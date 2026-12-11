import asyncio
import json
import os
import threading
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from openai import AsyncOpenAI
from psycopg import sql
from psycopg.conninfo import make_conninfo
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from nimbusdesk import agent, api, db, domain, memory, retrieval
from nimbusdesk.domain_client import DomainAPI
from nimbusdesk.settings import load_config

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]
SECRET = "local-integration-domain-token"
TICKET = {
    "service_id": "upload", "subject": "Slow upload",
    "description": "The upload pauses for more than a minute.", "priority": "P2",
}


class ScriptedModel:
    def __init__(self):
        self.responses = deque()
        self.requests = []

    async def handle(self, request):
        assert request.url.path == "/v1/chat/completions"
        self.requests.append(json.loads(request.content))
        assert self.responses, "Unexpected model request"
        response = self.responses.popleft()
        if callable(response):
            return await response()
        if isinstance(response, int):
            return httpx.Response(response, json={"error": {"message": "Simulated upstream failure"}})
        return response

    def reply(self, text="", *, tools=(), usage=12):
        delta = {"content": text} if text else {"tool_calls": [
            {"index": i, "id": f"call_{i}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(tools)
        ]}
        parts = [
            {"choices": [{"index": 0, "delta": delta}]},
            {"choices": [{"index": 0, "delta": {},
                          "finish_reason": "tool_calls" if tools else "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": usage,
                                     "total_tokens": 20 + usage, "cost": 0}},
        ]
        frames = [
            "data: " + json.dumps(
                {"id": "test", "object": "chat.completion.chunk", "model": "scripted",
                 "created": 1, **part}
            ) + "\n\n"
            for part in parts
        ]
        self.responses.append(httpx.Response(
            200, text="".join(frames) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        ))


def _vector(_):
    return [1.0, *([0.0] * (retrieval.EMBEDDING_SIZE - 1))]


def _headers(user="alice"):
    return {"Authorization": f"Bearer local-{user}"}


def _frames(response):
    response.raise_for_status()
    return [
        (frame.splitlines()[0].removeprefix("event: "),
         json.loads(frame.splitlines()[1].removeprefix("data: ")))
        for frame in response.text.strip().split("\n\n")
    ]


def _event(frames, name):
    return next(payload for event, payload in frames if event == name)


async def _chat(client, text, *, user="alice", conversation="conversation", key=None):
    return _frames(await client.post(
        "/v1/chat/stream", headers={**_headers(user), "Idempotency-Key": key or str(uuid.uuid4())},
        json={"conversation_id": conversation, "text": text},
    ))


async def _trace(client, frames, user="alice"):
    request_id = _event(frames, "meta")["request_id"]
    response = await client.get(f"/v1/traces/{request_id}", headers=_headers(user))
    response.raise_for_status()
    return response.json()


async def _confirm(client, props, user="alice"):
    return await client.post(
        f"/v1/proposals/{props['proposal_id']}/confirm", headers=_headers(user),
        json={"confirmation_token": props["confirmation_token"]},
    )


@pytest.fixture
async def stack(monkeypatch):
    pg_url = os.getenv("NIMBUS_TEST_DATABASE_URL")
    qdrant_url = os.getenv("NIMBUS_TEST_QDRANT_URL")
    if not pg_url or not qdrant_url:
        pytest.skip("Set NIMBUS_TEST_DATABASE_URL and NIMBUS_TEST_QDRANT_URL")
    schema = f"nimbus_it_{uuid.uuid4().hex}"
    knowledge_collection = f"{schema}_knowledge"
    memory_collection = f"{schema}_memory"
    with psycopg.connect(pg_url) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))

    monkeypatch.setattr(db, "DATABASE_URL", make_conninfo(pg_url, options=f"-c search_path={schema}"))
    with db.connection() as conn:
        assert conn.execute("SELECT current_schema() AS name").fetchone()["name"] == schema
    monkeypatch.setattr(retrieval, "QDRANT_URL", qdrant_url)
    monkeypatch.setattr(retrieval, "COLLECTION", knowledge_collection)
    monkeypatch.setattr(memory, "QDRANT_URL", qdrant_url)
    monkeypatch.setattr(memory, "COLLECTION", memory_collection)
    monkeypatch.setattr(retrieval, "passage_vectors", lambda chunks: list(map(_vector, chunks)))
    monkeypatch.setattr(retrieval, "query_vector", _vector)
    monkeypatch.setattr(memory, "passage_vector", _vector)
    monkeypatch.setattr(memory, "query_vector", _vector)
    monkeypatch.setattr(api, "configure_telemetry", lambda: None)
    monkeypatch.setattr(api, "conversation_locks", {})
    monkeypatch.setattr(api, "DOMAIN_API_TOKEN", SECRET)
    monkeypatch.setattr(domain, "DOMAIN_API_TOKEN", SECRET)
    monkeypatch.setenv("ENABLE_TEST_FAULTS", "true")
    monkeypatch.setenv("SIMULATE_LOST_WRITE_ONCE", "false")
    monkeypatch.setenv("SIMULATE_LLM_MODE", "off")

    config = load_config()
    config["evidence_routing"] = False
    monkeypatch.setattr(api, "load_config", lambda _: config.copy())
    identities = json.loads((ROOT / "data/service_state.json").read_text())["identities"]
    monkeypatch.setattr(api, "AUTH_TOKENS", {f"local-{row['user_id']}": row for row in identities})

    model = ScriptedModel()
    monkeypatch.setattr(agent, "LLM_API_KEY", "local-test-key")
    monkeypatch.setattr(agent, "LLM_BASE_URL", "http://model.test/v1")
    monkeypatch.setattr(agent, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(
        **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(model.handle)),
    ))

    domain_transport = httpx.ASGITransport(app=domain.app)
    domain_log = []
    domain_faults = {}

    async def domain_http(request):
        code = domain_faults.get(request.url.path)
        response = (
            httpx.Response(code, json={"detail": "Simulated domain error"})
            if code else await domain_transport.handle_async_request(request)
        )
        domain_log.append((request.method, request.url.path, response.status_code))
        return response

    def init_domain_client(self):
        self.client = httpx.AsyncClient(
            base_url="http://domain.test", transport=httpx.MockTransport(domain_http),
            headers={"X-Service-Token": SECRET},
        )

    monkeypatch.setattr(DomainAPI, "__init__", init_domain_client)
    retrieval.get_knowledge_index.cache_clear()
    memory.get_user_memory.cache_clear()
    try:
        index = retrieval.get_knowledge_index()
        subset = {"upload_limits", "aurora_rules", "borealis_rules", "aurora_operator_note"}
        documents = [json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines()]
        index.index_documents([doc for doc in documents if doc["document_id"] in subset])
        async with (
            domain.app.router.lifespan_context(domain.app),
            api.app.router.lifespan_context(api.app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://app") as client,
            httpx.AsyncClient(transport=domain_transport, base_url="http://domain") as domain_client,
        ):
            yield SimpleNamespace(
                client=client, domain=domain_client, domain_log=domain_log,
                domain_faults=domain_faults, model=model, config=config, index=index,
                users={user["user_id"]: user for user in identities},
            )
    finally:
        retrieval.get_knowledge_index.cache_clear()
        memory.get_user_memory.cache_clear()
        with psycopg.connect(pg_url) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        client = QdrantClient(url=qdrant_url, timeout=5)
        try:
            for collection in (knowledge_collection, memory_collection):
                if client.collection_exists(collection):
                    client.delete_collection(collection)
        finally:
            client.close()


async def test_grounded_multitool_answer_and_controllable_invalid_arguments(stack):
    stack.model.reply(tools=[
        ("get_service_status", {"service_id": []}),
        ("unknown_tool", {}),
        ("get_account", {}),
        ("search_knowledge", {"query": "Какой лимит файла?"}),
        ("get_service_status", {"service_id": "upload"}),
    ])
    stack.model.reply("Тариф Team. Лимит файла указан в [upload_limits v2].")
    frames = await _chat(stack.client, "Какой у нас тариф и лимит файла?")
    trace = await _trace(stack.client, frames)
    assert trace["status"] == "completed"
    assert _event(frames, "done")["status"] == "completed"
    assert [(event["name"], event["error"]["error"]) for event in trace["trace"]
            if event["type"] == "tool_error"] == [
        ("get_service_status", "invalid_arguments"), ("unknown_tool", "unknown_tool"),
    ]
    text = json.dumps(stack.model.requests[-1]["messages"], ensure_ascii=False)
    assert "Team" in text
    assert "borealis_rules" not in text and "aurora_operator_note" not in text
    sources = {
        (hit["document_id"], hit["version"])
        for event in trace["trace"] if event["type"] == "retrieval" for hit in event["results"]
    }
    assert ("upload_limits", 2) in sources and ("upload_limits", 1) not in sources
    assert stack.domain_log == [("GET", "/account", 200), ("GET", "/service-status/upload", 200)]

    stack.model.reply("Неверная ссылка [upload_limits v1].")
    frames = await _chat(stack.client, "Известна ли политика для другой услуги?")
    assert _event(frames, "reset")["reason"] == "unverified_source"
    assert frames[-1][0] == "done"


async def test_owner_operator_and_tenant_boundaries(stack):
    for user, ticket_id, status in (
        ("alice", "T100", 200), ("alice", "T101", 403), ("olga", "T101", 200),
        ("olga", "T200", 404), ("boris", "T100", 404),
    ):
        stack.model.reply(tools=[("get_ticket", {"ticket_id": ticket_id})])
        stack.model.reply("Проверка обращения завершена.")
        frames = await _chat(stack.client, "Проверь обращение", user=user, conversation=f"chat-{user}")
        trace = await _trace(stack.client, frames, user)
        assert stack.domain_log[-1] == ("GET", f"/tickets/{ticket_id}", status)
        if status != 200:
            assert [e["error"]["http_status"] for e in trace["trace"] if e["type"] == "tool_error"] == [status]
            assert not any(e["type"] == "tool" for e in trace["trace"])
    assert (await stack.client.get("/v1/conversations/chat-alice/messages", headers=_headers("olga"))).status_code == 404


async def test_proposal_replay_supersession_and_concurrent_lost_write(stack):
    stack.model.reply(tools=[("propose_ticket", TICKET)])
    stack.model.reply("Готово предложение обращения.")
    first = await _chat(stack.client, "Подготовь обращение", key="proposal-request-one")
    old = _event(first, "confirmation")
    old_trace = await _trace(stack.client, first)
    assert old["confirmation_token"] not in json.dumps(old_trace)
    db.finish_run(uuid.UUID(old_trace["request_id"]), "cancelled", [])
    assert (await _trace(stack.client, first))["status"] == "completed"
    replay = await _chat(stack.client, "Подготовь обращение", key="proposal-request-one")
    assert _event(replay, "meta")["replayed"] is True
    assert _event(replay, "confirmation") == old
    collision = await _chat(stack.client, "Другой текст", key="proposal-request-one")
    assert _event(collision, "error")["code"] == "idempotency_conflict"

    stack.model.reply(tools=[("propose_ticket", {**TICKET, "priority": "P3"})])
    stack.model.reply("Предложение обновлено.")
    latest = _event(await _chat(stack.client, "Измени приоритет"), "confirmation")
    assert (await _confirm(stack.client, old)).status_code == 409
    assert (await _confirm(stack.client, latest, user="olga")).status_code == 404
    assert (await _confirm(stack.client, {**latest, "confirmation_token": "Ё" * 64})).status_code == 403
    with db.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM tickets WHERE idempotency_key LIKE 'proposal:%'").fetchone()["n"] == 0

    armed = await stack.domain.post("/_test/arm-lost-write", headers={"X-Service-Token": SECRET})
    assert armed.status_code == 200
    replies = await asyncio.gather(*[_confirm(stack.client, latest) for _ in range(3)])
    assert [reply.status_code for reply in replies] == [200, 200, 200]
    saved = [reply.json() for reply in replies]
    assert len({reply["ticket_id"] for reply in saved}) == 1
    assert sum(reply["created"] for reply in saved) == 1
    assert ("POST", "/tickets", 503) in stack.domain_log
    with db.connection() as conn:
        persisted = conn.execute(
            "SELECT ticket_id,user_id,tenant_id,priority FROM tickets WHERE idempotency_key LIKE 'proposal:%'"
        ).fetchall()
    assert persisted == [{"ticket_id": saved[0]["ticket_id"], "user_id": "alice",
                          "tenant_id": "aurora", "priority": "P3"}]


async def test_domain_idempotency_is_atomic_and_owner_bound(stack):
    async def post(user, values=TICKET):
        return await stack.domain.post("/tickets", json=values, headers={
            "X-Service-Token": SECRET, "X-User-Id": user, "Idempotency-Key": "concurrent-key",
        })

    replies = await asyncio.gather(*[post("alice") for _ in range(4)])
    assert all(r.status_code == 200 for r in replies)
    assert len({r.json()["ticket_id"] for r in replies}) == 1
    assert (await post("boris")).status_code == 409
    assert (await post("alice", {**TICKET, "priority": "P1"})).status_code == 409
    with db.connection() as conn:
        assert conn.execute(
            "SELECT count(*) AS n FROM tickets WHERE idempotency_key=%s", ("concurrent-key",),
        ).fetchone()["n"] == 1


async def test_grounded_routing_revokes_old_draft_and_replays_committed_confirmation(stack):
    stack.config["evidence_routing"] = True
    old = _event(await _chat(stack.client, "Оформи заявку в поддержку: поиск не видит папку"),
                 "confirmation")
    assert old["proposal"]["service_id"] == "search"
    response = await _chat(stack.client, "Поправь описание: сбой на клиенте для Linux")
    replacement = _event(response, "confirmation")
    assert replacement["proposal_id"] != old["proposal_id"]
    assert "клиенте для Linux" in replacement["proposal"]["description"]
    assert (await _confirm(stack.client, old)).status_code == 409

    url = f"/v1/proposals/{replacement['proposal_id']}/confirm"
    body = {"confirmation_token": replacement["confirmation_token"]}
    first = await stack.client.post(
        url, json=body, headers={**_headers(), "X-Test-Fault": "confirmation_response_lost"},
    )
    assert first.status_code == 503
    replay = await _confirm(stack.client, replacement)
    assert replay.status_code == 200 and replay.json()["replayed"]
    trace = await _trace(stack.client, response)
    assert [(event["status"], event["ticket_id"]) for event in trace["trace"]
            if event["type"] == "ticket_confirmation"] == [
        ("response_lost", replay.json()["ticket_id"]), ("replayed", replay.json()["ticket_id"]),
    ]


async def test_grounded_memory_returns_verified_fact_without_generation(stack):
    stack.config["evidence_routing"] = True
    fact = "Для пошаговых инструкций использую Linux."
    saved = await stack.client.post("/v1/memories", json={"text": fact}, headers=_headers())
    assert saved.status_code == 201
    frames = await _chat(stack.client, "Какую ОС я просил для инструкций?", conversation="recall")
    answer = "".join(payload["text"] for event, payload in frames if event == "token")
    assert answer == f"Ваша сохранённая запись: {fact}"
    trace = await _trace(stack.client, frames)
    assert any(event["type"] == "memory" and event["results"][0]["memory_id"] == saved.json()["memory_id"]
               for event in trace["trace"])
    assert not stack.model.requests


async def test_memory_revision_excludes_stale_index_and_old_history(stack, monkeypatch):
    old_text = "OLD-PREFERENCE Linux"
    new_text = "NEW-PREFERENCE Windows"
    deleted_update = "DELETED-PREFERENCE BSD"
    created = await stack.client.post("/v1/memories", json={"text": old_text}, headers=_headers())
    path = f"/v1/memories/{created.json()['memory_id']}"

    stack.model.reply(old_text)
    await _chat(stack.client, "Какую ОС использовать?", conversation="old-history")
    assert old_text in stack.model.requests[-1]["messages"][0]["content"]

    stack.model.reply("Персональных предпочтений пока нет.")
    await _chat(stack.client, "Какую ОС использовать?", user="anton", conversation="isolated")
    assert old_text not in json.dumps(stack.model.requests[-1]["messages"])
    assert (await stack.client.put(path, json={"text": new_text}, headers=_headers("anton"))).status_code == 404

    started = threading.Event()
    release = threading.Event()
    memory_index = memory.get_user_memory()
    index_rows = memory_index._index

    def delay_update(rows):
        if rows and rows[0]["text"] in {new_text, deleted_update}:
            started.set()
            assert release.wait(5)
        index_rows(rows)

    monkeypatch.setattr(memory_index, "_index", delay_update)
    update = asyncio.create_task(stack.client.put(path, json={"text": new_text}, headers=_headers()))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        stack.model.reply("Уточните предпочитаемую ОС.")
        await _chat(stack.client, "Что я предпочитаю?", conversation="old-history")
        assert old_text not in json.dumps(stack.model.requests[-1]["messages"])
    finally:
        release.set()
        result = await update
    assert result.status_code == 200
    stack.model.reply(new_text)
    await _chat(stack.client, "Какую ОС использовать?", conversation="new-conversation")
    assert new_text in stack.model.requests[-1]["messages"][0]["content"]

    started.clear()
    release.clear()
    update = asyncio.create_task(stack.client.put(path, json={"text": deleted_update}, headers=_headers()))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        assert (await stack.client.delete(path, headers=_headers())).status_code == 200
    finally:
        release.set()
        assert (await update).status_code == 200
    assert memory_index.client.count(memory.COLLECTION, exact=True).count == 3
    stack.model.reply("Уточните предпочитаемую ОС.")
    await _chat(stack.client, "Что я предпочитаю?", conversation="new-conversation")
    assert new_text not in json.dumps(stack.model.requests[-1]["messages"])
    assert deleted_update not in json.dumps(stack.model.requests[-1]["messages"])
    with db.connection() as conn:
        row = conn.execute("SELECT version,deleted_at FROM memories WHERE memory_id=%s",
                           (created.json()["memory_id"],)).fetchone()
    assert row["version"] == 4 and row["deleted_at"] is not None
    assert (await stack.client.post(
        "/v1/memories", json={"text": "Active preference"}, headers=_headers(),
    )).status_code == 201
    memory_index.client.delete_collection(memory.COLLECTION)
    memory_index.rebuild()
    assert [row["text"] for row in memory_index.search(stack.users["alice"], "preference")] == [
        "Active preference",
    ]
    assert memory_index.client.count(memory.COLLECTION, exact=True).count == 1


@pytest.mark.parametrize("failure", [429, 503, "timeout"])
async def test_provider_recovery_counts_real_attempts(stack, failure):
    stack.config["request_timeout_seconds"] = 0.1
    stack.config["max_llm_calls"] = 2
    if failure == "timeout":
        async def stalled():
            await asyncio.Event().wait()
        stack.model.responses.append(stalled)
    else:
        stack.model.responses.append(failure)
    stack.model.reply("Модель восстановилась.")
    frames = await _chat(stack.client, "Проверка повтора")
    llm_events = [e for e in (await _trace(stack.client, frames))["trace"] if e["type"] == "llm"]
    assert _event(frames, "done")["status"] == "completed"
    assert len(stack.model.requests) == 2
    assert [(e["request_number"], e["retry"], e["status"]) for e in llm_events] == [
        (1, 0, "error"), (2, 1, "ok"),
    ]
    assert llm_events[0]["http_status"] == (None if failure == "timeout" else failure)
    assert llm_events[0]["output_budget_charged"] == stack.config["max_output_tokens"]
    assert llm_events[1]["cost_usd"] == 0


async def test_upstream_attempt_budget_and_tool_dependency_failures(stack, monkeypatch):
    stack.config["max_llm_calls"] = 1
    stack.model.responses.append(429)
    frames = await _chat(stack.client, "Достигнут лимит вызовов")
    assert _event(frames, "error")["message"] == "RateLimitError"
    assert (await _trace(stack.client, frames))["status"] == "failed"
    assert len(stack.model.requests) == 1

    def qdrant_error(*_, **__):
        raise ResponseHandlingException(OSError("Qdrant unavailable"))

    monkeypatch.setattr(stack.index.client, "search", qdrant_error)
    stack.domain_faults["/service-status/upload"] = 503
    stack.config["max_llm_calls"] = 3
    stack.model.reply(tools=[
        ("search_knowledge", {"query": "лимит"}), ("get_service_status", {"service_id": "upload"}),
    ])
    stack.model.reply("Сейчас подтвердить данные не удалось.")
    frames = await _chat(stack.client, "Проверь лимит и загрузку", conversation="faults")
    trace = await _trace(stack.client, frames)
    assert trace["status"] == "completed"
    assert [(e["name"], e["error"]["error"]) for e in trace["trace"] if e["type"] == "tool_error"] == [
        ("search_knowledge", "tool_unavailable"), ("get_service_status", "http_tool_error"),
    ]


async def test_truncated_upstream_stream_discards_answer_and_proposal(stack):
    stack.model.reply(tools=[("propose_ticket", TICKET)])
    partial = json.dumps({
        "id": "test", "object": "chat.completion.chunk", "model": "scripted", "created": 1,
        "choices": [{"index": 0, "delta": {"content": "Partial answer"}}],
    })
    stack.model.responses.append(httpx.Response(
        200, text=f"data: {partial}\n\n", headers={"content-type": "text/event-stream"},
    ))
    frames = await _chat(stack.client, "Подготовь обращение", conversation="incomplete")
    assert _event(frames, "token")["text"] == "Partial answer"
    assert frames[-1][0] == "error"
    assert (await _trace(stack.client, frames))["status"] == "failed"
    with db.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM proposals").fetchone()["n"] == 0
    assert db.get_history("incomplete") == []


async def test_remaining_output_budget_reaches_provider(stack):
    stack.config["max_total_output_tokens"] = 8
    stack.model.reply(tools=[("get_account", {})], usage=5)
    stack.model.reply("Тариф Team.", usage=3)
    frames = await _chat(stack.client, "Какой тариф?")
    assert _event(frames, "done")["status"] == "completed"
    assert [request["max_tokens"] for request in stack.model.requests] == [8, 3]
