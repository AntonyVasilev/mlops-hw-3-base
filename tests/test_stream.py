import asyncio
import json

import anyio
import pytest

from nimbusdesk import api
from nimbusdesk.settings import load_config

USER = {"user_id": "stream-test", "tenant_id": "local-test", "role": "user"}


@pytest.fixture
def runs(monkeypatch):
    persisted = []
    config = {**load_config(), "request_deadline_seconds": 0.15}
    monkeypatch.setattr(api, "load_config", lambda _: config)
    monkeypatch.setattr(api, "conversation_locks", {})
    monkeypatch.setattr(api, "run_semaphore", asyncio.Semaphore(1))
    monkeypatch.setattr(api.db, "create_conversation", lambda *_: None)
    monkeypatch.setattr(api.db, "record_run", lambda *_: persisted.append("running") or True)
    monkeypatch.setattr(api.db, "finish_run", lambda _, state, trace: persisted.append(state))
    async def inline(function, *args):
        return function(*args)

    monkeypatch.setattr(api.asyncio, "to_thread", inline)
    return persisted


async def test_deadline_joins_worker_before_returning_capacity(monkeypatch, runs):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def stalled_agent(*_):
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            assert api.run_semaphore.locked()
            cancelled.set()

    monkeypatch.setattr(api, "run_agent", stalled_agent)
    response = await api.chat_stream(
        api.ChatRequest(conversation_id="deadline", text="test"), USER, "deadline-001",
    )
    frames = [frame async for frame in response.body_iterator]
    assert started.is_set() and cancelled.is_set()
    assert not api.run_semaphore.locked()
    assert runs == ["running", "failed"]
    assert frames[-1].startswith("event: error")


async def test_deadline_counts_waiting_for_a_conversation(monkeypatch, runs):
    async def unexpected_agent(*_):
        pytest.fail("Agent should not launch while its conversation is locked")

    monkeypatch.setattr(api, "run_agent", unexpected_agent)
    lock = api.conversation_locks.setdefault("wait", asyncio.Lock())
    async with lock:
        response = await api.chat_stream(
            api.ChatRequest(conversation_id="wait", text="test"), USER, "wait-test-001",
        )
        frames = [frame async for frame in response.body_iterator]
    assert runs == ["running", "failed"]
    assert "deadline" in frames[-1]


@pytest.mark.parametrize("disconnect_after", ["meta", "token"])
async def test_asgi_disconnect_closes_generator(monkeypatch, runs, disconnect_after):
    disconnected = asyncio.Event()
    cancelled = asyncio.Event()
    sent_body = False

    async def stalled_agent(*args):
        on_event = args[-2]
        try:
            await on_event("token", {"text": "partial"})
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(api, "run_agent", stalled_agent)
    async def injected_user():
        return USER

    monkeypatch.setitem(api.app.dependency_overrides, api.current_user, injected_user)

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": json.dumps(
                {"conversation_id": "disconnect", "text": "test"}
            ).encode()}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        body = message.get("body", b"")
        if body.startswith(f"event: {disconnect_after}\n".encode()):
            disconnected.set()
            await anyio.sleep_forever()

    scope = {
        "type": "http", "asgi": {"spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/stream", "query_string": b"",
        "headers": [
            (b"authorization", b"Bearer local-stream-test"),
            (b"idempotency-key", b"disconnect-test-001"),
            (b"content-type", b"application/json"),
        ],
    }
    await asyncio.wait_for(api.app(scope, receive, send), timeout=2)
    assert disconnected.is_set()
    assert cancelled.is_set() == (disconnect_after == "token")
    assert runs == ["running", "cancelled"]
