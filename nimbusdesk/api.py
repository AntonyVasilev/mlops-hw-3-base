import asyncio
import hashlib
import hmac
import json
import logging
import os
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

import anyio
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from opentelemetry import trace as otel
from pydantic import BaseModel, Field

from nimbusdesk import db
from nimbusdesk.agent import format_events, run_agent
from nimbusdesk.concurrency import run_sync
from nimbusdesk.domain import seed_domain
from nimbusdesk.domain_client import DomainAPI
from nimbusdesk.memory import get_user_memory
from nimbusdesk.observability import configure_telemetry, get_tracer
from nimbusdesk.reproducibility import digest, runtime_manifest
from nimbusdesk.proposals import confirmation_token, payload_fingerprint, token_hash
from nimbusdesk.settings import (
    AUTH_TOKENS,
    CONFIG_PATH,
    DOMAIN_API_TOKEN,
    DOMAIN_API_URL,
    LLM_API_KEY,
    LLM_BASE_URL,
    JAEGER_QUERY_URL,
    QDRANT_URL,
    load_config,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nimbusdesk")
conversation_locks: dict[str, asyncio.Lock] = {}
run_semaphore: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global run_semaphore
    db.initialize()
    seed_domain()
    configure_telemetry()
    config = load_config(CONFIG_PATH)
    run_semaphore = asyncio.Semaphore(config["max_concurrency"])
    yield


app = FastAPI(title="NimbusDesk support agent", version="1.0.0", lifespan=lifespan)


class ConversationRequest(BaseModel):
    conversation_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,80}$")


class ChatRequest(BaseModel):
    conversation_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    text: str = Field(min_length=1, max_length=8000)


class MemoryRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class ConfirmRequest(BaseModel):
    confirmation_token: str = Field(min_length=24, max_length=256)


def current_user(authorization: Annotated[str | None, Header()] = None) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required")
    token = authorization.removeprefix("Bearer ")
    user = AUTH_TOKENS.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid bearer token")
    if set(user) != {"user_id", "tenant_id", "role"}:
        raise HTTPException(status_code=500, detail="Invalid token identity configuration")
    return user


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _run_for_key(user: dict, conversation_id: str, key: str):
    with db.connection() as conn:
        return conn.execute(
            """SELECT request_id,request_hash,status,response_text,config_version,trace
               FROM request_runs
               WHERE user_id=%s AND conversation_id=%s AND idempotency_key=%s""",
            (user["user_id"], conversation_id, key),
        ).fetchone()


@app.get("/health")
async def health():
    dependencies = {}
    try:
        with db.connection() as conn:
            conn.execute("SELECT 1")
        dependencies["postgres"] = "ok"
    except Exception as exc:
        logger.warning("postgres health check failed: %s", type(exc).__name__)
        dependencies["postgres"] = "unavailable"
    for service, url in (
        ("qdrant", f"{QDRANT_URL.rstrip('/')}/healthz"),
        ("domain_api", f"{DOMAIN_API_URL.rstrip('/')}/health"),
        ("jaeger", JAEGER_QUERY_URL),
    ):
        try:
            headers = {"X-Service-Token": DOMAIN_API_TOKEN} if service == "domain_api" else {}
            async with httpx.AsyncClient(timeout=2) as client:
                response = await client.get(url, headers=headers)
                response.raise_for_status()
            dependencies[service] = "ok"
        except httpx.HTTPError:
            dependencies[service] = "unavailable"
    required_ok = all(
        dependencies.get(key) == "ok" for key in ("postgres", "qdrant", "domain_api", "jaeger")
    )
    body = {"status": "ok" if required_ok else "degraded", "dependencies": dependencies}
    if not required_ok:
        raise HTTPException(status_code=503, detail=body)
    return body


@app.get("/health/runtime")
def runtime():
    return runtime_manifest(load_config(CONFIG_PATH))


@app.get("/health/llm")
async def llm_health(probe: bool = False):
    config = load_config(CONFIG_PATH)
    model = config["model"]
    result = {"model": model, "backend": os.getenv("LLM_BACKEND", "provider")}
    if not LLM_API_KEY:
        return {**result, "catalog": "not_configured", "generation": "not_configured"}
    async with httpx.AsyncClient(
        base_url=LLM_BASE_URL.rstrip("/") + "/", timeout=10,
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
    ) as client:
        try:
            response = await client.get("models")
            response.raise_for_status()
            entry = next((row for row in response.json()["data"] if row["id"] == model), None)
            result["catalog"] = "listed" if entry else "not_listed"
            if entry:
                result["pricing_per_token"] = entry.get("pricing")
                result["context_length"] = entry.get("context_length")
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            result["catalog"] = "unavailable"
            result["catalog_http_status"] = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None

        result["generation"] = "not_requested"
        if probe:
            try:
                response = await client.post("chat/completions", json={
                    "model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 8, "temperature": 0, "stream": False,
                })
                response.raise_for_status()
                result["generation"] = (
                    "available" if (response.json()["choices"][0]["message"].get("content") or "").strip()
                    else "empty"
                )
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                result["generation"] = "quota_exhausted" if status == 429 else "unavailable"
                result["generation_http_status"] = status
    return result


@app.post("/v1/conversations", status_code=201)
async def create_conversation(body: ConversationRequest, user: dict = Depends(current_user)):
    conversation_id = body.conversation_id or str(uuid.uuid4())
    try:
        await asyncio.to_thread(db.create_conversation, conversation_id, user)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"conversation_id": conversation_id}


@app.get("/v1/conversations/{conversation_id}/messages")
async def conversation_messages(conversation_id: str, user: dict = Depends(current_user)):
    try:
        messages = await asyncio.to_thread(db.get_history, conversation_id, 100, owner=user)
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    return {"messages": messages}


class ChatStreamResponse(StreamingResponse):
    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            # A disconnect can cancel ASGI send while the generator is suspended at yield.
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def _confirmation(row: dict, user: dict) -> dict:
    proposal_id = str(row["proposal_id"])
    result = {
        "proposal_id": proposal_id,
        "confirmation_token": confirmation_token(
            DOMAIN_API_TOKEN, proposal_id, user, row["payload_hash"],
        ),
    }
    if "payload" in row:
        result["proposal"] = row["payload"]
    return result


def _replay_confirmations(run: dict, user: dict) -> list[dict]:
    legacy_ids = [
        event["proposal_id"] for event in run["trace"]
        if event.get("type") == "proposal" and event.get("proposal_id")
    ]
    with db.connection() as conn:
        rows = conn.execute(
            """SELECT proposal_id,payload_hash,payload FROM proposals
               WHERE user_id=%s AND tenant_id=%s AND status IN ('pending','confirmed','created')
                 AND (request_id=%s OR (request_id IS NULL AND proposal_id::text=ANY(%s)))""",
            (user["user_id"], user["tenant_id"], run["request_id"], legacy_ids),
        ).fetchall()
    return [_confirmation(row, user) for row in rows] if DOMAIN_API_TOKEN else []


@app.post("/v1/chat/stream")
async def chat_stream(
    body: ChatRequest,
    user: dict = Depends(current_user),
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")] = "",
    x_test_fault: Annotated[str | None, Header(alias="X-Test-Fault")] = None,
):
    loop = asyncio.get_running_loop()
    accepted = loop.time()
    if not 8 <= len(idempotency_key) <= 128:
        raise HTTPException(status_code=422, detail="Idempotency-Key must be 8-128 characters")
    config = load_config(CONFIG_PATH)
    deadline = accepted + config["request_deadline_seconds"]
    try:
        async with asyncio.timeout_at(deadline):
            await asyncio.to_thread(db.create_conversation, body.conversation_id, user)
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail="Request deadline exceeded before streaming") from exc

    test_fault = None
    if os.getenv("ENABLE_TEST_FAULTS", "false").lower() == "true":
        test_fault = x_test_fault or {
            "429": "llm_429", "5xx": "llm_5xx", "timeout": "llm_timeout", "cancel": "cancel_stream",
        }.get(os.getenv("SIMULATE_LLM_MODE", "off").lower())
    request_id = uuid.uuid4()
    fingerprint = hashlib.sha256(body.text.encode("utf-8")).hexdigest()
    trace = [
        {"type": "request", "request_id": str(request_id), "config_version": config["version"],
         "prompt_version": config["prompt_version"], "model": config["model"],
         "context_limit_chars": config["max_context_chars"]}
    ]

    async def stream():
        span = get_tracer().start_span("chat.request", attributes={"request.id": str(request_id)})
        context = otel.set_span_in_context(span)
        delivery = get_tracer().start_span("sse.delivery", context=context)
        span_id = span.get_span_context()
        trace[0]["otel_trace_id"] = f"{span_id.trace_id:032x}" if span_id.is_valid else None
        trace[0]["config_sha256"] = digest(config)
        registered = terminal = False
        worker = None
        first_text_at = None
        events = asyncio.Queue(maxsize=32)

        async def on_event(name, data):
            await events.put((name, data))

        async def generate():
            lock = conversation_locks.setdefault(body.conversation_id, asyncio.Lock())
            with get_tracer().start_as_current_span("agent.run", context=context) as span:
                span.set_attribute("request.id", str(request_id))
                span.set_attribute("agent.config_version", config["version"])
                async with AsyncExitStack() as stack:
                    async with asyncio.timeout_at(deadline):
                        await stack.enter_async_context(lock)
                        assert run_semaphore is not None
                        await stack.enter_async_context(run_semaphore)
                        if test_fault in {"llm_unavailable", "qdrant_unavailable"}:
                            raise RuntimeError(f"Injected test fault: {test_fault}")
                        answer, stats = await run_agent(
                            user, body.conversation_id, body.text, config, trace, on_event, test_fault,
                        )
                        await events.join()

                    proposal = stats.pop("proposal", None)
                    confirmation = None
                    if proposal:
                        confirmation = _confirmation(
                            {"proposal_id": proposal["proposal_id"], "payload": proposal["proposal"],
                             "payload_hash": payload_fingerprint(proposal["proposal"])},
                            user,
                        )
                        proposal["confirmation_hash"] = token_hash(confirmation["confirmation_token"])
                    memory_revision = stats.pop("memory_revision")
                    trace.append(
                        {"type": "response",
                         "ttft_ms": (round((first_text_at - accepted) * 1000, 2)
                                     if first_text_at is not None else None),
                         "duration_ms": round((loop.time() - accepted) * 1000, 2),
                         "state": "completed", **stats}
                    )
                    # Once the atomic commit starts, resolve its outcome before releasing the slot.
                    with get_tracer().start_as_current_span("history.persist"):
                        await run_sync(
                            db.complete_run, request_id, body.conversation_id, user,
                            body.text, answer, trace, memory_revision, proposal,
                        )
                    return confirmation

        try:
            with anyio.CancelScope(shield=True):
                registered = await asyncio.to_thread(
                    db.record_run, request_id, user["user_id"], body.conversation_id,
                    idempotency_key, fingerprint, config["version"],
                )
            if not registered:
                existing = await asyncio.to_thread(_run_for_key, user, body.conversation_id, idempotency_key)
                if existing["request_hash"] != fingerprint:
                    yield _event("error", {"code": "idempotency_conflict"})
                elif existing["status"] == "completed":
                    yield _event("meta", {
                        "request_id": str(existing["request_id"]),
                        "config_version": existing["config_version"], "replayed": True,
                    })
                    for part in format_events(existing["response_text"] or ""):
                        yield _event("token", {"text": part})
                    for confirmation in await asyncio.to_thread(_replay_confirmations, existing, user):
                        yield _event("confirmation", confirmation)
                    yield _event("done", {"status": "completed", "replayed": True})
                else:
                    code = (
                        "request_already_in_progress" if existing["status"] == "running"
                        else "request_not_replayable_use_new_key"
                    )
                    yield _event("error", {"code": code})
                return

            yield _event("meta", {
                "request_id": str(request_id), "config_version": config["version"], "replayed": False,
            })
            yield _event("status", {"state": "running"})
            worker = asyncio.create_task(generate())

            def wake_on_completion(_):
                if events.empty():
                    events.put_nowait(None)

            worker.add_done_callback(wake_on_completion)
            while not worker.done() or not events.empty():
                event = await events.get()
                if event is None:
                    events.task_done()
                    break
                name, data = event
                if name == "token" and data.get("text", "").strip() and first_text_at is None:
                    first_text_at = loop.time()
                    delivery.set_attribute("response.ttft_ms", (first_text_at - accepted) * 1000)
                yield _event(name, data)
                events.task_done()
            confirmation = await worker
            terminal = True
            delivery.set_attribute("request.status", "completed")
            if confirmation:
                yield _event("confirmation", confirmation)
            yield _event("done", {"status": "completed"})
        except Exception as exc:
            if not isinstance(exc, (TimeoutError, RuntimeError)):
                logger.warning("Request %s failed: %s", request_id, type(exc).__name__)
            trace.append({
                "type": "request_error", "error_type": type(exc).__name__,
                "reason": ("deadline" if isinstance(exc, TimeoutError) else
                           "budget" if isinstance(exc, RuntimeError) and "budget" in str(exc) else "error"),
                "duration_ms": round((loop.time() - accepted) * 1000, 2),
                "ttft_ms": (round((first_text_at - accepted) * 1000, 2)
                            if first_text_at is not None else None),
            })
            delivery.set_attribute("request.status", "failed")
            if registered:
                with anyio.CancelScope(shield=True):
                    await asyncio.to_thread(db.finish_run, request_id, "failed", trace)
                terminal = True
            code = "agent_failed" if isinstance(exc, (TimeoutError, RuntimeError)) else "dependency_error"
            message = str(exc)[:300] if isinstance(exc, RuntimeError) else (
                "Request deadline exceeded" if isinstance(exc, TimeoutError) else type(exc).__name__
            )
            yield _event("error", {"code": code, "message": message})
        finally:
            with anyio.CancelScope(shield=True):
                if worker is not None:
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                if registered and not terminal:
                    delivery.set_attribute("request.status", "cancelled")
                    trace.append({
                        "type": "stream_cancelled", "reason": "client_disconnected",
                        "duration_ms": round((loop.time() - accepted) * 1000, 2),
                        "ttft_ms": (round((first_text_at - accepted) * 1000, 2)
                                    if first_text_at is not None else None),
                    })
                    await asyncio.to_thread(db.finish_run, request_id, "cancelled", trace)
                delivery.set_attribute("request.duration_ms", (loop.time() - accepted) * 1000)
                delivery.end()
                span.end()

    return ChatStreamResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/memories", status_code=201)
def remember(body: MemoryRequest, user: dict = Depends(current_user)):
    memory_id = get_user_memory().save(user, body.text)
    return {"memory_id": memory_id, "version": 1}


@app.put("/v1/memories/{memory_id}")
def update_memory(memory_id: str, body: MemoryRequest, user: dict = Depends(current_user)):
    try:
        stored_id = get_user_memory().save(user, body.text, memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid memory ID") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Memory not found") from exc
    return {"memory_id": stored_id, "updated": True}


@app.delete("/v1/memories/{memory_id}")
def delete_memory(memory_id: str, user: dict = Depends(current_user)):
    try:
        deleted = get_user_memory().delete(user, memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid memory ID") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Memory not found") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True}


@app.delete("/v1/memories")
def clear_memories(user: dict = Depends(current_user)):
    count = get_user_memory().clear(user)
    return {"deleted_count": count}


def _authorize_proposal(proposal_id: uuid.UUID, token: str, user: dict) -> dict:
    with db.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
                     (user["user_id"], user["tenant_id"]))
        row = conn.execute(
            """SELECT * FROM proposals WHERE proposal_id=%s AND user_id=%s AND tenant_id=%s
               FOR UPDATE""",
            (proposal_id, user["user_id"], user["tenant_id"]),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Proposal not found")
        submitted_hash = token_hash(token)
        stored_match = hmac.compare_digest(row["confirmation_hash"], submitted_hash)
        replay_match = DOMAIN_API_TOKEN and hmac.compare_digest(
            token_hash(_confirmation(row, user)["confirmation_token"]), submitted_hash,
        )
        if (
            not (stored_match or replay_match)
            or not hmac.compare_digest(row["payload_hash"], payload_fingerprint(row["payload"]))
        ):
            raise HTTPException(status_code=403, detail="Confirmation does not match this proposal")
        if row["status"] == "pending":
            conn.execute("UPDATE proposals SET status='confirmed' WHERE proposal_id=%s", (proposal_id,))
        elif row["status"] not in {"confirmed", "created"}:
            raise HTTPException(status_code=409, detail="Proposal has been superseded or revoked")
        return row


def _finish_proposal(proposal_id: uuid.UUID, ticket_id: str) -> bool:
    with db.connection() as conn:
        return conn.execute(
            """UPDATE proposals SET status='created',ticket_id=%s
               WHERE proposal_id=%s AND status='confirmed'""",
            (ticket_id, proposal_id),
        ).rowcount == 1


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: uuid.UUID,
    body: ConfirmRequest,
    user: dict = Depends(current_user),
    x_test_fault: Annotated[str | None, Header(alias="X-Test-Fault")] = None,
):
    row = await asyncio.to_thread(_authorize_proposal, proposal_id, body.confirmation_token, user)
    started = asyncio.get_running_loop().time()
    request_id = row["request_id"]

    async def record(status, ticket_id=None):
        if request_id:
            await run_sync(db.append_trace, request_id, {
                "type": "ticket_confirmation", "status": status, "proposal_id": str(proposal_id),
                "ticket_id": ticket_id, "duration_ms": round(
                    (asyncio.get_running_loop().time() - started) * 1000, 2),
            })

    if row["status"] == "created":
        await record("replayed", row["ticket_id"])
        return {"ticket_id": row["ticket_id"], "created": False, "replayed": True}
    domain = DomainAPI()
    try:
        async with asyncio.timeout(12):
            ticket = await domain.create_ticket(row["payload"], user, f"proposal:{proposal_id}")
    except (httpx.HTTPError, TimeoutError) as exc:
        await record("unavailable")
        raise HTTPException(status_code=503, detail="Ticket service unavailable") from exc
    finally:
        await domain.close()
    created = await asyncio.to_thread(_finish_proposal, proposal_id, ticket["ticket_id"])
    lose_response = (
        created and x_test_fault == "confirmation_response_lost"
        and os.getenv("ENABLE_TEST_FAULTS", "").lower() == "true"
    )
    await record("response_lost" if lose_response else "created" if created else "replayed",
                 ticket["ticket_id"])
    if lose_response:
        raise HTTPException(status_code=503, detail="Simulated lost confirmation response")
    return {"ticket_id": ticket["ticket_id"], "created": created, "replayed": not created}


@app.get("/v1/traces/{request_id}")
def get_trace(request_id: str, user: dict = Depends(current_user)):
    try:
        parsed_id = uuid.UUID(request_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid request ID") from exc
    with db.connection() as conn:
        row = conn.execute(
            """SELECT r.request_id,r.conversation_id,r.config_version,r.status,r.trace
               FROM request_runs r JOIN conversations c USING (conversation_id)
               WHERE r.request_id=%s AND r.user_id=%s AND c.tenant_id=%s""",
            (parsed_id, user["user_id"], user["tenant_id"]),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    return dict(row)
