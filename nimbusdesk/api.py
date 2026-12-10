import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nimbusdesk import db
from nimbusdesk.agent import format_events, run_agent
from nimbusdesk.domain import seed_domain
from nimbusdesk.memory import get_user_memory
from nimbusdesk.observability import configure_telemetry, get_tracer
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
proposal_locks: dict[str, asyncio.Lock] = {}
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


class MemoryUpdateRequest(MemoryRequest):
    memory_id: str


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
            """SELECT request_id,request_hash,status,response_text,config_version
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
    dependencies["llm"] = await _llm_health()
    required_ok = all(
        dependencies.get(key) == "ok" for key in ("postgres", "qdrant", "domain_api", "jaeger")
    )
    body = {"status": "ok" if required_ok else "degraded", "dependencies": dependencies}
    if not required_ok:
        raise HTTPException(status_code=503, detail=body)
    return body


async def _llm_health():
    if not LLM_API_KEY:
        return {"status": "not_configured"}
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(
                f"{LLM_BASE_URL.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            )
            response.raise_for_status()
        return {"status": "available"}
    except httpx.HTTPError as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}


@app.get("/health/llm")
async def llm_health():
    return await _llm_health()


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
        await asyncio.to_thread(db.create_conversation, conversation_id, user)
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    messages = await asyncio.to_thread(db.get_history, conversation_id, 100)
    return {"messages": messages}


@app.post("/v1/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    user: dict = Depends(current_user),
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")] = "",
    x_test_fault: Annotated[str | None, Header(alias="X-Test-Fault")] = None,
):
    test_fault = x_test_fault
    if os.getenv("ENABLE_TEST_FAULTS", "false").lower() == "true" and not test_fault:
        test_fault = {
            "429": "llm_429",
            "5xx": "llm_5xx",
            "timeout": "llm_timeout",
            "cancel": "cancel_stream",
        }.get(os.getenv("SIMULATE_LLM_MODE", "off").lower())
    if not 8 <= len(idempotency_key) <= 128:
        raise HTTPException(status_code=422, detail="Idempotency-Key must be 8-128 characters")
    try:
        await asyncio.to_thread(db.create_conversation, body.conversation_id, user)
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    request_id = uuid.uuid4()
    fingerprint = hashlib.sha256(body.text.encode("utf-8")).hexdigest()
    config = load_config(CONFIG_PATH)

    async def stream():
        lock = conversation_locks.setdefault(body.conversation_id, asyncio.Lock())
        async with lock:
            existing = await asyncio.to_thread(
                _run_for_key, user, body.conversation_id, idempotency_key
            )
            if existing:
                if existing["request_hash"] != fingerprint:
                    yield _event("error", {"code": "idempotency_conflict"})
                    return
                if existing["status"] == "completed":
                    yield _event(
                        "meta",
                        {
                            "request_id": str(existing["request_id"]),
                            "config_version": existing["config_version"],
                            "replayed": True,
                        },
                    )
                    for part in format_events(existing["response_text"] or ""):
                        yield _event("token", {"text": part})
                    yield _event("done", {"status": "completed", "replayed": True})
                    return
                code = (
                    "request_already_in_progress"
                    if existing["status"] == "running"
                    else "request_not_replayable_use_new_key"
                )
                yield _event("error", {"code": code})
                return

            try:
                await asyncio.to_thread(
                    db.record_run,
                    request_id,
                    user["user_id"],
                    body.conversation_id,
                    idempotency_key,
                    fingerprint,
                    config["version"],
                )
            except psycopg.errors.UniqueViolation:
                yield _event("error", {"code": "request_already_in_progress"})
                return
            trace = [
                {
                    "type": "request",
                    "request_id": str(request_id),
                    "config_version": config["version"],
                    "prompt_version": config["prompt_version"],
                    "model": config["model"],
                    "context_limit_chars": config["max_context_chars"],
                }
            ]
            accepted = time.monotonic()
            yield _event(
                "meta",
                {"request_id": str(request_id), "config_version": config["version"], "replayed": False},
            )
            yield _event("status", {"state": "running"})
            try:
                assert run_semaphore is not None
                with get_tracer().start_as_current_span("agent.run") as span:
                    span.set_attribute("request.id", str(request_id))
                    span.set_attribute("agent.config_version", config["version"])
                    async with asyncio.timeout(config["request_deadline_seconds"]):
                        async with run_semaphore:
                            if os.getenv("ENABLE_TEST_FAULTS", "false").lower() == "true" and test_fault in {"llm_unavailable", "qdrant_unavailable"}:
                                raise RuntimeError(f"Injected test fault: {test_fault}")
                            event_queue = asyncio.Queue()
                            async def on_agent_event(event, payload):
                                await event_queue.put((event, payload))
                            agent_task = asyncio.create_task(run_agent(
                                user, body.conversation_id, body.text, config, trace, on_agent_event,
                                test_fault if os.getenv("ENABLE_TEST_FAULTS", "false").lower() == "true" else None,
                            ))
                            first_text_at = None
                            while not agent_task.done() or not event_queue.empty():
                                if await request.is_disconnected():
                                    agent_task.cancel()
                                    await asyncio.gather(agent_task, return_exceptions=True)
                                    trace.append({"type": "stream_cancelled", "reason": "client_disconnected"})
                                    await asyncio.to_thread(db.finish_run, request_id, "cancelled", trace)
                                    return
                                try:
                                    event_name, event_data = await asyncio.wait_for(event_queue.get(), timeout=0.25)
                                except TimeoutError:
                                    continue
                                if event_name == "token" and event_data.get("text") and first_text_at is None:
                                    first_text_at = time.monotonic()
                                elif event_name == "reset":
                                    first_text_at = None
                                yield _event(event_name, event_data)
                            answer, agent_stats = await agent_task
                if await request.is_disconnected():
                    trace.append({"type": "stream_cancelled", "reason": "client_disconnected"})
                    await asyncio.to_thread(db.finish_run, request_id, "cancelled", trace)
                    return
                proposal_tokens = agent_stats.pop("proposal_tokens", {})
                trace.append(
                    {
                        "type": "response",
                        "ttft_ms": round((first_text_at - accepted) * 1000, 2)
                        if first_text_at
                        else None,
                        "duration_ms": round((time.monotonic() - accepted) * 1000, 2),
                        **agent_stats,
                    }
                )
                with get_tracer().start_as_current_span("history.persist") as persist_span:
                    persist_started = time.monotonic()
                    await asyncio.to_thread(db.complete_run, request_id, body.conversation_id, body.text, answer, trace)
                    persist_span.set_attribute("history.duration_ms", round((time.monotonic() - persist_started) * 1000, 2))
                for proposal_id, confirmation_token in proposal_tokens.items():
                    yield _event("confirmation", {"proposal_id": proposal_id, "confirmation_token": confirmation_token})
                yield _event("done", {"status": "completed"})
            except asyncio.CancelledError:
                if "agent_task" in locals() and not agent_task.done():
                    agent_task.cancel()
                    await asyncio.gather(agent_task, return_exceptions=True)
                trace.append({"type": "stream_cancelled", "reason": "generator_cancelled"})
                await asyncio.to_thread(db.finish_run, request_id, "cancelled", trace)
                raise
            except (TimeoutError, RuntimeError) as exc:
                trace.append(
                    {"type": "request_error", "error_type": type(exc).__name__, "message": str(exc)[:300]}
                )
                await asyncio.to_thread(db.finish_run, request_id, "failed", trace)
                yield _event("error", {"code": "agent_failed", "message": str(exc)[:300]})
            except Exception as exc:
                logger.exception("Request %s failed", request_id)
                trace.append(
                    {"type": "request_error", "error_type": type(exc).__name__, "message": str(exc)[:300]}
                )
                await asyncio.to_thread(db.finish_run, request_id, "failed", trace)
                yield _event("error", {"code": "dependency_error", "message": type(exc).__name__})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/memories", status_code=201)
async def remember(body: MemoryRequest, user: dict = Depends(current_user)):
    memory_id = await asyncio.to_thread(get_user_memory().save, user, body.text)
    return {"memory_id": memory_id, "version": 1}


@app.put("/v1/memories/{memory_id}")
async def update_memory(memory_id: str, body: MemoryRequest, user: dict = Depends(current_user)):
    try:
        stored_id = await asyncio.to_thread(get_user_memory().save, user, body.text, memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid memory ID") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Memory not found") from exc
    return {"memory_id": stored_id, "updated": True}


@app.delete("/v1/memories/{memory_id}")
async def delete_memory(memory_id: str, user: dict = Depends(current_user)):
    try:
        deleted = await asyncio.to_thread(get_user_memory().delete, user, memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid memory ID") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Memory not found") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True}


@app.delete("/v1/memories")
async def clear_memories(user: dict = Depends(current_user)):
    count = await asyncio.to_thread(get_user_memory().clear, user)
    return {"deleted_count": count}


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: str,
    body: ConfirmRequest,
    user: dict = Depends(current_user),
):
    try:
        proposal_uuid = uuid.UUID(proposal_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid proposal ID") from exc
    lock = proposal_locks.setdefault(proposal_id, asyncio.Lock())
    async with lock:
        with db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id=%s AND user_id=%s AND tenant_id=%s",
                (proposal_uuid, user["user_id"], user["tenant_id"]),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Proposal not found")
        confirmation_hash = hashlib.sha256(body.confirmation_token.encode()).hexdigest()
        if not secrets_compare(row["confirmation_hash"], confirmation_hash):
            raise HTTPException(status_code=403, detail="Confirmation does not match this proposal")
        if row["status"] == "created":
            return {"ticket_id": row["ticket_id"], "created": False, "replayed": True}
        if row["status"] != "pending":
            raise HTTPException(status_code=409, detail="Proposal has been superseded or revoked")
        from nimbusdesk.domain_client import DomainAPI

        domain = DomainAPI()
        try:
            ticket = await domain.create_ticket(
                row["payload"], user, f"proposal:{proposal_uuid}"
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="Ticket service unavailable") from exc
        finally:
            await domain.close()
        with db.connection() as conn:
            conn.execute(
                """UPDATE proposals SET status='created',ticket_id=%s
                   WHERE proposal_id=%s AND user_id=%s AND status='pending'""",
                (ticket["ticket_id"], proposal_uuid, user["user_id"]),
            )
        return {"ticket_id": ticket["ticket_id"], "created": True, "replayed": False}


@app.get("/v1/traces/{request_id}")
async def get_trace(request_id: str, user: dict = Depends(current_user)):
    try:
        parsed_id = uuid.UUID(request_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid request ID") from exc
    with db.connection() as conn:
        row = conn.execute(
            """SELECT request_id,conversation_id,config_version,status,trace
               FROM request_runs WHERE request_id=%s AND user_id=%s""",
            (parsed_id, user["user_id"]),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    return dict(row)


def secrets_compare(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left, right)
