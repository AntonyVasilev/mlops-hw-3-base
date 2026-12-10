import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from openai.types import CompletionUsage
from opentelemetry.trace import Status, StatusCode
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from nimbusdesk import db
from nimbusdesk.concurrency import run_sync
from nimbusdesk.context import build_context, context_size, encode
from nimbusdesk.domain_client import DomainAPI
from nimbusdesk.memory import get_user_memory
from nimbusdesk.observability import get_tracer
from nimbusdesk.retrieval import get_knowledge_index
from nimbusdesk.settings import LLM_API_KEY, LLM_BASE_URL, ROOT
from nimbusdesk.tool_contracts import TOOL_CONTRACTS, TOOLS, ToolData, ToolError
from nimbusdesk.trace_data import context_snapshot

CITATION = re.compile(r"\[([a-zA-Z0-9_.-]+) v(\d+)\]")
INVALID_CITATION_RESPONSE = (
    "Не удалось подтвердить ответ доступными документами. "
    "Уточните вопрос, чтобы я мог проверить сведения."
)


def _decode_arguments(raw: str) -> dict:
    args = json.loads(raw)
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return args


async def _search(args: ToolData, user: dict, config: dict, trace: list) -> dict:
    def lookup():
        index = get_knowledge_index()
        hits = index.search(args.query, user, config["top_k"], config["retrieval_strategy"])
        return index.index_version, hits

    with get_tracer().start_as_current_span("retrieval.search") as span:
        started = time.monotonic()
        index_version, hits = await run_sync(lookup)
        duration = round((time.monotonic() - started) * 1000, 2)
        span.set_attribute("retrieval.strategy", config["retrieval_strategy"])
        span.set_attribute("retrieval.top_k", config["top_k"])
        span.set_attribute("retrieval.duration_ms", duration)
        span.set_attribute("retrieval.result_count", len(hits))
    trace.append(
        {
            "type": "retrieval",
            "query": args.query,
            "top_k": config["top_k"],
            "strategy": config["retrieval_strategy"],
            "index_version": index_version,
            "duration_ms": duration,
            "filters": {"status": "current", "tenant_id": user["tenant_id"], "role": user["role"]},
            "results": hits,
        }
    )
    return {"documents": hits}


async def _dispatch(name: str, args: ToolData, user: dict, domain: DomainAPI, config: dict,
                    trace: list) -> dict:
    if name == "search_knowledge":
        return await _search(args, user, config, trace)
    if name == "get_account":
        return await domain.account(user)
    if name == "get_service_status":
        return await domain.service_status(args.service_id, user)
    if name == "get_ticket":
        return await domain.ticket(args.ticket_id, user)
    if name == "propose_ticket":
        return {
            "proposal_id": str(uuid.uuid4()),
            "proposal": args.model_dump(),
            "instruction": "Покажите предложение и дождитесь отдельного подтверждения через API.",
        }
    raise RuntimeError("Tool handler is missing")


async def _execute_tool(call: dict, user: dict, domain: DomainAPI, config: dict,
                        trace: list, seen: set) -> tuple[dict, dict]:
    name = call["function"]["name"]
    contract = TOOL_CONTRACTS.get(name)
    normalized = {}
    error = None
    if contract is None:
        error = ToolError(error="unknown_tool", message="Unknown tool")
    else:
        _, args_schema, result_schema = contract
        try:
            args = args_schema.model_validate(_decode_arguments(call["function"]["arguments"]))
            normalized = args.model_dump()
        except ValueError:
            error = ToolError(error="invalid_arguments", message="Arguments do not match tool schema")
    call_key = (name, encode(normalized))
    if error is None and call_key in seen:
        error = ToolError(error="repeated_call", message="Repeated tool call blocked")
    if error is None:
        seen.add(call_key)
        with get_tracer().start_as_current_span(f"tool.{name}") as span:
            started = time.monotonic()
            try:
                raw = await _dispatch(name, args, user, domain, config, trace)
                result = result_schema.model_validate(raw).model_dump()
            except httpx.HTTPStatusError as exc:
                error = ToolError(
                    error="http_tool_error", message="HTTP tool refused or failed the request",
                    http_status=exc.response.status_code,
                )
            except (httpx.RequestError, ResponseHandlingException, UnexpectedResponse):
                error = ToolError(error="tool_unavailable", message="Tool dependency is unavailable")
            except (ValidationError, json.JSONDecodeError):
                error = ToolError(error="invalid_result", message="Result does not match tool schema")
            duration = round((time.monotonic() - started) * 1000, 2)
            span.set_attribute("tool.duration_ms", duration)
            if error is None:
                trace.append(
                    {"type": "tool", "name": name, "arguments": normalized,
                     "result": result, "duration_ms": duration}
                )
                return normalized, result
            span.set_status(Status(StatusCode.ERROR, error.error))
    result = error.model_dump(exclude_none=True)
    trace.append({"type": "tool_error", "name": name, "arguments": normalized, "error": result})
    return normalized, result


@dataclass
class Completion:
    parts: list[str] = field(default_factory=list)
    calls: dict[int, dict] = field(default_factory=dict)
    usage: CompletionUsage | None = None
    first_delta_ms: float | None = None
    finish_reason: str | None = None


async def _read_completion(client, messages, config, max_tokens, completion, on_event, test_fault):
    started = time.monotonic()
    async with asyncio.timeout(config["request_timeout_seconds"]):
        if test_fault in {"llm_429", "llm_5xx"}:
            code = 429 if test_fault == "llm_429" else 503
            request = httpx.Request("POST", f"{LLM_BASE_URL.rstrip('/')}/chat/completions")
            response = httpx.Response(code, request=request)
            raise APIStatusError(f"Injected status {code}", response=response, body={})
        if test_fault == "llm_timeout":
            raise TimeoutError("Injected model timeout")
        response = await client.chat.completions.create(
            model=config["model"], messages=messages, tools=TOOLS, tool_choice="auto",
            temperature=config["temperature"], max_tokens=max_tokens, stream=True,
            stream_options={"include_usage": True},
        )
        async with response:
            async for chunk in response:
                if chunk.model_extra and chunk.model_extra.get("error"):
                    raise RuntimeError("LLM stream returned an error")
                if chunk.usage:
                    completion.usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if completion.first_delta_ms is None and (delta.content or delta.tool_calls):
                    completion.first_delta_ms = round((time.monotonic() - started) * 1000, 2)
                if delta.content:
                    completion.parts.append(delta.content)
                    if on_event:
                        await on_event("token", {"text": delta.content})
                for item in delta.tool_calls or []:
                    call = completion.calls.setdefault(
                        item.index, {"id": "", "type": "function",
                                     "function": {"name": "", "arguments": ""}},
                    )
                    call["id"] += item.id or ""
                    if item.function:
                        call["function"]["name"] += item.function.name or ""
                        call["function"]["arguments"] += item.function.arguments or ""
                if choice.finish_reason:
                    completion.finish_reason = choice.finish_reason
    if completion.finish_reason not in {"stop", "tool_calls"} or (
        completion.finish_reason == "tool_calls" and not completion.calls
    ):
        raise RuntimeError("LLM stream ended without a complete response")


def _retry_delay(error: Exception) -> float | None:
    if isinstance(error, (APIConnectionError, httpx.TransportError, TimeoutError)):
        return 0.25
    if isinstance(error, APIStatusError) and (
        error.status_code in {408, 409, 429} or 500 <= error.status_code < 600
    ):
        try:
            return max(0.25, float(error.response.headers.get("Retry-After", "")))
        except ValueError:
            return 0.25
    return None


def _record_attempt(trace: list, config: dict, completion: Completion, started: float,
                    attempt: int, retry: int, output_limit: int, error, reserved: int):
    usage = completion.usage
    cost = usage.model_extra.get("cost") if usage and usage.model_extra else None
    trace.append(
        {
            "type": "llm",
            "request_number": attempt,
            "retry": retry,
            "model": config["model"],
            "prompt_version": config["prompt_version"],
            "temperature": config["temperature"],
            "max_output_tokens": output_limit,
            "input_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else None,
            "output_budget_charged": reserved,
            "first_delta_ms": completion.first_delta_ms,
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
            "status": ("cancelled" if isinstance(error, asyncio.CancelledError)
                       else "error" if error else "ok"),
            "http_status": getattr(error, "status_code", None),
            "error_type": type(error).__name__ if error else None,
            "cost_usd": cost,
            "cost_note": "Provider did not report cost" if cost is None else None,
        }
    )


def _invalid_citations(answer: str, messages: list[dict]) -> bool:
    citations = set(CITATION.findall(answer))
    if not citations:
        return False
    sources = {
        (doc["document_id"], str(doc["version"]))
        for message in messages if message["role"] == "tool"
        for doc in json.loads(message["content"]).get("documents", [])
    }
    return not citations.issubset(sources)


async def run_agent(user: dict, conversation_id: str, text: str, config: dict,
                    trace: list, on_event=None, test_fault: str | None = None) -> tuple[str, dict]:
    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not configured")
    if test_fault == "cancel_stream":
        if on_event:
            await on_event("token", {"text": "partial test response"})
        await asyncio.sleep(3600)

    revision = await run_sync(db.get_memory_revision, user)
    with get_tracer().start_as_current_span("memory.search") as span:
        started = time.monotonic()
        memories = await run_sync(lambda: get_user_memory().search(user, text, 4))
        span.set_attribute("memory.result_count", len(memories))
        span.set_attribute("memory.duration_ms", round((time.monotonic() - started) * 1000, 2))
    trace.append({"type": "memory", "results": memories, "source_of_truth": "PostgreSQL"})
    with get_tracer().start_as_current_span("history.read") as span:
        began = time.monotonic()
        history = await run_sync(db.get_history, conversation_id, 16, revision)
        history_ms = round((time.monotonic() - began) * 1000, 2)
        span.set_attribute("history.duration_ms", history_ms)
        trace.append({"type": "history", "messages": len(history), "duration_ms": history_ms})
    prompt = (ROOT / config["prompt_file"]).read_text(encoding="utf-8")
    tool_turns = []
    seen = set()
    proposal = None
    llm_calls = tool_calls = charged_tokens = retry = 0

    domain = DomainAPI()
    try:
        async with AsyncOpenAI(
            api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
            timeout=config["request_timeout_seconds"], max_retries=0,
        ) as client:
            while llm_calls < config["max_llm_calls"]:
                if await run_sync(db.get_memory_revision, user) != revision:
                    raise RuntimeError("Memory changed during this request; retry with a new key")
                remaining = config["max_total_output_tokens"] - charged_tokens
                if remaining <= 0:
                    raise RuntimeError("Agent stopped: total output-token budget exceeded")
                messages = build_context(
                    prompt, text, history, memories, tool_turns, config["max_context_chars"],
                )
                llm_calls += 1
                trace.append(
                    {"type": "context_snapshot", "llm_request": llm_calls, "messages": context_snapshot(messages),
                     "input_chars": context_size(messages),
                     "max_context_chars": config["max_context_chars"]}
                )
                limit = min(remaining, config["max_output_tokens"])
                completion = Completion()
                started = time.monotonic()
                error = None
                with get_tracer().start_as_current_span("llm.chat.completions") as span:
                    span.set_attribute("llm.model", config["model"])
                    span.set_attribute("llm.attempt", llm_calls)
                    span.set_attribute("llm.retry", retry)
                    span.set_attribute("llm.temperature", config["temperature"])
                    span.set_attribute("llm.max_output_tokens", limit)
                    span.set_attribute("llm.prompt_version", config["prompt_version"])
                    try:
                        await _read_completion(client, messages, config, limit, completion, on_event, test_fault)
                    except (Exception, asyncio.CancelledError) as exc:
                        error = exc
                        span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                    reserved = completion.usage.completion_tokens if completion.usage else limit
                    if completion.usage:
                        span.set_attribute("llm.input_tokens", completion.usage.prompt_tokens)
                        span.set_attribute("llm.output_tokens", completion.usage.completion_tokens)
                    if completion.first_delta_ms is not None:
                        span.set_attribute("llm.first_delta_ms", completion.first_delta_ms)
                    charged_tokens += reserved
                    _record_attempt(trace, config, completion, started, llm_calls, retry, limit, error, reserved)
                if error is not None:
                    delay = _retry_delay(error)
                    if (
                        delay is None or completion.parts or retry >= config["max_llm_retries"]
                        or llm_calls >= config["max_llm_calls"]
                        or charged_tokens >= config["max_total_output_tokens"]
                    ):
                        raise error
                    retry += 1
                    await asyncio.sleep(delay)
                    continue
                if reserved > limit:
                    raise RuntimeError("LLM exceeded the requested output-token budget")
                retry = 0
                answer = "".join(completion.parts)
                if not completion.calls:
                    if not answer.strip():
                        raise RuntimeError("LLM returned an empty response")
                    if _invalid_citations(answer, messages):
                        if on_event:
                            await on_event("reset", {"reason": "unverified_source"})
                            await on_event("token", {"text": INVALID_CITATION_RESPONSE})
                        answer = INVALID_CITATION_RESPONSE
                        proposal = None
                    return answer, {
                        "proposal": proposal, "memory_revision": revision,
                        "llm_calls": llm_calls, "tool_calls": tool_calls,
                    }

                if answer and on_event:
                    await on_event("reset", {"reason": "tool_call_superseded_draft"})
                calls = [call for _, call in sorted(completion.calls.items())]
                ids = {call["id"] for call in calls if call["id"]}
                if len(ids) != len(calls):
                    raise RuntimeError("LLM returned missing or duplicate tool call IDs")
                if tool_calls + len(calls) > config["max_tool_calls"]:
                    raise RuntimeError("Agent stopped: tool-call budget exceeded")
                results = []
                for call in calls:
                    tool_calls += 1
                    arguments, result = await _execute_tool(call, user, domain, config, trace, seen)
                    name = call["function"]["name"]
                    call["function"]["arguments"] = encode(arguments)
                    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
                        call["function"]["name"] = "invalid_tool"
                    results.append(result)
                    if name == "propose_ticket" and "proposal" in result:
                        proposal = result
                tool_turns.append(({"role": "assistant", "content": None, "tool_calls": calls}, results))
        raise RuntimeError("Agent stopped: LLM-call budget exceeded")
    finally:
        await domain.close()


def format_events(text: str, chunk_size: int = 36) -> list[str]:
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)] or [""]
