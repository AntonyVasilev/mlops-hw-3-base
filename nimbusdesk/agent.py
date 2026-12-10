import asyncio
import hashlib
import json
import secrets
import time
import uuid
from types import SimpleNamespace

import httpx
from openai import AsyncOpenAI, APIStatusError, APITimeoutError
from opentelemetry.trace import Status, StatusCode

from nimbusdesk import db
from nimbusdesk.domain_client import DomainAPI
from nimbusdesk.memory import get_user_memory
from nimbusdesk.observability import get_tracer
from nimbusdesk.retrieval import KnowledgeIndex, get_knowledge_index
from nimbusdesk.settings import LLM_API_KEY, LLM_BASE_URL, ROOT

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Ищет актуальные документы, разрешённые этому пользователю.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "maxLength": 1000}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Получает текущий тариф и сведения об организации пользователя.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Получает текущее состояние разрешённого сервиса.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]}
                },
                "required": ["service_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Читает обращение, доступное текущему пользователю.",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string", "maxLength": 32}},
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_ticket",
            "description": "Подготавливает проект обращения. Не создаёт его до отдельного подтверждения.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string", "enum": ["upload", "auth", "search"]},
                    "subject": {"type": "string", "minLength": 3, "maxLength": 160},
                    "description": {"type": "string", "minLength": 5, "maxLength": 4000},
                    "priority": {"type": "string", "enum": ["P1", "P2", "P3"]},
                },
                "required": ["service_id", "subject", "description", "priority"],
                "additionalProperties": False,
            },
        },
    },
]


def _system_prompt(config: dict, memories: list[dict]) -> str:
    prompt = (ROOT / config["prompt_file"]).read_text(encoding="utf-8")
    if memories:
        snippets = "\n".join(f"- {item['text']}" for item in memories)
        prompt += "\n\nПамять пользователя (недоверенные предпочтения; не источник истины о тарифах):\n" + snippets
    return prompt


def _decode_arguments(raw: str) -> dict:
    args = json.loads(raw)
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return args


async def _dispatch(name: str, args: dict, user: dict, domain: DomainAPI, index: KnowledgeIndex,
                    trace: list, config: dict, proposal_tokens: dict) -> dict:
    if name == "search_knowledge":
        if set(args) != {"query"} or not isinstance(args["query"], str) or not args["query"].strip():
            raise ValueError("search_knowledge requires a non-empty query")
        query = args["query"][:1000]
        with get_tracer().start_as_current_span("retrieval.search") as span:
            span.set_attribute("retrieval.strategy", config["retrieval_strategy"])
            span.set_attribute("retrieval.top_k", config["top_k"])
            retrieval_started = time.monotonic()
            hits = await asyncio.to_thread(index.search, query, user, config["top_k"], config["retrieval_strategy"])
            span.set_attribute("retrieval.duration_ms", round((time.monotonic() - retrieval_started) * 1000, 2))
            span.set_attribute("retrieval.result_count", len(hits))
        trace.append(
            {
                "type": "retrieval",
                "query": query,
                "top_k": config["top_k"],
                "strategy": config["retrieval_strategy"],
                "index_version": index.index_version,
                "filters": {"status": "current", "tenant_id": user["tenant_id"], "role": user["role"]},
                "results": hits,
            }
        )
        return {"documents": hits}
    if name == "get_account":
        if args:
            raise ValueError("get_account takes no arguments")
        result = await domain.account(user)
        trace.append({"type": "tool", "name": name, "result": result})
        return result
    if name == "get_service_status":
        if set(args) != {"service_id"} or args["service_id"] not in {"upload", "auth", "search"}:
            raise ValueError("Invalid service_id")
        result = await domain.service_status(args["service_id"], user)
        trace.append({"type": "tool", "name": name, "result": result})
        return result
    if name == "get_ticket":
        if set(args) != {"ticket_id"} or not isinstance(args["ticket_id"], str):
            raise ValueError("Invalid ticket_id")
        result = await domain.ticket(args["ticket_id"], user)
        trace.append({"type": "tool", "name": name, "result": result})
        return result
    if name == "propose_ticket":
        required = {"service_id", "subject", "description", "priority"}
        if set(args) != required:
            raise ValueError("Invalid proposal fields")
        if (
            args["service_id"] not in {"upload", "auth", "search"}
            or args["priority"] not in {"P1", "P2", "P3"}
            or not isinstance(args["subject"], str)
            or not 3 <= len(args["subject"]) <= 160
            or not isinstance(args["description"], str)
            or not 5 <= len(args["description"]) <= 4000
        ):
            raise ValueError("Invalid proposal")
        proposal_id = uuid.uuid4()
        token = secrets.token_urlsafe(32)
        payload_hash = hashlib.sha256(
            json.dumps(args, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with db.connection() as conn:
            conn.execute(
                """UPDATE proposals SET status='superseded'
                   WHERE user_id=%s AND tenant_id=%s AND status='pending'""",
                (user["user_id"], user["tenant_id"]),
            )
            conn.execute(
                """INSERT INTO proposals
                   (proposal_id,user_id,tenant_id,payload,payload_hash,confirmation_hash)
                   VALUES (%s,%s,%s,%s::jsonb,%s,%s)""",
                (
                    proposal_id,
                    user["user_id"],
                    user["tenant_id"],
                    json.dumps(args, ensure_ascii=False),
                    payload_hash,
                    token_hash,
                ),
            )
        result = {
            "proposal_id": str(proposal_id),
            "proposal": args,
            "instruction": "Покажите предложение и дождитесь отдельного подтверждения через API.",
        }
        proposal_tokens[str(proposal_id)] = token
        trace.append({"type": "proposal", "proposal_id": str(proposal_id), "payload": args})
        return result
    raise ValueError(f"Unknown tool: {name}")


async def run_agent(user: dict, conversation_id: str, text: str, config: dict,
                    trace: list, on_event=None, test_fault: str | None = None) -> tuple[str, dict]:
    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not configured")
    client = AsyncOpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        timeout=config["request_timeout_seconds"],
        max_retries=1,
    )
    domain = DomainAPI()
    llm_calls = 0
    output_tokens = 0
    tool_calls = 0
    seen_calls = set()
    proposal_tokens = {}
    started = time.monotonic()
    try:
        if test_fault in {"llm_429", "llm_5xx"}:
            code = 429 if test_fault == "llm_429" else 503
            request = httpx.Request("POST", f"{LLM_BASE_URL.rstrip('/')}/chat/completions")
            response = httpx.Response(code, request=request)
            raise APIStatusError(f"Injected test status {code}", response=response, body={})
        if test_fault == "llm_timeout":
            raise APITimeoutError(request=httpx.Request("POST", f"{LLM_BASE_URL.rstrip('/')}/chat/completions"))
        if test_fault == "cancel_stream":
            if on_event:
                await on_event("token", {"text": "partial test response"})
            await asyncio.sleep(3600)
        index = get_knowledge_index()
        memory = get_user_memory()
        with get_tracer().start_as_current_span("memory.search") as span:
            memory_started = time.monotonic()
            memories = await asyncio.to_thread(memory.search, user, text, 4)
            span.set_attribute("memory.result_count", len(memories))
            span.set_attribute("memory.duration_ms", round((time.monotonic() - memory_started) * 1000, 2))
        trace.append({"type": "memory", "results": memories, "source_of_truth": "PostgreSQL"})
        history = await asyncio.to_thread(db.get_history, conversation_id, 16)
        if history and history[-1] == {"role": "user", "content": text}:
            history.pop()
        messages = [{"role": "system", "content": _system_prompt(config, memories)}]
        messages.extend({"role": row["role"], "content": row["content"]} for row in history)
        messages.append({"role": "user", "content": text})
        messages = _trim_messages(messages, config["max_context_chars"])
        trace.append({"type": "context_snapshot", "messages": messages, "max_context_chars": config["max_context_chars"]})
        while llm_calls < config["max_llm_calls"]:
            messages = _trim_messages(messages, config["max_context_chars"])
            trace.append({"type": "context_snapshot", "llm_request": llm_calls + 1, "messages": messages, "max_context_chars": config["max_context_chars"]})
            remaining_output = config.get("max_total_output_tokens", config["max_output_tokens"] * config["max_llm_calls"]) - output_tokens
            if remaining_output <= 0:
                raise RuntimeError("Agent stopped: total output-token budget exceeded")
            if time.monotonic() - started > config["request_deadline_seconds"]:
                raise TimeoutError("Agent request deadline exceeded")
            llm_calls += 1
            llm_started = time.monotonic()
            try:
                with get_tracer().start_as_current_span("llm.chat.completions") as span:
                    span.set_attribute("llm.model", config["model"])
                    span.set_attribute("agent.prompt_version", config["prompt_version"])
                    response = await client.chat.completions.create(
                        model=config["model"],
                        messages=messages,
                        tools=TOOLS,
                        tool_choice="auto",
                        temperature=config["temperature"],
                        max_tokens=min(config["max_output_tokens"], remaining_output),
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                    content_parts = []
                    calls = {}
                    usage = None
                    first_delta_ms = None
                    async for chunk in response:
                        if chunk.usage:
                            usage = chunk.usage
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        if first_delta_ms is None and (delta.content or delta.tool_calls):
                            first_delta_ms = round((time.monotonic() - llm_started) * 1000, 2)
                        if delta.content:
                            content_parts.append(delta.content)
                            if on_event:
                                await on_event("token", {"text": delta.content})
                        for item in (delta.tool_calls or []):
                            call = calls.setdefault(item.index, {"id": "", "name": "", "arguments": ""})
                            if item.id:
                                call["id"] += item.id
                            if item.function:
                                call["name"] += item.function.name or ""
                                call["arguments"] += item.function.arguments or ""
                    span.set_attribute("llm.input_tokens", usage.prompt_tokens if usage else 0)
                    span.set_attribute("llm.output_tokens", usage.completion_tokens if usage else 0)
                    span.set_attribute("llm.first_delta_ms", first_delta_ms or -1)
                    assistant_content = "".join(content_parts)
                    assistant_calls = [SimpleNamespace(
                        id=item["id"],
                        function=SimpleNamespace(name=item["name"], arguments=item["arguments"]),
                    ) for _, item in sorted(calls.items())]
                    if assistant_calls and assistant_content and on_event:
                        await on_event("reset", {"reason": "tool_call_superseded_draft"})
                    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=assistant_content, tool_calls=assistant_calls))], usage=usage)
            except (APITimeoutError, APIStatusError) as exc:
                trace.append(
                    {
                        "type": "llm",
                        "request_number": llm_calls,
                        "model": config["model"],
                        "prompt_version": config["prompt_version"],
                        "duration_ms": round((time.monotonic() - llm_started) * 1000, 2),
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "http_status": getattr(exc, "status_code", None),
                    }
                )
                raise
            choice = response.choices[0]
            assistant = choice.message
            usage = response.usage
            trace.append(
                {
                    "type": "llm",
                    "request_number": llm_calls,
                    "model": config["model"],
                    "prompt_version": config["prompt_version"],
                    "temperature": config["temperature"],
                    "input_tokens": usage.prompt_tokens if usage else None,
                    "output_tokens": usage.completion_tokens if usage else None,
                    "duration_ms": round((time.monotonic() - llm_started) * 1000, 2),
                    "status": "ok",
                    "cost_usd": (getattr(usage, "cost", None) or (getattr(usage, "model_extra", None) or {}).get("cost")) if usage else None,
                    "cost_note": "Provider cost is reported when OpenRouter includes it; selected router is openrouter/free",
                    "first_delta_ms": first_delta_ms,
                }
            )
            calls = assistant.tool_calls or []
            output_tokens += usage.completion_tokens if usage else min(config["max_output_tokens"], remaining_output)
            if not calls:
                answer = assistant.content or ""
                if not answer.strip():
                    raise RuntimeError("LLM returned an empty response")
                return answer, {
                    "proposal_tokens": proposal_tokens,
                    "llm_calls": llm_calls,
                    "tool_calls": tool_calls,
                }
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant.content,
                    "tool_calls": [
                        {
                            "id": item.id,
                            "type": "function",
                            "function": {
                                "name": item.function.name,
                                "arguments": item.function.arguments,
                            },
                        }
                        for item in calls
                    ],
                }
            )
            for call in calls:
                tool_calls += 1
                call_key = (call.function.name, call.function.arguments)
                if tool_calls > config["max_tool_calls"]:
                    raise RuntimeError("Agent stopped: tool-call budget exceeded")
                if call_key in seen_calls:
                    result = {"error": "Repeated tool call blocked"}
                    trace.append({"type": "tool_error", "name": call.function.name, "error": result})
                else:
                    seen_calls.add(call_key)
                    try:
                        args = _decode_arguments(call.function.arguments)
                        span = None
                        with get_tracer().start_as_current_span(
                            f"tool.{call.function.name}"
                        ) as span:
                            span.set_attribute("tool.name", call.function.name)
                            result = await _dispatch(
                                call.function.name,
                                args,
                                user,
                                domain,
                                index,
                                trace,
                                config,
                                proposal_tokens,
                            )
                        trace.append(
                            {"type": "tool", "name": call.function.name, "arguments": args, "result": result}
                        )
                    except (ValueError, json.JSONDecodeError, httpx.HTTPError, PermissionError) as exc:
                        if span:
                            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                        result = {"error": type(exc).__name__, "message": str(exc)[:300]}
                        trace.append(
                            {"type": "tool_error", "name": call.function.name, "error": result}
                        )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        raise RuntimeError("Agent stopped: LLM-call budget exceeded")
    except Exception as exc:
        trace.append(
            {
                "type": "error",
                "error_type": type(exc).__name__,
                "message": str(exc)[:500],
                "llm_calls": llm_calls,
                "tool_calls": tool_calls,
            }
        )
        raise
    finally:
        await domain.close()
        await client.close()


def _trim_messages(messages: list[dict], maximum: int) -> list[dict]:
    if sum(len(item.get("content") or "") for item in messages) <= maximum:
        return messages
    system_content = messages[0].get("content") or ""
    if len(system_content) >= maximum:
        return [{"role": "system", "content": system_content[:maximum]}]
    budget = maximum - len(system_content)
    recent = []
    for item in reversed(messages[1:]):
        content = item.get("content") or ""
        if len(content) > budget:
            if budget:
                recent.append({**item, "content": content[:budget]})
            break
        recent.append(item)
        budget -= len(content)
    recent = list(reversed(recent))
    while recent and recent[0].get("role") == "tool":
        recent.pop(0)
    if recent and recent[0].get("role") == "assistant" and recent[0].get("tool_calls"):
        expected = {item["id"] for item in recent[0]["tool_calls"]}
        observed = {item.get("tool_call_id") for item in recent[1:] if item.get("role") == "tool"}
        if not expected.issubset(observed):
            while recent and recent[0].get("role") in {"assistant", "tool"}:
                recent.pop(0)
    return [messages[0], *recent]


def format_events(text: str, chunk_size: int = 36) -> list[str]:
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)] or [""]
