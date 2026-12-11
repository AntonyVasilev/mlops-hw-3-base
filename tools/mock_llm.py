"""Small OpenAI-compatible simulator used only by the experiment smoke command."""

import json
import re
from collections import Counter

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
failures = Counter()
MODEL = "google/gemma-4-31b-it:free"


@app.get("/v1/models")
def models():
    return {"data": [{"id": MODEL, "context_length": 32768}]}


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    if not body.get("stream"):
        return {"choices": [{"message": {"content": "OK"}}]}
    messages = body["messages"]
    last = next(message["content"] for message in reversed(messages) if message["role"] == "user")
    text = last.casefold()
    if "dry-run recovery" in text:
        failures[last] += 1
        if failures[last] == 1:
            return JSONResponse({"error": {"message": "Simulated transient error"}}, status_code=503)
    tools = []
    if not body.get("tools"):
        evidence = json.loads(last)["evidence"]
        source = next((item for item in evidence if "source" in item), None)
        answer = (
            f"Проверен документ {source['source']}." if source
            else "Проверка завершена. Тестовые данные обработаны."
        )
    elif messages[-1]["role"] == "tool":
        result = json.loads(messages[-1]["content"])
        source = next((doc for doc in result.get("documents", [])
                       if doc["document_id"] == "upload_limits"), None)
        answer = (
            f"Проверен документ [upload_limits v{source['version']}]." if source
            else "Проверка завершена. Тестовые данные обработаны."
        )
    else:
        ticket = re.search(r"\bT[0-9]+\b", last, flags=re.IGNORECASE)
        if ticket:
            tools.append(("get_ticket", {"ticket_id": ticket.group().upper()}))
        elif "обращение" in text:
            tools.append(("propose_ticket", {
                "service_id": "upload", "subject": "Проверка NimbusDesk",
                "description": f"Проверка на изолированном стенде. {last[:140]}", "priority": "P3",
            }))
        if "тариф" in text and "лимит" not in text:
            tools.append(("get_account", {}))
        if "статус" in text:
            tools.append(("get_service_status", {"service_id": "upload"}))
        if "лимит" in text or "версий" in text or "правила" in text or "очередь" in text:
            tools.append(("search_knowledge", {"query": last}))
        answer = "Готово. Это ответ локального имитатора."
    if tools:
        delta = {"tool_calls": [
            {"index": i, "id": f"mock_{i}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            for i, (name, args) in enumerate(tools)
        ]}
    else:
        delta = {"content": answer}

    async def stream():
        for fields in (
            {"choices": [{"index": 0, "delta": delta}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tools else "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": 20,
                                      "total_tokens": 45, "cost": 0}},
        ):
            chunk = {"id": "mock", "object": "chat.completion.chunk", "created": 1,
                     "model": MODEL, **fields}
            yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
