import json
import os
import re

from nimbusdesk.settings import AUTH_TOKENS, DOMAIN_API_TOKEN, LLM_API_KEY

CREDENTIAL = re.compile(r"(?i)\bBearer\s+[^\s\"'\\]+|\bsk-[a-zA-Z0-9_-]+")
HEX_SECRET = re.compile(r"\b[a-f0-9]{64}\b", re.I)


def experimental() -> bool:
    return os.getenv("NIMBUS_EXPERIMENT", "").lower() == "true"


def safe_text(text: str) -> str:
    for secret in (*AUTH_TOKENS, DOMAIN_API_TOKEN, LLM_API_KEY):
        if secret:
            text = text.replace(secret, "[redacted]")
    return HEX_SECRET.sub("[redacted]", CREDENTIAL.sub("[redacted]", text))


def scrub(value):
    if isinstance(value, str):
        return safe_text(value)
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def context_snapshot(messages, *, evidence_only=False):
    if experimental():
        return scrub(messages)
    snapshot = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        item = {"role": role, "content_chars": len(content)}
        if evidence_only and message is messages[-1]:
            evidence = json.loads(content)["evidence"]
            item["evidence_sources"] = [value["source"] for value in evidence if "source" in value]
            item["evidence_tools"] = [value["api"] for value in evidence if "api" in value]
        if role == "assistant" and "tool_calls" in message:
            item["tool_calls"] = [
                {"id": call["id"], "name": call["function"]["name"]}
                for call in message["tool_calls"]
            ]
        if role == "tool":
            result = json.loads(content)
            item["tool_call_id"] = message["tool_call_id"]
            item["keys"] = sorted(result)
            if "documents" in result:
                item["documents"] = [
                    {key: doc[key] for key in ("document_id", "version", "chunk_id")}
                    for doc in result["documents"]
                ]
        snapshot.append(item)
    return scrub(snapshot)


def stored_trace(events: list[dict]) -> list[dict]:
    result = []
    for original in events:
        event = original.copy()
        if event["type"] == "request":
            # The run fingerprint is a digest of a public source artifact.
            result.append(event)
            continue
        if not experimental():
            if event["type"] == "memory":
                event["results"] = [
                    {key: value for key, value in item.items() if key != "text"}
                    for item in event["results"]
                ]
            elif event["type"] == "retrieval":
                event.pop("query", None)
                event["results"] = [
                    {key: value for key, value in hit.items() if key not in {"text", "title"}}
                    for hit in event["results"]
                ]
            elif event["type"] in {"tool", "tool_error"}:
                event["arguments"] = {
                    key: value for key, value in event.get("arguments", {}).items()
                    if key == "service_id"
                }
                if "result" in event:
                    event["result"] = {
                        key: value for key, value in event["result"].items()
                        if key in {"status", "service_id", "plan", "proposal_id"}
                    }
        result.append(scrub(event))
    return result
