import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def token_for(user: str, tokens: dict | None = None) -> str:
    if tokens is None:
        tokens = json.loads(os.getenv("AUTH_TOKENS_JSON", "{}"))
    for token, identity in tokens.items():
        if identity["user_id"] == user:
            return token
    raise ValueError(f"No bearer token configured for {user}")


async def sse(lines):
    name = None
    data = []
    async for line in lines:
        if not line:
            if name and data:
                yield name, json.loads("\n".join(data))
            name, data = None, []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


async def chat(client, token, conversation, text, key, *, fault=None, cancel=False, on_event=None):
    seen = {"http_status": None, "events": [], "answer": "", "confirmation": None,
            "meta": {}, "done": None, "error": None, "ttft_ms": None, "final_ttft_ms": None}
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": key}
    if fault:
        headers["X-Test-Fault"] = fault
    began = time.perf_counter()
    try:
        async with client.stream(
            "POST", "/v1/chat/stream", headers=headers,
            json={"conversation_id": conversation, "text": text}, timeout=110,
        ) as response:
            seen["http_status"] = response.status_code
            if response.is_success:
                async for name, payload in sse(response.aiter_lines()):
                    seen["events"].append(name)
                    if name == "meta":
                        seen["meta"] = payload
                    elif name == "token" and payload.get("text", "").strip():
                        elapsed = (time.perf_counter() - began) * 1000
                        if seen["ttft_ms"] is None:
                            seen["ttft_ms"] = elapsed
                        if seen["final_ttft_ms"] is None:
                            seen["final_ttft_ms"] = elapsed
                    if name == "token":
                        seen["answer"] += payload.get("text", "")
                    elif name == "reset":
                        seen["answer"] = ""
                        seen["final_ttft_ms"] = None
                    elif name == "confirmation":
                        seen["confirmation"] = payload
                    elif name in {"done", "error"}:
                        seen[name] = payload
                    if on_event:
                        on_event(name, payload)
                    if cancel and name == "token":
                        break
            else:
                seen["error"] = {"code": f"http_{response.status_code}"}
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        seen["error"] = {"code": type(exc).__name__}
    if not cancel and not seen["done"] and not seen["error"]:
        seen["error"] = {"code": "missing_done"}
    seen["duration_ms"] = (time.perf_counter() - began) * 1000
    return seen


async def fetch_trace(client, token, request_id, *, cancelled=False):
    if not request_id:
        return None
    for _ in range(20 if cancelled else 1):
        try:
            response = await client.get(
                f"/v1/traces/{request_id}", headers={"Authorization": f"Bearer {token}"}, timeout=10,
            )
            if response.is_success:
                trace = response.json()
                if not cancelled or trace["status"] != "running":
                    return trace
        except httpx.HTTPError:
            pass
        if cancelled:
            await asyncio.sleep(0.1)
    return None


async def run(args):
    async with httpx.AsyncClient(base_url=args.url) as client:
        token = token_for(args.user)
        headers = {"Authorization": f"Bearer {token}"}
        if args.command == "ask":
            def output(name, payload):
                if name == "meta":
                    print(f"request={payload['request_id']} config={payload['config_version']}", flush=True)
                elif name == "token":
                    print(payload["text"], end="", flush=True)
                elif name == "reset":
                    print("\n[Начало нового ответа]", flush=True)
                elif name in {"confirmation", "error"}:
                    print(f"\n{json.dumps(payload, ensure_ascii=False)}", flush=True)

            result = await chat(
                client, token, args.conversation, args.text, args.key or str(uuid.uuid4()),
                on_event=output,
            )
            print()
            return 0 if result["done"] and not result["error"] else 1
        if args.command == "confirm":
            response = await client.post(f"/v1/proposals/{args.proposal}/confirm",
                                         headers=headers, json={"confirmation_token": args.token})
        elif args.command == "remember":
            response = await client.post("/v1/memories", headers=headers, json={"text": args.text})
        else:
            response = await client.get(f"/v1/conversations/{args.conversation}/messages", headers=headers)
        print(response.text)
        return 0 if response.is_success else 1


def main():
    load_dotenv(os.getenv("NIMBUS_ENV_FILE", ROOT / ".env"))
    parser = argparse.ArgumentParser(description="NimbusDesk SSE client")
    parser.add_argument("--url", default=os.getenv("BASE_URL", "http://127.0.0.1:8088"))
    parser.add_argument("--user", default="alice")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("conversation")
    ask.add_argument("text")
    ask.add_argument("--key")
    confirm = sub.add_parser("confirm")
    confirm.add_argument("proposal")
    confirm.add_argument("token")
    sub.add_parser("remember").add_argument("text")
    sub.add_parser("history").add_argument("conversation")
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
