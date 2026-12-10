import argparse
import asyncio
import json
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "artifacts"
load_dotenv(ROOT / ".env")
SAMPLE_TEXTS = [
    "Каков лимит одного файла на Team?",
    "Какой текущий статус загрузки файлов?",
    "Сколько версий файла хранит Business?",
    "Какой тариф у моей организации?",
]


def get_token():
    users = json.loads(os.getenv("AUTH_TOKENS_JSON", "{}"))
    for token, identity in users.items():
        if identity.get("user_id") == "alice":
            return token
    raise SystemExit("AUTH_TOKENS_JSON has no token for alice")


async def send_one(client, base_url, token, index, run_id):
    conversation_id = f"load-{run_id}-{index}"
    start = time.perf_counter()
    first_text = None
    events = []
    error = None
    request_id = None
    try:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/stream",
            headers={
                "Authorization": f"Bearer {token}",
                "Idempotency-Key": f"load-{run_id}-{index}",
            },
            json={
                "conversation_id": conversation_id,
                "text": SAMPLE_TEXTS[index % len(SAMPLE_TEXTS)],
            },
            timeout=100,
        ) as response:
            response.raise_for_status()
            event = None
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: ") and event:
                    payload = json.loads(line[6:])
                    events.append((event, payload))
                    if event == "meta":
                        request_id = payload.get("request_id")
                    if event == "token" and payload.get("text") and first_text is None:
                        first_text = (time.perf_counter() - start) * 1000
                    elif event == "reset":
                        first_text = None
                    if event == "error":
                        error = payload
                    event = None
    except httpx.HTTPError as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:200]}
    finished_at = time.perf_counter()
    response_duration_ms = (finished_at - start) * 1000
    trace = {}
    if request_id:
        try:
            result = await client.get(
                f"{base_url}/v1/traces/{request_id}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
            )
            if result.is_success:
                trace = result.json()
        except httpx.HTTPError:
            pass
    llm_events = [event for event in trace.get("trace", []) if event.get("type") == "llm"]
    return {
        "index": index,
        "success": first_text is not None and error is None,
        "ttft_ms": first_text,
        "duration_ms": response_duration_ms,
        "finished_at_monotonic": finished_at,
        "error": error,
        "request_id": request_id,
        "trace_status": trace.get("status"),
        "input_tokens": sum(event.get("input_tokens") or 0 for event in llm_events),
        "output_tokens": sum(event.get("output_tokens") or 0 for event in llm_events),
        "llm_calls": len(llm_events),
        "llm_errors": sum(event.get("status") == "error" for event in llm_events),
        "cost_usd": sum(event.get("cost_usd") or 0 for event in llm_events) if llm_events and all(event.get("cost_usd") is not None for event in llm_events) else None,
        "events": len(events),
    }


def percentile(samples, ratio):
    if not samples:
        return None
    sorted_values = sorted(samples)
    return round(sorted_values[max(0, math.ceil(ratio * len(sorted_values)) - 1)], 2)


async def run(args):
    token = get_token()
    run_id = uuid.uuid4().hex
    async with httpx.AsyncClient() as client:
        warmup = await send_one(client, args.base_url, token, 90_000, run_id)
        semaphore = asyncio.Semaphore(args.concurrency)
        run_started = time.perf_counter()

        async def bounded(index):
            async with semaphore:
                return await send_one(client, args.base_url, token, index, run_id)

        measurements = await asyncio.gather(*(bounded(index) for index in range(args.requests)))
    durations = [item["duration_ms"] for item in measurements]
    ttfts = [item["ttft_ms"] for item in measurements if item["ttft_ms"] is not None]
    total_time = max((item["finished_at_monotonic"] for item in measurements), default=run_started) - run_started
    summary = {
        "config": args.config,
        "concurrency": args.concurrency,
        "request_count": args.requests,
        "warmup": warmup,
        "successes": sum(item["success"] for item in measurements),
        "errors": sum(not item["success"] for item in measurements),
        "input_tokens_total": sum(item["input_tokens"] for item in measurements),
        "output_tokens_total": sum(item["output_tokens"] for item in measurements),
        "llm_calls_total": sum(item["llm_calls"] for item in measurements),
        "llm_errors_total": sum(item["llm_errors"] for item in measurements),
        "cancelled_requests": sum(item["trace_status"] == "cancelled" for item in measurements),
        "failed_requests": sum(item["trace_status"] == "failed" for item in measurements),
        "cost_usd_total": sum(item["cost_usd"] for item in measurements) if all(item["cost_usd"] is not None for item in measurements) else None,
        "ttft_p50_ms": percentile(ttfts, 0.5),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "duration_p50_ms": percentile(durations, 0.5),
        "duration_p95_ms": percentile(durations, 0.95),
        "throughput_per_second": round(args.requests / total_time, 3) if total_time else 0,
        "note": "p95 is highly uncertain at 30 requests; timings include API and provider/network.",
        "measurements": measurements,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = OUT / f"load-{args.config}-c{args.concurrency}-{stamp}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "measurements"}, indent=2))
    print(f"Raw measurements: {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--base-url", default=os.getenv("BASE_URL", "http://localhost:8088"))
    parser.add_argument("--concurrency", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()
    if args.requests != 30:
        print("Warning: assignment specifies 30 requests per concurrency level.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
