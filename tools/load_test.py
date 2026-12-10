import asyncio
import math
import time

import httpx

from tools.chat_client import chat, fetch_trace, token_for

SAMPLE_TEXTS = [
    "Каков лимит одного файла на Team?",
    "Какой текущий статус загрузки файлов?",
    "Сколько версий файла хранит Business?",
    "Какой тариф у моей организации?",
]


def percentile(samples, ratio):
    if not samples:
        return None
    ordered = sorted(samples)
    return round(ordered[max(0, math.ceil(ratio * len(ordered)) - 1)], 2)


def request_metrics(result: dict, trace: dict | None, version: str) -> dict:
    attempts = [item for item in (trace or {}).get("trace", []) if item["type"] == "llm"]
    cost = (sum(item["cost_usd"] for item in attempts)
            if trace and all(item.get("cost_usd") is not None for item in attempts) else None)
    observed_version = result["meta"].get("config_version")
    verified = (
        observed_version == version and result["done"] and result["done"].get("status") == "completed"
        and not result["error"] and trace and trace["status"] == "completed"
        and trace["config_version"] == version
    )
    return {
        "success": bool(verified and result["answer"].strip()),
        "ttft_ms": result["ttft_ms"], "final_ttft_ms": result["final_ttft_ms"],
        "duration_ms": result["duration_ms"], "request_id": result["meta"].get("request_id"),
        "config_version": observed_version, "trace_status": (trace or {}).get("status"),
        "error": result["error"] or (
            None if verified and result["answer"].strip() else {"code": "unverified_completion"}
        ),
        "llm_calls": len(attempts), "llm_retries": sum(item["retry"] > 0 for item in attempts),
        "llm_http_errors": [item["http_status"] for item in attempts if item.get("http_status")],
        "input_tokens": (sum(item["input_tokens"] for item in attempts)
                         if attempts and all(item.get("input_tokens") is not None for item in attempts) else None),
        "output_tokens": (sum(item["output_tokens"] for item in attempts)
                          if attempts and all(item.get("output_tokens") is not None for item in attempts) else None),
        "cost_usd": cost,
        "limited": any(item.get("error_type") == "TimeoutError" or item.get("reason") == "budget"
                       for item in (trace or {}).get("trace", []) if item["type"] == "request_error"),
    }


def aggregate(measurements: list[dict], elapsed: float) -> dict:
    successes = sum(item["success"] for item in measurements)
    count = len(measurements)
    durations = [item["duration_ms"] for item in measurements]
    ttfts = [item["ttft_ms"] for item in measurements if item["ttft_ms"] is not None]
    cost = sum(item["cost_usd"] for item in measurements) if all(
        item["cost_usd"] is not None for item in measurements
    ) else None
    return {
        "request_count": count, "successes": successes, "success_rate": successes / count,
        "error_rate": (count - successes) / count,
        "cancel_rate": sum(item["trace_status"] == "cancelled" for item in measurements) / count,
        "retry_rate": sum(item["llm_retries"] > 0 for item in measurements) / count,
        "limit_rate": sum(item["limited"] for item in measurements) / count,
        "requests_with_429": sum(429 in item["llm_http_errors"] for item in measurements),
        "ttft_samples": len(ttfts), "ttft_p50_ms": percentile(ttfts, 0.5),
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "duration_p50_ms": percentile(durations, 0.5), "duration_p95_ms": percentile(durations, 0.95),
        "throughput_per_second": count / elapsed if elapsed else None,
        "llm_calls_total": sum(item["llm_calls"] for item in measurements),
        "input_tokens_known_total": sum(item["input_tokens"] or 0 for item in measurements),
        "output_tokens_known_total": sum(item["output_tokens"] or 0 for item in measurements),
        "requests_with_usage": sum(item["input_tokens"] is not None for item in measurements),
        "cost_usd_total": cost,
        "cost_usd_per_request": cost / count if cost is not None else None,
        "cost_usd_per_success": cost / successes if cost is not None and successes else None,
    }


async def run(args, stack):
    token = token_for("alice", stack.tokens)
    version = stack.config["version"]
    async with httpx.AsyncClient(base_url=stack.url) as client:
        warm = await chat(client, token, "load-warmup", SAMPLE_TEXTS[0], f"{stack.run_id}-warm")
        warm_trace = await fetch_trace(client, token, warm["meta"].get("request_id"))
        semaphore = asyncio.Semaphore(args.concurrency)

        async def sample(index):
            async with semaphore:
                return await chat(
                    client, token, f"load-{stack.run_id}-{index}", SAMPLE_TEXTS[index % len(SAMPLE_TEXTS)],
                    f"{stack.run_id}-{index}",
                )

        started = time.perf_counter()
        responses = await asyncio.gather(*(sample(index) for index in range(args.requests)))
        elapsed = time.perf_counter() - started
        measurements = []
        for index, result in enumerate(responses):
            trace = await fetch_trace(client, token, result["meta"].get("request_id"))
            measurements.append({
                "index": index, "query": SAMPLE_TEXTS[index % len(SAMPLE_TEXTS)],
                **request_metrics(result, trace, version),
            })
    return {
        "concurrency": args.concurrency, "mixture": SAMPLE_TEXTS, "elapsed_s": elapsed,
        "warmup": request_metrics(warm, warm_trace, version),
        "summary": aggregate(measurements, elapsed), "measurements": measurements,
    }
