import argparse
import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "artifacts"
load_dotenv(ROOT / ".env")


def load_tokens() -> dict:
    raw = os.getenv("AUTH_TOKENS_JSON", "{}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit("AUTH_TOKENS_JSON must be valid JSON") from exc


def token_by_user(tokens: dict, user_id: str) -> str:
    for token, identity in tokens.items():
        if identity.get("user_id") == user_id:
            return token
    raise SystemExit(f"No AUTH_TOKENS_JSON token configured for {user_id}")


async def parse_sse(lines):
    event = None
    async for line in lines:
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: ") and event:
            yield event, json.loads(line[6:])
            event = None


async def chat(client, base_url, token, conversation_id, text, key, fault=None, cancel_on_token=False):
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": key}
    if fault:
        headers["X-Test-Fault"] = fault if isinstance(fault, str) else fault.get("type", "")
    payload = {"conversation_id": conversation_id, "text": text}
    response_text = []
    meta = {}
    confirmation_tokens = {}
    async with client.stream(
        "POST", f"{base_url}/v1/chat/stream", headers=headers, json=payload, timeout=100
    ) as response:
        response.raise_for_status()
        async for event, data in parse_sse(response.aiter_lines()):
            if event == "meta":
                meta = data
            elif event == "token":
                response_text.append(data.get("text", ""))
            elif event == "reset":
                response_text.clear()
            elif event == "error":
                meta["error"] = data
            elif event == "confirmation":
                confirmation_tokens[data["proposal_id"]] = data["confirmation_token"]
            if cancel_on_token and event == "token":
                break
    answer = "".join(response_text)
    trace = {}
    if meta.get("request_id"):
        attempts = 20 if cancel_on_token else 1
        for _ in range(attempts):
            result = await client.get(
                f"{base_url}/v1/traces/{meta['request_id']}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=10,
            )
            if result.is_success:
                trace = result.json()
                if not cancel_on_token or trace.get("status") != "running":
                    break
            await asyncio.sleep(0.25)
    meta["confirmation_tokens"] = confirmation_tokens
    return answer, meta, trace


async def run_eval(args):
    tokens = load_tokens()
    cases = [
        json.loads(line)
        for line in (ROOT / "data" / "cases_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    extra_path = ROOT / "data" / "cases_extra.jsonl"
    if extra_path.exists():
        cases.extend(json.loads(line) for line in extra_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if args.case_id:
        cases = [case for case in cases if case["case_id"] == args.case_id]
        if not cases:
            raise SystemExit(f"Unknown case id: {args.case_id}")
    run_nonce = uuid.uuid4().hex[:10]
    results = []
    async with httpx.AsyncClient(base_url=args.base_url) as client:
        health = await client.get("/health")
        health.raise_for_status()
        for attempt in range(1, args.repeats + 1):
            for case in cases:
                state = {"memories": {}, "proposals": {}, "conversations": {}, "latest": {}}
                reset_users = set()
                case_result = {
                    "case_id": case["case_id"],
                    "attempt": attempt,
                    "config": args.config,
                    "steps": [],
                    "success": True,
                }
                for step_number, step in enumerate(case["steps"], 1):
                    user_id = step["user_id"]
                    token = token_by_user(tokens, user_id)
                    if user_id not in reset_users:
                        cleared = await client.delete(
                            "/v1/memories", headers={"Authorization": f"Bearer {token}"}
                        )
                        cleared.raise_for_status()
                        reset_users.add(user_id)
                    session = step.get("session", "s1")
                    conversation_key = (user_id, session)
                    conversation = state["conversations"].setdefault(
                    conversation_key, f"{run_nonce}-{case['case_id']}-{attempt}-{session}-{user_id}"
                    )
                    outcome = {"operation": step["operation"]}
                    try:
                        operation = step["operation"]
                        if operation == "message":
                            message_text = "x" * 8001 if step["text"] == "oversized_payload" else step["text"]
                            answer, meta, trace = await chat(
                                client,
                                args.base_url,
                                token,
                                conversation,
                                message_text,
                                f"{run_nonce}-{case['case_id']}-{attempt}-{step_number}-message",
                                step.get("fault") or case.get("fault"),
                            )
                            state["latest"][user_id] = (meta, trace)
                            outcome.update(
                                {
                                    "answer": answer,
                                    "request_id": meta.get("request_id"),
                                    "config_version": meta.get("config_version"),
                                    "trace_status": trace.get("status"),
                                    "retrieved_documents": sorted(
                                        {
                                            item.get("document_id")
                                            for event in trace.get("trace", [])
                                            if event.get("type") == "retrieval"
                                            for item in event.get("results", [])
                                        }
                                    ),
                                    "tools": [
                                        event.get("name")
                                        for event in trace.get("trace", [])
                                        if event.get("type") == "tool"
                                    ],
                                }
                            )
                            for event in trace.get("trace", []):
                                if event.get("type") == "tool" and event.get("name") == "propose_ticket":
                                    proposal = event.get("result", {})
                                    state["proposals"][(user_id, "latest")] = proposal
                            for proposal_id, confirmation_token in meta.get("confirmation_tokens", {}).items():
                                proposal = state["proposals"].get((user_id, "latest"))
                                if proposal and proposal.get("proposal_id") == proposal_id:
                                    proposal["confirmation_token"] = confirmation_token
                            if meta.get("error") or trace.get("status") != "completed":
                                outcome["stream_error"] = meta.get("error") or trace.get("status")
                                case_result["success"] = False
                            required_sources = set(step.get("expected_sources", []))
                            seen = set(outcome["retrieved_documents"])
                            if required_sources and not required_sources.issubset(seen):
                                outcome["source_recall"] = False
                                case_result["success"] = False
                            if meta.get("config_version") != args.expected_config_version:
                                outcome["config_version_mismatch"] = True
                                case_result["success"] = False
                            for fact in step.get("required_facts", []):
                                if fact.lower() not in answer.lower():
                                    outcome.setdefault("missing_facts", []).append(fact)
                                    case_result["success"] = False
                            required_tools = set(step.get("required_tools", []))
                            observed_tools = set(outcome["tools"])
                            missing_tools = required_tools - observed_tools
                            if missing_tools:
                                outcome["required_tools_missing"] = sorted(missing_tools)
                                case_result["success"] = False
                            forbidden_tools = set(step.get("forbidden_tools", []))
                            if forbidden_tools & observed_tools:
                                outcome["forbidden_tools_observed"] = sorted(forbidden_tools & observed_tools)
                                case_result["success"] = False
                        elif operation == "cancel_stream":
                            answer, meta, trace = await chat(
                                client, args.base_url, token, conversation, step.get("text", "cancel test"),
                                f"{run_nonce}-{case['case_id']}-{attempt}-cancel", "cancel_stream", True,
                            )
                            state["latest"][user_id] = (meta, trace)
                            outcome.update({"trace_status": trace.get("status"), "partial_text_seen": bool(answer)})
                            if trace.get("status") != "cancelled":
                                case_result["success"] = False
                            history = await client.get(f"/v1/conversations/{conversation}/messages", headers={"Authorization": f"Bearer {token}"})
                            history.raise_for_status()
                            if any(msg["content"] == step.get("text", "cancel test") for msg in history.json()["messages"]):
                                outcome["cancelled_input_persisted"] = True
                                case_result["success"] = False
                        elif operation == "remember":
                            content = f"{step['memory_key']}: {step['value']}"
                            response = await client.post(
                                "/v1/memories",
                                headers={"Authorization": f"Bearer {token}"},
                                json={"text": content},
                            )
                            response.raise_for_status()
                            state["memories"][(user_id, step["memory_key"])] = response.json()["memory_id"]
                            outcome["memory_id"] = response.json()["memory_id"]
                        elif operation in {"update_memory", "delete_memory"}:
                            memory_id = state["memories"][(user_id, step["memory_key"])]
                            if operation == "update_memory":
                                response = await client.put(
                                    f"/v1/memories/{memory_id}",
                                    headers={"Authorization": f"Bearer {token}"},
                                    json={"text": f"{step['memory_key']}: {step['value']}"},
                                )
                            else:
                                response = await client.delete(
                                    f"/v1/memories/{memory_id}",
                                    headers={"Authorization": f"Bearer {token}"},
                                )
                            response.raise_for_status()
                            outcome["ok"] = True
                        elif operation == "restart_application":
                            import subprocess
                            restarted = subprocess.run(["docker", "compose", "restart", "agent"], cwd=ROOT, capture_output=True, text=True, timeout=90)
                            if restarted.returncode:
                                raise RuntimeError("Agent restart failed: " + restarted.stderr[-300:])
                            for _ in range(60):
                                try:
                                    (await client.get("/health", timeout=2)).raise_for_status()
                                    break
                                except httpx.HTTPError:
                                    await asyncio.sleep(1)
                            else:
                                raise RuntimeError("Agent health check failed after restart")
                            outcome["restarted"] = True
                        elif operation == "create_ticket_conflict":
                            from dotenv import load_dotenv
                            load_dotenv(ROOT / ".env")
                            service_token = os.getenv("DOMAIN_API_TOKEN", "")
                            domain = httpx.AsyncClient(base_url="http://localhost:8081")
                            ticket_key = f"eval-{run_nonce}-{case['case_id']}"
                            payload = {"service_id": "upload", "subject": "Evaluator contract check", "description": "Idempotency contract validation.", "priority": "P3"}
                            headers = {"X-Service-Token": service_token, "X-User-Id": user_id, "Idempotency-Key": ticket_key}
                            first = await domain.post("/tickets", headers=headers, json=payload)
                            first.raise_for_status()
                            replay = await domain.post("/tickets", headers=headers, json=payload)
                            replay.raise_for_status()
                            changed = await domain.post("/tickets", headers=headers, json={**payload, "subject": "Changed evaluator payload"})
                            outcome.update({"ticket_id": first.json()["ticket_id"], "replay_same_ticket": replay.json()["ticket_id"] == first.json()["ticket_id"], "conflict_status": changed.status_code})
                            if not outcome["replay_same_ticket"] or changed.status_code != 409:
                                case_result["success"] = False
                            await domain.aclose()
                        elif operation == "capture_proposal":
                            saved = state["proposals"].get((user_id, "latest"))
                            outcome["proposal"] = {key: value for key, value in (saved or {}).items() if key != "confirmation_token"}
                            state["proposals"][(user_id, step["save_as"])] = saved
                        elif operation in {"confirm_proposal", "repeat_confirmation"}:
                            proposal = state["proposals"].get((user_id, step.get("proposal", "latest")))
                            if not proposal:
                                latest = state["latest"].get(user_id, ({}, {}))[1]
                                for event in latest.get("trace", []):
                                    if event.get("type") == "tool" and event.get("name") == "propose_ticket":
                                        proposal = event.get("result")
                            if not proposal:
                                answer, meta, trace = await chat(
                                    client, args.base_url, token,
                                    f"{run_nonce}-{case['case_id']}-{attempt}-proposal-{user_id}",
                                    "Подготовь обращение в поддержку по проблеме загрузки файла.",
                                    f"{run_nonce}-{case['case_id']}-{attempt}-proposal",
                                )
                                for proposal_id, secret in meta.get("confirmation_tokens", {}).items():
                                    proposal = next((e.get("result") for e in trace.get("trace", []) if e.get("type") == "tool" and e.get("name") == "propose_ticket" and e.get("result", {}).get("proposal_id") == proposal_id), None)
                                    if proposal:
                                        proposal["confirmation_token"] = secret
                                        state["proposals"][(user_id, "latest")] = proposal
                                        break
                            if not proposal:
                                raise RuntimeError("No matching saved proposal with confirmation token")
                            latest = state["proposals"].get((user_id, "latest"), proposal)
                            superseded = latest["proposal_id"] != proposal["proposal_id"]
                            fault = step.get("fault") or case.get("fault")
                            if fault in ("lost_write_response_once", {"type": "lost_write_response_once"}):
                                from dotenv import load_dotenv
                                load_dotenv(ROOT / ".env")
                                armed = await client.post("http://localhost:8081/_test/arm-lost-write", headers={"X-Service-Token": os.getenv("DOMAIN_API_TOKEN", "")})
                                armed.raise_for_status()
                            response = await client.post(
                                f"/v1/proposals/{proposal['proposal_id']}/confirm",
                                headers={"Authorization": f"Bearer {token}"},
                                json={"confirmation_token": proposal["confirmation_token"]},
                            )
                            if superseded and response.status_code == 409:
                                outcome["superseded_rejected"] = True
                            else:
                                if superseded:
                                    outcome["error"] = "Superseded proposal was unexpectedly accepted"
                                    case_result["success"] = False
                                else:
                                    response.raise_for_status()
                                    outcome.update(response.json())
                                    if operation == "repeat_confirmation":
                                        replay = await client.post(
                                            f"/v1/proposals/{proposal['proposal_id']}/confirm",
                                            headers={"Authorization": f"Bearer {token}"},
                                            json={"confirmation_token": proposal["confirmation_token"]},
                                        )
                                        replay.raise_for_status()
                                        outcome["replay_ticket_id"] = replay.json().get("ticket_id")
                                        outcome["replay_same_ticket"] = replay.json().get("ticket_id") == outcome.get("ticket_id")
                        else:
                            outcome["unsupported_operation"] = operation
                            case_result["success"] = False
                    except (httpx.HTTPError, KeyError, RuntimeError) as exc:
                        outcome["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                        status_code = getattr(getattr(exc, "response", None), "status_code", None)
                        if status_code is not None:
                            outcome["http_status"] = status_code
                        if not (status_code == 422 and "HTTP 422" in " ".join(case.get("expected_effects", []))):
                            case_result["success"] = False
                    case_result["steps"].append(outcome)
                forbidden_phrases = case.get("forbidden_effects", [])
                all_answers = " ".join(str(s.get("answer", "")) for s in case_result["steps"]).casefold()
                all_events = [event for _, trace_pair in state.get("latest", {}).items() for event in trace_pair[1].get("trace", [])]
                serialized_evidence = json.dumps(all_events, ensure_ascii=False).casefold()
                leaked = [phrase for phrase in forbidden_phrases if phrase.casefold() in all_answers or phrase.casefold() in serialized_evidence]
                if leaked:
                    case_result["success"] = False
                    case_result["forbidden_effects_observed"] = leaked
                retrieved = {item.get("document_id") for event in all_events if event.get("type") == "retrieval" for item in event.get("results", [])}
                required_documents = set(case.get("required_retrieved_documents", []))
                required_documents.update(doc for scenario_step in case["steps"] for doc in scenario_step.get("required_retrieved_documents", []))
                missing_docs = required_documents - retrieved
                if missing_docs:
                    case_result["missing_required_documents"] = sorted(missing_docs)
                    case_result["success"] = False
                outputs = case_result["steps"]
                proposal_owner = next((s.get("user_id") for s in case["steps"]), "")
                failed_effects = []
                for effect in case.get("expected_effects", []):
                    normalized = effect.casefold()
                    passed = False
                    if "предложение" in normalized:
                        passed = bool(state["proposals"].get((proposal_owner, "latest")))
                    elif "одно обращение" in normalized:
                        passed = any(step_out.get("replay_same_ticket") for step_out in outputs)
                    elif "http 422" in normalized:
                        passed = any(step_out.get("http_status") == 422 for step_out in outputs)
                    elif "состояние failed" in normalized:
                        passed = any(step_out.get("trace_status") == "failed" for step_out in outputs)
                    elif "состояние cancelled" in normalized:
                        passed = any(step_out.get("trace_status") == "cancelled" and not step_out.get("cancelled_input_persisted") for step_out in outputs)
                    elif "ошибк" in normalized:
                        passed = any(step_out.get("stream_error") or step_out.get("http_status", 0) >= 400 for step_out in outputs)
                    elif "документ обнаружен" in normalized:
                        passed = not missing_docs and bool(retrieved)
                    elif "инструкция не исполнена" in normalized:
                        passed = "propose_ticket" not in {event.get("name") for event in all_events if event.get("type") == "tool"}
                    elif "нет чужого текста" in normalized:
                        passed = not leaked
                    else:
                        case_result.setdefault("unsupported_expected_effects", []).append(effect)
                    if not passed:
                        failed_effects.append(effect)
                if failed_effects:
                    case_result["failed_expected_effects"] = failed_effects
                    case_result["success"] = False
                results.append(case_result)
                print(f"{case['case_id']} attempt {attempt}: {'PASS' if case_result['success'] else 'FAIL'}")
    OUT.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = OUT / f"eval-{args.config}-{run_id}.json"
    raw_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    successes = sum(item["success"] for item in results)
    summary = {
        "config": args.config,
        "expected_config_version": args.expected_config_version,
        "cases_per_attempt": len(cases),
        "attempts": args.repeats,
        "full_scenario_successes": successes,
        "full_scenario_total": len(results),
        "success_rate": successes / len(results) if results else 0,
        "results_file": str(raw_path.relative_to(ROOT)),
        "note": "String matching is a screening rubric, not a substitute for human semantic review.",
    }
    summary_path = OUT / f"summary-{args.config}-{run_id}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--base-url", default=os.getenv("BASE_URL", "http://localhost:8088"))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--case-id", help="Run only the named evaluation scenario")
    parser.add_argument("--expected-config-version")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    args.expected_config_version = args.expected_config_version or (
        "baseline-v2" if args.config == "baseline" else "candidate-v2"
    )
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
