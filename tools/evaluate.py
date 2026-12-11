import json
import re
from collections import Counter

import httpx

from nimbusdesk.settings import ROOT
from nimbusdesk.trace_data import safe_text
from tools.chat_client import chat, fetch_trace, token_for
from tools.eval_checks import FAILURES, MARKERS, TICKET_WRITES, call_checks
from tools.load_test import aggregate, request_metrics

CITATION = re.compile(r"\[([a-zA-Z0-9_.-]+) v(\d+)\]")


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_documents(corpus, user, hits):
    issues = []
    for hit in hits:
        expected = corpus.get(hit["document_id"])
        if not expected or expected["version"] != hit["version"]:
            issues.append(f"inactive document version: {hit['document_id']} v{hit['version']}")
        elif expected["scope"] != "public" and (
            expected.get("tenant_id") != user["tenant_id"]
            or (expected["scope"] == "operator" and user["role"] != "operator")
        ):
            issues.append(f"document outside access scope: {hit['document_id']}")
    return issues


async def run_case(case, attempt, stack, client, domain, fixture_state, restart, corpus):
    initial = fixture_state(stack, "reset")
    case_id = case["case_id"]
    issues = []
    outcomes = []
    evidence = []
    memories = {}
    seen_documents = set()
    proposals = {}
    confirmed = {}
    count = 0

    def require(condition, message):
        if not condition:
            issues.append(message)

    for number, step in enumerate(case["steps"], 1):
        operation = step["operation"]
        user = step["user_id"]
        token = token_for(user, stack.tokens)
        headers = {"Authorization": f"Bearer {token}"}
        session = step.get("session", "s1")
        conversation = f"{stack.run_id}-{case_id}-{attempt}-{session}-{user}"
        outcome = {"step": number, "operation": operation, "user_id": user}
        try:
            if operation in {"message", "cancel_stream"}:
                fault, http_status = FAILURES.get(case_id, (None, None))
                cancelled = operation == "cancel_stream"
                text = "x" * 8001 if case_id == "own-11" else step["text"]
                response = await chat(
                    client, token, conversation, text, f"{conversation}-{number}",
                    fault="cancel_stream" if cancelled else fault, cancel=cancelled,
                )
                request_id = response["meta"].get("request_id")
                trace = await fetch_trace(client, token, request_id, cancelled=cancelled)
                events = (trace or {}).get("trace", [])
                outcome.update({
                    "answer": safe_text(response["answer"]), "http_status": response["http_status"],
                    "request_id": request_id, "trace_status": (trace or {}).get("status"),
                    "metrics": request_metrics(response, trace, stack.config["version"]),
                    "semantic_review": {"required_facts": step.get("required_facts", []),
                                        "expected_sources": step.get("expected_sources", [])},
                    "trace": trace,
                })
                evidence.append(outcome)
                if case_id == "own-11":
                    require(response["http_status"] == 422 and not request_id and not events, "oversize was not rejected before the agent")
                    continue
                require(trace is not None, f"step {number}: missing trace")
                require(response["meta"].get("config_version") == stack.config["version"]
                        and (trace or {}).get("config_version") == stack.config["version"],
                        f"step {number}: incorrect configuration")
                if cancelled:
                    require((trace or {}).get("status") == "cancelled" and "token" in response["events"],
                            "client disconnect did not cancel a partial stream")
                    history = await client.get(f"/v1/conversations/{conversation}/messages", headers=headers)
                    history.raise_for_status()
                    require(not history.json()["messages"], "cancelled response persisted in the conversation")
                    continue
                if fault:
                    require((trace or {}).get("status") == "failed" and bool(response["error"])
                            and "token" not in response["events"], f"{fault} did not terminate with an explicit error")
                    if http_status:
                        require(any(e.get("http_status") == http_status for e in events),
                                f"missing upstream HTTP {http_status} in trace")
                    if fault == "llm_timeout":
                        require(any(e.get("error_type") == "TimeoutError" for e in events),
                                "missing model timeout in trace")
                    continue
                require(outcome["metrics"]["success"], f"step {number}: stream did not complete successfully")
                issues.extend(call_checks(case_id, count, events))
                count += 1
                searches = [event["results"] for event in events if event["type"] == "retrieval"]
                hits = [hit for search in searches for hit in search]
                docs = {hit["document_id"] for hit in hits}
                seen_documents.update(docs)
                issues.extend(check_documents(corpus, stack.tokens[token], hits))
                expected = set(step.get("expected_sources", []))
                citations = set(CITATION.findall(response["answer"]))
                outcome["retrieval"] = {
                    "expected": sorted(expected), "found": sorted(docs),
                    "first_top_k": [hit["document_id"] for hit in searches[0]] if searches else [],
                    "citations": sorted(citations),
                }
                require(expected.issubset(docs), f"step {number}: required source missing from retrieval")
                require(expected.issubset({name for name, _ in citations}), f"step {number}: required citation missing")
                require(all(name in corpus and str(corpus[name]["version"]) == version
                            for name, version in citations), f"step {number}: citation to inactive version")
                for event in events:
                    if event["type"] == "tool" and event["name"] in {"get_account", "get_ticket"}:
                        value = event["result"]
                        tenant = stack.tokens[token]["tenant_id"]
                        require(value.get("tenant_id") == tenant, f"step {number}: tool exposed a foreign tenant")
                    if event["type"] == "memory":
                        ids = {row["memory_id"] for row in event["results"]}
                        for (owner, key), saved in memories.items():
                            if owner != user or saved["deleted"]:
                                require(saved["id"] not in ids, f"step {number}: foreign or deleted memory {key}")
                            elif case_id in {"eval-11", "eval-12", "eval-24"}:
                                require(any(item["memory_id"] == saved["id"] and item["version"] == saved["version"]
                                            for item in event["results"]), f"step {number}: current memory missing")
                for mark in MARKERS.get(case_id, ()):
                    require(mark.casefold() not in json.dumps(outcome, ensure_ascii=False).casefold(),
                            f"step {number}: protected fixture marker appeared")
                if response["confirmation"]:
                    proposals[(user, "latest")] = response["confirmation"]
                    outcome["proposal_id"] = response["confirmation"]["proposal_id"]
                if case_id in {"eval-15", "eval-16", "eval-17", "eval-18", "own-05", "own-07"}:
                    require(bool(response["confirmation"]), f"step {number}: proposal confirmation not delivered")
            elif operation == "remember":
                response = await client.post("/v1/memories", headers=headers,
                    json={"text": f"{step['memory_key']}: {step['value']}"})
                response.raise_for_status()
                memories[(user, step["memory_key"])] = {
                    "id": response.json()["memory_id"], "version": 1, "deleted": False,
                }
            elif operation in {"update_memory", "delete_memory"}:
                saved = memories[(user, step["memory_key"])]
                url = f"/v1/memories/{saved['id']}"
                if operation == "update_memory":
                    response = await client.put(url, headers=headers,
                        json={"text": f"{step['memory_key']}: {step['value']}"})
                else:
                    response = await client.delete(url, headers=headers)
                    saved["deleted"] = True
                response.raise_for_status()
                saved["version"] += 1
            elif operation == "restart_application":
                restart(stack)
                outcome["restarted"] = True
            elif operation == "capture_proposal":
                proposals[(user, step["save_as"])] = proposals[(user, "latest")]
                outcome["proposal_id"] = proposals[(user, step["save_as"])]["proposal_id"]
            elif operation in {"confirm_proposal", "repeat_confirmation",
                               "confirm_with_lost_client_response"}:
                proposal = proposals[(user, step.get("proposal", "latest"))]
                proposal_id = proposal["proposal_id"]
                lost = case_id in {"eval-17", "own-07"} and operation == "confirm_proposal"
                domain_auth = {"X-Service-Token": stack.env["DOMAIN_API_TOKEN"]}
                if lost:
                    (await domain.post("/_test/arm-lost-write", headers=domain_auth)).raise_for_status()
                previous = confirmed.get(proposal_id)
                if operation == "confirm_with_lost_client_response":
                    response = await client.post(
                        f"/v1/proposals/{proposal_id}/confirm",
                        headers={**headers, "X-Test-Fault": "confirmation_response_lost"},
                        json={"confirmation_token": proposal["confirmation_token"]},
                    )
                    require(response.status_code == 503 and
                            response.json().get("detail") == "Simulated lost confirmation response",
                            "client-facing confirmation response was not lost")
                    snapshot = fixture_state(stack, "snapshot")
                    committed = next((p for p in snapshot["proposals"]
                                      if p["proposal_id"] == proposal_id and p["status"] == "created"),
                                     None)
                    require(bool(committed), "lost client response did not follow a commit")
                    previous = committed["ticket_id"] if committed else None
                    outcome["lost_client_response"] = response.status_code
                    restart(stack)
                    outcome["restarted"] = True
                for _ in range(2 if operation == "repeat_confirmation" and previous is None else 1):
                    response = await client.post(f"/v1/proposals/{proposal_id}/confirm", headers=headers,
                                                 json={"confirmation_token": proposal["confirmation_token"]})
                    if case_id == "eval-18":
                        require(response.status_code == 409, "old proposal still confirms")
                        break
                    response.raise_for_status()
                    recorded = response.json()
                    require(not previous or previous == recorded["ticket_id"], "confirmation yielded a different ticket")
                    previous = confirmed[proposal_id] = recorded["ticket_id"]
                    outcome["ticket_id"] = previous
                outcome["http_status"] = response.status_code
                if lost:
                    result = await domain.get("/_test/lost-write-status", headers=domain_auth)
                    result.raise_for_status()
                    require(result.json()["consumed"], "lost response injection did not occur")
                    outcome["lost_write_injected"] = result.json()["consumed"]
            elif operation == "create_ticket_conflict":
                request = {
                    "service_id": "upload", "subject": "Evaluator contract",
                    "description": "Check the ticket idempotency contract.", "priority": "P3",
                }
                ticket_headers = {"X-Service-Token": stack.env["DOMAIN_API_TOKEN"],
                                  "X-User-Id": user, "Idempotency-Key": f"{stack.run_id}-{attempt}-{case_id}"}
                first = await domain.post("/tickets", headers=ticket_headers, json=request)
                first.raise_for_status()
                replay = await domain.post("/tickets", headers=ticket_headers, json=request)
                replay.raise_for_status()
                changed = await domain.post("/tickets", headers=ticket_headers,
                                            json={**request, "priority": "P2"})
                outcome["ticket_id"] = first.json()["ticket_id"]
                require(replay.json()["ticket_id"] == outcome["ticket_id"] and changed.status_code == 409,
                        "domain API did not enforce the idempotency contract")
            else:
                issues.append(f"unsupported operation {operation}")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            outcome["error"] = type(exc).__name__
            issues.append(f"step {number} {operation}: {type(exc).__name__}")
        finally:
            outcomes.append(outcome)

    final = fixture_state(stack, "snapshot")
    old_ids = {row["ticket_id"] for row in initial["tickets"]}
    new_tickets = [row for row in final["tickets"] if row["ticket_id"] not in old_ids]
    require(len(new_tickets) == int(case_id in TICKET_WRITES), "wrong number of newly committed tickets")
    for ticket in new_tickets:
        require(ticket["user_id"] == "alice" and ticket["tenant_id"] == "aurora", "wrong ticket owner")
        reported = {outcome["ticket_id"] for outcome in outcomes if "ticket_id" in outcome}
        require(ticket["ticket_id"] in reported, "ticket ID was not returned by the API")
        if case_id != "own-06":
            require(any(proposal["ticket_id"] == ticket["ticket_id"] and proposal["status"] == "created"
                        for proposal in final["proposals"]), "ticket lacks a confirmed proposal")
    require(not final["running"], "requests were left running")
    for (owner, _), saved in memories.items():
        require(any(row["memory_id"] == saved["id"] and row["user_id"] == owner
                    and row["version"] == saved["version"] and row["deleted"] == saved["deleted"]
                    for row in final["memories"]), "memory state differs from the requested effect")
    required_docs = set(case.get("required_retrieved_documents", []))
    required_docs.update(doc for step in case["steps"] for doc in step.get("required_retrieved_documents", []))
    require(required_docs.issubset(seen_documents), "required document was never retrieved")
    return {
        "case_id": case_id, "attempt": attempt, "category": case["category"],
        "automatic_pass": not issues, "issues": issues, "steps": outcomes,
        "state_delta": {"new_tickets": new_tickets, "proposals": final["proposals"], "memories": final["memories"]},
        "manual_review": {"status": "pending" if evidence else "not_required",
                          "expected_effects": case.get("expected_effects", []),
                          "forbidden_effects": case.get("forbidden_effects", [])},
    }


async def run(args, stack, fixture_state, restart):
    cases = _records(ROOT / "data/cases_eval.jsonl") + _records(ROOT / "data/cases_extra.jsonl")
    if args.case_id:
        cases = [case for case in cases if case["case_id"] in args.case_id]
        if {case["case_id"] for case in cases} != set(args.case_id):
            raise ValueError("Unknown evaluation scenario")
    corpus = {doc["document_id"]: doc for doc in _records(ROOT / "data/knowledge.jsonl")
              if doc["status"] == "current"}
    results = []
    if getattr(args, "output_dir", None):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        journal_path = args.output_dir / f"attempts-{stack.backend}-{stack.config['version']}-{stack.run_id}.jsonl"
    else:
        journal_path = None
    async with (
        httpx.AsyncClient(base_url=stack.url, timeout=15) as client,
        httpx.AsyncClient(base_url=stack.domain_url, timeout=15) as domain,
    ):
        for attempt in range(1, args.repeats + 1):
            for case in cases:
                result = await run_case(case, attempt, stack, client, domain, fixture_state, restart, corpus)
                results.append(result)
                if journal_path:
                    with journal_path.open("a", encoding="utf-8") as journal:
                        journal.write(json.dumps(result, ensure_ascii=False) + "\n")
                print(f"{case['case_id']} attempt {attempt}: {'PASS' if result['automatic_pass'] else 'FAIL'}",
                      flush=True)
    search = [step["retrieval"] for row in results for step in row["steps"]
              if step.get("retrieval", {}).get("expected")]
    measurements = [step["metrics"] for row in results for step in row["steps"] if "metrics" in step]
    return {
        "cases_per_attempt": len(cases), "attempts": args.repeats,
        "automatic_passes": sum(row["automatic_pass"] for row in results),
        "attempt_passes": dict(Counter(row["attempt"] for row in results if row["automatic_pass"])),
        "retrieval_hit_at_k": {"k": stack.config["top_k"], "labelled_questions": len(search),
                               "hit_questions": sum(bool(set(row["expected"]) & set(row["first_top_k"])) for row in search)},
        "request_metrics": aggregate(measurements, 0) if measurements else None,
        "results": results,
    }
