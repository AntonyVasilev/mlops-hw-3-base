import json
from argparse import Namespace

import httpx

from nimbusdesk.reproducibility import digest
from nimbusdesk.settings import ROOT, load_config
from tools import evaluate
from tools.chat_client import chat, fetch_trace, token_for

REGRESSION_CASES = (
    "eval-15", "eval-16", "eval-17", "eval-18", "eval-20",
    "own-03", "own-04", "own-05", "own-06", "own-10", "own-16",
)


def select_config(stack, name, compose, wait_ready):
    stack.env["AGENT_CONFIG"] = name
    stack.config = load_config(ROOT / "config" / f"{name}.json")
    compose(stack, "up", "-d", "--no-build", "--force-recreate", "--no-deps", "agent")
    stack.manifest = wait_ready(stack)


async def demonstrate_rollback(stack, compose, wait_ready, fixture_state):
    token = token_for("alice", stack.tokens)
    headers = {"Authorization": f"Bearer {token}"}
    conversation = f"release-{stack.run_id}"
    url = f"/v1/conversations/{conversation}/messages"
    evidence = []
    previous_messages = []
    original_proposal = None
    original_ticket = None
    original_state = None

    async with httpx.AsyncClient(base_url=stack.url, timeout=15) as client:
        for index, variant in enumerate(("baseline", "candidate", "baseline")):
            if index:
                select_config(stack, variant, compose, wait_ready)
                history = await client.get(url, headers=headers)
                history.raise_for_status()
                if history.json()["messages"] != previous_messages:
                    raise RuntimeError(f"History changed when switching to {variant}")
            request = await chat(
                client, token, conversation,
                "Подготовь обращение: загрузка файла не завершается." if index == 0 else
                "Проверь тариф и текущий статус загрузки файлов.",
                f"{conversation}-{index}",
            )
            version = request["meta"].get("config_version")
            current = await fetch_trace(client, token, request["meta"].get("request_id"))
            if (
                not request["done"] or request["error"] or not current
                or current["status"] != "completed"
                or version != stack.config["version"] or current["config_version"] != version
                or current["trace"][0]["config_sha256"] != stack.manifest["config_sha256"]
            ):
                raise RuntimeError(f"Invalid runtime evidence at stage {index + 1}")
            if index == 0:
                original_proposal = request["confirmation"]
                if not original_proposal:
                    raise RuntimeError("Initial request did not produce the proposal")
                memory = await client.post("/v1/memories", headers=headers,
                                           json={"text": "Руководства для Linux"})
                memory.raise_for_status()
                confirmation = await client.post(
                    f"/v1/proposals/{original_proposal['proposal_id']}/confirm", headers=headers,
                    json={"confirmation_token": original_proposal["confirmation_token"]},
                )
                confirmation.raise_for_status()
                original_ticket = confirmation.json()["ticket_id"]
                original_state = fixture_state(stack, "snapshot")
            else:
                previous = evidence[-1]
                persisted = await fetch_trace(client, token, previous["request_id"])
                if not persisted or persisted["config_version"] != previous["version"]:
                    raise RuntimeError("Previous trace changed after switching configuration")
                replay = await client.post(
                    f"/v1/proposals/{original_proposal['proposal_id']}/confirm", headers=headers,
                    json={"confirmation_token": original_proposal["confirmation_token"]},
                )
                replay.raise_for_status()
                if replay.json()["ticket_id"] != original_ticket or not replay.json()["replayed"]:
                    raise RuntimeError("Ticket replay changed after switching")
                if fixture_state(stack, "snapshot") != original_state:
                    raise RuntimeError("Stored ticket, proposal or memory changed after switching")

            history = await client.get(url, headers=headers)
            history.raise_for_status()
            messages = history.json()["messages"]
            if messages[:len(previous_messages)] != previous_messages or len(messages) != 2 * (index + 1):
                raise RuntimeError("Conversation chain was lost or duplicated")
            previous_messages = messages
            evidence.append({
                "stage": index + 1, "version": version, "strategy": stack.config["retrieval_strategy"],
                "config_sha256": stack.manifest["config_sha256"], "request_id": current["request_id"],
                "history_messages": len(messages), "history_sha256": digest(messages), "trace": current,
            })
    return {
        "conversation_id": conversation, "confirmed_ticket_id": original_ticket,
        "retained_state": original_state, "stages": evidence,
    }


def retrieval_evidence(stack, variant, compose):
    result = []
    for _ in range(2):
        summary = json.loads(compose(stack, "exec", "-T", "agent", "python", "-m",
                                     "tools.retrieval_eval", "--config", variant, capture=True))
        raw = json.loads(compose(stack, "exec", "-T", "agent", "cat",
                                 "/app/" + summary["results_file"], capture=True))
        ranks = [
            next((rank for rank, hit in enumerate(query["results"], start=1)
                  if hit["document_id"] in query["expected_sources"]), 0)
            for query in raw["queries"] if query["expected_sources"]
        ]
        result.append({
            **raw, "ranks_for_labelled_questions": ranks,
            "hit_at_5": sum(bool(rank) for rank in ranks) / len(ranks),
            "mrr_at_5": sum(1 / rank if rank else 0 for rank in ranks) / len(ranks),
        })
    return result


async def demonstrate_update(stack, compose, wait_ready, fixture_state):
    token = token_for("alice", stack.tokens)
    stages = []
    async with httpx.AsyncClient(base_url=stack.url, timeout=15) as client:
        for index in range(2):
            if index:
                changed = fixture_state(stack, "revise-demo-document")
                compose(stack, "restart", "agent")
                wait_ready(stack, check_version=False)
            manifest_response = await client.get("/health/runtime")
            manifest_response.raise_for_status()
            request = await chat(client, token, f"source-revision-{index}",
                                 "Какой лимит одного файла на Team?", f"source-revision-{index}")
            trace = await fetch_trace(client, token, request["meta"].get("request_id"))
            if not request["done"] or request["error"] or not trace:
                raise RuntimeError("Document-version probe did not complete")
            matches = [
                (hit["version"], hit["index_version"])
                for event in trace["trace"] if event["type"] == "retrieval"
                for hit in event["results"] if hit["document_id"] == "upload_limits"
            ]
            stages.append({"request_id": trace["request_id"], "answer": request["answer"],
                           "versions": sorted({version for version, _ in matches}),
                           "index_versions": sorted({version for _, version in matches}),
                           "knowledge_sha256": manifest_response.json()["knowledge_sha256"], "trace": trace})
    if (
        stages[0]["versions"] != [changed["old_version"]]
        or stages[1]["versions"] != [changed["new_version"]]
        or stages[0]["knowledge_sha256"] == stages[1]["knowledge_sha256"]
        or stages[0]["index_versions"] == stages[1]["index_versions"]
        or f"[upload_limits v{changed['new_version']}]" not in stages[1]["answer"]
    ):
        raise RuntimeError("Document update did not replace the searchable version")
    return {"change": changed, "stages": stages}


async def run(args, stack, compose, wait_ready, fixture_state, restart):
    cases = Namespace(case_id=REGRESSION_CASES, repeats=1)
    results = {}
    for variant in ("baseline", "candidate"):
        if stack.env["AGENT_CONFIG"] != variant:
            select_config(stack, variant, compose, wait_ready)
        result = await evaluate.run(cases, stack, fixture_state, restart)
        results[variant] = {"runtime": stack.manifest,
                            "retrieval_repeats": retrieval_evidence(stack, variant, compose), **result}
    select_config(stack, "baseline", compose, wait_ready)
    fixture_state(stack, "reset")
    rollback = await demonstrate_rollback(stack, compose, wait_ready, fixture_state)
    revision = await demonstrate_update(stack, compose, wait_ready, fixture_state)
    passed = all(
        row["automatic_passes"] == len(REGRESSION_CASES)
        and all(not run["summary"]["access_or_version_violations"] for run in row["retrieval_repeats"])
        for row in results.values()
    )
    return {"passed": passed, "document_update": revision, "reference_protocol": str((ROOT / "reports" / "EXPERIMENT.md").relative_to(ROOT)),
            "regression_cases": REGRESSION_CASES, "regression": results, "rollback": rollback}

