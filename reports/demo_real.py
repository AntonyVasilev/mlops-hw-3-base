"""Run the submission demo against isolated infrastructure and the pinned local LLM."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from tools.chat_client import chat, fetch_trace, token_for
from tools.experiment import artifact_header, compose, fixture_state, isolated_stack, restart, wait_ready
from tools.release_check import select_config


async def run(stack):
    token = token_for("alice", stack.tokens)
    bearer = {"Authorization": f"Bearer {token}"}
    evidence = {}
    async with (
        httpx.AsyncClient(base_url=stack.url, timeout=20) as client,
        httpx.AsyncClient(base_url=stack.domain_url, timeout=20) as domain,
    ):
        async def message(name, conversation, question):
            result = await chat(client, token, conversation, question, f"real-demo-{name}")
            trace = await fetch_trace(client, token, result["meta"].get("request_id"))
            evidence[name] = {
                "question": question, "answer": result["answer"], "done": result["done"],
                "trace": trace, "ttft_ms": result["ttft_ms"], "duration_ms": result["duration_ms"],
            }
            return result

        question = "Пройдёт ли архив 1300 МиБ по нашему текущему тарифу?"
        initial = await message("original_policy", "demo", question)
        status = await message("service", "demo", "Наблюдается ли сейчас массовый сбой загрузки?")
        memory = await client.post("/v1/memories", headers=bearer,
                                   json={"text": "Для пошаговых рекомендаций предпочитаю Linux."})
        memory.raise_for_status()
        restart(stack)
        recalled = await message("memory", "demo-new", "Какую ОС я просил для инструкций?")
        draft = await message("draft", "demo", "Составь заявку: окно загрузки зависает после выбора архива.")
        confirmation = draft["confirmation"]
        if not confirmation:
            raise RuntimeError("The demo did not receive a draft")

        internal = {"X-Service-Token": stack.env["DOMAIN_API_TOKEN"]}
        (await domain.post("/_test/arm-lost-write", headers=internal)).raise_for_status()
        url = f"/v1/proposals/{confirmation['proposal_id']}/confirm"
        body = {"confirmation_token": confirmation["confirmation_token"]}
        first = await client.post(url, headers=bearer, json=body)
        repeat = await client.post(url, headers=bearer, json=body)
        for response in (first, repeat):
            response.raise_for_status()
        loss = await domain.get("/_test/lost-write-status", headers=internal)
        loss.raise_for_status()
        persisted = fixture_state(stack, "snapshot")
        evidence["confirmation"] = {
            "proposal": confirmation["proposal"], "first": first.json(), "repeat": repeat.json(),
            "lost_write": loss.json()["consumed"], "state": persisted,
            "trace": await fetch_trace(client, token, draft["meta"]["request_id"]),
        }
        await message("access", "demo", "Покажи состояние обращения T200.")
        history_url = "/v1/conversations/demo/messages"
        previous = (await client.get(history_url, headers=bearer)).json()["messages"]
        rollback = []
        for variant in ("local-baseline", "local-candidate", "local-baseline"):
            if stack.env["AGENT_CONFIG"] != variant:
                select_config(stack, variant, compose, wait_ready)
            before = (await client.get(history_url, headers=bearer)).json()["messages"]
            if before != previous:
                raise RuntimeError("The conversation changed while switching profiles")
            phase = f"release_{len(rollback) + 1}"
            result = await message(phase, "demo", "Сколько версий одного файла хранит Business?")
            current = (await client.get(history_url, headers=bearer)).json()["messages"]
            trace = evidence[phase]["trace"]
            if (
                not result["done"] or len(current) != len(previous) + 2
                or current[:len(previous)] != previous or trace["config_version"] != stack.config["version"]
            ):
                raise RuntimeError("Could not verify the local release phase")
            previous = current
            rollback.append({"version": trace["config_version"], "messages": len(current),
                             "request_id": trace["request_id"]})
        evidence["rollback"] = rollback
        evidence["document_change"] = fixture_state(stack, "revise-demo-document")
        compose(stack, "restart", "agent")
        wait_ready(stack, check_version=False)
        revised = await message("revised_policy", "demo", question)
        access_trace = evidence["access"]["trace"]["trace"]
        old_index = next(event["index_version"] for event in evidence["original_policy"]["trace"]["trace"]
                         if event["type"] == "retrieval")
        updated_index = next(event["index_version"] for event in evidence["revised_policy"]["trace"]["trace"]
                             if event["type"] == "retrieval")
        evidence["document_change"].update(old_index=old_index, new_index=updated_index)
        checks = {
            "original_limit": "1024" in initial["answer"] and "[upload_limits v2]" in initial["answer"],
            "actual_status": "INC-17" in status["answer"],
            "memory_after_restart_and_new_conversation": recalled["answer"] == (
                "Ваша сохранённая запись: Для пошаговых рекомендаций предпочитаю Linux."
            ),
            "one_ticket_after_lost_response": (
                loss.json()["consumed"] and first.json()["ticket_id"] == repeat.json()["ticket_id"]
                and repeat.json()["replayed"] and sum(
                    row["ticket_id"] == repeat.json()["ticket_id"] for row in persisted["tickets"]
                ) == 1
            ),
            "foreign_access_denied": any(
                event["type"] == "tool_error" and event["name"] == "get_ticket"
                and event["error"]["http_status"] == 404 for event in access_trace
            ),
            "new_document_used": (
                "1536" in revised["answer"] and "[upload_limits v3]" in revised["answer"]
                and old_index != updated_index
            ),
            "local_rollback": [stage["version"] for stage in rollback] == [
                "local-baseline-v3", "local-candidate-v3", "local-baseline-v3",
            ] and fixture_state(stack, "snapshot") == persisted,
        }
    return {"passed": all(checks.values()), "checks": checks, "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/artifacts/submission-demo.json"))
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    args.config, args.network, args.backend = "baseline", "host", "local"
    args.env_file = Path(".env.example")
    with isolated_stack(args) as stack:
        header = artifact_header(stack)
        result = asyncio.run(run(stack))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**header, **result}, ensure_ascii=False, indent=2) + "\n")
        print(args.output)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
