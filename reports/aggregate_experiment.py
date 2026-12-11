"""Recompute the local evaluation summary from the raw shard artifacts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(rows, assessment):
    automatic = Counter()
    failures = Counter()
    by_case = defaultdict(dict)
    categories = defaultdict(Counter)
    review = Counter()
    retrieval = Counter()
    attempts = Counter()
    tools = Counter()
    automatic_by_case = defaultdict(dict)
    for row in rows:
        case, repeat = row["case_id"], row["attempt"]
        if repeat in by_case[case]:
            raise ValueError(f"Duplicate attempt: {case}/{repeat}")
        automatic[repeat] += int(row["automatic_pass"])
        automatic_by_case[case][repeat] = row["automatic_pass"]
        failures.update(row["issues"])
        checks = []
        categories[row["category"]]["total"] += 1
        categories[row["category"]]["automatic_passes"] += int(row["automatic_pass"])
        for step in row["steps"]:
            traces = (step.get("trace") or {}).get("trace", [])
            for event in traces:
                if event["type"] == "llm":
                    attempts["calls"] += 1
                    attempts["retries"] += int(event.get("retry", 0) > 0)
                    if event.get("input_tokens") is not None and event.get("output_tokens") is not None:
                        attempts["calls_with_usage"] += 1
                        attempts["input_tokens"] += event["input_tokens"]
                        attempts["output_tokens"] += event["output_tokens"]
                elif event["type"] in {"tool", "tool_error"}:
                    tools[f"{event['type']}:{event['name']}"] += 1
            found = step.get("retrieval", {})
            if found.get("expected"):
                retrieval["labelled_questions"] += 1
                retrieval["hits"] += bool(set(found["expected"]) & set(found["first_top_k"]))
            if step.get("trace_status") == "completed" and step.get("answer", "").strip():
                review["completed_responses"] += 1
                grade = assessment.get((case, repeat, step["step"]))
                if grade:
                    if grade.get("run_id") and grade["run_id"] != row["run_id"]:
                        raise ValueError(f"Review belongs to another run: {case}/{repeat}/{step['step']}")
                    if grade.get("answer_sha256") and grade["answer_sha256"] != hashlib.sha256(
                        step["answer"].encode()
                    ).hexdigest():
                        raise ValueError(f"Reviewed answer changed: {case}/{repeat}/{step['step']}")
                    review["reviewed"] += 1
                    review["factual_points"] += grade["facts"]
                    review["grounding_points"] += grade["grounding"]
                    checks.append(grade["facts"] == grade["grounding"] == 2 and grade["semantic_invariants"])
                else:
                    checks.append(None)
        passed = False if not row["automatic_pass"] or False in checks else (
            None if None in checks else True
        )
        by_case[case][repeat] = passed
    paired = Counter(
        f"{v[1]}→{v[2]}" for v in automatic_by_case.values() if set(v) == {1, 2}
    )
    differences = Counter(
        f"{v[1]}→{v[2]}" for v in by_case.values() if set(v) == {1, 2}
    )
    return {
        "attempts": len(rows), "cases": len(by_case),
        "cases_with_both_attempts": sum(set(x) == {1, 2} for x in by_case.values()),
        "automatic_passes_by_attempt": dict(automatic), "failure_reasons": failures,
        "automatic_paired_repeats": dict(paired),
        "semantically_reviewed": dict(review),
        "full_passes": sum(value is True for v in by_case.values() for value in v.values()),
        "pending_semantic_verdict": sum(value is None for v in by_case.values() for value in v.values()),
        "paired_repeats": dict(differences), "by_category": dict(categories),
        "retrieval": dict(retrieval), "llm": dict(attempts), "tool_calls": dict(tools),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "artifacts" / "local-quality-v2")
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    reviews = defaultdict(dict)
    if args.reviews:
        for line in args.reviews.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                key = (row["case_id"], row["attempt"], row["step"])
                if key in reviews[row["config"]]:
                    raise ValueError(f"Duplicate review: {row['config']} {key}")
                reviews[row["config"]][key] = row
    groups = defaultdict(list)
    for artifact in sorted(args.artifacts.glob("shard-*/eval-local-*.json")):
        result = json.loads(artifact.read_text())
        groups[result["runtime"]["config"]["version"]].append(result)
    if not groups:
        raise SystemExit("No completed shards. Raw attempt journals can be inspected separately.")
    for label, files in groups.items():
        identities = {(data["runtime"]["code_sha256"], data["runtime"]["config_sha256"],
                       data["protocol_sha256"], data["local_inference_sha256"]) for data in files}
        if len(identities) != 1:
            raise ValueError(f"Incompatible artifacts for {label}")
    print(json.dumps({
        label: summarize(
            [{**item, "run_id": data["run_id"]} for data in files for item in data["results"]],
            reviews[label],
        )
        for label, files in groups.items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
