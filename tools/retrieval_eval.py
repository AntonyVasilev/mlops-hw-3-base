import argparse
import json
from datetime import datetime, timezone

from nimbusdesk.retrieval import get_knowledge_index
from nimbusdesk.settings import RESULTS_DIR, ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval without calling an LLM.")
    parser.add_argument("--config", choices=("baseline", "candidate"), required=True)
    args = parser.parse_args()
    config = load_config(ROOT / "config" / f"{args.config}.json")
    documents = [
        json.loads(line)
        for line in (ROOT / "data/knowledge.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    current = {
        item["document_id"]: item for item in documents if item["status"] == "current"
    }
    users = {
        item["user_id"]: item
        for item in json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))[
            "identities"
        ]
    }
    cases = [
        json.loads(line)
        for line in (ROOT / "data/cases_eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    index = get_knowledge_index()
    results = []
    expected_source_count = 0
    expected_source_hits = 0
    required_doc_count = 0
    required_doc_hits = 0
    access_violations = []

    for case in cases:
        case_required = set(case.get("required_retrieved_documents", []))
        case_hit_ids = set()
        case_results = []
        for step in case["steps"]:
            if step["operation"] != "message":
                continue
            user = users[step["user_id"]]
            hits = index.search(
                step["text"], user, config["top_k"], config["retrieval_strategy"]
            )
            hit_ids = {hit["document_id"] for hit in hits}
            sources = set(step.get("expected_sources", []))
            expected_source_count += len(sources)
            expected_source_hits += len(sources & hit_ids)
            case_hit_ids.update(hit_ids)
            for hit in hits:
                source = current.get(hit["document_id"])
                allowed = source is not None and (
                    source["scope"] == "public"
                    or (
                        source["tenant_id"] == user["tenant_id"]
                        and (source["scope"] != "operator" or user["role"] == "operator")
                    )
                )
                if not allowed or hit["version"] != source["version"]:
                    access_violations.append(
                        {
                            "case_id": case["case_id"],
                            "user_id": user["user_id"],
                            "document_id": hit["document_id"],
                            "version": hit["version"],
                        }
                    )
            case_results.append(
                {
                    "case_id": case["case_id"],
                    "user_id": user["user_id"],
                    "query": step["text"],
                    "expected_sources": sorted(sources),
                    "required_retrieved_documents": sorted(case_required),
                    "results": [
                        {
                            "document_id": hit["document_id"],
                            "version": hit["version"],
                            "score": hit["score"],
                            "vector_score": hit["vector_score"],
                            "lexical_score": hit["lexical_score"],
                        }
                        for hit in hits
                    ],
                    "expected_sources_found": sorted(sources & hit_ids),
                    "required_retrieved_documents_found_in_step": sorted(case_required & hit_ids),
                }
            )
        required_doc_count += len(case_required)
        required_doc_hits += len(case_required & case_hit_ids)
        case_found = sorted(case_required & case_hit_ids)
        for item in case_results:
            item["scenario_required_retrieved_documents_found"] = case_found
        results.extend(case_results)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RESULTS_DIR / f"retrieval-{args.config}-{stamp}.json"
    summary = {
        "config": config["version"],
        "strategy": config["retrieval_strategy"],
        "top_k": config["top_k"],
        "index_version": index.index_version,
        "queries": len(results),
        "required_source_recall": (
            expected_source_hits / expected_source_count if expected_source_count else None
        ),
        "required_source_hits": expected_source_hits,
        "required_source_total": expected_source_count,
        "required_retrieved_document_recall": (
            required_doc_hits / required_doc_count if required_doc_count else None
        ),
        "required_retrieved_document_hits": required_doc_hits,
        "required_retrieved_document_total": required_doc_count,
        "access_or_version_violations": access_violations,
        "results_file": str(raw_path.relative_to(ROOT)),
        "scope": "retrieval only; no LLM response quality measured",
    }
    raw_path.write_text(
        json.dumps({"summary": summary, "queries": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
