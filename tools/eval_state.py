"""Control fixture state in the disposable Compose project."""

import argparse
import json
import os

import httpx

from nimbusdesk import db
from nimbusdesk.domain import seed_domain
from nimbusdesk.settings import KNOWLEDGE_PATH, QDRANT_URL, ROOT


def snapshot():
    with db.connection() as conn:
        return {
            "tickets": conn.execute(
                "SELECT ticket_id,user_id,tenant_id,idempotency_key FROM tickets ORDER BY ticket_id"
            ).fetchall(),
            "proposals": conn.execute(
                "SELECT proposal_id::text,user_id,tenant_id,ticket_id,status FROM proposals ORDER BY proposal_id"
            ).fetchall(),
            "memories": conn.execute(
                "SELECT memory_id::text,user_id,tenant_id,version,deleted_at IS NOT NULL AS deleted "
                "FROM memories ORDER BY memory_id"
            ).fetchall(),
            "running": conn.execute("SELECT count(*) AS n FROM request_runs WHERE status='running'").fetchone()["n"],
        }


def reset():
    with db.connection() as conn:
        conn.execute(
            "TRUNCATE proposals,request_runs,messages,conversations,memories,memory_revisions,tickets "
            "RESTART IDENTITY"
        )
        conn.execute("ALTER SEQUENCE ticket_number_seq RESTART WITH 1001")
    response = httpx.delete(f"{QDRANT_URL}/collections/user_memories", timeout=5)
    if response.status_code != 404:
        response.raise_for_status()
    seed_domain()
    return snapshot()


def revise_demo_document():
    if ROOT.as_posix() != "/app":
        raise RuntimeError("Only revise the corpus inside the disposable Compose container")
    documents = [json.loads(line) for line in KNOWLEDGE_PATH.read_text().splitlines()]
    old = next(doc for doc in documents if doc["document_id"] == "upload_limits"
               and doc["status"] == "current")
    new = {**old, "version": old["version"] + 1,
           "text": "Лимит одного файла на тарифе Team составляет 1536 МиБ."}
    old["status"] = "obsolete"
    KNOWLEDGE_PATH.write_text(
        "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in [*documents, new])
    )
    return {"document_id": new["document_id"], "old_version": old["version"], "new_version": new["version"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("reset", "snapshot", "revise-demo-document"))
    args = parser.parse_args()
    if os.getenv("NIMBUS_EXPERIMENT") != "true" or os.getenv("POSTGRES_DB") != "nimbus_experiment":
        raise SystemExit("Fixture reset/snapshot requires the dedicated experiment database")
    operations = {"reset": reset, "snapshot": snapshot, "revise-demo-document": revise_demo_document}
    print(json.dumps(operations[args.command]()))
