import json
import time
from contextlib import contextmanager

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from nimbusdesk.proposals import payload_fingerprint
from nimbusdesk.settings import DATABASE_URL
from nimbusdesk.trace_data import stored_trace

SCHEMA = """
CREATE TABLE IF NOT EXISTS domain_state (
  singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
  state JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  service_id TEXT NOT NULL,
  subject TEXT NOT NULL,
  description TEXT NOT NULL,
  priority TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  idempotency_key TEXT NOT NULL UNIQUE,
  request_hash TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS conversations (
  conversation_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS messages (
  message_id BIGSERIAL PRIMARY KEY,
  conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id),
  role TEXT NOT NULL CHECK (role IN ('user','assistant','tool')),
  content TEXT NOT NULL,
  completed BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages(conversation_id, message_id);
CREATE TABLE IF NOT EXISTS memories (
  memory_id UUID PRIMARY KEY,
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  text TEXT NOT NULL,
  version INTEGER NOT NULL,
  deleted_at TIMESTAMPTZ,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_owner_idx ON memories(user_id, deleted_at);
CREATE TABLE IF NOT EXISTS proposals (
  proposal_id UUID PRIMARY KEY,
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  payload JSONB NOT NULL,
  payload_hash TEXT NOT NULL,
  confirmation_hash TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  ticket_id TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS request_runs (
  request_id UUID PRIMARY KEY,
  user_id TEXT NOT NULL,
  conversation_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  request_hash TEXT NOT NULL,
  config_version TEXT NOT NULL,
  status TEXT NOT NULL,
  response_text TEXT,
  trace JSONB NOT NULL DEFAULT '[]'::jsonb,
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  completed_at TIMESTAMPTZ,
  UNIQUE(user_id, conversation_id, idempotency_key)
);
ALTER TABLE memories ADD COLUMN IF NOT EXISTS vector_id UUID;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS memory_revision BIGINT NOT NULL DEFAULT 0;
ALTER TABLE proposals ADD COLUMN IF NOT EXISTS request_id UUID REFERENCES request_runs(request_id);
CREATE INDEX IF NOT EXISTS proposals_request_idx ON proposals(request_id);
CREATE TABLE IF NOT EXISTS memory_revisions (
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  revision BIGINT NOT NULL,
  PRIMARY KEY (user_id, tenant_id)
);
INSERT INTO memory_revisions (user_id, tenant_id, revision)
SELECT DISTINCT user_id, tenant_id, 1 FROM memories WHERE version > 1 OR deleted_at IS NOT NULL
ON CONFLICT DO NOTHING;
"""


@contextmanager
def connection():
    options = conninfo_to_dict(DATABASE_URL).get("options", "")
    with psycopg.connect(
        DATABASE_URL, row_factory=dict_row, connect_timeout=5,
        options=f"{options} -c statement_timeout=5000 -c lock_timeout=3000".strip(),
    ) as conn:
        yield conn


def initialize():
    with connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('nimbusdesk-schema'))")
        conn.execute(SCHEMA)


def json_value(value):
    return json.dumps(value, ensure_ascii=False)


def create_conversation(conversation_id: str, user: dict):
    with connection() as conn:
        conn.execute(
            """INSERT INTO conversations(conversation_id,user_id,tenant_id) VALUES (%s,%s,%s)
               ON CONFLICT (conversation_id) DO NOTHING""",
            (conversation_id, user["user_id"], user["tenant_id"]),
        )
        _require_conversation(conn, conversation_id, user)


def _require_conversation(conn, conversation_id: str, user: dict):
    row = conn.execute(
        "SELECT user_id,tenant_id FROM conversations WHERE conversation_id=%s", (conversation_id,)
    ).fetchone()
    if not row or any(row[key] != user[key] for key in ("user_id", "tenant_id")):
        raise PermissionError("Conversation does not belong to this user")


def get_history(
    conversation_id: str, limit: int = 20, memory_revision: int | None = None,
    owner: dict | None = None,
) -> list[dict]:
    with connection() as conn:
        if owner is not None:
            _require_conversation(conn, conversation_id, owner)
        rows = conn.execute(
            """SELECT role,content FROM (
                 SELECT role,content,message_id FROM messages
                 WHERE conversation_id=%s AND completed=TRUE
                 AND (%s::bigint IS NULL OR memory_revision=%s)
                 ORDER BY message_id DESC LIMIT %s
               ) recent ORDER BY message_id""",
            (conversation_id, memory_revision, memory_revision, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def get_memory_revision(user: dict) -> int:
    with connection() as conn:
        row = conn.execute(
            "SELECT revision FROM memory_revisions WHERE user_id=%s AND tenant_id=%s",
            (user["user_id"], user["tenant_id"]),
        ).fetchone()
    return row["revision"] if row else 0


def advance_memory_revision(conn, user: dict):
    conn.execute(
        """INSERT INTO memory_revisions (user_id,tenant_id,revision) VALUES (%s,%s,1)
           ON CONFLICT (user_id,tenant_id) DO UPDATE SET revision=memory_revisions.revision+1""",
        (user["user_id"], user["tenant_id"]),
    )


def record_run(request_id, user_id, conversation_id, key, fingerprint, config_version):
    with connection() as conn:
        return conn.execute(
            """INSERT INTO request_runs
               (request_id,user_id,conversation_id,idempotency_key,request_hash,config_version,status)
               VALUES (%s,%s,%s,%s,%s,%s,'running')
               ON CONFLICT (user_id,conversation_id,idempotency_key) DO NOTHING""",
            (request_id, user_id, conversation_id, key, fingerprint, config_version),
        ).rowcount == 1


def finish_run(request_id, status, trace):
    with connection() as conn:
        conn.execute(
            """UPDATE request_runs SET status=%s,trace=%s::jsonb,completed_at=now()
               WHERE request_id=%s AND status='running'""",
            (status, json_value(stored_trace(trace)), request_id),
        )


def append_trace(request_id, event):
    with connection() as conn:
        conn.execute("UPDATE request_runs SET trace=trace || %s::jsonb WHERE request_id=%s",
                     (json_value(stored_trace([event])), request_id))


def revoke_pending_proposal(conversation_id: str, user: dict) -> dict | None:
    owner = (user["user_id"], user["tenant_id"])
    with connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))", owner)
        row = conn.execute(
            """SELECT p.proposal_id,p.payload FROM proposals p JOIN request_runs r USING(request_id)
               WHERE r.conversation_id=%s AND p.user_id=%s AND p.tenant_id=%s
                 AND p.status='pending' ORDER BY p.created_at DESC LIMIT 1 FOR UPDATE OF p""",
            (conversation_id, *owner),
        ).fetchone()
        if row:
            conn.execute("UPDATE proposals SET status='superseded' WHERE proposal_id=%s",
                         (row["proposal_id"],))
        return row["payload"] if row else None


def complete_run(
    request_id, conversation_id: str, user: dict, user_text: str, response_text: str,
    trace: list, memory_revision: int, proposal: dict | None,
):
    started = time.monotonic()
    with connection() as conn:
        result = conn.execute(
            """UPDATE request_runs SET status='completed',response_text=%s,
               trace=%s::jsonb,completed_at=now() WHERE request_id=%s AND status='running'""",
            (response_text, json_value(stored_trace(trace)), request_id),
        )
        if result.rowcount != 1:
            raise RuntimeError("Request is no longer running")
        conn.execute(
            """INSERT INTO messages(conversation_id,role,content,memory_revision)
               VALUES (%s,'user',%s,%s), (%s,'assistant',%s,%s)""",
            (conversation_id, user_text, memory_revision, conversation_id, response_text, memory_revision),
        )
        if proposal:
            owner = (user["user_id"], user["tenant_id"])
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))", owner)
            conn.execute(
                """UPDATE proposals SET status='superseded'
                   WHERE user_id=%s AND tenant_id=%s AND status='pending'""",
                owner,
            )
            conn.execute(
                """INSERT INTO proposals
                   (proposal_id,request_id,user_id,tenant_id,payload,payload_hash,confirmation_hash)
                   VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s)""",
                (
                    proposal["proposal_id"], request_id, *owner, json_value(proposal["proposal"]),
                    payload_fingerprint(proposal["proposal"]), proposal["confirmation_hash"],
                ),
            )

        conn.execute(
            "UPDATE request_runs SET trace=trace || %s::jsonb WHERE request_id=%s",
            (json_value([{"type": "persistence", "status": "completed",
                          "duration_ms": round((time.monotonic() - started) * 1000, 2)}]),
             request_id),
        )
