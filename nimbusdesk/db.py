import json
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from nimbusdesk.settings import DATABASE_URL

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
"""


@contextmanager
def connection():
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        yield conn


def initialize():
    with connection() as conn:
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
        row = conn.execute(
            "SELECT user_id FROM conversations WHERE conversation_id=%s", (conversation_id,)
        ).fetchone()
        if not row or row["user_id"] != user["user_id"]:
            raise PermissionError("Conversation does not belong to this user")


def get_history(conversation_id: str, limit: int = 20) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT role,content FROM (
                 SELECT role,content,message_id FROM messages
                 WHERE conversation_id=%s AND completed=TRUE
                 ORDER BY message_id DESC LIMIT %s
               ) recent ORDER BY message_id""",
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def save_message(conversation_id: str, role: str, content: str, completed: bool = True):
    with connection() as conn:
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,completed) VALUES (%s,%s,%s,%s)",
            (conversation_id, role, content, completed),
        )


def record_run(request_id, user_id, conversation_id, key, fingerprint, config_version):
    with connection() as conn:
        conn.execute(
            """INSERT INTO request_runs
               (request_id,user_id,conversation_id,idempotency_key,request_hash,config_version,status)
               VALUES (%s,%s,%s,%s,%s,%s,'running')""",
            (request_id, user_id, conversation_id, key, fingerprint, config_version),
        )


def finish_run(request_id, status, trace):
    with connection() as conn:
        conn.execute(
            """UPDATE request_runs SET status=%s,trace=%s::jsonb,completed_at=now()
               WHERE request_id=%s""",
            (status, json_value(trace), request_id),
        )


def save_run_response(request_id, response_text: str):
    with connection() as conn:
        conn.execute(
            "UPDATE request_runs SET response_text=%s WHERE request_id=%s",
            (response_text, request_id),
        )


def complete_run(request_id, conversation_id: str, user_text: str, response_text: str, trace):
    with connection() as conn:
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,completed) VALUES (%s,'user',%s,TRUE)",
            (conversation_id, user_text),
        )
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,completed) VALUES (%s,'assistant',%s,TRUE)",
            (conversation_id, response_text),
        )
        conn.execute(
            """UPDATE request_runs SET status='completed',response_text=%s,
               trace=%s::jsonb,completed_at=now() WHERE request_id=%s""",
            (response_text, json_value(trace), request_id),
        )
