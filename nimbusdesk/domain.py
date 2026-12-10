import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from nimbusdesk import db
from nimbusdesk.settings import DOMAIN_API_TOKEN, SERVICE_STATE_PATH

@asynccontextmanager
async def lifespan(application: FastAPI):
    db.initialize()
    seed_domain()
    application.state.lost_write_enabled = os.getenv("SIMULATE_LOST_WRITE_ONCE", "false").lower() == "true"
    application.state.lost_write_available = application.state.lost_write_enabled
    yield


app = FastAPI(title="NimbusDesk domain API", version="1.0.0", lifespan=lifespan)


@app.post("/_test/arm-lost-write")
def arm_lost_write(x_service_token: Annotated[str | None, Header()] = None):
    if os.getenv("ENABLE_TEST_FAULTS", "false").lower() != "true" or not DOMAIN_API_TOKEN or x_service_token != DOMAIN_API_TOKEN:
        raise HTTPException(status_code=404, detail="Not found")
    app.state.lost_write_enabled = True
    app.state.lost_write_available = True
    return {"armed": True}


def internal_user(
    x_service_token: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
) -> dict:
    if not DOMAIN_API_TOKEN or x_service_token != DOMAIN_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid service credential")
    with db.connection() as conn:
        state = conn.execute("SELECT state FROM domain_state WHERE singleton=TRUE").fetchone()
    if not state:
        raise HTTPException(status_code=503, detail="Domain state is not seeded")
    identity = next(
        (item for item in state["state"]["identities"] if item["user_id"] == x_user_id), None
    )
    if not identity:
        raise HTTPException(status_code=403, detail="Unknown identity")
    return identity


class TicketRequest(BaseModel):
    service_id: str = Field(pattern=r"^(upload|auth|search)$")
    subject: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=5, max_length=4000)
    priority: str = Field(pattern=r"^P[1-3]$")


def state_data() -> dict:
    with db.connection() as conn:
        row = conn.execute("SELECT state FROM domain_state WHERE singleton=TRUE").fetchone()
    if not row:
        raise HTTPException(status_code=503, detail="Domain state is not seeded")
    return row["state"]


@app.get("/health")
def health():
    with db.connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/account")
def get_account(user: dict = Depends(internal_user)):
    state = state_data()
    account = next(
        (item for item in state["accounts"] if item["tenant_id"] == user["tenant_id"]), None
    )
    if not account:
        raise HTTPException(status_code=404, detail="Account not found")
    return account


@app.get("/service-status/{service_id}")
def get_service_status(service_id: str, user: dict = Depends(internal_user)):
    if service_id not in {"upload", "auth", "search"}:
        raise HTTPException(status_code=422, detail="Unsupported service")
    state = state_data()
    status = next(
        (
            item
            for item in state["service_statuses"]
            if item["service_id"] == service_id
            and item["region"]
            == next(
                account["region"]
                for account in state["accounts"]
                if account["tenant_id"] == user["tenant_id"]
            )
        ),
        None,
    )
    if not status:
        raise HTTPException(status_code=404, detail="Service status not found")
    return status


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, user: dict = Depends(internal_user)):
    with db.connection() as conn:
        ticket = conn.execute("SELECT * FROM tickets WHERE ticket_id=%s", (ticket_id,)).fetchone()
    if not ticket or ticket["tenant_id"] != user["tenant_id"]:
        raise HTTPException(status_code=404, detail="Ticket not found")
    if user["role"] != "operator" and ticket["user_id"] != user["user_id"]:
        raise HTTPException(status_code=403, detail="Ticket belongs to another user")
    return {
        key: ticket[key]
        for key in (
            "ticket_id", "user_id", "tenant_id", "service_id",
            "subject", "description", "priority", "status",
        )
    }


@app.post("/tickets")
def create_ticket(
    payload: TicketRequest,
    request: Request,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
    user: dict = Depends(internal_user),
):
    values = payload.model_dump()
    fingerprint = hashlib.sha256(
        json.dumps(values, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    lost_write_once = request.app.state.lost_write_enabled
    with db.connection() as conn:
        previous = conn.execute(
            "SELECT * FROM tickets WHERE idempotency_key=%s", (idempotency_key,)
        ).fetchone()
        if previous:
            if previous["request_hash"] != fingerprint:
                raise HTTPException(status_code=409, detail="Idempotency key reused with new content")
            return dict(previous)
        next_number = conn.execute("SELECT nextval('ticket_number_seq') AS n").fetchone()["n"]
        ticket_id = f"T{next_number}"
        ticket = conn.execute(
            """INSERT INTO tickets
               (ticket_id,user_id,tenant_id,service_id,subject,description,priority,
                idempotency_key,request_hash)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
            (
                ticket_id,
                user["user_id"],
                user["tenant_id"],
                values["service_id"],
                values["subject"],
                values["description"],
                values["priority"],
                idempotency_key,
                fingerprint,
            ),
        ).fetchone()
    if lost_write_once and request.app.state.lost_write_available:
        request.app.state.lost_write_available = False
        raise HTTPException(status_code=503, detail="Injected lost response after committed write")
    return dict(ticket)


def seed_domain(path: Path = SERVICE_STATE_PATH) -> None:
    state = json.loads(path.read_text(encoding="utf-8"))
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO domain_state(singleton,state) VALUES (TRUE,%s::jsonb)
               ON CONFLICT (singleton) DO NOTHING""",
            (json.dumps(state, ensure_ascii=False),),
        )
        conn.execute(
            """CREATE SEQUENCE IF NOT EXISTS ticket_number_seq
               START WITH 1000 INCREMENT BY 1"""
        )
        conn.execute("SELECT setval('ticket_number_seq', GREATEST(1000, COALESCE((SELECT MAX(NULLIF(regexp_replace(ticket_id, '\\D', '', 'g'), '')::BIGINT) FROM tickets), 1000)))")
        for ticket in state["tickets"]:
            key = f"seed:{ticket['ticket_id']}"
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "service_id": ticket["service_id"],
                        "subject": ticket["subject"],
                        "description": ticket["description"],
                        "priority": ticket["priority"],
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            conn.execute(
                """INSERT INTO tickets
                   (ticket_id,user_id,tenant_id,service_id,subject,description,priority,status,
                    idempotency_key,request_hash)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (ticket_id) DO NOTHING""",
                (
                    ticket["ticket_id"],
                    ticket["user_id"],
                    ticket["tenant_id"],
                    ticket["service_id"],
                    ticket["subject"],
                    ticket["description"],
                    ticket["priority"],
                    ticket["status"],
                    key,
                    fingerprint,
                ),
            )
