import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from nimbusdesk import db
from nimbusdesk.proposals import payload_fingerprint
from nimbusdesk.settings import DOMAIN_API_TOKEN, SERVICE_STATE_PATH
from nimbusdesk.tool_contracts import (
    AccountResult, ServiceId, StatusResult, TicketId, TicketRequest, TicketResult,
)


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
    if (
        os.getenv("ENABLE_TEST_FAULTS", "false").lower() != "true"
        or not DOMAIN_API_TOKEN
        or x_service_token != DOMAIN_API_TOKEN
    ):
        raise HTTPException(status_code=404, detail="Not found")
    app.state.lost_write_enabled = True
    app.state.lost_write_available = True
    return {"armed": True}


@app.get("/_test/lost-write-status")
def lost_write_status(x_service_token: Annotated[str | None, Header()] = None):
    if (os.getenv("ENABLE_TEST_FAULTS", "false").lower() != "true"
            or not DOMAIN_API_TOKEN or x_service_token != DOMAIN_API_TOKEN):
        raise HTTPException(status_code=404, detail="Not found")
    return {"consumed": app.state.lost_write_enabled and not app.state.lost_write_available}


def internal_user(
    x_service_token: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
) -> dict:
    if not DOMAIN_API_TOKEN or x_service_token != DOMAIN_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid service credential")
    identity = next(
        (item for item in state_data()["identities"] if item["user_id"] == x_user_id), None
    )
    if not identity:
        raise HTTPException(status_code=403, detail="Unknown identity")
    return identity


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


def _account(state: dict, user: dict) -> dict:
    account = next((item for item in state["accounts"] if item["tenant_id"] == user["tenant_id"]), None)
    if not account:
        raise HTTPException(status_code=404, detail="Account not found")
    return account


@app.get("/account", response_model=AccountResult)
def get_account(user: dict = Depends(internal_user)):
    return _account(state_data(), user)


@app.get("/service-status/{service_id}", response_model=StatusResult)
def get_service_status(service_id: ServiceId, user: dict = Depends(internal_user)):
    state = state_data()
    region = _account(state, user)["region"]
    status = next(
        (item for item in state["service_statuses"]
         if item["service_id"] == service_id and item["region"] == region),
        None,
    )
    if not status:
        raise HTTPException(status_code=404, detail="Service status not found")
    return status


def _ticket_result(ticket: dict) -> dict:
    return {field: ticket[field] for field in TicketResult.model_fields}


@app.get("/tickets/{ticket_id}", response_model=TicketResult)
def get_ticket(ticket_id: TicketId, user: dict = Depends(internal_user)):
    with db.connection() as conn:
        ticket = conn.execute("SELECT * FROM tickets WHERE ticket_id=%s", (ticket_id,)).fetchone()
    if not ticket or ticket["tenant_id"] != user["tenant_id"]:
        raise HTTPException(status_code=404, detail="Ticket not found")
    if user["role"] != "operator" and ticket["user_id"] != user["user_id"]:
        raise HTTPException(status_code=403, detail="Ticket belongs to another user")
    return _ticket_result(ticket)


@app.post("/tickets", response_model=TicketResult)
def create_ticket(
    payload: TicketRequest,
    request: Request,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)],
    user: dict = Depends(internal_user),
):
    values = payload.model_dump()
    fingerprint = payload_fingerprint(values)
    with db.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock_shared(hashtext('nimbusdesk-ticket-seed'))")
        next_number = conn.execute("SELECT nextval('ticket_number_seq') AS n").fetchone()["n"]
        ticket = conn.execute(
            """INSERT INTO tickets
               (ticket_id,user_id,tenant_id,service_id,subject,description,priority,
                idempotency_key,request_hash)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (idempotency_key) DO NOTHING RETURNING *""",
            (
                f"T{next_number}", user["user_id"], user["tenant_id"],
                values["service_id"], values["subject"], values["description"], values["priority"],
                idempotency_key, fingerprint,
            ),
        ).fetchone()
        if not ticket:
            previous = conn.execute(
                "SELECT * FROM tickets WHERE idempotency_key=%s", (idempotency_key,)
            ).fetchone()
            if (
                previous["user_id"] != user["user_id"]
                or previous["tenant_id"] != user["tenant_id"]
                or previous["request_hash"] != fingerprint
            ):
                raise HTTPException(status_code=409, detail="Idempotency key is already in use")
            return _ticket_result(previous)
    if request.app.state.lost_write_enabled and request.app.state.lost_write_available:
        request.app.state.lost_write_available = False
        raise HTTPException(status_code=503, detail="Injected lost response after committed write")
    return _ticket_result(ticket)


def seed_domain(path: Path = SERVICE_STATE_PATH) -> None:
    state = json.loads(path.read_text(encoding="utf-8"))
    with db.connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('nimbusdesk-ticket-seed'))")
        conn.execute(
            """INSERT INTO domain_state(singleton,state) VALUES (TRUE,%s::jsonb)
               ON CONFLICT (singleton) DO NOTHING""",
            (json.dumps(state, ensure_ascii=False),),
        )
        conn.execute("CREATE SEQUENCE IF NOT EXISTS ticket_number_seq START WITH 1000 INCREMENT BY 1")
        for ticket in state["tickets"]:
            conn.execute(
                """INSERT INTO tickets
                   (ticket_id,user_id,tenant_id,service_id,subject,description,priority,status,
                    idempotency_key,request_hash)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (ticket_id) DO NOTHING""",
                (
                    ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"],
                    ticket["service_id"], ticket["subject"], ticket["description"],
                    ticket["priority"], ticket["status"], f"seed:{ticket['ticket_id']}",
                    payload_fingerprint({field: ticket[field] for field in TicketRequest.model_fields}),
                ),
            )
        conn.execute(
            """SELECT setval('ticket_number_seq', GREATEST(
               (SELECT last_value FROM ticket_number_seq),
               (SELECT MAX(substring(ticket_id FROM 2)::bigint) FROM tickets
                WHERE ticket_id ~ '^T[0-9]{1,18}$')
            ))"""
        )
