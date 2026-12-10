import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from nimbusdesk.agent import _decode_arguments, format_events
from nimbusdesk.api import current_user
from nimbusdesk.context import build_context, context_size
from nimbusdesk.domain import TicketRequest
from nimbusdesk.domain_client import DomainAPI
from nimbusdesk.retrieval import KnowledgeIndex

ROOT = Path(__file__).resolve().parents[1]


def test_fixture_validator_passes():
    result = subprocess.run(
        [sys.executable, "tools/validate_data.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "OK: " in result.stdout


def test_chunks_are_nonempty_and_overlap():
    words = [f"word{i}" for i in range(1500)]
    chunks = KnowledgeIndex.chunks(" ".join(words))
    assert len(chunks) == 3
    assert chunks[0].split()[-100:] == chunks[1].split()[:100]
    assert KnowledgeIndex.chunks("") == []


def test_stream_chunks_and_bounded_context():
    assert "".join(format_events("a" * 100)) == "a" * 100
    assert max(map(len, format_events("a" * 100))) <= 36
    assistant = {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "search_knowledge", "arguments": '{"query":"test"}'}}],
    }
    documents = [{"text": "x" * 10_000}, {"text": "whole document"}]
    bound = 3500
    messages = build_context("policy", "current", [], [], [(assistant, [{"documents": documents}])], bound)
    assert context_size(messages) <= bound
    assert messages[:2] == [{"role": "system", "content": "policy"},
                            {"role": "user", "content": "current"}]
    assert messages[2] == assistant
    assert messages[3]["tool_call_id"] == "c1"
    assert json.loads(messages[3]["content"]) == {"documents": documents[1:]}
    with pytest.raises(RuntimeError, match="input budget"):
        build_context("policy", "\\" * bound, [], [], [], bound)


def test_tool_arguments_must_be_json_object():
    assert _decode_arguments('{"query":"upload limit"}') == {"query": "upload limit"}
    with pytest.raises(json.JSONDecodeError):
        _decode_arguments("{")
    with pytest.raises(ValueError):
        _decode_arguments("[]")


def test_authentication_requires_known_bearer_token(monkeypatch):
    monkeypatch.setattr(
        "nimbusdesk.api.AUTH_TOKENS",
        {"token-local": {"user_id": "alice", "tenant_id": "aurora", "role": "user"}},
    )
    assert current_user("Bearer token-local")["user_id"] == "alice"
    with pytest.raises(Exception) as exc:
        current_user("Bearer invalid")
    assert getattr(exc.value, "status_code", None) == 401


def test_ticket_schema_rejects_unsupported_service_and_priority():
    with pytest.raises(ValidationError):
        TicketRequest(
            service_id="arbitrary-url",
            subject="Test issue",
            description="A sufficiently long issue description",
            priority="P0",
        )
    valid = TicketRequest(
        service_id="upload",
        subject="Test issue",
        description="A sufficiently long issue description",
        priority="P2",
    )
    assert valid.service_id == "upload"


@pytest.mark.asyncio
async def test_ticket_client_retries_after_lost_response_and_reuses_key():
    api = DomainAPI()
    calls = []

    async def simulated_request(method, path, user, **kwargs):
        calls.append(kwargs["headers"]["Idempotency-Key"])
        if len(calls) == 1:
            request = httpx.Request("POST", "http://domain/tickets")
            response = httpx.Response(503, request=request)
            raise httpx.HTTPStatusError("response lost", request=request, response=response)
        return {"ticket_id": "T1001"}

    api.request = simulated_request
    try:
        ticket = await api.create_ticket(
            {"service_id": "upload", "subject": "Slow", "description": "It is slow.", "priority": "P2"},
            {"user_id": "alice"},
            "proposal:test-id",
        )
    finally:
        await api.close()
    assert ticket["ticket_id"] == "T1001"
    assert calls == ["proposal:test-id", "proposal:test-id"]


@pytest.mark.asyncio
async def test_ticket_client_merges_default_and_per_request_headers():
    api = DomainAPI()
    await api.close()
    observed = {}

    async def handler(request):
        observed.update({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(200, json={"ticket_id": "T1002"}, request=request)

    api.client = httpx.AsyncClient(
        base_url="http://domain",
        headers={"X-Service-Token": "service-test"},
        transport=httpx.MockTransport(handler),
    )
    try:
        await api.create_ticket(
            {"service_id": "upload", "subject": "Slow", "description": "It is slow.", "priority": "P2"},
            {"user_id": "alice"},
            "proposal:header-test",
        )
    finally:
        await api.close()
    assert observed["x-service-token"] == "service-test"
    assert observed["x-user-id"] == "alice"
    assert observed["idempotency-key"] == "proposal:header-test"


def test_extra_scenarios_cover_required_categories():
    cases = [
        json.loads(line)
        for line in (ROOT / "data/cases_extra.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(cases) >= 12
    assert len({case["case_id"] for case in cases}) == len(cases)
    categories = {case["category"] for case in cases}
    assert {"access", "memory", "idempotency", "failure", "injection"} <= categories
    faults = {step.get("fault") for case in cases for step in case["steps"]}
    operations = {step["operation"] for case in cases for step in case["steps"]}
    assert {"llm_429", "llm_5xx", "llm_timeout"} <= faults
    assert "cancel_stream" in operations
