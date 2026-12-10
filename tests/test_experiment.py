import httpx
import pytest

from nimbusdesk.trace_data import context_snapshot, stored_trace
from tools.chat_client import chat
from tools.eval_checks import call_checks
from tools.load_test import request_metrics


@pytest.mark.parametrize("terminator", ["", 'event: done\ndata: {"status": "completed"}\n\n'])
async def test_load_requires_both_sse_done_and_matching_persisted_version(terminator):
    async def transport(_):
        return httpx.Response(200, text=(
            'event: meta\ndata: {"request_id":"r","config_version":"baseline-v3"}\n\n'
            'event: status\ndata: {"state":"running"}\n\n'
            'event: token\ndata: {"text":"partial"}\n\n' + terminator
        ))

    async with httpx.AsyncClient(base_url="http://agent", transport=httpx.MockTransport(transport)) as client:
        response = await chat(client, "local", "c", "work", "load-test-001")
    trace = {"status": "completed", "config_version": "baseline-v3", "trace": []}
    assert request_metrics(response, trace, "baseline-v3")["success"] is bool(terminator)
    assert not request_metrics(response, trace, "candidate-v3")["success"]
    assert not request_metrics(response, None, "baseline-v3")["success"]


def test_private_trace_context_and_credentials_are_redacted(monkeypatch):
    context = [{"role": "user", "content": "private text Bearer local-secret"}]
    monkeypatch.delenv("NIMBUS_EXPERIMENT", raising=False)
    assert context_snapshot(context) == [{"role": "user", "content_chars": 32}]
    events = [{"type": "memory", "results": [{"memory_id": "id", "text": "private text"}]}]
    assert stored_trace(events)[0]["results"] == [{"memory_id": "id"}]
    monkeypatch.setenv("NIMBUS_EXPERIMENT", "true")
    assert context_snapshot(context)[0]["content"] == "private text [redacted]"


def test_tool_scoring_catches_bad_arguments_and_excess_calls():
    tools = [
        {"type": "tool", "name": "get_account", "arguments": {}, "result": {}},
        {"type": "tool", "name": "get_service_status", "arguments": {"service_id": "upload"}, "result": {}},
        {"type": "tool", "name": "propose_ticket", "arguments": {}, "result": {}},
    ]
    assert call_checks("eval-08", 0, tools) == [
        "wrong arguments or outcome: get_service_status",
        "unexpected tool: propose_ticket",
        "required tool missing: get_service_status",
    ]
