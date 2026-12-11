import argparse
import asyncio
import json
import os
import secrets
import socket
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
from dotenv import dotenv_values

from nimbusdesk.reproducibility import file_digest, runtime_manifest
from nimbusdesk.settings import ROOT, load_config
from tools import evaluate, load_test, release_check
from tools.chat_client import chat, fetch_trace, token_for

PORTS = ("AGENT_HOST_PORT", "DOMAIN_HOST_PORT", "JAEGER_HOST_PORT", "PG_HOST_PORT",
         "QDRANT_HOST_PORT", "OTLP_HOST_PORT", "MOCK_HOST_PORT")


def compose(stack, *args, capture=False):
    return subprocess.run(
        [*stack.command, *args], cwd=ROOT, env=stack.env, text=True, check=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def wait_ready(stack, *, check_version=True):
    subprocess.run(
        ["curl", "--retry", "45", "--retry-delay", "1", "--retry-all-errors",
         "--fail", "--silent", "--show-error", f"{stack.url}/health"],
        check=True, stdout=subprocess.DEVNULL,
    )
    if check_version:
        with httpx.Client(base_url=stack.url, timeout=10) as client:
            response = client.get("/health/runtime")
            response.raise_for_status()
            actual = response.json()
        expected = runtime_manifest(stack.config)
        keys = set(expected) - {"llm_backend"}
        mismatches = [key for key in sorted(keys) if actual.get(key) != expected[key]]
        if actual.get("llm_backend") != stack.backend or mismatches:
            raise RuntimeError(f"Experiment runtime mismatch: {mismatches}, backend={actual.get('llm_backend')}")
        return actual


def fixture_state(stack, command):
    return json.loads(compose(stack, "exec", "-T", "agent", "python", "-m",
                              "tools.eval_state", command, capture=True))


def restart(stack):
    compose(stack, "restart", "agent")
    wait_ready(stack)


@contextmanager
def isolated_stack(args):
    from nimbusdesk.embeddings import passage_vector

    if args.backend == "local" and args.network != "host":
        raise SystemExit("Local CPU model requires --network host")
    os.environ["FASTEMBED_CACHE_PATH"] = os.getenv("FASTEMBED_CACHE_DIR", "/tmp/fastembed_cache")
    passage_vector("NimbusDesk experiment setup")
    with tempfile.TemporaryDirectory(prefix="nimbus-experiment-") as directory:
        path = Path(directory)
        reports = path / "reports"
        (reports / "results").mkdir(parents=True)
        values = dotenv_values(args.env_file)
        if args.backend == "provider" and not (os.getenv("LLM_API_KEY") or values.get("LLM_API_KEY")):
            raise SystemExit("Set LLM_API_KEY for the provider run")
        state = json.loads((ROOT / "data/service_state.json").read_text())
        tokens = {secrets.token_urlsafe(24): row for row in state["identities"]}
        # Generate a separate database identity and service credentials per run.
        public = {
            "POSTGRES_USER": "nimbus", "POSTGRES_DB": "nimbus_experiment",
            "POSTGRES_PASSWORD": secrets.token_hex(16),
            "DOMAIN_API_TOKEN": secrets.token_urlsafe(24),
            "AUTH_TOKENS_JSON": json.dumps(tokens),
            "LLM_API_KEY": ("local-experiment-key" if args.backend != "provider" else
                            os.getenv("LLM_API_KEY") or values["LLM_API_KEY"]),
        }
        env_file = path / ".env"
        env_file.touch(mode=0o600)
        env_file.write_text("".join(f"{key}='{value}'\n" for key, value in public.items()))
        with _reserve_ports() as ports:
            # Sockets are released together just before Compose starts.
            published = ports
        config_name = f"local-{args.config}" if args.backend == "local" else args.config
        env = {
            **os.environ, **public, **published, "NIMBUS_ENV_FILE": str(env_file),
            "NIMBUS_REPORTS_DIR": str(reports), "NIMBUS_EXPERIMENT": "true", "ENABLE_TEST_FAULTS": "true",
            "SIMULATE_LLM_MODE": "off", "SIMULATE_LOST_WRITE_ONCE": "false",
            "AGENT_CONFIG": config_name, "LLM_BACKEND": args.backend,
        }
        env["LLM_BASE_URL"] = (
            (f"http://127.0.0.1:{published['MOCK_HOST_PORT']}/v1" if args.network == "host"
             else "http://mock-llm:8090/v1") if args.backend == "mock"
            else os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:18092/v1") if args.backend == "local"
            else os.getenv("LLM_BASE_URL") or values.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        )
        identifier = uuid.uuid4().hex[:12]
        project = f"nimbus-exp-{identifier}"
        command = ["docker", "compose", "-p", project, "--env-file", str(env_file), "-f", "compose.yaml"]
        if args.network == "host":
            command += ["-f", "compose.host.yaml"]
        if args.backend == "mock":
            command += ["-f", "compose.mock.yaml"]
        stack = SimpleNamespace(
            command=command, env=env, backend=args.backend, tokens=tokens, run_id=identifier,
            url=f"http://127.0.0.1:{published['AGENT_HOST_PORT']}",
            domain_url=f"http://127.0.0.1:{published['DOMAIN_HOST_PORT']}",
            jaeger=f"http://127.0.0.1:{published['JAEGER_HOST_PORT']}",
            config=load_config(ROOT / "config" / f"{config_name}.json"),
        )
        try:
            if not args.no_build:
                compose(stack, "build", "agent")
            compose(stack, "up", "-d", "--no-build")
            stack.manifest = wait_ready(stack)
            with httpx.Client(base_url=stack.url, timeout=15) as client:
                pricing = client.get("/health/llm")
                pricing.raise_for_status()
                stack.pricing = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                                 "currency": "USD", "catalog": pricing.json()}
            print(f"Experiment {project} at {stack.url} ({args.backend}, {stack.config['version']})", flush=True)
            yield stack
        finally:
            compose(stack, "down", "-v", "--remove-orphans")


@contextmanager
def _reserve_ports():
    sockets = []
    try:
        for _ in PORTS:
            sock = socket.socket()
            sockets.append(sock)
            sock.bind(("127.0.0.1", 0))
        yield dict(zip(PORTS, (str(sock.getsockname()[1]) for sock in sockets), strict=True))
    finally:
        for sock in sockets:
            sock.close()


def artifact_header(stack):
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    local_lock = ROOT / "config" / "local-inference.json"
    return {
        **({"local_inference": json.loads(local_lock.read_text()),
            "local_inference_sha256": file_digest(local_lock)} if stack.backend == "local" else {}),
        "run_id": stack.run_id, "utc": datetime.now(timezone.utc).isoformat(),
        "git_head": revision.stdout.strip() or None,
        "worktree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "protocol_sha256": file_digest(
            ROOT / "reports" / ("FINAL_PROTOCOL.md" if stack.backend == "local" else "EXPERIMENT.md")
        ),
        "runtime": stack.manifest,
        "provider_catalog": stack.pricing,
    }


def save(args, stack, data):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.command}-{args.backend}-{args.config}-{stack.run_id}.json"
    path = args.output_dir / name
    path.write_text(json.dumps({**artifact_header(stack), **data}, ensure_ascii=False, indent=2))
    print(path, flush=True)


async def dry_run(stack):
    token = token_for("alice", stack.tokens)
    cases = (
        ("ordinary", "Проверка простого ответа", None),
        ("tools", "Проверь тариф и текущий статус загрузки файлов", None),
        ("recovery", "dry-run recovery", None),
        ("cancelled", "Проверка клиентской отмены", "cancel_stream"),
    )
    traces = {}
    async with httpx.AsyncClient(base_url=stack.url) as client:
        for name, question, fault in cases:
            result = await chat(
                client, token, "dry-run", question, f"dry-run-{name}", fault=fault, cancel=bool(fault),
            )
            trace = await fetch_trace(client, token, result["meta"].get("request_id"), cancelled=bool(fault))
            expected = "cancelled" if fault else "completed"
            if not trace or trace["status"] != expected or (not fault and not result["done"]):
                raise RuntimeError(f"Dry-run failed for {name}: {result.get('error')}")
            traces[name] = trace
        memory = await client.post("/v1/memories", headers={"Authorization": f"Bearer {token}"},
                                   json={"text": "Предпочтительно Linux"})
        memory.raise_for_status()
        first = await chat(client, token, "dry-run", "Подготовь обращение", "dry-run-proposal")
        proposal = first["confirmation"]
        response = await client.post(
            f"/v1/proposals/{proposal['proposal_id']}/confirm", headers={"Authorization": f"Bearer {token}"},
            json={"confirmation_token": proposal["confirmation_token"]},
        )
        response.raise_for_status()
        conversation_url = f"{stack.url}/v1/conversations/dry-run/messages"
        old_history = (await client.get(conversation_url, headers={"Authorization": f"Bearer {token}"})).json()
    jaeger = {}
    async with httpx.AsyncClient(base_url=stack.jaeger, timeout=10) as client:
        for name, trace in traces.items():
            trace_id = trace["trace"][0]["otel_trace_id"]
            for _ in range(20):
                exported = await client.get(f"/api/traces/{trace_id}")
                if exported.is_success and exported.json().get("data"):
                    jaeger[name] = exported.json()["data"]
                    break
                await asyncio.sleep(0.5)
            if name not in jaeger:
                raise RuntimeError(f"No Jaeger export for {name} ({trace_id})")
    before = fixture_state(stack, "snapshot")
    compose(stack, "exec", "-T", "agent", "python", "-m", "nimbusdesk.seed")
    compose(stack, "exec", "-T", "agent", "python", "-m", "nimbusdesk.seed")
    compose(stack, "down")
    compose(stack, "up", "-d", "--no-build")
    wait_ready(stack)
    after = fixture_state(stack, "snapshot")
    async with httpx.AsyncClient() as client:
        response = await client.get(conversation_url, headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        assert response.json() == old_history
    assert before == after
    return {"traces": traces, "jaeger": jaeger, "retained_fixture_state": after,
            "history_messages": len(old_history["messages"])}


def main():
    parser = argparse.ArgumentParser(description="Run NimbusDesk in a disposable Compose project")
    parser.add_argument("command", choices=("eval", "load", "smoke", "release-check"))
    parser.add_argument("--config", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--network", choices=("bridge", "host"), default="bridge")
    parser.add_argument("--backend", choices=("provider", "mock", "local"), default="provider")
    parser.add_argument("--concurrency", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "artifacts")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if args.command in {"smoke", "release-check"}:
        args.backend = "mock"
    if args.requests <= 0 or args.repeats <= 0:
        parser.error("requests and repeats must be positive")
    with isolated_stack(args) as stack:
        if args.command == "eval":
            result = asyncio.run(evaluate.run(args, stack, fixture_state, restart))
        elif args.command == "load":
            result = asyncio.run(load_test.run(args, stack))
        elif args.command == "release-check":
            result = asyncio.run(release_check.run(args, stack, compose, wait_ready, fixture_state, restart))
        else:
            result = asyncio.run(dry_run(stack))
        save(args, stack, result)
        if args.command == "release-check" and not result["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
