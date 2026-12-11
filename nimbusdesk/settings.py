import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/nimbus")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
JAEGER_QUERY_URL = os.getenv("JAEGER_QUERY_URL", "http://jaeger:16686")
DOMAIN_API_URL = os.getenv("DOMAIN_API_URL", "http://localhost:8081")
DOMAIN_API_TOKEN = os.getenv("DOMAIN_API_TOKEN", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
ACTIVE_CONFIG = os.getenv("AGENT_CONFIG", "baseline")
CONFIG_PATH = ROOT / "config" / f"{ACTIVE_CONFIG}.json"
AUTH_TOKENS = json.loads(os.getenv("AUTH_TOKENS_JSON", "{}"))
SERVICE_STATE_PATH = Path(os.getenv("SERVICE_STATE_PATH", ROOT / "data/service_state.json"))
KNOWLEDGE_PATH = Path(os.getenv("KNOWLEDGE_PATH", ROOT / "data/knowledge.jsonl"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", ROOT / "reports/results"))


def load_config(path: Path = CONFIG_PATH) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("max_llm_retries", 1)
    config.setdefault("evidence_routing", False)
    required = {
        "version", "model", "temperature", "top_k", "max_context_chars",
        "max_output_tokens", "max_total_output_tokens", "max_llm_calls", "max_llm_retries", "max_tool_calls",
        "request_timeout_seconds", "request_deadline_seconds", "max_concurrency",
        "prompt_version", "prompt_file", "retrieval_strategy", "evidence_routing",
    }
    if set(config) != required:
        raise ValueError(f"Invalid config keys in {path}")
    if config["retrieval_strategy"] not in {"dense", "hybrid"}:
        raise ValueError("retrieval_strategy must be dense or hybrid")
    return config

