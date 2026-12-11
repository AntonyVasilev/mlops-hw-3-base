import hashlib
import json
import os
from functools import lru_cache

from nimbusdesk.retrieval import CHUNK_OVERLAP, CHUNK_SIZE
from nimbusdesk.retrieval_constants import EMBEDDING_MODEL, EMBEDDING_SIZE
from nimbusdesk.settings import KNOWLEDGE_PATH, ROOT, SERVICE_STATE_PATH
from nimbusdesk.tool_contracts import TOOLS


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def source_hash() -> str:
    files = sorted(
        path for directory in ("nimbusdesk", "tools") for path in (ROOT / directory).glob("*.py")
    )
    return digest({str(path.relative_to(ROOT)): file_digest(path) for path in files})


def runtime_manifest(config: dict) -> dict:
    return {
        "code_sha256": source_hash(),
        "lock_sha256": file_digest(ROOT / "uv.lock"),
        "config": config,
        "config_sha256": digest(config),
        "prompt_sha256": file_digest(ROOT / config["prompt_file"]),
        "tools_sha256": digest(TOOLS),
        "tool_contracts_sha256": file_digest(ROOT / "nimbusdesk/tool_contracts.py"),
        "knowledge_sha256": file_digest(KNOWLEDGE_PATH),
        "service_state_sha256": file_digest(SERVICE_STATE_PATH),
        "scenario_sha256": {
            split: file_digest(ROOT / "data" / f"cases_{split}.jsonl")
            for split in ("dev", "eval", "extra")
        },
        "index": {
            "embedding_model": EMBEDDING_MODEL, "dimensions": EMBEDDING_SIZE,
            "distance": "cosine", "chunk_words": CHUNK_SIZE, "overlap_words": CHUNK_OVERLAP,
        },
        "llm_backend": os.getenv("LLM_BACKEND", "provider"),
        "seed": None,
    }
