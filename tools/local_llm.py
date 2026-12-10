import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from nimbusdesk.settings import ROOT


def ensure_download(path: Path, url: str, expected: str):
    def checksum(filename: Path) -> str:
        with filename.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--continue-at", "-",
                        "--output", str(part), url], check=True)
        if checksum(part) != expected:
            raise RuntimeError(f"Checksum mismatch: {part}")
        part.replace(path)
    elif checksum(path) != expected:
        raise RuntimeError(f"Checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description="Start the pinned local NimbusDesk LLM on loopback")
    parser.add_argument("--cache", type=Path, default=Path("/tmp/nimbus-final-local"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / "config/local-inference.json").read_text())
    archive_url = ("https://github.com/ggml-org/llama.cpp/releases/download/"
                   f"{spec['llama_build']}/{spec['archive']}")
    weights_url = (f"https://huggingface.co/{spec['weights_repository']}/resolve/"
                   f"{spec['weights_revision']}/{spec['weights_file']}?download=true")
    archive, model = args.cache / "llama.tar.gz", args.cache / spec["weights_file"]
    ensure_download(archive, archive_url, spec["archive_sha256"])
    ensure_download(model, weights_url, spec["weights_sha256"])
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(args.cache)], check=True)
    server = args.cache / f"llama-{spec['llama_build']}" / "llama-server"
    os.execv(server, [
        str(server), "--model", str(model), "--alias", spec["model_alias"],
        "--host", "127.0.0.1", "--port", str(spec["port"]), "--jinja",
        "--ctx-size", str(spec["context_total_tokens"]), "--parallel", str(spec["parallel"]),
        "--threads", str(spec["threads"]), "--threads-batch", str(spec["threads"]),
        "--n-gpu-layers", str(spec["gpu_layers"]),
    ])


if __name__ == "__main__":
    main()
