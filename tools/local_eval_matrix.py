import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nimbusdesk.settings import ROOT


def case_ids():
    return [
        json.loads(line)["case_id"]
        for name in ("cases_eval.jsonl", "cases_extra.jsonl")
        for line in (ROOT / "data" / name).read_text().splitlines() if line.strip()
    ]


def main():
    parser = argparse.ArgumentParser(description="Run both local profiles in paired fixture shards")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "artifacts" / "local-quality-v2")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_build:
        subprocess.run(["docker", "compose", "--env-file", ".env.example",
                        "-f", "compose.yaml", "-f", "compose.host.yaml", "build", "agent"],
                       cwd=ROOT, check=True)
    ids = case_ids()
    logs = Path(tempfile.mkdtemp(prefix="nimbus-local-matrix-"))
    jobs = []
    print(f"Worker logs: {logs}", flush=True)
    try:
        for index in range(2):
            for variant in ("baseline", "candidate"):
                output = args.output_dir / f"shard-{index + 1}"
                command = [
                    sys.executable, "-m", "tools.experiment", "eval", "--backend", "local",
                    "--network", "host", "--config", variant, "--no-build",
                    "--output-dir", str(output.resolve()),
                ]
                for case in ids[index::2]:
                    command += ["--case-id", case]
                with (logs / f"{variant}-{index + 1}.log").open("w") as log:
                    jobs.append(subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        failures = [job.wait() for job in jobs]
        if any(failures):
            raise SystemExit(f"At least one worker failed. See {logs}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.send_signal(2)
                job.wait()


if __name__ == "__main__":
    main()
