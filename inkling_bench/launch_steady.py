"""Gate sustained runs on real streaming-token accounting, then detach jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import modal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-run", required=True)
    parser.add_argument("--engine", choices=["sglang", "vllm"], default="sglang")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{32}", args.smoke_run):
        raise ValueError("Invalid smoke ID")
    volume = modal.Volume.from_name("inkling2-mini-benchmark")
    deadline = time.monotonic() + 1800
    print("Waiting for real-server token-accounting validation", flush=True)
    while time.monotonic() < deadline:
        try:
            result = json.loads(b"".join(volume.read_file(f"results/{args.smoke_run}/result.json")))
        except (FileNotFoundError, modal.exception.NotFoundError):
            time.sleep(15)
            continue
        if result["status"] != "running":
            if result["status"] != "completed":
                raise RuntimeError(f"Smoke validation failed: {result['status']}")
            summaries = result["summaries"]
            if len(summaries) != 2 or any(s["failed_requests"] or s.get("emitted_output_tokens", 0) <= 0 for s in summaries):
                raise RuntimeError("Smoke did not validate both token-accounted windows")
            break
        time.sleep(15)
    else:
        raise TimeoutError("Smoke validation did not finish; no sustained runs launched")
    artifacts = "configs/artifacts.json" if args.engine == "vllm" else "configs/sglang-artifacts.json"
    image = json.loads(Path(artifacts).read_text())["image"]
    env = dict(os.environ, BENCH_IMAGE=image)
    registry = Path("results/steady-vllm-campaign.json" if args.engine == "vllm" else "results/steady-campaign.json")
    if registry.exists():
        raise ValueError("Campaign registry already exists; inspect before resubmitting")
    runs = []
    registry.write_text(json.dumps({"smoke_run": args.smoke_run, "image": image, "runs": runs}, indent=2))
    for length in [2048, 32768]:
        for concurrency in [16, 64]:
            for mode in (["fp8", "bf16"] if args.engine == "vllm" else ["fused", "bf16_control"]):
                prefix = "steady-vllm" if args.engine == "vllm" else "steady"
                config = Path(f"configs/{prefix}-{mode}-{length}-c{concurrency}.json")
                print(f"Submitting {config}", flush=True)
                process = subprocess.run([".venv/bin/modal", "run", "--detach", "modal_app.py::main",
                    "--config", str(config), "--background"], env=env, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
                match = re.search(r"Run ID: ([0-9a-f]{32})", process.stdout)
                if process.returncode or not match:
                    print(process.stdout, flush=True)
                    raise RuntimeError("Submission failed; inspect persisted partial registry")
                app = re.search(r"https://modal.com/apps/[^\s]+", process.stdout)
                runs.append(dict(config=str(config), config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                                 run_id=match.group(1), app_url=app.group(0) if app else None))
                registry.write_text(json.dumps({"smoke_run": args.smoke_run, "image": image, "runs": runs}, indent=2))
                print(json.dumps(runs[-1]), flush=True)


if __name__ == "__main__":
    main()
