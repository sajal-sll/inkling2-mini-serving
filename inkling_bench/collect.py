"""Fetch durable run artifacts; safe to rerun while detached jobs are active."""
import argparse
import json
from pathlib import Path
import re

import modal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    volume = modal.Volume.from_name("inkling2-mini-benchmark")
    for run_id in args.run_ids:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Expected a hexadecimal benchmark run ID")
        prefix = Path("results") / run_id
        destination = prefix / "raw"
        destination.mkdir(parents=True, exist_ok=True)
        count = 0
        try:
            entries = list(volume.iterdir(str(prefix), recursive=True))
        except (FileNotFoundError, modal.exception.NotFoundError):
            print(f"{run_id}: awaiting worker artifacts")
            continue
        for entry in entries:
            remote = Path(entry.path)
            if not remote.suffix:
                continue
            if not args.full and remote.suffix != ".json":
                continue
            relative = remote.relative_to(prefix)
            if ".." in relative.parts:
                raise ValueError("Unexpected artifact path")
            local = destination / relative
            local.parent.mkdir(parents=True, exist_ok=True)
            if remote.name.endswith(".summary.json") and local.exists() and local.stat().st_size:
                count += 1
                continue
            with local.open("wb") as output:
                for chunk in volume.read_file(str(remote)):
                    output.write(chunk)
            if remote.name.endswith(".summary.json"):
                count += 1
        state = destination / "result.json"
        status = json.loads(state.read_text())["status"] if state.exists() else "in_progress_or_interrupted"
        print(f"{run_id}: {status}, {count} measured cells")


if __name__ == "__main__":
    main()
