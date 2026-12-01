"""Build CSV and a static throughput plot from downloaded, measured runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics


def collect(root):
    records = []
    for path in root.rglob("*.summary.json"):
        row = json.loads(path.read_text())
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        config = manifest.get("config", {})
        row.update(run_id=path.parent.name, speculative_tokens=config.get("speculative_tokens", 0),
                   batch_tokens=config.get("max_num_batched_tokens"),
                   memory_fraction=config.get("gpu_memory_utilization"),
                   omp_num_threads=config.get("omp_num_threads", 8),
                   gpu_count=config.get("gpu_count", 1), strategy=config.get("strategy", "tensor_parallel"),
                   max_model_len=config.get("max_model_len"))
        samples = []
        telemetry = path.parent / "telemetry.jsonl"
        if telemetry.exists() and "started_at" in row:
            for line in telemetry.read_text().splitlines():
                sample = json.loads(line)
                if row["started_at"] <= sample["timestamp"] <= row["finished_at"]:
                    samples.append(sample)
        gpu_memory, utilization, power, host_memory, process_pss = [], [], [], [], []
        for sample in samples:
            try:
                for device in sample["gpu_csv"].splitlines():
                    fields = device.split(",")
                    gpu_memory.append(float(fields[3]))
                    utilization.append(float(fields[4]))
                    power.append(float(fields[5]))
            except (KeyError, ValueError, IndexError):
                pass
            if "cgroup_memory.current" in sample:
                host_memory.append(int(sample["cgroup_memory.current"]) / 2**30)
            if sample.get("process_tree_pss_bytes") is not None:
                process_pss.append(sample["process_tree_pss_bytes"] / 2**30)
        row.update(peak_gpu_memory_mib=max(gpu_memory, default=None),
                   mean_gpu_utilization=statistics.mean(utilization) if utilization else None,
                   mean_power_w=statistics.mean(power) if power else None,
                   peak_container_memory_gib=max(host_memory, default=None),
                   peak_process_tree_pss_gib=max(process_pss, default=None))
        reduced = path.parent / "resources.json"
        if reduced.exists():
            row.update(json.loads(reduced.read_text())["resources"].get(path.name, {}))
        # List-price GPU-only normalization, not actual billed cost.
        row["gpu_only_usd_per_million_output_tokens"] = (
            row["gpu_count"] * 0.001097 * 1e6 / row["output_tokens_per_s"] if row["output_tokens_per_s"] else None)
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/report"))
    args = parser.parse_args()
    rows = collect(args.root)
    if not rows:
        raise SystemExit("No measured cells found")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cells.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        if row["failed_requests"]:
            continue
        key = (row["input_length"], row["output_length"], row["speculative_tokens"], row["batch_tokens"], row["omp_num_threads"], row["memory_fraction"], row["gpu_count"], row["strategy"])
        groups.setdefault(key, []).append(row)
    winners = []
    for key, cells in sorted(groups.items()):
        best = max(cells, key=lambda r: r["output_tokens_per_s"])
        winners.append(best)
    (args.output / "best_observed.json").write_text(json.dumps(winners, indent=2))
    try:
        cache = args.output / ".cache"
        cache.mkdir(exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
        os.environ.setdefault("XDG_CACHE_HOME", str(cache.resolve()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("CSV and observed winners written; install analysis extra for plots")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key, cells in sorted(groups.items()):
        cells.sort(key=lambda r: r["concurrency"])
        label = f"{key[0]} in / {key[1]} out; draft={key[2]}, batch={key[3]}, OMP={key[4]}, mem={key[5]}, GPU={key[6]} {key[7]}"
        axes[0].plot([r["concurrency"] for r in cells], [r["output_tokens_per_s"] for r in cells], "o-", label=label)
        axes[1].scatter([r["latency_s_p95"] for r in cells], [r["output_tokens_per_s"] for r in cells], label=label)
    axes[0].set(xlabel="Concurrent clients", ylabel="Generated tokens/s", xscale="log", title="Measured batch throughput")
    axes[1].set(xlabel="p95 end-to-end latency (s)", ylabel="Generated tokens/s", title="Latency / throughput tradeoff")
    for ax in axes:
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(args.output / "throughput.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
