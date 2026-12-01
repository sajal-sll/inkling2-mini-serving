"""Reduce telemetry in one streaming pass; keep raw traces on the Modal Volume."""
import json
from pathlib import Path
import re


def reduce_run(directory):
    directory = Path(directory)
    cells = {p.name: json.loads(p.read_text()) for p in directory.glob("*.summary.json")}
    stats = {key: {"samples": 0, "peak_gpu_memory_mib": 0, "peak_process_tree_pss_gib": None,
                   "peak_process_tree_rss_gib": 0, "gpu_utilization_sum": 0, "power_w_sum": 0}
             for key in ["overall", *cells]}
    last_counters = {}
    telemetry_files = sorted(directory.glob("attempts/*/telemetry.jsonl"))
    if (directory / "telemetry.jsonl").exists():
        telemetry_files.append(directory / "telemetry.jsonl")
    malformed = 0
    for telemetry in telemetry_files:
        with telemetry.open() as source:
            for line in source:
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                gpu = []
                for device in sample.get("gpu_csv", "").splitlines():
                    try:
                        fields = device.split(",")
                        gpu.append((float(fields[3]), float(fields[4]), float(fields[5])))
                    except (ValueError, IndexError):
                        pass
                if not gpu:
                    continue
                keys = ["overall"] + [key for key, row in cells.items()
                        if row.get("started_at", float("inf")) <= sample["timestamp"] <= row.get("finished_at", 0)]
                for key in keys:
                    acc = stats[key]
                    acc["samples"] += 1
                    acc["peak_gpu_memory_mib"] = max(acc["peak_gpu_memory_mib"], max(g[0] for g in gpu))
                    acc["gpu_utilization_sum"] += sum(g[1] for g in gpu) / len(gpu)
                    acc["power_w_sum"] += sum(g[2] for g in gpu)
                    acc["peak_process_tree_rss_gib"] = max(acc["peak_process_tree_rss_gib"], sample.get("process_tree_rss_bytes", 0) / 2**30)
                    if sample.get("process_tree_pss_bytes") is not None:
                        acc["peak_process_tree_pss_gib"] = max(acc["peak_process_tree_pss_gib"] or 0, sample["process_tree_pss_bytes"] / 2**30)
                counters = {}
                for name, text in sample.items():
                    if not name.startswith("engine_metrics"):
                        continue
                    for metric, value in re.findall(r"^([a-zA-Z_:][a-zA-Z_0-9:]*)(?:\{[^\n]*\})?\s+([-+0-9.eE]+)", text, re.M):
                        if any(word in metric for word in ("spec_decode", "prefix_cache", "preempt", "cache_usage")):
                            counters[metric] = counters.get(metric, 0) + float(value)
                if counters:
                    last_counters = counters
                    for key in keys:
                        acc = stats[key]
                        acc.setdefault("_first_counters", counters)
                        acc["_last_counters"] = counters
                        occupancy = counters.get("vllm:kv_cache_usage_perc")
                        if occupancy is not None:
                            acc["peak_kv_cache_usage_fraction"] = max(acc.get("peak_kv_cache_usage_fraction", 0), occupancy)
    for acc in stats.values():
        n = acc["samples"]
        acc["mean_gpu_utilization"] = acc.pop("gpu_utilization_sum") / n if n else None
        acc["mean_total_power_w"] = acc.pop("power_w_sum") / n if n else None
        first, last = acc.pop("_first_counters", {}), acc.pop("_last_counters", {})
        metric = "vllm:num_preemptions_total"
        acc["preemptions_delta"] = last[metric] - first[metric] if metric in last and metric in first else None
        draft = "vllm:spec_decode_num_draft_tokens_total"
        accepted = "vllm:spec_decode_num_accepted_tokens_total"
        drafted = last.get(draft, 0) - first.get(draft, 0)
        acc["spec_acceptance_fraction"] = (last.get(accepted, 0) - first.get(accepted, 0)) / drafted if drafted > 0 else None
    result = {"resources": stats, "last_engine_counters_including_warmup": last_counters,
              "malformed_telemetry_lines": malformed}
    (directory / "resources.json").write_text(json.dumps(result, indent=2))
    return result
