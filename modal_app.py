"""Run: BENCH_IMAGE=<immutable vLLM image> modal run modal_app.py::main --config configs/smoke.json"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import modal

from inkling_bench.core import validate

IMAGE = os.environ.get("BENCH_IMAGE", "")
if not IMAGE and Path("configs/artifacts.json").exists():
    IMAGE = json.loads(Path("configs/artifacts.json").read_text())["image"]
if "@sha256:" not in IMAGE:
    raise ValueError("Set BENCH_IMAGE to a digest-pinned Inkling-capable vLLM image")

app = modal.App("inkling2-mini-benchmark")
volume = modal.Volume.from_name("inkling2-mini-benchmark", create_if_missing=True)
image = (modal.Image.from_registry(IMAGE).entrypoint([])
         .run_commands("command -v python3",
                       "if ! command -v python; then ln -s /usr/bin/python3 /usr/local/bin/python; fi")
         .pip_install("datasets==5.2.0", "psutil==7.2.2")
         .env({"HF_HOME": "/data/hf", "BENCH_IMAGE": IMAGE})
         .add_local_python_source("inkling_bench"))


@app.function(image=image, gpu="H100!", cpu=8, memory=65536,
              volumes={"/data": volume}, timeout=1500, retries=0,
              scaledown_window=2, single_use_containers=True)
def fp8_kernel_probe(run_id, mode):
    output = Path("/data/results") / run_id
    try:
        if mode in ("native_attention", "native_attention_steady", "native_attention_large"):
            from inkling_bench.fp8_attention_probe import probe
            result = probe(output, sustained=mode != "native_attention", large=mode.endswith("_large"))
        elif mode == "vllm":
            from inkling_bench.vllm_fp8_probe import probe
            result = probe(output)
        else:
            from inkling_bench.fp8_probe import probe
            result = probe(output, mode)
        (output / "result.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def probe_fp8(mode: str = "reference"):
    if mode not in ("reference", "fused", "vllm", "native_attention", "native_attention_steady", "native_attention_large"):
        raise ValueError("Expected reference, fused, vllm, or native_attention")
    run_id = uuid.uuid4().hex
    print(f"Probe run ID: {run_id}", flush=True)
    result = fp8_kernel_probe.remote(run_id, mode)
    local = Path("results") / run_id
    local.mkdir(parents=True, exist_ok=True)
    (local / "probe.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


@app.function(image=image, volumes={"/data": volume}, timeout=7200,
              cpu=4, memory=16384, retries=0, scaledown_window=2)
def prepare_data(config, preparation_id):
    from inkling_bench.prepare import prepare
    manifest_path = Path(f"/data/prepared/{preparation_id}/manifest.json")
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    manifest = prepare(config, f"/data/prepared/{preparation_id}")
    volume.commit()
    return manifest


@app.function(image=image, gpu="H100!", cpu=8, memory=65536,
              volumes={"/data": volume}, timeout=7500, max_containers=1,
              scaledown_window=2, retries=0, single_use_containers=True)
def benchmark(config, preparation_id, run_id):
    volume.reload()
    output = Path("/data/results") / run_id
    output.mkdir(parents=True, exist_ok=True)
    requested = output / "requested-config.json"
    if requested.exists() and json.loads(requested.read_text()) != config:
        raise ValueError("Cannot resume a run with a different configuration")
    requested.write_text(json.dumps(config))
    budget_path = output / "budget.json"
    if not budget_path.exists():
        prior_manifest = output / "manifest.json"
        first_start = json.loads(prior_manifest.read_text()).get("started_at", time.time()) if prior_manifest.exists() else time.time()
        budget_path.write_text(json.dumps({"deadline": first_start + config["run_timeout_s"]}))
    remaining = int(json.loads(budget_path.read_text())["deadline"] - time.time())
    if remaining <= 0:
        return {"run_id": run_id, "status": "timeout", "summaries": [json.loads(p.read_text()) for p in output.glob("*.summary.json")]}
    config = dict(config, run_timeout_s=remaining)
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config))
    volume.commit()
    process = subprocess.Popen(["python", "-m", "inkling_bench.worker", str(config_path),
                                f"/data/prepared/{preparation_id}", str(output)], start_new_session=True, cwd="/root")
    status = "failed"
    started = time.monotonic()
    try:
        code = process.wait(timeout=config["run_timeout_s"])
        status = "completed" if code == 0 else f"failed:{code}"
    except subprocess.TimeoutExpired:
        # Modal ends this function/container after returning; kill the worker group
        # now. The worker's server starts a separate group, so terminate it too.
        import signal
        import psutil
        children = psutil.Process(process.pid).children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        status = "timeout"
    finally:
        (output / "status.json").write_text(json.dumps({"status": status, "worker_elapsed_s": time.monotonic() - started}))
        volume.commit()
    summaries = [json.loads(p.read_text()) for p in output.glob("*.summary.json")]
    warmup_errors = [json.loads(p.read_text()) for p in output.glob("*.warmup-error.json")]
    if status == "completed" and (warmup_errors or any(s["failed_requests"] for s in summaries)):
        status = "completed_with_errors"
    return {"run_id": run_id, "status": status, "worker_elapsed_s": time.monotonic() - started,
            "summaries": summaries, "warmup_errors": warmup_errors}


@app.function(image=image, gpu="H100!", cpu=4, memory=32768,
              volumes={"/data": volume}, timeout=7500, max_containers=1,
              scaledown_window=2, retries=0, single_use_containers=True)
def benchmark_small_host(config, preparation_id, run_id):
    return benchmark.local(config, preparation_id, run_id)


@app.function(image=image, gpu="H100!:2", cpu=16, memory=131072,
              volumes={"/data": volume}, timeout=7500, max_containers=1,
              scaledown_window=2, retries=0, single_use_containers=True)
def benchmark_two_gpu(config, preparation_id, run_id):
    return benchmark.local(config, preparation_id, run_id)


@app.local_entrypoint()
def main(config: str = "configs/smoke.json", background: bool = False, resume_run: str = ""):
    settings = json.loads(Path(config).read_text())
    validate(settings)
    if settings["run_timeout_s"] > 7200:
        raise ValueError("Per-run GPU limit is two hours")
    run_id = resume_run or uuid.uuid4().hex
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Expected a hexadecimal run ID")
    preparation_keys = ("model", "model_revision", "dataset_revision", "input_lengths", "requests",
                        "warmup_requests", "seed", "reasoning_effort")
    preparation_config = {key: settings.get(key) for key in preparation_keys}
    preparation_id = hashlib.sha256(json.dumps(preparation_config, sort_keys=True).encode()).hexdigest()[:24]
    local = Path("results") / run_id
    local.mkdir(parents=True, exist_ok=True)
    (local / "submission.json").write_text(json.dumps({"config": settings, "run_id": run_id}, indent=2))
    print(f"Run ID: {run_id}", flush=True)
    if background:
        call = orchestrate.spawn(settings, preparation_id, run_id)
        print(f"Cloud orchestration: {call.object_id}", flush=True)
        print(f"Results: inkling2-mini-benchmark/results/{run_id}", flush=True)
        return
    result = orchestrate.remote(settings, preparation_id, run_id)
    (local / "result.json").write_text(json.dumps(result, indent=2))
    (local / "raw").mkdir(exist_ok=True)
    print(json.dumps(result, indent=2))
    print(f"Raw logs: modal volume get inkling2-mini-benchmark results/{run_id} {local}/raw")
    if result["status"] != "completed":
        raise RuntimeError(f"Benchmark {result['status']}; inspect persisted logs")


@app.function(image=image, volumes={"/data": volume}, timeout=14700,
              cpu=0.25, memory=1024, retries=0, scaledown_window=2)
def orchestrate(settings, preparation_id, run_id):
    """Keep preparation and GPU dispatch alive even when the laptop disconnects."""
    output = Path("/data/results") / run_id
    volume.reload()
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(json.dumps({"run_id": run_id, "status": "running"}))
    volume.commit()
    try:
        manifest = prepare_data.remote(settings, preparation_id)
        runner = benchmark_two_gpu if settings.get("gpu_count") == 2 else (
            benchmark_small_host if settings.get("host_profile") == "small" else benchmark)
        result = runner.remote(settings, preparation_id, run_id)
        result["preparation"] = manifest
    except Exception as exc:
        result = {"run_id": run_id, "status": "orchestration_failed", "error": str(exc)}
    volume.reload()
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(json.dumps(result, indent=2))
    from inkling_bench.resources import reduce_run
    reduce_run(output)
    volume.commit()
    return result


@app.function(image=image, volumes={"/data": volume}, timeout=900,
              cpu=1, memory=2048, retries=0, scaledown_window=2)
def summarize_resources(run_id):
    from inkling_bench.resources import reduce_run
    volume.reload()
    result = reduce_run(Path("/data/results") / run_id)
    volume.commit()
    return result


@app.local_entrypoint()
def summarize(run_ids: str):
    for run_id in run_ids.split(","):
        if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("Expected hexadecimal run IDs")
        result = summarize_resources.remote(run_id)
        destination = Path("results") / run_id / "raw"
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "resources.json").write_text(json.dumps(result, indent=2))
        print(run_id, json.dumps(result["resources"]["overall"]))


@app.function(image=image, cpu=1, memory=1024, timeout=120)
def profiling_tools():
    import glob
    import shutil
    return {"ncu": shutil.which("ncu"), "nsys": shutil.which("nsys"),
            "candidates": glob.glob("/opt/nvidia/nsight-compute/*/ncu") + glob.glob("/usr/local/cuda*/bin/ncu"),
            "apt": subprocess.run(["apt-cache", "search", "nsight-compute"], capture_output=True, text=True).stdout}


@app.local_entrypoint()
def inspect_profiling():
    print(json.dumps(profiling_tools.remote(), indent=2))
