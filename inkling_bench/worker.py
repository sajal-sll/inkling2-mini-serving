"""One bounded GPU experiment. Logs survive engine or benchmark failures."""
import argparse
import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time
import traceback
import urllib.request
import uuid

from inkling_bench.core import run_cell, stream_request, validate


def probe_topology():
    try:
        result = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=15)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def command(config, manifest, port=8000):
    if config.get("engine") == "sglang":
        if config.get("speculative_tokens", 0):
            raise ValueError("SGLang adapter currently supports plain decoding only")
        result = ["python", "-m", "sglang.launch_server", "--model-path", manifest["model_path"],
                  "--served-model-name", config["model"], "--host", "127.0.0.1", "--port", str(port),
                  "--context-length", str(config["max_model_len"]), "--mem-fraction-static", str(config["gpu_memory_utilization"]),
                  "--max-running-requests", str(config["max_num_seqs"]),
                  "--chunked-prefill-size", str(config["max_num_batched_tokens"]),
                  "--reasoning-parser", "inkling", "--enable-metrics"]
        if not config["prefix_caching"]:
            result += ["--disable-radix-cache"]
        if config.get("kv_cache_dtype"):
            result += ["--kv-cache-dtype", config["kv_cache_dtype"]]
        if config.get("attention_backend"):
            result += ["--attention-backend", config["attention_backend"]]
        if config.get("disable_cuda_graph"):
            result += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        return result
    cmd = ["vllm", "serve", manifest["model_path"], "--served-model-name", config["model"],
           "--host", "127.0.0.1", "--port", str(port), "--reasoning-parser", "inkling",
           "--max-model-len", str(config["max_model_len"]),
           "--max-num-seqs", str(config["max_num_seqs"]),
           "--max-num-batched-tokens", str(config["max_num_batched_tokens"]),
           "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
           "--enable-chunked-prefill",
           "--enable-prefix-caching" if config["prefix_caching"] else "--no-enable-prefix-caching"]
    tp = 1 if config.get("strategy") == "replicas" else config.get("gpu_count", 1)
    cmd += ["--tensor-parallel-size", str(tp)]
    if tp > 1:
        cmd += ["--enable-expert-parallel"]
    if config.get("speculative_tokens"):
        cmd += ["--speculative-config", json.dumps({"method": "dspark",
                 "num_speculative_tokens": config["speculative_tokens"], "draft_sample_method": "probabilistic"})]
    if config.get("enforce_eager"):
        cmd += ["--enforce-eager"]
    if config.get("kv_cache_dtype"):
        cmd += ["--kv-cache-dtype", config["kv_cache_dtype"]]
    if config.get("profiler_config"):
        cmd += ["--profiler-config", json.dumps(config["profiler_config"])]
    return cmd


def telemetry(path, stop, urls):
    import psutil
    with path.open("w") as output:
        while not stop.is_set():
            row = {"timestamp": time.time(), "cpu_percent": psutil.cpu_percent(),
                   "host_memory": dict(psutil.virtual_memory()._asdict())}
            # Container-wide /proc memory can describe the host or a virtualized
            # total. Record the serving process tree separately.
            rss, pss, pss_complete = 0, 0, True
            for proc in [psutil.Process(), *psutil.Process().children(recursive=True)]:
                try:
                    rss += proc.memory_info().rss
                    full = proc.memory_full_info()
                    if hasattr(full, "pss"):
                        pss += full.pss
                    else:
                        pss_complete = False
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pss_complete = False
            row["process_tree_rss_bytes"] = rss
            row["process_tree_pss_bytes"] = pss if pss_complete else None
            for name in ("memory.current", "memory.peak", "memory.max", "cpu.stat"):
                path = Path("/sys/fs/cgroup") / name
                if path.exists():
                    row["cgroup_" + name] = path.read_text().strip()
            try:
                row["gpu_csv"] = subprocess.check_output([
                    "nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
                for index, url in enumerate(urls):
                    with urllib.request.urlopen(url + "/metrics", timeout=2) as response:
                        row["engine_metrics" if index == 0 else f"engine_metrics_{index}"] = response.read().decode()
            except Exception as exc:
                row["telemetry_error"] = str(exc)
            output.write(json.dumps(row) + "\n")
            output.flush()
            stop.wait(1)


def execute(config, prepared, output):
    validate(config)
    output.mkdir(parents=True, exist_ok=True)
    attempt = uuid.uuid4().hex
    if (output / "manifest.json").exists():
        previous = json.loads((output / "manifest.json").read_text()).get("attempt_id", "initial")
        archive = output / "attempts" / previous
        archive.mkdir(parents=True, exist_ok=True)
        for pattern in ("manifest.json", "server*.log", "telemetry.jsonl", "error.json", "fatal-error.json"):
            for path in output.glob(pattern):
                path.rename(archive / path.name)
    manifest = json.loads((prepared / "manifest.json").read_text())
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid",
                                   "--format=csv,noheader"], text=True)
    gpu_count = config.get("gpu_count", 1)
    if len(gpu.strip().splitlines()) != gpu_count or any("H100" not in line for line in gpu.strip().splitlines()):
        raise RuntimeError(f"Expected {gpu_count} H100s, observed {gpu}")
    experimental_patches = None
    if config.get("experimental_vllm_fp8"):
        if config.get("engine") != "vllm" or config.get("kv_cache_dtype") != "fp8_e4m3" or config.get("experimental_fp8_path"):
            raise ValueError("Experimental vLLM path requires vLLM FP8 E4M3 only")
        from inkling_bench.vllm_fp8_adapter import install
        experimental_patches = install(native_attention=config.get('native_fp8_attention',False))
    elif config.get('native_fp8_attention'):
        raise ValueError('Native FP8 attention requires the experimental vLLM FP8-cache adapter')
    if config.get("experimental_fp8_path"):
        if config.get("engine") != "sglang" or (config.get("experimental_fp8_path") != "bf16_control" and config.get("kv_cache_dtype") != "fp8_e4m3"):
            raise ValueError("Experimental FA4 patch requires SGLang FP8 E4M3 cache")
        from inkling_bench.fp8_adapter import install
        experimental_patches = install(config["experimental_fp8_path"])
    replicas = gpu_count if config.get("strategy") == "replicas" else 1
    urls = [f"http://127.0.0.1:{8000 + index}" for index in range(replicas)]
    if config.get("profile_gpu"):
        if config.get("engine") != "vllm" or not config.get("steady_state") or replicas != 1:
            raise ValueError("GPU profiling requires single-server vLLM continuous load")
        config = dict(config, profiler_config={
            "profiler": "torch", "torch_profiler_dir": str(output / "traces"),
            "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False,
            "ignore_frontend": True, "max_iterations": config.get("profile_max_iterations", 100),
            "torch_profiler_activities": ["CPU", "CUDA"],
        })
    cmd = command(config, manifest)
    metadata = {"config": config, "prepared": manifest, "hardware": gpu, "command": cmd,
                "experimental_patches": experimental_patches,
                "attempt_id": attempt,
                "image": os.environ.get("BENCH_IMAGE"), "started_at": time.time(),
                "packages": subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)}
    metadata["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in Path(__file__).parent.glob("*.py")}
    engine_env = dict(os.environ, OMP_NUM_THREADS=str(config.get("omp_num_threads", 8)))
    if config.get('native_fp8_attention'):
        engine_env['TRITON_CACHE_DIR']='/tmp/inkling-native-serving-triton'
    metadata["omp_num_threads"] = engine_env["OMP_NUM_THREADS"]
    metadata["commands"] = [command(config, manifest, 8000 + index) for index in range(replicas)]
    metadata["topology"] = probe_topology()
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2))
    stop = threading.Event()
    monitor = threading.Thread(target=telemetry, args=(output / "telemetry.jsonl", stop, urls), daemon=True)
    monitor.start()
    processes = []
    started = time.monotonic()
    try:
        with contextlib.ExitStack() as stack:
            for index in range(replicas):
                log = stack.enter_context((output / ("server.log" if index == 0 else f"server-{index}.log")).open("w"))
                env = dict(engine_env)
                if replicas > 1:
                    env["CUDA_VISIBLE_DEVICES"] = str(index)
                processes.append(subprocess.Popen(command(config, manifest, 8000 + index), stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True, env=env))
            while True:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("Engine exited during startup; see server.log")
                try:
                    for url in urls:
                        with urllib.request.urlopen(url + "/health", timeout=2):
                            pass
                    break
                except OSError:
                    if time.monotonic() - started > min(1200, config["run_timeout_s"]):
                        raise TimeoutError("Engine readiness deadline exceeded")
                    time.sleep(2)
            metadata["engine_ready_s"] = time.monotonic() - started
            print(f"Engine ready in {metadata['engine_ready_s']:.1f}s on {gpu.strip()}", flush=True)
            (output / "manifest.json").write_text(json.dumps(metadata, indent=2))
            cells = list(itertools.product(config.get("measure_input_lengths", config["input_lengths"]), config["output_lengths"],
                                           range(config["repeats"]), config.get("arrival_rates", [config.get("arrival_rate", 0)])))
            random.Random(config["seed"]).shuffle(cells)
            tokenizer = None
            if config.get("request_api") == "completions":
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(manifest["model_path"])
            for length, output_length, repeat, rate in cells:
                prompts = [json.loads(line) for line in (prepared / f"prompts-{length}.jsonl").read_text().splitlines()]
                if tokenizer is not None:
                    from collections.abc import Mapping
                    for prompt in prompts:
                        ids = tokenizer.apply_chat_template(prompt["messages"], tokenize=True,
                            add_generation_prompt=True, reasoning_effort=config["reasoning_effort"])
                        if isinstance(ids, Mapping):
                            ids = ids["input_ids"]
                        if ids and isinstance(ids[0], list):
                            ids = ids[0]
                        if len(ids) != prompt["input_tokens"]:
                            raise ValueError("Token-ID rendering differs from prepared prompt length")
                        prompt["input_ids"] = ids
                    hashes = {p["sample_id"]: hashlib.sha256(json.dumps(p["input_ids"]).encode()).hexdigest()
                              for p in prompts}
                    (output / f"input-ids-{length}.json").write_text(json.dumps(hashes, indent=2))
                if config.get("quality_probe") and not (output / f"quality-{length}.json").exists():
                    from inkling_bench.quality import score_prompts
                    quality = score_prompts(urls[0], config, prompts[config["warmup_requests"]:][:8])
                    (output / f"quality-{length}.json").write_text(json.dumps(quality, indent=2))
                for prompt in ([] if config.get("steady_state") else prompts[:config["warmup_requests"]]):
                    row = stream_request(urls[0], config, prompt, output_length)
                    if not row["ok"]:
                        raise RuntimeError(f"Warmup failed: {row}")
                prompts = prompts[config["warmup_requests"]:]
                for concurrency in sorted(config["concurrencies"]):
                    if time.monotonic() - started >= config["run_timeout_s"]:
                        raise TimeoutError("Run budget exhausted")
                    stem = f"in{length}-out{output_length}-c{concurrency}-r{repeat}"
                    if rate:
                        stem += f"-rate{rate:g}"
                    existing = output / f"{stem}.summary.json"
                    if config.get("steady_state"):
                        from inkling_bench.steady import run_steady
                        paths = [output / f"{stem}-w{i}.summary.json" for i in range(config["steady_windows"])]
                        if all(p.exists() for p in paths):
                            print(f"Resuming: retained steady windows for {stem}", flush=True)
                            continue
                        with (output / f"{stem}.steady-requests.jsonl").open("w") as sink:
                            windows = run_steady(urls, config, prompts, output_length, concurrency, sink)
                        for result, path in zip(windows, paths):
                            result.update(input_length=length, output_length=output_length,
                                concurrency=concurrency, repeat=repeat, gpu_count=gpu_count,
                                attempt_id=attempt, steady_state=True,
                                output_tokens_per_gpu_s=result["output_tokens_per_s"] / gpu_count)
                            path.write_text(json.dumps(result, indent=2))
                        continue
                    if existing.exists():
                        if json.loads(existing.read_text())["failed_requests"]:
                            break
                        print(f"Resuming: retained {stem}", flush=True)
                        continue
                    print(f"Measuring {stem}", flush=True)
                    cell_config = dict(config, arrival_rate=rate, requests=config.get("measurement_requests", config["requests"]))
                    if config.get("screening"):
                        cell_config["requests"] = min(config["requests"], max(8, concurrency * 2))
                    warm_config = dict(config, arrival_rate=0, requests=max(2 * concurrency, config["warmup_requests"]))
                    with (output / f"{stem}.warmup.jsonl").open("w") as sink:
                        warm = run_cell(urls, warm_config, prompts,
                                        min(output_length, 128), concurrency, sink)
                    if warm["failed_requests"]:
                        (output / f"{stem}.warmup-error.json").write_text(json.dumps(warm, indent=2))
                        break
                    with (output / f"{stem}.requests.jsonl").open("w") as sink:
                        result = run_cell(urls, cell_config, prompts, output_length, concurrency, sink)
                    result.update(input_length=length, output_length=output_length,
                                  concurrency=concurrency, repeat=repeat, gpu_count=gpu_count,
                                  attempt_id=attempt,
                                  output_tokens_per_gpu_s=result["output_tokens_per_s"] / gpu_count)
                    (output / f"{stem}.summary.json").write_text(json.dumps(result, indent=2))
                    print(json.dumps(result), flush=True)
                    if result["failed_requests"]:
                        break  # Do not keep increasing pressure after errors.
    except Exception as exc:
        (output / "error.json").write_text(json.dumps({"type": type(exc).__name__, "message": str(exc)}))
        raise
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        stop.set()
        monitor.join(timeout=10)
        if config.get('native_fp8_attention'):
            audits=[]
            for path in Path(engine_env['TRITON_CACHE_DIR']).rglob('*native_fp8*.ptx'):
                ptx=path.read_text()
                instructions=sorted(set(line.strip() for line in ptx.splitlines() if 'mma' in line and 'e4m3' in line))
                audits.append(dict(file=path.name,sha256=hashlib.sha256(ptx.encode()).hexdigest(),fp8_mma_instructions=instructions))
            (output/'native-kernel-audit.json').write_text(json.dumps(dict(compiled_native_kernels=audits,
                fp8_mma_verified=any(a['fp8_mma_instructions'] for a in audits),
                limitation='Compilation evidence; separate CUDA trace is required to measure execution share.'),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("prepared")
    parser.add_argument("output")
    args = parser.parse_args()
    try:
        execute(json.loads(Path(args.config).read_text()), Path(args.prepared), Path(args.output))
    except Exception:
        destination = Path(args.output)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "fatal-error.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        raise
