"""Continuous closed-loop load with token-exact interior measurement windows."""
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request

from inkling_bench.core import stream_request, summarize


def window_summary(rows, start, end, bins=5):
    """Throughput uses emission times; latency uses requests started in window.

    Every request is drained and validated before its token timestamps count.
    Requests crossing either boundary contribute only tokens emitted within it.
    """
    cohort = [r for r in rows if start <= r["scheduled_at"] < end]
    result = summarize(cohort, end - start)
    tokens = [r["scheduled_at"] + t for r in rows if r["ok"] for t in r["token_times_s"]
              if start <= r["scheduled_at"] + t < end]
    width = (end - start) / bins
    counts = [0] * bins
    for t in tokens:
        counts[min(bins - 1, int((t - start) / width))] += 1
    rates = [n / width for n in counts]
    mean = statistics.mean(rates)
    result.update(started_at=start, finished_at=end,
                  output_tokens_per_s=len(tokens) / (end - start), emitted_output_tokens=len(tokens),
                  throughput_definition="Validated output tokens emitted within the fixed interior window",
                  latency_cohort="Requests started within window, including those finishing afterwards",
                  subwindow_seconds=width, subwindow_tokens_per_s=rates,
                  subwindow_cv=statistics.pstdev(rates) / mean if mean else None,
                  last_to_first_subwindow_ratio=rates[-1] / rates[0] if rates[0] else None)
    # Input/completion throughput uses a separate completion-based definition.
    completed = [r for r in rows if r["ok"] and start <= r["finished_at"] < end]
    result["completed_requests_in_window"] = len(completed)
    result["requests_per_s"] = len(completed) / (end - start)
    result["input_tokens_per_s"] = sum(r["input_tokens"] for r in completed) / (end - start)
    return result


def run_steady(urls, config, prompts, output_length, concurrency, sink):
    config = dict(config, record_token_times=True)
    warmup_s = config["steady_warmup_s"]
    window_s = config["steady_window_s"]
    windows = config.get("steady_windows", 3)
    max_warmup_s = config.get("steady_max_warmup_s", warmup_s * 2)
    minimum_per_client = config.get("steady_warmup_completions_per_client", 2)
    rows, completed = [], [0] * concurrency
    lock, stop = threading.Lock(), threading.Event()
    ready = threading.Barrier(concurrency + 1)
    started_mono, started_wall = time.perf_counter(), time.time()
    measurement_start = measurement_end = None
    warmup_completed = None

    def client(index):
        ready.wait()
        serial = 0
        while not stop.is_set():
            prompt = prompts[(index + serial * concurrency) % len(prompts)]
            endpoint = urls[index % len(urls)] if isinstance(urls, list) else urls
            row = stream_request(endpoint, config, prompt, output_length)
            row["client_id"] = index
            with lock:
                rows.append(row)
                completed[index] += int(row["ok"])
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                if not row["ok"]:
                    stop.set()
            serial += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(client, i) for i in range(concurrency)]
        ready.wait()
        try:
            while not stop.wait(.2):
                elapsed = time.perf_counter() - started_mono
                if elapsed >= warmup_s and min(completed) >= minimum_per_client:
                    warmup_completed = completed.copy()
                    if config.get("profile_gpu"):
                        endpoint = urls[0] if isinstance(urls, list) else urls
                        request = urllib.request.Request(endpoint + "/start_profile", data=b"{}",
                            headers={"Content-Type": "application/json"}, method="POST")
                        with urllib.request.urlopen(request, timeout=120) as response:
                            response.read()
                    measurement_start = time.time()
                    measurement_end = measurement_start + window_s * windows
                    print(f"Steady measurement begins after {elapsed:.1f}s; per-client completions {min(completed)}..{max(completed)}", flush=True)
                    stop.wait(window_s * windows)
                    break
                if elapsed >= max_warmup_s:
                    raise TimeoutError("Continuous warmup did not finish enough requests per client")
                for future in futures:
                    if future.done():
                        future.result()
                        raise RuntimeError("A continuous-load client stopped unexpectedly")
        finally:
            stop.set()
        # Finish all in-flight requests; drain emission is outside the windows.
        for future in futures:
            future.result()
    if any(not r["ok"] for r in rows):
        failure = next(r for r in rows if not r["ok"])
        raise RuntimeError(f"Steady-load request failed: {failure.get('error')}")
    if measurement_start is None:
        raise RuntimeError("Steady measurement never began")
    if config.get("profile_gpu"):
        request = urllib.request.Request(endpoint + "/stop_profile", data=b"{}",
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=120) as response:
            response.read()
    results = [window_summary(rows, measurement_start + i * window_s,
                              measurement_start + (i + 1) * window_s) for i in range(windows)]
    for i, result in enumerate(results):
        result.update(window_index=i, continuous_load_started_at=started_wall,
                      warmup_duration_s=measurement_start - started_wall,
                      warmup_completed_requests_per_client=warmup_completed,
                      drained_at=time.time(), total_load_requests=len(rows),
                      all_load_failed_requests=0, record_token_times=True,
                      repeated_windows_are_independent_runs=False)
    return results
