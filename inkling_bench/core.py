"""Dependency-free workload validation, streaming client and aggregation."""
import concurrent.futures
import json
import math
import random
import time
import urllib.request


def validate(config):
    if config.get("gpu_count", 1) not in (1, 2):
        raise ValueError("This harness supports one or two H100s")
    if config.get("strategy", "tensor_parallel") not in ("tensor_parallel", "replicas"):
        raise ValueError("Unsupported serving strategy")
    for key in ("input_lengths", "output_lengths", "concurrencies"):
        if not config[key] or any(type(n) is not int or n < 1 for n in config[key]):
            raise ValueError(f"{key} must contain positive integers")
    for key in ("requests", "repeats", "run_timeout_s", "request_timeout_s"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    measured = config.get("measure_input_lengths", config["input_lengths"])
    if not measured or not set(measured).issubset(config["input_lengths"]):
        raise ValueError("Measured input lengths must be a nonempty subset of prepared lengths")
    if max(measured) + max(config["output_lengths"]) > config["max_model_len"]:
        raise ValueError("Input plus output exceeds configured context")
    if max(config["concurrencies"]) > config.get("measurement_requests", config["requests"]):
        raise ValueError("Need at least one request per concurrent client")
    if not 0 < config["gpu_memory_utilization"] < 1:
        raise ValueError("GPU memory utilization must be between zero and one")
    if config.get("arrival_rate", 0) < 0:
        raise ValueError("Arrival rate must be nonnegative")
    if any(rate < 0 for rate in config.get("arrival_rates", [])):
        raise ValueError("Arrival rates must be nonnegative")
    if config.get("steady_state"):
        if config.get("request_api") != "completions" or config.get("screening"):
            raise ValueError("Steady state requires completions and screening disabled")
        for key in ("steady_warmup_s", "steady_window_s", "steady_windows"):
            if config.get(key, 0) <= 0:
                raise ValueError(f"{key} must be positive")
        if config.get("steady_max_warmup_s", 2 * config["steady_warmup_s"]) < config["steady_warmup_s"]:
            raise ValueError("Maximum warmup must cover minimum warmup")


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def summarize(rows, elapsed):
    good = [r for r in rows if r.get("ok")]
    result = {"requests": len(rows), "successful_requests": len(good),
              "failed_requests": len(rows) - len(good), "elapsed_s": elapsed,
              "requests_per_s": len(good) / elapsed,
              "output_tokens_per_s": sum(r["output_tokens"] for r in good) / elapsed,
              "input_tokens_per_s": sum(r["input_tokens"] for r in good) / elapsed}
    for key in ("ttft_s", "latency_s", "tpot_s", "client_queue_s"):
        values = [r[key] for r in good if r.get(key) is not None]
        for label, q in (("p50", .5), ("p95", .95), ("p99", .99)):
            result[f"{key}_{label}"] = percentile(values, q)
    result["tail_sample_warning"] = len(good) < 1000
    return result


def stream_request(base_url, config, prompt, output_length, scheduled=None):
    started = time.perf_counter()
    scheduled = started if scheduled is None else scheduled
    row = {"sample_id": prompt["sample_id"], "ok": False,
           "client_queue_s": started - scheduled, "requested_output_tokens": output_length,
           "scheduled_at": time.time() - (started - scheduled)}
    payload = {"model": config["model"], "messages": prompt["messages"],
               "max_tokens": output_length, "temperature": config["temperature"],
               "seed": config["seed"], "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    if "reasoning_effort" in config:
        payload["reasoning_effort"] = config["reasoning_effort"]
    endpoint = "/v1/chat/completions"
    if config.get("request_api") == "completions":
        endpoint = "/v1/completions"
        payload.pop("messages")
        payload.pop("reasoning_effort", None)
        payload["prompt"] = prompt["input_ids"]
    if config.get("record_token_times"):
        if config.get("request_api") != "completions":
            raise ValueError("Token accounting requires the completions API")
        payload["logprobs"] = 1
    first = last = None
    events, usage, preview = [], None, ""
    token_times = []
    try:
        request = urllib.request.Request(base_url + endpoint,
                                         json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        done = False
        with urllib.request.urlopen(request, timeout=config["request_timeout_s"]) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    if config.get("record_token_times"):
                        scores = (choice.get("logprobs") or {}).get("token_logprobs", [])
                        token_times.extend([time.perf_counter() - scheduled] * len(scores))
                    delta = choice.get("delta", {})
                    content = (choice.get("text") or "") + "".join(delta.get(k) or "" for k in ("content", "reasoning", "reasoning_content"))
                    if content:
                        now = time.perf_counter()
                        first = now if first is None else first
                        last = now
                        events.append(now - scheduled)
                        preview = (preview + content)[:512]
        if not done or not usage or first is None:
            raise RuntimeError("Incomplete stream, no generated text, or missing token usage")
        if usage["prompt_tokens"] != prompt["input_tokens"]:
            raise RuntimeError(f"Server prompt count {usage['prompt_tokens']} differs from prepared {prompt['input_tokens']}")
        n = usage["completion_tokens"]
        if n != output_length:
            raise RuntimeError(f"Expected {output_length} output tokens, got {n}")
        if config.get("record_token_times") and len(token_times) != n:
            raise RuntimeError(f"Stream accounted for {len(token_times)} tokens, usage reports {n}")
        row.update(ok=True, input_tokens=usage["prompt_tokens"], output_tokens=n,
                   ttft_s=first - scheduled, tpot_s=(last - first) / (n - 1) if n > 1 else None,
                   stream_event_times_s=events, preview=preview)
        if config.get("record_token_times"):
            row["token_times_s"] = token_times
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_s"] = time.perf_counter() - scheduled
    row["finished_at"] = time.time()
    return row


def run_cell(base_url, config, prompts, output_length, concurrency, sink):
    """Bounded clients; optional Poisson arrivals retain client-side queue delay."""
    rng = random.Random(config["seed"])
    started = time.perf_counter()
    started_at = time.time()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = []
        scheduled = started
        for i in range(config["requests"]):
            if config.get("arrival_rate", 0):
                if i:
                    scheduled += rng.expovariate(config["arrival_rate"])
                time.sleep(max(0, scheduled - time.perf_counter()))
                arrival = scheduled
            else:
                arrival = None  # closed-loop: begins when a client becomes free
            endpoint = base_url[i % len(base_url)] if isinstance(base_url, list) else base_url
            futures.append(pool.submit(stream_request, endpoint, config, prompts[i % len(prompts)],
                                       output_length, arrival))
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            rows.append(row)
    result = summarize(rows, time.perf_counter() - started)
    successful = sorted((row for row in rows if row["ok"]), key=lambda row: row["scheduled_at"])
    quarter = max(1, len(successful) // 4)
    result["latency_first_quarter_p50"] = percentile([row["latency_s"] for row in successful[:quarter]], .5)
    result["latency_last_quarter_p50"] = percentile([row["latency_s"] for row in successful[-quarter:]], .5)
    result["target_arrival_rate"] = config.get("arrival_rate", 0)
    result.update(started_at=started_at, finished_at=time.time())
    return result
