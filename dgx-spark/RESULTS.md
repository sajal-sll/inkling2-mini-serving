# Inkling-2-Mini on DGX Spark — SGLang, NVFP4, Balanced recipe

Date: 2026-12-01. Hardware: 1× NVIDIA GB10 (DGX Spark), 121 GB unified memory, driver 580.173.02, CUDA 13.0.
Software: sglang `0.5.6.post3.dev15594+gffc106df9` (PR #51926, pip install in `.venv`, not the Docker image), torch 2.14.1+cu130.
Launch: `launch_server.sh` (flags copied from the cookbook deploy panel, hw=dgx-spark / quant=nvfp4 / strategy=balanced).

## Accuracy (the cookbook's published number)

`sgl-eval run gsm8k --num-examples 1319 --temperature 0 --max-tokens 8192 --num-threads 64`

| | GSM8K |
|---|---|
| Cookbook (DGX Spark, nvfp4, balanced) | 93.56% |
| This machine | **93.56%** |

## Throughput vs concurrency (1k in / 1k out) — `bench_throughput.sh`

| Concurrency | Output tok/s | Total tok/s | Median TTFT | Median TPOT | Per-user tok/s |
|---|---|---|---|---|---|
| 1 | 36.3 | 72.6 | 0.36 s | 27.2 ms | 36.7 |
| 4 | 78.8 | 157.6 | 1.15 s | 49.9 ms | 20.0 |
| 16 | 150.2 | 300.3 | 2.70 s | 103.4 ms | 9.7 |
| 64 | 210.0 | 419.9 | 50.3 s | 203.4 ms | 4.9 |

## Throughput vs input length (1k out) — `bench_context_sweep.sh`

| Input | Conc. | Output tok/s | Total tok/s | Median TTFT | Median TPOT | Per-user tok/s |
|---|---|---|---|---|---|---|
| 1k | 1 | 35.6 | 71.3 | 0.36 s | 27.7 ms | 36.1 |
| 1k | 16 | 139.3 | 278.6 | 2.78 s | 112.2 ms | 8.9 |
| 2k | 1 | 34.9 | 104.5 | 0.29 s | 28.4 ms | 35.2 |
| 2k | 16 | 145.7 | 437.0 | 4.61 s | 105.8 ms | 9.5 |
| 4k | 1 | 34.5 | 172.7 | 0.56 s | 28.4 ms | 35.2 |
| 4k | 16 | 126.9 | 634.3 | 9.85 s | 117.1 ms | 8.5 |
| 8k | 1 | 30.6 | 275.4 | 2.47 s | 30.6 ms | 32.7 |
| 8k | 16 | 106.6 | 959.6 | 17.7 s | 132.8 ms | 7.5 |
| 16k | 1 | 27.5 | 468.2 | 5.09 s | 31.9 ms | 31.3 |
| 16k | 16 | 79.6 | 1353.1 | 37.8 s | 164.2 ms | 6.1 |
| 32k | 1 | 24.2 | 799.1 | 10.3 s | 33.1 ms | 30.2 |
| 32k | 16 | 51.6 | 1702.9 | 78.7 s | 233.5 ms | 4.3 |
| 64k | 1 | 18.7 | 1213.4 | 21.7 s | 36.9 ms | 27.1 |
| 64k | 8* | 27.2 | 1770.4 | 87.6 s | 208.3 ms | 4.8 |

\* 64k uses concurrency 8 instead of 16: 16 × ~66.5k tokens exceeds the 629,760-token KV pool, so only ~9 requests could run at once.
64k rows come from `raw/bench_context_64k.log` (`INPUT_LENS=65536 CONCURRENCY="1 8" ./bench_context_sweep.sh`).

Notes:
- The cookbook publishes no throughput numbers for DGX Spark; these have no official reference.
- Total tok/s includes input tokens, so it rises with prompt length even as generation slows.
- CORRECTION: the single-user rows above (2k and 4k especially) are biased by prefix-cache reuse (same seed across runs +
  warmup duplicating the first prompt). The earlier "prefill drops from ~7k to ~3.2k tok/s above 8k" claim was an artifact.
  Use the cache-free table below for single-user TTFT.
- Concurrency is capped by the 62,976-token sliding-window KV pool (99–100% used at concurrency 64; only 35–45 requests running).
- Raw outputs: `raw/gsm8k.log`, `raw/bench.log`, `raw/bench_context.log`, `raw/bench_results.jsonl`, `raw/bench_context_results.jsonl`.

## Single user, cache-free (E4) — `bench_ttft_nocache.sh`

Radix cache flushed before each length, no warmup, distinct seed per length; 4 requests, 1024 output tokens.

| Input | Output tok/s | Total tok/s | Median TTFT | Prefill rate | Median TPOT | Per-user tok/s |
|---|---|---|---|---|---|---|
| 1k | 36.2 | 72.4 | 0.37 s | 2.7k tok/s | 27.3 ms | 36.7 |
| 2k | 35.5 | 106.5 | 0.65 s | 3.2k tok/s | 27.5 ms | 36.4 |
| 4k | 34.4 | 171.9 | 1.19 s | 3.4k tok/s | 28.0 ms | 35.7 |
| 8k | 32.9 | 295.8 | 2.28 s | 3.6k tok/s | 28.2 ms | 35.4 |
| 16k | 29.5 | 502.1 | 4.69 s | 3.5k tok/s | 29.3 ms | 34.1 |
| 32k | 24.3 | 802.6 | 9.87 s | 3.3k tok/s | 31.5 ms | 31.7 |
| 64k | 17.6 | 1140.7 | 21.70 s | 3.0k tok/s | 35.8 ms | 27.9 |
