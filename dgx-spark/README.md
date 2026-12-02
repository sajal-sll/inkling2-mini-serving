# Inkling 2 Mini on DGX Spark (GB10)

This directory is a separate experiment from the H100 work in the repository root. It
runs Inkling-2-Mini locally on a single NVIDIA DGX Spark with SGLang (not vLLM, not
Modal), using the SGLang cookbook's DGX Spark recipe: NVFP4 + MXFP8, Balanced strategy.
Nothing here shares code, configs or results with the H100 harness.

Results are in [RESULTS.md](RESULTS.md).

## Hardware and software

- 1× NVIDIA GB10 (DGX Spark), 121 GB unified memory, driver 580.173.02, CUDA 13.0
- SGLang built from PR #51926 (`0.5.6.post3.dev15594+gffc106df9`), torch 2.14.1+cu130
- Model: `thinkingmachines/Inkling-2-Mini`, snapshot `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`

## Files

| File | Purpose |
|---|---|
| `launch_server.sh` | Starts the SGLang server on port 30000 with the cookbook flags (hw=dgx-spark, quant=nvfp4, strategy=balanced) |
| `bench_throughput.sh` | 1k in / 1k out sweep over concurrency 1, 4, 16, 64 |
| `bench_context_sweep.sh` | Input length 1k–32k (64k via `INPUT_LENS`) at concurrency 1 and 16 |
| `bench_ttft_nocache.sh` | Single-user sweep with the prefix cache flushed before each length (cache-free TTFT) |
| `RESULTS.md` | Summary tables, including the GSM8K accuracy check |
| `raw/` | Unedited logs and `sglang.benchmark.serving` JSONL output from the runs in RESULTS.md |

## Reproduce

Run from this directory. The scripts expect a `.venv` here (ignored by Git).

```bash
cd dgx-spark
uv venv .venv --python 3.12 --managed-python
# Building sglang from source needs a Rust toolchain (rustup) and CUDA at /usr/local/cuda.
MAX_JOBS=4 uv pip install --python .venv/bin/python \
  'git+https://github.com/sgl-project/sglang.git@refs/pull/51926/head#subdirectory=python' \
  sgl-eval "huggingface_hub[hf_xet]"
.venv/bin/hf download thinkingmachines/Inkling-2-Mini

./launch_server.sh            # in one terminal; wait until the server is ready

# in another terminal
.venv/bin/sgl-eval run gsm8k --base-url http://localhost:30000/v1 \
  --num-examples 1319 --temperature 0 --max-tokens 8192 --num-threads 64
./bench_throughput.sh
./bench_context_sweep.sh
INPUT_LENS=65536 CONCURRENCY="1 8" ./bench_context_sweep.sh
./bench_ttft_nocache.sh
```

The benchmark scripts append to the JSONL files in `raw/` by default; set `OUTFILE` to
write elsewhere.

## Caveat

The single-user rows of `bench_context_sweep.sh` are biased by prefix-cache reuse (same
seed across runs and a warmup request that repeats the first prompt). Use the cache-free
table from `bench_ttft_nocache.sh` for single-user TTFT. RESULTS.md explains the correction.
