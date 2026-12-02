#!/usr/bin/env bash
# Single-request (concurrency 1) sweep over input length with NO prefix-cache reuse:
# the radix cache is flushed before every run, warmup is disabled (a warmup request
# duplicates the first prompt and would be a cache hit), and each length gets its own seed.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
OUT=${OUT:-1024}
OUTFILE=${OUTFILE:-raw/bench_ttft_nocache_results.jsonl}
for IN in ${INPUT_LENS:-1024 2048 4096 8192 16384 32768 65536}; do
  curl -sf -X POST http://127.0.0.1:30000/flush_cache >/dev/null && echo "flushed cache"
  echo "=== input=$IN output=$OUT concurrency=1 num_prompts=4 (no cache reuse) ==="
  python -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --dataset-name random --random-input-len "$IN" --random-output-len "$OUT" \
    --random-range-ratio 1.0 \
    --num-prompts 4 --max-concurrency 1 --warmup-requests 0 \
    --seed $((1000 + IN)) --disable-tqdm --output-file "$OUTFILE"
done
