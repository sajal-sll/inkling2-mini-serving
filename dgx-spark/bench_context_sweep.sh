#!/usr/bin/env bash
# Throughput vs. input context length against the running SGLang server (launch_server.sh).
# Input lengths 1k..32k, fixed output length, at a couple of concurrency levels.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
OUT=${OUT:-1024}
OUTFILE=${OUTFILE:-raw/bench_context_results.jsonl}
for IN in ${INPUT_LENS:-1024 2048 4096 8192 16384 32768}; do
  for C in ${CONCURRENCY:-1 16}; do
    N=$(( C * 2 )); [ "$N" -lt 4 ] && N=4
    echo "=== input=$IN output=$OUT concurrency=$C num_prompts=$N ==="
    python -m sglang.benchmark.serving \
      --backend sglang --host 127.0.0.1 --port 30000 \
      --dataset-name random --random-input-len "$IN" --random-output-len "$OUT" \
      --random-range-ratio 1.0 \
      --num-prompts "$N" --max-concurrency "$C" --warmup-requests 1 \
      --seed 42 --disable-tqdm --output-file "$OUTFILE"
  done
done
