#!/usr/bin/env bash
# Throughput sweep against the running SGLang server (launch_server.sh).
# Random prompts, fixed 1024 input / 1024 output tokens, several concurrency levels.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
IN=${IN:-1024}; OUT=${OUT:-1024}
OUTFILE=${OUTFILE:-raw/bench_results.jsonl}
for C in ${CONCURRENCY:-1 4 16 64}; do
  N=$(( C * 4 )); [ "$N" -lt 8 ] && N=8
  echo "=== concurrency=$C num_prompts=$N in=$IN out=$OUT ==="
  python -m sglang.benchmark.serving \
    --backend sglang --host 127.0.0.1 --port 30000 \
    --dataset-name random --random-input-len "$IN" --random-output-len "$OUT" \
    --random-range-ratio 1.0 \
    --num-prompts "$N" --max-concurrency "$C" --warmup-requests 2 \
    --seed 42 --disable-tqdm --output-file "$OUTFILE"
done
