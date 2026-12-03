#!/usr/bin/env bash
# Inkling-2-Mini on DGX Spark — NVFP4 + MXFP8, Balanced strategy.
# Flags copied verbatim from the SGLang cookbook deploy panel (hw=dgx-spark, quant=nvfp4, strategy=balanced).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=4
exec .venv/bin/python -m sglang.launch_server \
  --model-path thinkingmachines/Inkling-2-Mini \
  --tp 1 \
  --ep 1 \
  --attention-backend fa4 \
  --dtype bfloat16 \
  --page-size 128 \
  --mem-fraction-static 0.45 \
  --grammar-backend xgrammar \
  --enable-multimodal \
  --reasoning-parser inkling \
  --tool-call-parser inkling2 \
  --host 0.0.0.0 \
  --port 30000
