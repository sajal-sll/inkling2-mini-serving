# Native FP8 attention prototype

Run `a241df8ad3d34e738d6f54b15878a2ac` on one NVIDIA H100 80GB HBM3.

An isolated copy of the pinned vLLM Hopper attention kernel quantizes Q per row to E4M3, reads existing E4M3 K/V directly, and quantizes the unnormalized softmax tile with a fixed 448 multiplier for the PV product. Scores, relative bias, softmax reductions, and accumulation remain FP32. The baseline reads the same quantized cache and computes using BF16 operands. Model serving is unchanged.

Compiled PTX contains `wgmma.mma_async...f32.e4m3.e4m3`, verifying native FP8 matrix arithmetic.

| Query tokens | KV tokens | Window | Baseline ms | FP8 ms | Speedup | Relative RMS error |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 0 | 0.03987 | 0.03943 | 1.011x | 2.65% |
| 128 | 2048 | 0 | 0.12269 | 0.14382 | 0.853x | 2.72% |
| 128 | 32768 | 0 | 1.89950 | 2.24655 | 0.846x | 2.64% |
| 128 | 32768 | 1024 | 0.07846 | 0.08662 | 0.906x | 2.70% |

Batch 2, 24 query heads, 8 KV heads, head dimension 128. Randomized page tables and synthetic random inputs; one split. The 128-token cases are chunked-prefill shapes, not full-sequence prefills. Timings are median of five CUDA-event measurements, each replaying a graph of 20 calls after warmup. Baseline is measured before candidate; no robust speedup claim follows from the 1% difference in the decode case.

This establishes feasibility, not production readiness. It does not validate gated/split decode, non-unit KV scaling, outliers, end-to-end quality, or sustained serving. Relative RMS error is measured against the same quantized KV baseline and excludes the original KV quantization error. Kernel tuning must address layouts, tiling, conversion overhead, and scheduling before integration; timing alone does not attribute the slowdown.

Raw results: [native-fp8-attention-probe.json](native-fp8-attention-probe.json).

Follow-up: [sustained full 8K/32K results](h100-performance-analysis.md) and
[Nsight hardware-counter analysis](native-attention-counters.md) are complete.
