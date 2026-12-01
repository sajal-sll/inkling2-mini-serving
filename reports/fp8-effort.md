# FP8 effort: implementation and results guide

This bundle contains the serving benchmark harness, experimental precision integrations, isolated native-FP8 attention kernels, GPU profiling tools, configurations, and compact result artifacts. It targets the pinned Inkling-2-Mini checkpoint on Modal `H100!` (no H200 substitution).

## Three different precision experiments

1. **FP8 KV cache in serving:** changes cache storage precision while retaining the checkpoint's mixed weight quantization. It is not an all-FP8 model. See [steady serving results](vllm-steady-state.md) and [phase/MFU analysis](h100-performance-analysis.md).
2. **FA4/SGLang integration experiments:** prototype attention dispatch and cache compatibility changes. See [FA4 prototype](fa4-prototype.md) and [weight-format investigation](fp8-weights-investigation.md).
3. **Native-FP8 attention arithmetic:** isolated copies of the pinned vLLM Hopper kernel with FP8 QK/PV matrix operands, relative bias, paged KV, and FP32 accumulation. These do not modify the serving module. See [packed-load tuning](native-attention-packed-tuning.md) and [expanded optimization suite](attention-optimization-suite.md).

No end-to-end serving speedup should be inferred directly from an isolated attention-kernel speedup.

## Established native-attention results

Batch 2, H24/KV8, head dimension 128, full causal prefill; identical FP8 KV values. Warmed CUDA graphs, three measurement windows per path on one H100:

| Context | Original native FP8 | Packed loads + M64/N64/four warps | BF16-math control |
|---|---:|---:|---:|
| 8K | 6.736 ms | 4.744 ms | 5.544 ms |
| 32K | 97.713 ms | 69.351 ms | 79.848 ms |

The packed/tiled candidate is about 1.41× faster than original native FP8. Shared-store bank conflicts fell 97.46%; scalar byte stores disappeared, and there were no local register spills. Numerical error statistics remained unchanged. Occupancy remained near 12.5%, and global-load sectors increased 68% because smaller query tiles reload more KV data.

A prior [transposed-cache candidate](native-attention-v-layout.md) was rejected: it reduced conflicts but increased global traffic and spilled registers, making full-prefill runtime over twice as slow. Negative results are retained.

The expanded suite tests larger tiles, pipeline stages, register lifetimes, interior/boundary specialization, gated split-K decode, TMA descriptors, and automatic warp specialization. Its outcomes and compiler failures are recorded separately in [the suite report](attention-optimization-suite.md).

All three expanded campaigns completed. Interior-tile specialization reduced sustained prefill from **4.805 to 3.895 ms at 8K** and **70.298 to 54.263 ms at 32K** on the same H100, with unchanged numerical error statistics. The 27-point tile/stage screen retained the existing control. TMA did not improve performance, and automatic warp specialization hit compiler failures. At batch 64, split-16 decode improved 32K by 5.1% but made 2K slower; that selected small-tile path uses FP16 MMA after FP8 conversion. There is no single winning decode policy across these workloads.

## Code map

| File | Purpose |
|---|---|
| `inkling_bench/fp8_attention_probe.py` | Build isolated native-FP8 candidates; validate, time, and verify generated instructions |
| `inkling_bench/attention_variants.py` | Guarded source transformations for register scheduling, interior tiles, TMA, and warp specialization |
| `inkling_bench/kernel_steady.py` | Warmup, alternating repeated measurement windows, and GPU telemetry |
| `modal_profile.py` | Pinned H100 image, Nsight Compute captures, initial tuning and V-layout experiments |
| `modal_experiments.py` | Expanded prefill/decode/structural screens, isolated compiler processes, finalist validation and sustained timing |
| `analysis/tuning_report.py` | Packed-load timings, counters, and instruction-level store attribution |
| `analysis/optimization_suite_report.py` | Expanded suite results and counter summaries |
| `modal_app.py`, `inkling_bench/steady.py` | Model-serving orchestration and steady-state load generation |

The probe reads the pinned vLLM source inside the GPU image, checks exact replacement anchors, and writes the generated candidate source and SHA-256 into each run's artifacts. A change in upstream source must be reviewed if those checks fail.

## Reproduce

Install the local launcher with `uv sync` and authenticate your Modal account. The account needs a volume named `inkling2-mini-benchmark`; create it with `uv run modal volume create inkling2-mini-benchmark` if absent. GPU images contain the runtime dependencies; local CUDA is unnecessary.

```sh
# Initial packed-load and tile comparison
uv run modal run --detach modal_profile.py::tune
uv run modal run --detach modal_profile.py::tune --profile-config configs/profile-packed-attention.json

# Expanded optimization families (each command allocates one H100)
uv run modal run --detach modal_experiments.py --group prefill
uv run modal run --detach modal_experiments.py --group structure
uv run modal run --detach modal_experiments.py --group decode

# Interior-tile and TMA hardware counters
uv run modal run --detach modal_profile.py::tune --profile-config configs/profile-interior-attention.json

# Download durable artifacts; use the ID printed by the launcher
uv run python -m inkling_bench.collect RUN_ID --full
uv run python -m unittest discover -s tests -v
```

Raw Nsight reports, PTX/compiler IR, generated kernel sources, logs, and detailed manifests are stored under `results/<run-id>` on the Modal volume. They are not committed to Git. Compact JSON/CSV summaries and reports are committed. Historical raw artifacts require access to the original Modal account; the scripts can create independent runs in another account. Model weights, credentials, and downloaded datasets are not bundled.

## Interpretation and remaining work

- Numerical checks use synthetic inputs and unit KV scales. Prefill references run BF16 math over the same quantized cache. Relative RMS error around 2.4–2.7% is not a model-quality certification.
- Small decode tiles can compile to FP16 MMA after FP8 conversion. The suite records the emitted instruction types and distinguishes these from native FP8 arithmetic.
- Decode timing includes gated output and split merging. Split-K gains must not be attributed solely to precision; the experimental control is single-split, not the production dispatch policy.
- CUDA-graph timing excludes Python dispatch and any one-time cache-layout conversion. NCU replay timing is separate from sustained timing.
- Automatic warp-specialization compilation failures are not GPU speed measurements. Manual producer/consumer scheduling remains a separate implementation task.
- Next integration work: real model activations and quality checks, non-unit cache scales, dispatch selection, and end-to-end serving throughput/latency measurements.
