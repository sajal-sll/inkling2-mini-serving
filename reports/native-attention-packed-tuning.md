# Packed V loads and attention tile tuning

Isolated native-FP8 attention on a single H100 per run. Fixed random seed; identical FP8 KV values, relative biases, batch 2, H24/KV8/D128. The winner keeps the original interleaved KV layout. Four bytes are loaded as uint32 and unpacked by bit operations without a floating-point conversion.

## Screening (short CUDA-graph timings)

| Variant | 8K ms | 32K ms | Status |
|---|---:|---:|---|
| baseline | 6.833 | 97.263 | measured |
| packed | 6.052 | 85.762 | measured |
| transposed-packed | 7.214 | 103.883 | measured |
| m64n64w4 | 8.185 | 122.029 | measured |
| m64n64w8 | 10.680 | 159.394 | measured |
| m128n64w4 | 8.105 | 112.048 | measured |
| m64n128w4 | 8.621 | 126.142 | measured |
| m128n128w8 | 7.161 | 100.281 | measured |
| packed-m64n64w4 | 4.802 | 69.002 | measured |
| transposed-packed-m64n64w4 | 9.727 | 141.336 | measured |

## Sustained comparison

10-second warmup per path; three 10-second measurement windows per path, alternating with BF16 math. Baseline and winner suites run sequentially on the same GPU. Reported times are medians of window means, excluding host dispatch. No V-layout conversion is required by the winner.

| Variant | Context | BF16 ms | FP8 ms | FP8 window range, ms | Relative RMS error |
|---|---:|---:|---:|---|---:|
| baseline | 8192 | 5.538 | 6.736 | 6.736–6.736 | 0.024237 |
| baseline | 32768 | 79.760 | 97.713 | 97.711–97.715 | 0.024540 |
| packed-m64n64w4 | 8192 | 5.544 | 4.744 | 4.744–4.744 | 0.024237 |
| packed-m64n64w4 | 32768 | 79.848 | 69.351 | 69.349–69.352 | 0.024540 |

## Full 32K Nsight Compute capture

| Metric | baseline | packed | packed-m64n64w4 | Unit |
|---|---:|---:|---:|---|
| Profiled kernel duration | 99.602 | 88.3671 | 70.6195 | ms |
| Registers per thread | 242 | 254 | 254 | register/thread |
| Shared memory per block | 66.56 | 66.56 | 41.984 | Kbyte/block |
| Achieved warp occupancy | 12.4996 | 12.4996 | 12.4479 | % |
| Tensor pipeline active | 6.90025 | 7.83286 | 9.66115 | % |
| Eligible warps per scheduler cycle | 0.559549 | 0.682068 | 0.803864 | warp |
| Issue active | 37.2369 | 44.9125 | 57.5844 | % |
| DRAM throughput | 46.9857 | 52.9328 | 66.2081 | Gbyte/s |
| L2 hit rate | 90.3649 | 90.301 | 94.8695 | % |
| L1/TEX throughput | 54.4079 | 49.1133 | 50.1954 | % |
| Shared-store bank conflicts | 5.75671e+09 | 2.46715e+09 | 1.4615e+08 |  |
| Shared-memory load instructions | 4.11189e+08 | 4.11189e+08 | 4.10415e+08 | inst |
| MIO throttle per issued instruction | 1.41461 | 0.504098 | 0.108689 | inst |
| Local spill requests | 0 | 0 | 0 |  |
| Global-load sectors | 2.55937e+09 | 2.55937e+09 | 4.30034e+09 | sector |
| Executed global-load instructions | 2.08415e+08 | 1.57016e+08 | 2.59437e+08 | inst |
| Long-scoreboard stalls per issued instruction | 0.601338 | 0.358844 | 0.302091 | inst |

## Shared-store instruction attribution

| Variant | Store | Static instructions | Excessive wavefronts | Actual / ideal |
|---|---|---:|---:|---:|
| baseline | STS.64 | 8 | 0 | 1.000 |
| baseline | STS.128 | 31 | 0 | 1.000 |
| baseline | STS.U8 | 32 | 5756649472 | 8.000 |
| baseline | STS | 4 | 0 | 1.000 |
| packed | STS.64 | 8 | 0 | 1.000 |
| packed | STS.128 | 31 | 0 | 1.000 |
| packed | STS.U8 | 32 | 2467135488 | 4.000 |
| packed | STS | 4 | 0 | 1.000 |
| packed-m64n64w4 | STS.64 | 10 | 0 | 1.000 |
| packed-m64n64w4 | STS.128 | 35 | 0 | 1.000 |

## Interpretation

Packing alone preserves the global-load sector count and reduces the hot byte stores from eight-way to four-way serialization, with no local spilling. Combining packing with M64/N64/four warps removes STS.U8 instructions entirely: shared stores become STS.64/STS.128, with zero source-attributed excessive wavefronts for those stores. Aggregate shared-store conflicts drop from 5.757 billion to 146.15 million (97.46%); aggregate counters can include conflicts not attributed to individual instructions.

The combined candidate keeps coalesced loading within tiles, but smaller query tiles repeat more KV loading: global-load sectors rise from 2.559 billion to 4.300 billion (68.0%). Despite that increase, profiled runtime improves from 99.60 to 70.62 ms. MIO-throttle stalls per issued instruction fall from 1.415 to 0.109, and local spilling remains zero. This supports reduced shared-memory serialization as a useful intervention.

Registers/thread increase from 242 to 254; this is not an occupancy improvement. Warp occupancy stays near 12.5%. The promising next targets are reducing register pressure and KV reloads while preserving the packed/vectorized staging. The ten-point screen is not an exhaustive optimum search.

The candidate is opt-in in the isolated probe; the production vLLM serving module is unchanged. End-to-end serving benefit remains unmeasured.

## Numerical screening

Candidates must produce finite outputs, relative RMS error below 5% versus BF16 math over the same FP8 cache, and no more than a 5% increase (plus 1e-6 tolerance) in relative RMS or maximum log-sum-exp error versus the native-FP8 baseline. These are experiment screening thresholds, not model-quality acceptance criteria.

The initial run stopped before sustained timing because an absolute 0.01 log-sum-exp error threshold also rejected the unchanged baseline (0.01192 at 8K and 0.01609 at 32K). The completed screen was reused with the explicit baseline-relative regression check above; absolute errors remain in the JSON artifacts. Small validation cases cover one-token decode, 128-query partial prefill at 2K/32K and a 1K sliding window.

## Limits and reproduction

These are synthetic attention-kernel measurements, not model-serving throughput. Relative RMS errors use BF16 math over the same FP8 cache as reference. Unit KV scales; no model-quality or gated/split-decode validation. Warm caches, no independent GPU replication; NCU replay uses uncontrolled clocks/cache and is separate from the unprofiled timings. Stall ratios are per issued instruction, not fractions of wall time.

`modal run --detach modal_profile.py::tune` screens ten variants and validates/times the winner. `modal run --detach modal_profile.py::tune --profile-config configs/profile-packed-attention.json` collects baseline, packed-load-only and combined-candidate counters.

Screen run `466a24b8b77749dbbb31e4ff8fd08f2c`; timing run `29bc8511916e4f4fbfd890ab9c59aa45`; counter run `b001efa440314fabb304fc5bbcb1badd`.
