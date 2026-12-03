# FP8 Attention and Serving Optimization for Inkling 2 Mini on H100

## Abstract

This study investigates the performance and integration requirements of FP8 inference for Inkling-2-Mini on NVIDIA H100 GPUs rented through Modal. The motivation was a gap between hardware support for FP8 and the precision paths available to this model in the pinned serving implementations. In particular, stock SGLang did not support the desired FP8 KV-cache configuration for the model's 128-dimensional Hopper attention path, and neither backend exposed a verified switch to turn the released mixed-precision checkpoint into an entirely FP8 model. We therefore investigated cache compatibility, native FP8 attention arithmetic, and integration into full-model serving as separate interventions.

An experimental SGLang/FA4 adapter enabled FP8 cache storage but computed attention after conversion to FP16; it reduced throughput by 4.6–14.9% in the tested screening workloads. A separate vLLM implementation introduced native FP8 attention matrix products. Its initial implementation was slower than BF16 attention math. Profiling identified severe shared-memory serialization in V staging. Packed loads and tile tuning improved sustained kernel throughput by approximately 41–42%; interior-tile specialization supplied a further 23–30% improvement against its contemporaneous control. The resulting kernel was 44.2% faster than BF16 math at 8K and 49.1% faster at 32K in isolated full-prefill tests. Integrating the selected kernel into eligible vLLM prefill calls improved aggregate output throughput by 7.3% at 32K/concurrency 16 and 5.0% at concurrency 64, with approximately unchanged performance at 2K and 8K. Expert computation and dedicated decode attention were unchanged. These results demonstrate a useful but bounded serving improvement, rather than an all-FP8 model or a proportional translation of isolated kernel speedup into application throughput.

## 1 Motivation and precision scope

### 1.1 Why the stock serving path was insufficient

The pinned SGLang integration rejected the desired FP8 KV-cache path for Inkling's attention head dimension of 128. Its supported configuration and implementation guards could not simply be interpreted as proof that the H100 hardware was incapable of the operation. The investigation consequently proceeded from an explicit dequantization reference, to a fused cache-conversion implementation, and finally to native FP8 matrix products in a separate vLLM Hopper kernel. The SGLang work established compatibility and numerical reference behavior; the later vLLM work addressed arithmetic throughput. These are distinct backend implementations, not a single SGLang patch that produced the final serving result. [1–3]

The objective was to expand FP8 use across the attention serving path. However, describing the achieved system as “mostly FP8 serving” would imply a measured fraction of FP8 arithmetic that this study does not establish. The precise result is **mixed-precision serving with FP8 KV storage and native FP8 arithmetic for eligible prefill attention**.

### 1.2 Checkpoint precision versus execution precision

The released checkpoint already stores expert weights in mixed quantized formats: NVFP4 in layers 0–19 and MXFP8 in layers 20–23; other tensors include BF16/FP32. On Hopper, the pinned vLLM expert path uses Humming indexed/grouped GEMMs with BF16 activations and the checkpoint's quantized weight schemas. SGLang uses its model-specific Marlin path and activation-quantization handling. Weight format does not by itself establish the Tensor Core instruction type. This study did not convert expert weights or verify an all-FP8 expert arithmetic path. [2]

Three experimental meanings of “FP8” must therefore remain separate:

| Experiment | Changed | Held constant or outside scope |
|---|---|---|
| FP8 KV storage | Cache element format and compatible attention dispatch | Released weights; no claim of native FP8 matrix products |
| Native FP8 attention | QK and probability–V matrix operands in eligible attention kernels | Expert implementation and checkpoint; FP32 softmax/accumulation retained |
| Integrated optimized attention | Runtime dispatch to the optimized prefill kernel | Dedicated gated/split decode and unsupported attention shapes |

The latest BF16-attention control and FP8-attention candidate both read FP8 KV storage. Neither is an all-BF16 model. A separate earlier experiment compared BF16 and FP8 **cache storage**.

## 2 Experimental design

### 2.1 Hardware and software

Each reported performance cell used one H100 80GB. Modal's `H100!` selection excluded automatic H200 substitution. Campaigns could execute concurrently on separate GPUs; the measurements below are not tensor-parallel or multi-GPU aggregate rates. The model revision, dataset revision, image digests, exact configurations, prompts, source-patch hashes, and hardware records were retained in the experiment artifacts.

| Artifact | Pinned identifier |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini` |
| Model revision | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` |
| C4 revision | `1588ec454efa1a09f29cd18ddd04fe05fc8653a2` |
| vLLM image digest | `sha256:8d9ecb2413bc35d32ab21e5369aa989d1833803ab88811ba1a9e7e81070de5a0` |
| SGLang image digest | `sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de` |

### 2.2 Kernel measurements

Full-prefill microbenchmarks used batch size 2, 24 query heads, 8 KV heads, head dimension 128, relative bias, and identical FP8 KV values. Cache page mappings were randomized. The BF16 reference dequantized the same cache values for attention arithmetic. Sustained measurements used 10 seconds of warmup and three 10-second windows per path, with alternating reference/candidate ordering and warmed CUDA graphs. Timings exclude host dispatch and any explicitly excluded cache-layout conversion. These are repeated measurements of warm synthetic inputs, not independent workload replicas. [4–6]

### 2.3 End-to-end measurements

The final vLLM campaign used identical prepared C4 token-ID prompts, fixed 512-token outputs, temperature zero, and seed 42. Prefix caching and speculative decoding were disabled; CUDA graphs were enabled. Maximum model length was 33,280, the scheduler's batch-token budget was 8,192, maximum sequences was 64, and GPU memory utilization was configured to 0.9. Each paired configuration differed only in the native-attention opt-in flag. All 132 prepared prompt hashes matched within each pair. [7]

Warmup required at least 180 seconds at 2K/8K or 300 seconds at 32K, and at least two completed responses per client. Three consecutive 300-second measurement windows followed. Primary throughput is the number of emitted output tokens divided by the complete 900-second measured interval, including tokens from requests crossing window boundaries. Failed requests invalidate a run. Latency is the median of the three window p95 values, not a pooled p95.

The 2K native worker experienced a platform restart. Its interrupted attempt was excluded; the final report requires all measured windows to match the final attempt identifier and to follow a new completed warmup. No failed measured requests or measured preemptions occurred in the eight final cells.

### 2.4 Profiling and attribution

Torch traces attribute kernel durations to expert GEMMs, attention, routing/activation, dense GEMMs, normalization, and other phases. GPU activity uses an interval union, while phase shares use summed kernel durations. Nsight Compute profiles isolated kernels for memory transactions, instruction counts, register usage, occupancy, and stalls. Instrumented timing is kept separate from unprofiled serving throughput. KV reads, conversion, and arithmetic overlap inside fused kernels; their individual elapsed-time shares cannot be reconstructed by adding hardware-counter percentages.

## 3 Integration patches

### 3.1 SGLang and FA4 cache compatibility

The experimental adapter first constructed an explicit reference: dequantize FP8 cache pages into BF16 and invoke the existing attention implementation. This was a correctness aid, not a performance candidate, because full cache-buffer conversion creates temporary storage and additional work.

The fused implementation instantiated the Hopper FP8 staging/conversion algorithm for head dimension 128, allowed FP32 output, and represented Inkling relative bias through an existing score-modifier callback. It retained guards for unsupported cache layouts, staged relative bias, and formats. The adapter disabled compact decode, used one KV split, and disabled packed GQA on the wrapper path; the matched custom BF16 control used the same restrictions. The normal projection and gate/sink path remained active. The fused path narrowed queries and converted cache operands to FP16 for computation: it did **not** introduce native FP8 matrix products. [1]

Tests covered randomized page tables and tails, mixed KV lengths, causal and sliding-window attention, decode and chunked prefill, GQA, and non-unit per-request/per-head scales. The largest fused-versus-reference absolute output error across four probe cases was 0.000334. Full-model experiments used default unit scales, so the non-unit synthetic checks do not establish calibrated full-model quality.

### 3.2 vLLM FP8 cache opt-in

The vLLM adapter extends the pinned Inkling dtype guard to accept `fp8` and `fp8_e4m3` on SM90, enabling the existing cache read/decode machinery. It checks an exact source anchor and records pre- and post-patch SHA-256 hashes. This is an opt-in source overlay inside disposable workers, not an upstream stock configuration. The prototype supports unit cache scales; calibrated KV scales are outside its supported scope. [3]

### 3.3 Native FP8 arithmetic

The shared source generator transforms the pinned Hopper attention implementation. Query rows are scaled by their maximum absolute value divided by 448, bounded away from zero, and cast to E4M3. Keys and values remain FP8 operands. Query scaling is restored in the score calculation. Softmax is evaluated in FP32; its probability operand is multiplied by 448 before an FP8 cast, with reciprocal scaling applied after the probability–V product. Accumulation remains FP32. Thus “native FP8” refers to the matrix operands and verified MMA instructions, not every intermediate or operation. [3]

The same generator is used for isolated tuning and serving. Its selected generated source, before the serving symbol rename, has SHA-256 `c18ce2a8ca9abeaf978cc5354faacc0daa20e8ce69d624a60b22912448453795`. This connects the integrated candidate to the previously measured kernel rather than maintaining an independently edited serving copy.

### 3.4 Guarded serving dispatch and auditing

The serving adapter selects the optimized kernel only when both caches are E4M3, the output mode is unsplit `MODE_OUT_LSE`, maximum query length is at least 128, relative logits are present, head dimension is 128, GQA ratio is 3, and K/V layouts have identical strides and contiguous head dimensions. Other calls retain the pinned implementation. Mixed batches can include one-token queries; dedicated gated/split decode is unchanged.

Native kernels use a distinct symbol and a dedicated Triton cache. The worker records compiled PTX hashes and FP8 MMA instructions. A separate serving trace demonstrates execution of the named kernel, rather than compilation alone. Dispatch tests cover argument preservation and fallbacks for unsupported modes, shapes, types, and layouts. The runtime rejects the native flag unless the experimental FP8-cache adapter is enabled. [3,7,8]

## 4 Kernel optimization results

### 4.1 Initial bottleneck

The first native-FP8 arithmetic implementation was slower than BF16 math: approximately 6.74 versus 5.54 ms at 8K and 97.8 versus 80.1 ms at 32K. Nsight instruction attribution identified 32 static byte-store instructions in V staging with eight actual shared-memory wavefronts per ideal wavefront. Their excessive wavefront counts explained virtually all of approximately 5.76 billion aggregate shared-store conflicts in the full-32K capture. Both implementations had approximately 12.5% occupancy; the initial FP8 kernel did not suffer local register spills. This evidence motivated changing operand staging rather than assuming a compute-peak advantage would automatically improve execution. [4,9]

### 4.2 Packed V loads and tile selection

Loading four contiguous FP8 bytes as a `uint32` and unpacking their bit patterns in registers preserved the original cache layout and exact stored values. Packing alone reduced the hot byte-store serialization from eight-way to four-way. Short screening measurements showed approximately 13% higher kernel throughput.

Combining packing with 64×64 query/key tiles and four warps removed the problematic byte-store instructions. Aggregate shared-store conflicts fell 97.46%, from 5.757 billion to 146 million, with no local spilling. Sustained performance improved by 42.0% at 8K and 40.9% at 32K relative to the initial FP8 prototype. The gain was not an occupancy improvement: register count increased from 242 to 254 and occupancy remained near 12.5%. Smaller query tiles increased global-load sectors by 68%, but reduced shared-memory serialization enough to improve elapsed time. [5]

### 4.3 Interior tiles and register lifetimes

Interior-tile specialization identifies blocks wholly inside the valid causal/sliding-window region. It skips unnecessary boundary masking and relative-bias work when the tile is outside the finite relative-bias extent, while retaining the general path for boundary tiles. The selected variant also delayed V pointer construction and moved accumulator rescaling earlier. Those lifetime changes alone were approximately neutral; the evidence attributes the material gain to interior specialization rather than establishing an additional independent lifetime benefit.

Compared with the packed/tiled control in the same campaign, the selected implementation improved throughput by 23.3% at 8K and 29.6% at 32K. Executed warp instructions fell 24.8%, from 38.88 to 29.26 billion. Registers and occupancy remained approximately unchanged, and aggregate shared-store conflicts increased somewhat. This second gain is therefore associated with reduced instruction work, not another reduction in conflicts. [6]

| Sustained intervention | 8K before → after, ms | 8K throughput gain | 32K before → after, ms | 32K throughput gain |
|---|---:|---:|---:|---:|
| Packed loads plus tile tuning | 6.736 → 4.744 | 42.0% | 97.713 → 69.351 | 40.9% |
| Interior specialization with lifetime changes | 4.805 → 3.895 | 23.3% | 70.298 → 54.263 | 29.6% |
| Final candidate versus BF16 math | 5.616 → 3.895 | 44.2% | 80.912 → 54.263 | 49.1% |

Each row uses its own paired measurements. Small differences between the first row's endpoint and the second row's control arise from separate campaigns; the rows should not be treated as one uninterrupted timing sequence. Throughput gain is `before_time / after_time − 1`, not the percentage reduction in latency.

### 4.4 Negative and workload-specific results

| Intervention | Evidence | Interpretation |
|---|---|---|
| Transposed V cache | 8K: 6.743 → 15.732 ms; 32K: 97.779 → 236.288 ms | Rejected. Conflicts decreased, but global-load sectors rose 11.26× and register spilling appeared. Cache conversion cost was excluded. |
| Expanded tile/stage sweep | 27 configurations; retained 64×64, four warps, two stages | Larger tiles and deeper pipelines did not improve the tested prefill workload. |
| Register lifetimes alone | Approximately neutral | No separately demonstrated sustained gain. |
| TMA original/transposed layouts | 8K screen: 7.433/4.989 ms versus 4.813 ms control | Actual TMA instructions were emitted, but neither implementation won. Transposed-cache conversion cost was excluded. |
| Automatic warp specialization | Three variants failed compilation | Pinned Triton compiler failure, not a hardware performance measurement. Manual producer/consumer scheduling was not implemented. |
| Split-16 decode, batch 64 | 32K: 2.542 → 2.418 ms; 2K: 0.177 → 0.219 ms | +5.1% throughput at 32K, −19.2% at 2K. Selected small tiles used FP16 MMA after conversion, not native FP8 MMA. |

The decode control was an experimental single-split kernel, not the production dispatch policy. This decode result was not integrated into the final serving comparison. [6,10]

## 5 Serving performance and resource use

### 5.1 SGLang compatibility experiment

The graph-enabled matched custom SGLang experiment completed six cells without failed requests. FP8 cache storage was slower in every cell:

| Input tokens | Concurrency | BF16-cache output tokens/s | FP8-cache output tokens/s | Change |
|---:|---:|---:|---:|---:|
| 2,048 | 1 | 106.5 | 101.7 | −4.6% |
| 2,048 | 16 | 505.5 | 481.8 | −4.7% |
| 2,048 | 64 | 780.6 | 724.3 | −7.2% |
| 32,768 | 1 | 46.8 | 42.2 | −9.8% |
| 32,768 | 16 | 115.4 | 106.9 | −7.4% |
| 32,768 | 64 | 118.2 | 100.5 | −14.9% |

These are single-pass screening results with 8/32/128 measured requests at concurrency 1/16/64, respectively. They are not the sustained vLLM protocol and cannot isolate a general backend advantage. The simplified custom path also differs from stock SGLang scheduling/attention choices. Compatibility was achieved, but a throughput improvement was not. [1]

### 5.2 Earlier vLLM cache-only experiment

Before native arithmetic integration, sustained vLLM measurements compared FP8 and BF16 KV storage using unchanged model weights. Median-window output rates were:

| Input / concurrency | BF16 cache, tokens/s | FP8 cache, tokens/s | Approximate change |
|---|---:|---:|---:|
| 2K / 16 | 1,118.9 | 1,134.1 | +1.4% |
| 2K / 64 | 2,139.5 | 2,216.9 | +3.6% |
| 32K / 16 | 273.3 | 269.1 | −1.5% |
| 32K / 64 | 286.9 | 300.3 | +4.7% |

At 32K/concurrency 64, mean running requests increased from 27.94 to 58.92, demonstrating increased cache capacity without a proportional throughput gain. These earlier experiments used longer 32K measurement windows and different warmup limits. Their rates should not be combined with the next experiment to manufacture an unmeasured all-BF16-to-optimized-FP8 speedup. [4,11]

### 5.3 Integrated native FP8 attention

The final comparison holds FP8 KV storage and expert execution fixed. All eight cells completed. Aggregate throughput pools three five-minute windows after warmup. [7]

| Input | Concurrency | BF16 attention, output tokens/s | Optimized FP8 attention, output tokens/s | Gain | BF16 → FP8 p95 latency, s |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 16 | 1,140.70 | 1,133.55 | −0.6% | 7.33 → 7.27 |
| 8,192 | 16 | 744.81 | 748.79 | +0.5% | 11.38 → 11.14 |
| 32,768 | 16 | 273.51 | 293.36 | +7.3% | 30.30 → 28.15 |
| 32,768 | 64 | 300.53 | 315.61 | +5.0% | 116.21 → 107.87 |

At 32K/concurrency 16, the FP8 windows were 299.09, 299.23, and 281.76 tokens/s. Reporting only the median would produce a 9.5% gain and conceal the slower third window. The primary result therefore uses the complete 900-second interval. The 2K/8K differences are too small to justify a claim of a reliable improvement or regression without independent repeated runs.

| Input / concurrency | BF16 → FP8 mean GPU power, W | BF16 → FP8 peak GPU memory, MiB |
|---|---:|---:|
| 2K / 16 | 494.7 → 495.9 | 72,405 → 72,405 |
| 8K / 16 | 578.1 → 586.5 | 72,125 → 72,125 |
| 32K / 16 | 597.0 → 650.6 | 72,121 → 72,124 |
| 32K / 64 | 635.8 → 680.4 | 72,125 → 72,125 |

GPU busy was approximately 99.6–100%. Neither high busy time nor reserved memory demonstrates high Tensor Core utilization. Similar memory footprints are expected here because both arms use the same cache format and memory-pool target. The long-context throughput improvement also raises measured GPU power; throughput alone is not an energy-efficiency result.

## 6 Explaining the kernel-to-serving gap

Separate 800-iteration profiles of the latest BF16-attention and FP8-attention implementations provide phase evidence. Restricting the comparison to matching iteration annotations gives:

| Step type | BF16 / FP8 samples | Expert GEMM BF16 → FP8, ms/step | Attention BF16 → FP8, ms/step |
|---|---:|---:|---:|
| Decode with 16 generated tokens | 664 / 675 | 5.508 → 5.430 | 4.835 → 4.828 |
| 8,178 prefill plus 14 decode tokens | 90 / 55 | 106.178 → 107.134 | 150.433 → 123.089 |

“BF16” and “FP8” in this table label attention implementations; expert precision is identical. Expert GEMM excludes routing and activation kernels. Matching token counts does not establish identical KV-prefix distributions or expert routing, so these comparisons are descriptive rather than an exact causal phase ablation. [8]

Three factors explain why a 44–49% isolated attention throughput improvement becomes a 5–7% serving improvement. First, a 1.4× throughput increase reduces affected execution time by 28.6%, not 40%. If all attention represented fraction `f` of total execution, Amdahl's model would predict:

`S = 1 / [(1 − f) + f / s]`, where `s` is the attention speedup.

For `f = 0.30–0.40` and `s = 1.4`, the predicted total gain is 9.4–12.9%. Second, dedicated decode attention is not accelerated: the measured decode attention times are virtually identical. Third, serving uses an 8K token budget and mixed prefill/decode shapes, rather than the full-32K synthetic attention shape. In the matched mixed-step sample, attention time falls 18.2%, corresponding to 22.2% higher phase throughput. Its baseline share is 39.1%, giving the illustrative prediction `1 / (1 − 0.391 × 0.182) ≈ 1.076`. Unchanged decode and other work further limit the aggregate opportunity. This calculation explains the scale of the measured gain; it is not a fitted or exact decomposition of the serving result.

The FP8 trace records 10.911 seconds in the distinctly named native attention kernel, or 21.67% of summed kernel time. GPU activity interval union was 99.31%. The matched BF16 trace had 99.21% activity. Near-continuous activity is compatible with substantial instruction and memory-layout inefficiency.

Earlier cache-only reports estimate useful model-matmul throughput relative to a BF16 dense-peak convention, yielding approximately 5–22% across serving cells. Those estimates exclude scalar work, padding, and some overhead, and use completion-based FLOP accounting. They are not instruction-level utilization or a mixed-precision hardware MFU. No new all-model FP8 MFU is claimed for the integrated candidate. [4]

## 7 Numerical validation and threats to validity

Synthetic candidate checks require finite outputs, relative RMS error below 5% against BF16 math over the same quantized cache, and no material regression relative to the initial FP8 implementation. Tests include non-aligned lengths, sliding windows, partial prefill, and gated/split decode where applicable. Full-prefill relative RMS error remained approximately 2.4–2.5% for the selected prefill kernel. Comparing against the same FP8 cache isolates arithmetic changes but does not measure error relative to an unquantized cache.

The serving launch gate scores the final 256 tokens of eight fixed C4 prompts per context under teacher forcing. It requires matching prompts, finite scores, mean NLL increase no greater than 0.1 nat, and per-prompt increase no greater than 0.25 nat. [12]

| Context | BF16 attention mean tail NLL | FP8 attention mean tail NLL | Difference |
|---|---:|---:|---:|
| 2K | 6.382034 | 6.350342 | −0.031692 |
| 8K | 5.216739 | 5.150185 | −0.066554 |
| 32K | 4.146554 | 4.092754 | −0.053800 |

The candidate passed this gate. Lower NLL on this small diagnostic is not evidence of improved downstream quality, nor does the gate certify task-quality equivalence. Full-model unit KV scales, FP8 probability quantization, and distribution-specific behavior remain limitations.

Performance windows from one process are correlated, not independent replicates. GPU clocks/cache state were not comprehensively controlled across separate campaigns; Nsight replay adds another measurement regime. The final serving study has no per-optimization end-to-end ablation: only the combined winner was integrated. There is also no calibrated energy study, matched all-BF16 checkpoint, all-FP8 expert conversion, or instruction-level audit of expert MMA precision. Source overlays are pinned-version experiments rather than generally supported backend features.

## 8 Conclusions

The effort progressed from missing SGLang cache compatibility to a validated experimental cache path, and then to a separately optimized native-FP8 prefill path in vLLM. Enabling FP8 storage alone did not ensure higher throughput. Native arithmetic initially regressed until profiling-guided changes reduced shared-memory serialization and unnecessary instructions. Packed V loads, 64×64 tiles, and interior specialization produced the useful kernel gains; transposition, TMA, larger tiles, deeper pipelines, and automatic warp specialization did not supply additional measured improvements in their tested forms.

The integrated candidate improves long-context vLLM throughput by approximately 5–7% on one H100 while retaining the original mixed-precision experts and decode implementation. Future work should measure exact serving-shape kernel ablations, independently repeat the serving pairs, validate broader model quality, and investigate decode/expert bottlenecks. These are prospective experiments, not gains established by the present results.

## Appendix A Reproduction and implementation map

Use the repository's pinned images and model/dataset revisions, authenticate Modal, and prepare the `inkling2-mini-benchmark` volume. Quality runs precede throughput launches. The campaign plan contains historical quality-run identifiers; an independent reproduction must launch the quality configurations and substitute its own identifiers before using the gated launcher. Raw artifacts require the originating Modal account; they are not bundled in Git.

```sh
# Quality configurations: launch both and record the new run identifiers.
uv run modal run --detach modal_app.py::main --config configs/e2e-bf16math-quality.json --background
uv run modal run --detach modal_app.py::main --config configs/e2e-nativefp8-quality.json --background

# After updating quality identifiers in the campaign plan:
uv run python -m inkling_bench.launch_e2e

# Download each completed run before generating the report.
uv run python -m inkling_bench.collect RUN_ID
uv run python -m analysis.e2e_report

# Kernel campaigns and hardware-counter capture:
uv run modal run --detach modal_profile.py::tune
uv run modal run --detach modal_experiments.py --group prefill
uv run modal run --detach modal_experiments.py --group structure
uv run modal run --detach modal_experiments.py --group decode
uv run modal run --detach modal_profile.py::tune --profile-config configs/profile-interior-attention.json
```

| Component | Implementation |
|---|---|
| SGLang compatibility/reference adapter | [fp8_adapter.py](../inkling_bench/fp8_adapter.py), [fp8_probe.py](../inkling_bench/fp8_probe.py) |
| vLLM cache and native dispatch patches | [vllm_fp8_adapter.py](../inkling_bench/vllm_fp8_adapter.py) |
| Shared native kernel generator | [native_attention_source.py](../inkling_bench/native_attention_source.py) |
| Structural transformations | [attention_variants.py](../inkling_bench/attention_variants.py) |
| Worker manifests and instruction audit | [worker.py](../inkling_bench/worker.py) |
| Steady measurement and launch gate | [steady.py](../inkling_bench/steady.py), [launch_e2e.py](../inkling_bench/launch_e2e.py) |
| Dispatch verification | [test_native_serving.py](../tests/test_native_serving.py) |
| Serving and phase analysis | [e2e_report.py](../analysis/e2e_report.py), [phase_report.py](../analysis/phase_report.py) |

The final serving rows and run identifiers are retained in [machine-readable results](vllm-native-fp8-e2e.json). Isolated tuning reports retain their campaign identifiers. The native serving trace is `714aded3ecf34a4fba187d36e62f5dd5`; its matched BF16-attention trace is `eab952b3c1cb4f29bda5ff760898b337`.

## References and experimental artifacts

1. [SGLang FA4 compatibility implementation and results](fa4-prototype.md).
2. [Checkpoint and expert-format investigation](fp8-weights-investigation.md), including pinned upstream source references.
3. [vLLM integration source](../inkling_bench/vllm_fp8_adapter.py) and [native arithmetic source generator](../inkling_bench/native_attention_source.py).
4. [Earlier H100 cache-only serving and initial native-kernel analysis](h100-performance-analysis.md). This historical report precedes the final serving integration.
5. [Packed-load and tile-tuning measurements](native-attention-packed-tuning.md).
6. [Expanded optimization suite and counter results](attention-optimization-suite.md).
7. [Completed native-attention serving campaign](vllm-native-fp8-e2e.md), [JSON](vllm-native-fp8-e2e.json), and [CSV](vllm-native-fp8-e2e.csv).
8. [Native-FP8 serving trace summary](vllm-native-fp8-serving-trace.json) and [BF16-attention serving trace summary](vllm-bf16-math-serving-trace.json).
9. [Instruction-level bank-conflict attribution](native-attention-bank-conflicts.md).
10. [Rejected transposed-cache experiment](native-attention-v-layout.md).
11. [Earlier sustained cache-precision protocol](vllm-steady-state.md) and [capacity metrics](vllm-capacity-metrics.json).
12. [Full-model native-attention numerical validation](vllm-native-fp8-validation.json).
