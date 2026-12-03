# End-to-end vLLM: optimized native FP8 attention

Status: **completed**; 8/8 measured cells collected.

Each run serves the full Inkling-2-Mini model on one H100 80GB. Both arms use the same checkpoint weights and FP8 E4M3 KV cache. The control uses the pinned BF16-math Hopper attention implementation. The candidate dispatches eligible unsplit MODE_OUT_LSE prefill (D128, GQA3, max query length at least 128) to packed M64/N64/four-warp native FP8 with interior-tile specialization. Dedicated gated/split decode stays on the existing path; mixed prefill batches can include one-token queries.

This is a comparison of attention computation precision/implementation, not all-BF16 versus all-FP8 model weights or BF16 versus FP8 cache storage.

## Sustained serving results

The primary throughput table pools all emitted tokens over the full 15 measured minutes. Median-window rates and window variation are also retained in JSON/CSV; pooling avoids hiding the slower third FP8 window at 32K/concurrency 16.

| Input | Concurrency | BF16 math output tok/s | Native FP8 output tok/s | Aggregate speedup | BF16 p95 latency, s | FP8 p95 latency, s |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 16 | 1140.70 | 1133.55 | 0.994× | 7.33 | 7.27 |
| 8192 | 16 | 744.81 | 748.79 | 1.005× | 11.38 | 11.14 |
| 32768 | 16 | 273.51 | 293.36 | 1.073× | 30.30 | 28.15 |
| 32768 | 64 | 300.53 | 315.61 | 1.050× | 116.21 | 107.87 |

## Window variation and resources

| Input / concurrency | Math | Window range, output tok/s | GPU busy | Mean power, W | Peak GPU memory, MiB | Preemptions |
|---|---|---|---:|---:|---:|---:|
| 2048 / 16 | bf16math | 1139.73–1141.63 | 99.7% | 494.7 | 72405 | 0.0 |
| 2048 / 16 | nativefp8 | 1127.06–1139.51 | 99.6% | 495.9 | 72405 | 0.0 |
| 8192 / 16 | bf16math | 739.54–748.16 | 100.0% | 578.1 | 72125 | 0.0 |
| 8192 / 16 | nativefp8 | 742.58–759.33 | 100.0% | 586.5 | 72125 | 0.0 |
| 32768 / 16 | bf16math | 273.12–274.29 | 100.0% | 597.0 | 72121 | 0.0 |
| 32768 / 16 | nativefp8 | 281.76–299.23 | 100.0% | 650.6 | 72124 | 0.0 |
| 32768 / 64 | bf16math | 300.34–300.73 | 100.0% | 635.8 | 72125 | 0.0 |
| 32768 / 64 | nativefp8 | 315.61–315.61 | 100.0% | 680.4 | 72125 | 0.0 |

## Measurement protocol

Fixed 512-token outputs; token-exact streaming counts; identical pinned C4 token-ID prompts. Prefix caching and speculation disabled; CUDA graphs enabled; maximum model length 33,280; batch-token budget 8,192; maximum sequences 64; GPU memory utilization 0.9. Paired configs differ only in the native-attention opt-in flag.

Warmup lasts at least 180 seconds at 2K/8K or 300 seconds at 32K, and must complete two full responses per client. Three consecutive five-minute windows follow. Both aggregate and median-window output-token rates are reported. Latency is the median of window p95s, not a pooled p95. Windows are correlated samples from one process, not independent restarts. Short-subwindow variability and window ranges are retained in JSON. Failed requests invalidate a run.

The 2K native worker was restarted by the platform before completing its windows. Its interrupted attempt is excluded. The report requires all three windows to match the final worker attempt ID and validates warmup duration and per-client completion counts.

## Full-model output diagnostic

| Context | BF16 mean tail NLL | Native FP8 mean tail NLL | Delta |
|---:|---:|---:|---:|
| 2048 | 6.382034 | 6.350342 | -0.031692 |
| 8192 | 5.216739 | 5.150185 | -0.066554 |
| 32768 | 4.146554 | 4.092754 | -0.053800 |

## Separate execution trace

Run `714aded3ecf34a4fba187d36e62f5dd5` captured the integrated `_rel_attention_native_fp8_kernel`: 10911.3 ms, 21.67% of summed GPU kernel time. GPU activity interval union was 99.31%. This proves execution in serving, beyond compilation-only evidence.

The trace contains 800 model iterations, including mixed prefill/decode and pure decode. It is a separate instrumented run and is excluded from throughput results. Kernel shares are descriptive for that sample; they do not establish a matched phase-by-phase speedup. Raw phase attribution is in `vllm-native-fp8-serving-trace.json`.

Eight matching prompts per context, teacher-forced final-256-token log probabilities. All scored values must be finite; the launch gate rejects a mean NLL increase above 0.1 nat or a per-prompt increase above 0.25 nat. These are diagnostic thresholds, not downstream task-quality certification. The candidate passed and compiled FP8 MMA instructions were verified in its serving cache. Lower NLL on this small sample does not establish improved model quality.

## Reproduction

`configs/e2e-native-campaign.json` lists the quality runs and eight matched configurations. `python -m inkling_bench.launch_e2e` waits for the quality/instruction gate, then launches the cells. Launch individual configs with `modal run --detach modal_app.py::main --config CONFIG --background`. Collect run IDs from `results/e2e-native-campaign.json`, then run `python -m analysis.e2e_report`.

The shared source generator is `inkling_bench/native_attention_source.py`; integration is opt-in in `vllm_fp8_adapter.py`. Native generated-source hash before serving-symbol renaming matches the previously measured isolated winner (`c18ce2a8ca9abeaf978cc5354faacc0daa20e8ce69d624a60b22912448453795`). Raw artifacts remain on the Modal volume.
