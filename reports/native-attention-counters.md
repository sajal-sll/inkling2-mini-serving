# Native attention: Nsight Compute hardware counters

Identical batch-2 full causal 32768-token prefill, H24/KV8/D128, same FP8 KV, BF16 versus native FP8 matrix operands; 10-second warmup each, one profiled launch each, 38 replay passes, Nsight Compute 2025.3.1

| Metric | BF16 math | Native FP8 math | Unit |
|---|---:|---:|---|
| Profiled kernel duration | 81.46 | 99.67 | ms |
| Registers per thread | 238 | 242 | register/thread |
| Shared memory per block | 66.56 | 66.56 | Kbyte/block |
| Achieved warp occupancy | 12.5 | 12.5 | % |
| Tensor pipeline active | 16.84 | 6.907 | % |
| Eligible warps per scheduler cycle | 0.6137 | 0.5604 | warp |
| Issue active | 41.59 | 37.27 | % |
| DRAM throughput | 57.48 | 46.97 | Gbyte/s |
| L2 hit rate | 90.46 | 90.39 | % |
| L1/TEX throughput | 46.23 | 54.46 | % |
| Shared-store bank conflicts | 8.23e+08 | 5.757e+09 |  |
| Shared-memory load instructions | 3.084e+08 | 4.112e+08 | inst |
| MIO throttle per issued instruction | 0.4239 | 1.415 | inst |
| Local spill requests | 0 | 0 |  |

## Interpretation

The matched native FP8 kernel is about 22% slower under Nsight (99.67 versus 81.46 ms), consistent with the separate sustained result (97.83 versus 80.09 ms). Shared-store bank conflicts increase from 0.823 billion to 5.757 billion (7.0x), shared-memory load instructions rise from 308 million to 411 million, and MIO-throttle stall ratio rises from 0.424 to 1.415 per issued instruction (3.34x). This is evidence of increased shared-memory/layout and memory-instruction pipeline pressure, rather than an HBM bandwidth ceiling.

Both paths use 256 threads/block and approximately 240 registers/thread, with measured warp occupancy near 12.5%. Register allocation is sufficient to constrain residency to one such block per SM. Neither path spills locally. DRAM throughput is only 57.5/47.0 GB/s, and L2 hit rate is about 90%. Tensor pipeline active falls from 16.84% to 6.91%; this is pipeline activity, not model MFU, and FP8 also requires fewer tensor cycles for the same work.

Prioritize shared-memory layouts/swizzles and the staging of FP8 Q/P/V operands; verify generated load/store patterns and bank conflicts. Then test tile/warp/stage choices that reduce register pressure without introducing spills. Preserve numerical checks and retest with identical workloads. These counters do not isolate a separate elapsed time for conversion, KV reads or softmax, and do not prove a particular code change will improve performance.

One capture per path. Clocks/cache left uncontrolled; no CTC metrics. Nsight-replayed time is separate from unprofiled sustained timing. Stall ratios are per issued instruction, not percentages of wall time. Counters support a shared-memory/MIO bottleneck hypothesis; no tuning intervention has yet established causality.

Raw reports are in `results/7a63d5236851441d9b2a07d0e7fa1c21/raw/{bf16,fp8}.ncu-rep`; complete CSV exports are beside them. Reproduce with `modal run --detach modal_profile.py`, then collect and run `python -m analysis.counter_report`.

[NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) documents counter semantics and the serialization caused by shared-memory bank conflicts.
