# Native FP8 attention: V layout experiment

Single H100; batch 2, H24/KV8/D128, full causal prefill. Both FP8 paths use identical quantized values. The candidate stores V with sequence slots contiguous within each page/head/dimension. K and the attention arithmetic are unchanged.

Each path receives 10 seconds of warmup and three 10-second CUDA-graph measurement windows, alternating with the BF16-math control. Original and candidate layout suites run sequentially on the same GPU. Times are medians of window means; conversion to the new cache layout is excluded.

| Context | BF16 control, ms | Original FP8, ms | Transposed V FP8, ms | FP8 speedup | BF16 recheck, ms |
|---|---:|---:|---:|---:|---:|
| 8192 | 5.542 | 6.743 | 15.732 | 0.429× | 5.541 |
| 32768 | 79.821 | 97.779 | 236.288 | 0.414× | 79.818 |

## Numerical checks

Checks cover one-token decode, 128-query partial prefill at 2K/32K, a 1K sliding window, and full 8K/32K prefill. Inputs use a randomized page table and fixed seed. The conversion preserves V values exactly. Relative RMS errors below compare FP8 arithmetic against BF16 arithmetic reading the same FP8 cache; this is not a model quality evaluation.

- 8192: original 0.024237, transposed 0.024237 relative RMS error.
- 32768: original 0.024540, transposed 0.024540 relative RMS error.

## Full 32K Nsight Compute counters

| Metric | Original FP8 | Transposed V FP8 | Unit |
|---|---:|---:|---|
| Profiled kernel duration | 100.019 | 237.279 | ms |
| Registers per thread | 242 | 255 | register/thread |
| Shared memory per block | 66.56 | 66.56 | Kbyte/block |
| Achieved warp occupancy | 12.4996 | 12.4998 | % |
| Tensor pipeline active | 6.90305 | 2.94095 | % |
| Eligible warps per scheduler cycle | 0.559751 | 0.381175 | warp |
| Issue active | 37.2403 | 27.8162 | % |
| DRAM throughput | 46.8223 | 19.9921 | Gbyte/s |
| L2 hit rate | 90.3394 | 94.26 | % |
| L1/TEX throughput | 54.4296 | 66.5765 | % |
| Shared-store bank conflicts | 5.75671e+09 | 2.46714e+09 |  |
| Shared-memory load instructions | 4.11189e+08 | 4.11189e+08 | inst |
| MIO throttle per issued instruction | 1.41482 | 0.132343 | inst |
| Local spill requests | 0 | 4.12789e+08 |  |
| Global-load sectors | 2.55937e+09 | 2.88241e+10 | sector |
| Global-load requests | 2.59814e+08 | 1.80177e+09 |  |
| Executed global-load instructions | 2.08415e+08 | 1.75037e+09 | inst |
| Long-scoreboard stalls per issued instruction | 0.600818 | 2.48541 | inst |

## Outcome and instruction attribution

Reject this candidate as a performance improvement: sustained full-prefill runtime regresses by 2.33× at 8K and 2.42× at 32K. BF16 controls remain essentially unchanged. All six synthetic cases pass the finite-output and relative-RMS screening; their reported error statistics are unchanged.

The layout reduces aggregate shared-store conflicts by 57%, and MIO-throttle stalls per issued instruction fall from 1.415 to 0.132. However, global-load sectors rise 11.26×, executed global-load instructions rise 8.40×, registers/thread rise from 242 to 255, and 412,788,736 local-spill requests appear. Long-scoreboard stalls per issued instruction rise from 0.601 to 2.485. The evidence supports a trade from shared-store serialization to inefficient global loads and register spilling, not a successful optimization.

Source SASS still contains 32 STS.U8 stores. Their total ideal wavefront count remains 822,378,496; actual wavefronts fall from 6,579,027,968 to 3,289,513,984. Thus the hot stores improve from eight-way to four-way serialization, but remain byte stores. Source-attributed excessive wavefronts fall from 5,756,649,472 to 2,467,135,488. These are instruction-level counts; the aggregate counters also include other effects.

The next candidate should preserve coalesced global loads while explicitly packing and redistributing V for bank-aware shared-memory staging. Merely transposing the backing cache does not accomplish that. Keep this variant opt-in and do not integrate it into serving.

## Limits

Synthetic isolated kernel, unit KV scales, warm caches. No serving integration, cache-write cost, end-to-end model quality, or gated/split-decode validation. New layout currently allocates a separate V tensor; a serving integration would need cache allocation and write-path changes. NCU uses replay, uncontrolled clocks/cache, and one capture per path; its timings are separate from sustained measurements.

Benchmark run: `98f60c1d7c9a466ca20bf86008557942`. Counter run: `8bfdb1831c754587a38d279b4b71b801`.
