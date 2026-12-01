# Native FP8 attention: shared-store conflict attribution

This finding concerns the isolated native-FP8 attention prototype on one H100, full 32K prefill. It does not establish the cause of performance differences in the production vLLM serving runs.

Source: Nsight Compute run `7a63d5236851441d9b2a07d0e7fa1c21`, exported SASS and PTX under that run's `raw/` directory. Aggregates are in `native-attention-store-attribution.json`.

## Measured hotspot

The FP8 kernel contains 32 static `STS.U8` instructions whose combined shared-memory wavefront counts are:

| Counter | Count |
|---|---:|
| Ideal | 822,378,496 |
| Actual | 6,579,027,968 |
| Excessive | 5,756,649,472 |

Each of these instructions has eight actual wavefronts per ideal wavefront: eight-way serialization. Together they explain virtually all of the aggregate 5,756,708,888 shared-store bank conflicts. The FP8 `STS.64` and `STS.128` instructions show zero excessive wavefronts in the source report. The BF16 hotspots instead have two actual wavefronts per ideal wavefront and account for 822,378,496 excessive wavefronts.

The source and aggregate counters need not match exactly; NVIDIA documents that aggregate memory-table counters can include cross-client conflicts absent from instruction-level attribution.

## Operand attribution and mechanism

In exported FP8 PTX, kernel parameter 2 is V. Its pointer is loaded into `%rd52`, used to construct `%rd181` and `%rd182`, and read with `ld.global.v4.b32`. The loaded packed bytes pass through `prmt.b32` and then 32 `st.shared::cta.b8` stores. SASS shows corresponding byte unpacking and `STS.U8` instructions. This identifies V staging/layout conversion as the hotspot.

Shared memory has 32 banks indexed by successive 32-bit words. Different words addressed in the same bank by a warp require separate service wavefronts. Here the generated lane-to-address mapping of the scattered byte stores is inefficient. FP8's smaller element size alone does not imply bank conflicts; packed, appropriately distributed byte accesses can avoid them. We have not reconstructed every lane's address or tested a replacement layout.

The billions of conflicts are accumulated across all blocks and repeated attention tiles, not billions of distinct problematic instructions.

## Optimization implication

Investigate V staging with packed stores and a bank-aware shared-memory layout, or a V cache layout suited to the FP8 matrix multiplication. A replacement must preserve the matrix operand layout, pass numerical checks, and reduce both instruction-level excessive wavefronts and sustained runtime. No fix has yet been measured. These conflicts are a concrete bottleneck candidate; eliminating them is not a measured end-to-end speedup and will not remove the separate low-occupancy limitation.

Follow-up: the [transposed V-layout experiment](native-attention-v-layout.md) reduced these hot stores from eight-way to four-way serialization, but increased global-load traffic and caused spilling. It regressed sustained runtime and is not a serving optimization.

Further follow-up: the [packed-load and tile sweep](native-attention-packed-tuning.md) preserves the original cache layout. Packing alone halves serialization without increasing global-load sectors; packing plus a smaller tile removes the byte stores, reduces aggregate shared-store conflicts by 97.46%, and avoids spilling. See that report for timing and remaining limitations.

References: [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/), [NVIDIA compute triage guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/).
