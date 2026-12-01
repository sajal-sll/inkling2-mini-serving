# Expanded attention optimization suite

Single H100 per campaign; campaigns run independently. All variants are isolated from production serving. The prefill/structure control is packed V loads, M64/N64, four warps, two pipeline stages. Decode has a separate single-split, automatic-tile control.

## Outcomes

- The 27-configuration tile/stage screen retained M64/N64, four warps, two stages. Larger query tiles and deeper pipelines did not improve the tested full-prefill workloads.
- Interior-tile specialization delivered the additional prefill improvement. Register-lifetime changes alone were approximately neutral; the small difference between interior-only and interior-plus-lifetime is not evidence of a separate sustained benefit.
- The interior-plus-lifetime candidate reduced executed warp instructions from 38.88 billion to 29.26 billion (24.8%), without changing the ordinary global-load sector count. It remains at 254 registers/thread and about 12.5% occupancy, with zero spilling. Aggregate shared-store conflicts increase somewhat relative to the packed control; this gain is not another bank-conflict reduction.
- Both TMA variants emitted actual `cp.async.bulk.tensor` instructions and passed initial numerical checks. They did not beat the packed control. Transposed-cache conversion cost is excluded, so integration would not make that comparison more favorable.
- All three automatic warp-specialization variants failed in the pinned Triton compiler. The transposed-TMA variant reports an assertion in `TaskIdPropagation.cpp:162`, `TaskIdBackwardPropagation::visitBranchOperand`, during `NVGPUWarpSpecialization`. This is a compiler-path limitation; manual producer/consumer specialization has not been implemented.
- Decode tuning is workload-specific. The selected split-16 configuration uses FP16 MMA after FP8 conversion, not native FP8 MMA; compare its short- and long-context results separately. The successful native-FP8 M64 decode configurations were also screened and were slower than the selected fallback at the screening workload.

| Group / workload | Sustained control, ms | Sustained selected, ms | Speedup |
|---|---:|---:|---:|
| prefill, batch 2, Q8192/KV8192 | 4.7481 | 4.7481 | 1.000× |
| prefill, batch 2, Q32768/KV32768 | 69.4327 | 69.4327 | 1.000× |
| structure, batch 2, Q8192/KV8192 | 4.8048 | 3.8953 | 1.233× |
| structure, batch 2, Q32768/KV32768 | 70.2979 | 54.2628 | 1.296× |
| decode, batch 64, Q1/KV2048 | 0.1770 | 0.2191 | 0.808× |
| decode, batch 64, Q1/KV32768 | 2.5419 | 2.4177 | 1.051× |

## Prefill

Run `4a5f51207e7c42b5a6955a393ccbb95c`; status **completed**; selected candidate `control`.

| Screen configuration | Kernel times, ms (case order) | FP8 MMA verified | Status |
|---|---|---|---|
| control | 4.8129 | True | measured |
| m64n64w4s1 | 5.1317 | True | measured |
| m64n64w4s3 | 5.0998 | True | measured |
| m64n64w8s1 | 9.8556 | True | measured |
| m64n64w8s3 | 9.7521 | True | measured |
| m64n128w4s1 | 6.6861 | True | measured |
| m64n128w4s3 | 6.9618 | True | measured |
| m64n128w8s1 | 9.7364 | True | measured |
| m64n128w8s3 | 10.2619 | True | measured |
| m128n64w4s1 | 6.6795 | True | measured |
| m128n64w4s3 | 7.6437 | True | measured |
| m128n64w8s1 | 6.2344 | True | measured |
| m128n64w8s3 | 6.1163 | True | measured |
| m128n128w4s1 | 17.2556 | True | measured |
| m128n128w4s3 | 16.1964 | True | measured |
| m128n128w8s1 | 6.9977 | True | measured |
| m128n128w8s3 | 7.6552 | True | measured |
| m256n64w4s1 | 20.1155 | True | measured |
| m256n64w4s3 | 20.9641 | True | measured |
| m256n64w8s1 | 7.8648 | True | measured |
| m256n64w8s3 | 8.8850 | True | measured |
| m256n128w4s1 | 34.9752 | True | measured |
| m256n128w4s3 | 33.8140 | True | measured |
| m256n128w8s1 | 16.5357 | True | measured |
| m256n128w8s3 | 17.3094 | True | measured |
| control-s4 | 5.1118 | True | measured |
| control-s5 | 4.8828 | True | measured |

Prefill/structure screen: batch 2, full 8K causal prefill. Decode screen: batch 16, one query token, KV lengths 2K then 32K. Short screening times are not steady-state measurements. Finalists use 8K/32K prefill or batch-64 decode.

| Sustained variant | Batch | Query / KV length | Window | BF16 control, ms | Candidate, ms | Relative RMS error |
|---|---:|---|---:|---:|---:|---:|
| control | 2 | 8192 / 8192 | 0 | 5.5484 | 4.7481 | 0.024237 |
| control | 2 | 32768 / 32768 | 0 | 79.9340 | 69.4327 | 0.024540 |
## Structure

Run `6d0c419c889f43aeaa279decf0497b93`; status **completed**; selected candidate `interior-lifetime`.

| Screen configuration | Kernel times, ms (case order) | FP8 MMA verified | Status |
|---|---|---|---|
| control | 4.8131 | True | measured |
| late_v | 4.7535 | True | measured |
| early_scale | 4.8086 | True | measured |
| both | 4.8113 | True | measured |
| interior | 3.9326 | True | measured |
| interior-lifetime | 3.9061 | True | measured |
| warp-specialize | — | False | failed |
| tma-original | 7.4326 | True | measured |
| tma-original-ws | — | False | failed |
| tma-transposed | 4.9891 | True | measured |
| tma-transposed-ws | — | False | failed |

Prefill/structure screen: batch 2, full 8K causal prefill. Decode screen: batch 16, one query token, KV lengths 2K then 32K. Short screening times are not steady-state measurements. Finalists use 8K/32K prefill or batch-64 decode.

| Sustained variant | Batch | Query / KV length | Window | BF16 control, ms | Candidate, ms | Relative RMS error |
|---|---:|---|---:|---:|---:|---:|
| control | 2 | 8192 / 8192 | 0 | 5.6154 | 4.8048 | 0.024237 |
| control | 2 | 32768 / 32768 | 0 | 80.9120 | 70.2979 | 0.024540 |
| interior-lifetime | 2 | 8192 / 8192 | 0 | 5.6161 | 3.8953 | 0.024237 |
| interior-lifetime | 2 | 32768 / 32768 | 0 | 80.9123 | 54.2628 | 0.024540 |

- `warp-specialize` failed: /data/results/6d0c419c889f43aeaa279decf0497b93/screen-warp-specialize/native_fp8_attention_kernel.py:60:1: error: Failures have been detected while processing an MLIR pass pipeline {"status": "failed", "traceback": "Traceback (most recent call last):\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 163, in probe\n    for fn in funcs: fn()\n                     ~~^^\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 128, in <lambda>\n    lambda: candidate.rel_attention(q,k,candidate_v,outs[1],lses[1],rel,**kw)]\n            ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/data/results/6d0c419c889f43aeaa279decf0497b93/screen-warp-specialize/native_fp8_attention_kernel.py\", line 320, in rel_attention\n    _rel_attention_kernel[grid](\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~^\n        q,\n        ^^\n    ...<34 lines>...\n        num_stages=2,\n        ^^^^^^^^^^^^^\n    )\n    ^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 374, in <lambda>\n    return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)\n                                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 757, in run\n    kernel = self._do_compile(key, signature, device, constexprs, options, attrs, warmup)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 902, in _do_compile\n    kernel = self.compile(src, target=target, options=options.__dict__)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/compiler/compiler.py\", line 327, in compile\n    next_module = compile_ir(module, metadata)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 602, in <lambda>\n    stages[\"ttgir\"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)\n                                            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 337, in make_ttgir\n    pm.run(mod, 'make_ttgir')\n    ~~~~~~^^^^^^^^^^^^^^^^^^^\nRuntimeError: PassManager::run failed\n"}

- `tma-original-ws` failed: /data/results/6d0c419c889f43aeaa279decf0497b93/screen-tma-original-ws/native_fp8_attention_kernel.py:60:1: error: Failures have been detected while processing an MLIR pass pipeline {"status": "failed", "traceback": "Traceback (most recent call last):\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 163, in probe\n    for fn in funcs: fn()\n                     ~~^^\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 128, in <lambda>\n    lambda: candidate.rel_attention(q,k,candidate_v,outs[1],lses[1],rel,**kw)]\n            ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/data/results/6d0c419c889f43aeaa279decf0497b93/screen-tma-original-ws/native_fp8_attention_kernel.py\", line 312, in rel_attention\n    _rel_attention_kernel[grid](\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~^\n        q,\n        ^^\n    ...<36 lines>...\n        num_stages=2,\n        ^^^^^^^^^^^^^\n    )\n    ^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 374, in <lambda>\n    return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)\n                                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 757, in run\n    kernel = self._do_compile(key, signature, device, constexprs, options, attrs, warmup)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 902, in _do_compile\n    kernel = self.compile(src, target=target, options=options.__dict__)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/compiler/compiler.py\", line 327, in compile\n    next_module = compile_ir(module, metadata)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 602, in <lambda>\n    stages[\"ttgir\"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)\n                                            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 337, in make_ttgir\n    pm.run(mod, 'make_ttgir')\n    ~~~~~~^^^^^^^^^^^^^^^^^^^\nRuntimeError: PassManager::run failed\n"}

- `tma-transposed-ws` failed: /data/results/6d0c419c889f43aeaa279decf0497b93/screen-tma-transposed-ws/native_fp8_attention_kernel.py:60:1: error: Failures have been detected while processing an MLIR pass pipeline {"status": "failed", "traceback": "Traceback (most recent call last):\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 163, in probe\n    for fn in funcs: fn()\n                     ~~^^\n  File \"/root/inkling_bench/fp8_attention_probe.py\", line 128, in <lambda>\n    lambda: candidate.rel_attention(q,k,candidate_v,outs[1],lses[1],rel,**kw)]\n            ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/data/results/6d0c419c889f43aeaa279decf0497b93/screen-tma-transposed-ws/native_fp8_attention_kernel.py\", line 316, in rel_attention\n    _rel_attention_kernel[grid](\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~^\n        q,\n        ^^\n    ...<37 lines>...\n        num_stages=2,\n        ^^^^^^^^^^^^^\n    )\n    ^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 374, in <lambda>\n    return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)\n                                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 757, in run\n    kernel = self._do_compile(key, signature, device, constexprs, options, attrs, warmup)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/runtime/jit.py\", line 902, in _do_compile\n    kernel = self.compile(src, target=target, options=options.__dict__)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/compiler/compiler.py\", line 327, in compile\n    next_module = compile_ir(module, metadata)\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 602, in <lambda>\n    stages[\"ttgir\"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)\n                                            ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/compiler.py\", line 337, in make_ttgir\n    pm.run(mod, 'make_ttgir')\n    ~~~~~~^^^^^^^^^^^^^^^^^^^\nRuntimeError: PassManager::run failed\n"}
## Decode

Run `35694f80054d442b82b373ac3fa2c0b7`; status **completed**; selected candidate `m16n128w4-split16`.

| Screen configuration | Kernel times, ms (case order) | FP8 MMA verified | Status |
|---|---|---|---|
| control | 0.0693, 0.9756 | False | measured |
| m16n128w4-split1 | 0.0698, 0.9764 | False | measured |
| m16n128w4-split4 | 0.0522, 0.6457 | False | measured |
| m16n128w4-split16 | 0.0643, 0.6202 | False | measured |
| m16n128w4-split64 | 0.1050, 0.6552 | False | measured |
| m32n64w4-split1 | 0.0971, 1.3373 | False | measured |
| m32n64w4-split4 | 0.0652, 0.8390 | False | measured |
| m32n64w4-split16 | 0.0798, 0.8641 | False | measured |
| m32n64w4-split64 | 0.1315, 0.8791 | False | measured |
| m32n128w4-split1 | 0.1004, 1.4140 | False | measured |
| m32n128w4-split4 | 0.0693, 0.8739 | False | measured |
| m32n128w4-split16 | 0.0873, 0.8619 | False | measured |
| m32n128w4-split64 | 0.1490, 0.9144 | False | measured |
| m64n64w4-split1 | 0.0944, 1.2584 | True | measured |
| m64n64w4-split4 | 0.0644, 0.7798 | True | measured |
| m64n64w4-split16 | 0.0866, 0.7980 | True | measured |
| m64n64w4-split64 | 0.1718, 0.8627 | True | measured |

Prefill/structure screen: batch 2, full 8K causal prefill. Decode screen: batch 16, one query token, KV lengths 2K then 32K. Short screening times are not steady-state measurements. Finalists use 8K/32K prefill or batch-64 decode.

| Sustained variant | Batch | Query / KV length | Window | BF16 control, ms | Candidate, ms | Relative RMS error |
|---|---:|---|---:|---:|---:|---:|
| control | 64 | 1 / 2048 | 0 | 0.1373 | 0.1770 | 0.027172 |
| control | 64 | 1 / 32768 | 0 | 1.8673 | 2.5419 | 0.026365 |
| m16n128w4-split16 | 64 | 1 / 2048 | 0 | 0.1376 | 0.2191 | 0.027492 |
| m16n128w4-split16 | 64 | 1 / 32768 | 0 | 1.8671 | 2.4177 | 0.027272 |

## Hardware counters

Run `e80d4df0fad54fb096388fb45b305a3f`: completed. Full 32K prefill; NCU replay timing is separate from sustained timing.

| Metric | control | interior | interior-lifetime | tma-transposed | Unit |
|---|---:|---:|---:|---:|---|
| Profiled kernel duration | 70.8688 | 55.0372 | 54.7451 | 73.3665 | ms |
| Registers per thread | 254 | 254 | 254 | 253 | register/thread |
| Shared memory per block | 41.984 | 41.984 | 41.984 | 42.008 | Kbyte/block |
| Achieved warp occupancy | 12.4483 | 12.4674 | 12.4621 | 12.4436 | % |
| Tensor pipeline active | 9.67545 | 12.4575 | 12.5236 | 9.26281 | % |
| Eligible warps per scheduler cycle | 0.804198 | 0.810791 | 0.81722 | 0.7998 | warp |
| Issue active | 57.599 | 55.9437 | 56.2614 | 55.4367 | % |
| DRAM throughput | 65.9866 | 84.9506 | 85.3638 | 63.7168 | Gbyte/s |
| L2 hit rate | 94.8853 | 94.8774 | 94.8784 | 94.9158 | % |
| L1/TEX throughput | 50.2694 | 59.599 | 59.5518 | 39.1668 | % |
| Shared-store bank conflicts | 1.46052e+08 | 2.86234e+08 | 2.37057e+08 | 2.69348e+08 |  |
| Shared-memory load instructions | 4.10415e+08 | 3.14615e+08 | 3.14615e+08 | 4.10415e+08 | inst |
| MIO throttle per issued instruction | 0.108767 | 0.057738 | 0.058468 | 0.033131 | inst |
| Local spill requests | 0 | 0 | 0 | 0 |  |
| Executed warp instructions | 3.88826e+10 | 2.92559e+10 | 2.92559e+10 | 3.90602e+10 | inst |

## Validation and limits

Selected candidates receive a second-seed validation on non-aligned lengths: query/KV pairs 1/2051, 7/2051, 128/32771 (1K sliding window), and 129/2051. Gated decode includes the split-merge kernel when splits exceed one. Acceptance checks finite outputs, relative RMS error below 5%, and no more than a 5% regression (plus 1e-6) in relative RMS or maximum log-sum-exp error versus the relevant baseline. These are synthetic screening checks, not model-quality certification.

Sustained results use 10 seconds of warmup and three 10-second windows per path, alternating with a BF16-math reference. The decode BF16 reference remains single-split; speed differences involving split-K are not precision-only comparisons. Small decode tiles can lower to FP16 MMA even with quantized FP8 inputs; emitted instruction types distinguish this fallback.

TMA prototypes preserve randomized paged-cache addressing and relative bias. The transposed TMA candidate excludes cache conversion cost. Automatic warp-specialization failures are compiler results, not evidence that manual warp specialization cannot work.

No end-to-end serving integration or throughput improvement is established by these microbenchmarks. Larger query tiles, deeper pipelines and transposed layouts are not assumed improvements merely because they reduce one resource metric.
