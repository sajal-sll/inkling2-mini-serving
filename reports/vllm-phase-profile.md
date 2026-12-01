# vLLM phase timing capture

Four matched H100 profiling runs completed for FP8/BF16 KV at 2K/32K input,
concurrency 16 and 512 output tokens. CUDA graphs were enabled. Each captures
100 engine iterations after 180/300 seconds of continuous warmup and at least
two full-response completions per client. An additional 800-iteration FP8
32K trace captures mixed prefill/decode work.

[Consolidated measured analysis](h100-performance-analysis.md) reports phases,
utilization, explicit MFU estimates, and sustained throughput. GPU kernel
interval unions avoid double-counting overlap. Matched batch-16 decode steps
are compared separately from mixed prefill/decode steps. Kernel timings include
profiler overhead and must not be used as unprofiled serving throughput.

Registry: `results/profile-vllm-campaign.json`. Summaries:
`vllm-phase-timings.json` and `vllm-prefill-phase-timings.json`.

A separate matched full-32K native-attention capture succeeded with Nsight
Compute on H100, run `7a63d5236851441d9b2a07d0e7fa1c21`.
[Hardware-counter analysis](native-attention-counters.md) identifies increased
shared-store bank conflicts and MIO pressure in the FP8 arithmetic prototype.
Those are isolated-kernel counters, not hardware counters for whole serving.

KV reads, conversion and arithmetic overlap within fused kernels. Neither
trace timings nor aggregate counters give additive elapsed-time percentages
for those internal operations. The earlier 30% KV-read example was hypothetical.
