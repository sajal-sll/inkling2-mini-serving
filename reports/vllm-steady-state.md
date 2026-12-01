# vLLM FP8 KV versus BF16 sustained comparison

The matched matrix uses one Modal H100 per run, the pinned vLLM image and model
revision, unchanged native model weights, and the experimental H100 FP8 KV
opt-in. FP8 E4M3 uses unit scales. BF16 uses the stock cache path. CUDA graphs
are enabled for both; prefix caching and speculative decoding are disabled.

Inputs are the same prepared C4 token IDs. Each response contains 512 tokens.
The matrix covers 2K and 32K inputs at concurrency 16 and 64, for eight runs.
The shared [steady-state methodology](steady-state-methodology.md) specifies
continuous load, minimum warmup plus two completions per client, three measured
windows, boundary token accounting, latency cohorts, and drift diagnostics.

The graph-enabled vLLM streaming smoke run is
`ad6917ec700245a2a2fd6b527c675044`. The launcher gates the full matrix on two
successful token-accounted smoke windows and records each submission in
`results/steady-vllm-campaign.json`. Configurations are
`configs/steady-vllm-{fp8,bf16}-{2048,32768}-c{16,64}.json`.

Warmup is at least 3 minutes for 2K, 5 minutes for 32K/concurrency 16, and
15 minutes for 32K/concurrency 64. Measurement is 3 x 5 minutes for 2K and
3 x 10 minutes for 32K. Worker limits are 60 and 90 minutes respectively,
including startup and draining. All eight jobs together have a 10 GPU-hour
worker cap, excluding the short validation job.

All eight runs completed with zero failed measured requests and zero measured
preemptions. Results and profiling interpretation are in
[h100-performance-analysis.md](h100-performance-analysis.md).
Three windows from a single continuous run are correlated,
not independent replicas. Report window rates and drift before interpreting
medians as steady performance. GPU memory reservation can stay similar while
FP8 increases cache token capacity; report capacity separately from allocation.
