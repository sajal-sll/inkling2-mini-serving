# Experimental H100 FA4 FP8 KV cache

This experiment retains the original Inkling model weights. It stores KV in FP8
E4M3 and converts KV inside the attention kernel; it does not introduce FP8
attention matrix multiplication or FP8 model weights. The serving image remains
the pinned SGLang digest, with recorded source overlays in each disposable
worker. These changes are not a stock SGLang configuration.

## Correctness work

The explicit reference converts quantized cache pages into BF16, runs the
existing FA4 implementation, and checks an independent float32 attention
calculation. Tests cover mixed KV lengths, non-contiguous page tables and page
boundary tails, causal/full and 1024-token sliding-window attention, decode and
chunked-prefill queries, and 24-query-head/8-KV-head grouped-query attention.

The reference probe passed all four cases: the existing score-modifier callback
matched the specialized relative-bias output exactly; maximum absolute error
against dense float32 was below 0.0005. Raw results: [reference](fa4-probe-reference.json).

The fused candidate instantiates the existing Hopper FP8 staging/cast algorithm
at head dimension 128, allows FP32 attention output, and represents relative bias
through the existing score modifier. It does not remove the guards for staged
relative bias, non-paged cache, or unsupported formats. All four GPU cases
passed output and log-sum-exp tolerances. Largest fused-vs-reference absolute
output error was 0.000334. Raw results: [fused](fa4-probe-fused.json).

Kernel tests are not model-quality validation. The fused path computes using
FP16 after narrowing BF16 queries and converting FP8 KV; its scale handling and
rounding differ from explicit BF16 dequantization. Both tests use non-unit,
per-request/per-head scales. Full-model runs currently use the backend's
default scalar scales (1.0), so accuracy must be measured separately.

## Serving validation

The custom serving adapter disables the compact decode path, uses one KV split
and disables packed GQA on the FP8 wrapper path. It retains the standard
Inkling projection and gate/sink path. CUDA graphs are disabled for the initial
full-model tests. Reference serving dequantizes complete per-layer cache
buffers into temporary tensors, so it is a correctness aid, not a deployable
performance result.

| Experiment | Run ID |
|---|---|
| Full-model explicit reference retry | `e00cea0a9a88476c82498d49596a0add` |
| Fused FP8 + log-probability diagnostic | `1974c91fef994a189ed8a7bb9ecd9add` |
| BF16 control + log-probability diagnostic | `3787bfe5af63432ca6cc9e33ca802936` |

The fused FP8 and BF16 quality runs completed with zero failed measured requests. The explicit reference produced one successful measured cell; its orchestration restarted and was still running at last collection. The diagnostic scores the final
256 tokens of eight fixed C4 input prompts under teacher forcing. It measures
a distribution shift on a small sample, not downstream task accuracy.

The mean tail negative log likelihood was 6.3816918693 for fused FP8 and
6.3853507567 for BF16. This small-sample result does not establish task-quality
parity. See [FP8 diagnostic](fa4-quality-fused.json) and
[BF16 diagnostic](fa4-quality-bf16.json).

Eager-mode smoke rates (2K input, 32 output, concurrency 1, eight requests):
explicit reference 9.377 tokens/s; fused FP8 10.267; BF16 10.502. The fused path
showed no speedup in this smoke test. These rates are not comparable to the
prior production-style sweeps with CUDA graphs and 512 output tokens.

The next matched sweep enables CUDA graphs and uses the score-modifier bias
path, unpacked GQA and one KV split in both custom FP8 and custom BF16. Both
disable compact decode. It covers 2K/32K inputs, 512 outputs and concurrency
1/16/64. Configs are `sglang-fused-benchmark.json` and
`sglang-bf16_control-benchmark.json`. Throughput and resource results are recorded below.


Submitted graph-enabled benchmark runs:

- Fused FP8: `343d0ad1974c42ed807f99a07fc534a7`
- BF16 control: `6a50d7239abb481283dc1273c8e921b6`

All eight diagnostic prompt hashes match between the full-model FP8 and BF16
runs. Local harness checks: 17 unit tests passed.

## Completed graph-enabled comparison

Both runs completed all six configurations with zero failed requests. The 132
prepared prompt hashes at each input length match across runs. Each run used
one H100 80GB, fixed 512-token outputs, plain decoding, and disabled prefix caching.

| Input | Concurrency | FP8 tokens/s | BF16 tokens/s | FP8 change |
|---:|---:|---:|---:|---:|
| 2048 | 1 | 101.7 | 106.5 | -4.6% |
| 2048 | 16 | 481.8 | 505.5 | -4.7% |
| 2048 | 64 | 724.3 | 780.6 | -7.2% |
| 32768 | 1 | 42.2 | 46.8 | -9.8% |
| 32768 | 16 | 106.9 | 115.4 | -7.4% |
| 32768 | 64 | 100.5 | 118.2 | -14.9% |

FP8 was slower in all tested cells (4.6–14.9%). At 32K/concurrency 64,
p95 request latency was 448.9 seconds with FP8 versus 372.9 seconds with BF16.
This prototype is not a throughput improvement and is not recommended over
the stock serving path. The simplified custom path also underperforms the
previous stock SGLang results; no profiling attribution has been established.

Peak allocated GPU memory was 80862 MiB (FP8) versus 80660 MiB (BF16).
Both used a 90% static pool setting plus graph allocations; FP8 cache storage
does not imply lower observed total allocation when the pool reserves the
available memory. A larger cache capacity is not itself a throughput gain.

Mean tail NLL on eight C4 prompts per context: 2K FP8 6.38169 / BF16 6.38535;
32K FP8 4.03578 / BF16 4.08431. Lower is better, but this small diagnostic
does not establish quality equivalence or improvement on downstream tasks.

These are single-pass screening measurements, not repeated performance
validation. Configurations at concurrency 1/16/64 measured 8/32/128 requests.
Raw compact results: [CSV](fa4-fp8-comparison.csv).
