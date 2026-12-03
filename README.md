# Inkling 2 Mini H100 benchmarks

This repository contains the H100 serving benchmarks and experimental FP8 attention
work for Inkling-2-Mini. Start with the [FP8 effort guide](reports/fp8-effort.md)
for implementation boundaries, measured results, reproduction commands, and remaining work.
The model, datasets, and serving images are pinned; raw GPU traces live on the Modal
Volume and are excluded from Git.

The [academic report](reports/fp8-serving-study.md) describes the compatibility patches,
kernel optimizations, negative results, and completed experimental vLLM integration.
The selected native-FP8 prefill kernel improves measured 32K serving throughput by
5–7%; isolated kernel gains are 44–49% versus BF16 attention math. This is an opt-in
experimental serving path, with unchanged mixed-precision experts and dedicated decode.

## Hardware targets

| Target | Location | Stack |
|---|---|---|
| H100 (Modal) | repository root: `modal_*.py`, `configs/`, `reports/`, `tests/` | vLLM on Modal |
| DGX Spark (GB10) | [`dgx-spark/`](dgx-spark/README.md) | SGLang, NVFP4, run locally |

Everything else in this README covers the H100 work. The DGX Spark experiment is
self-contained in `dgx-spark/` and has its own README and results.

## Start with the smoke test

1. Clone `https://github.com/sajal-sll/inkling2-mini-serving` and enter the checkout.
2. Install with `uv sync` and authenticate Modal using the existing local configuration.
3. The checked-in `configs/artifacts.json` pins the vLLM image. To deliberately resolve
   new versions, run `uv run python -m inkling_bench.preflight` and review its output in
   `results/preflight.json` before updating the checked-in pins. `BENCH_IMAGE` can override
   the image with another immutable digest.
   The official recipe currently requires nightly support and a compatible CUDA driver.
4. Run `uv run modal run modal_app.py::main --config configs/smoke.json`.
5. Download the raw logs using the command printed by the run. Inspect the hardware,
   engine startup, effective quantization, actual outputs, and telemetry before proceeding.
6. Run `uv run modal run modal_app.py::main --config configs/baseline.json` only after the
   smoke test succeeds. Split the baseline into smaller context-specific JSON configs
   if the two-hour run limit prevents completion.

The CPU preparation job downloads a revision-pinned model and C4 validation text before
allocating a GPU. Input lengths are measured after applying the tokenizer's chat template.
The GPU worker asserts exactly one H100; Modal's `H100!` prevents H200 upgrades.
No automatic retries are configured. Each GPU invocation is bounded by the configured
worker timeout (maximum two hours), with a 7,500-second outer Modal timeout.
This is a per-run runtime cap, **not an account-level dollar cap**. Set a Modal account
budget before a full campaign. CPU preparation, image builds, startup, storage, and
container shutdown may add billable resources outside the worker timing interval.

## What is measured

- Fixed-output, real-text chat requests with temperature and seed recorded.
- Successful generated/input tokens per wall second, request throughput, failures.
- First text/reasoning event latency, end-to-end latency, and average time per output
  token (TPOT); completion counts include reasoning tokens as reported by the server.
- Raw streaming event timestamps. **Events are not tokens**; this harness does not
  claim token-level inter-token latency, especially with speculative decoding.
- One-second NVIDIA telemetry, host CPU/RAM, and raw engine Prometheus metrics.
- Engine readiness time measured separately; full Modal scheduling/download latency
  and actual billing still require Modal logs/account usage.

Throughput uses all completed batch wall time, including fill and drain. It is not a
steady-state-only estimate. Failed/truncated requests contribute no successful tokens.
Warmup uses separate samples. Prefix caching and speculation are off in the baseline.
Erroring cells stop the concurrency ramp for that workload. Summaries flag fewer than
1,000 successful samples as insufficient for confident tail estimates.

Optional `arrival_rate` sets Poisson arrivals. Requests wait in the bounded client pool;
reported latency includes this client queue. This measures the configured admission
policy, not unconstrained direct arrivals at the engine. A zero/absent rate uses closed-loop
clients. The client runs on the GPU container CPU, so a separate client deployment and
CPU saturation checks are required before claiming endpoint capacity.

## Reproducibility and outputs

Model and dataset commits, prompt source hashes, exact configurations, image reference,
installed packages, hardware, server command, and sample IDs are persisted on the
`inkling2-mini-benchmark` Modal Volume. The image must be digest pinned. Added Python
dependencies currently resolve during image build and are recorded by `pip freeze`;
freeze those versions after the first successful compatibility run.
Copy the resolved `model_revision` and `dataset_revision` into subsequent experiment
configs so comparisons cannot silently use different checkpoints or dataset versions.

Raw requests, summaries, engine logs, and telemetry live under `results/<run-id>` on
the Volume. Local results contain the returned summary. Aggregate downloaded raw results:

```sh
python3 analysis/summarize.py results > results/summary.csv
python3 -m unittest discover -s tests -v
```

## Original campaign plan (historical; see reports for completed work)

1. Validate the runtime, token accounting, generated text, GPU metrics, and memory
   footprint. Inspect loop-aware local/global KV allocation; do not infer it from the
   checkpoint size. Validate the server flags against the pinned engine.
2. Baseline contexts: 512, 2K, 8K, 32K, 64K, 128K with 512 generated tokens and
   concurrency 1–64. Stop at capacity/error limits. Compare context-specific maximum
   length settings rather than assuming one large configured limit is free.
3. Expand outputs to 128 and 2K near promising operating points; probe up to 256K
   total context while reserving output space. Record unsupported/OOM cells explicitly.
4. Tune batch-token budgets, sequence limits, memory fraction, graphs, supported KV
   precision, and DSpark draft lengths. Use realistic text and record acceptance rates.
5. Add explicit shared-prefix cold/warm experiments, LongBench natural-stopping quality
   evaluation, and held-out quality gates before precision changes. The current harness
   is fixed-length C4 only; it is not a quality evaluator.
6. Validate SGLang on H100, two independent replicas versus supported TP/EP configurations,
   then four GPUs only when justified. Current worker intentionally accepts one GPU only.
7. Repeat finalists at least three times with enough requests and duration to characterize
   tails and steady state; inspect client CPU saturation. Add external endpoint measurements.
8. Publish throughput/latency/memory curves, actual cost accounting, and reproducible
   recommended configurations. No optimal configuration can be claimed before measurement.

## Detached execution

For long runs, use cloud orchestration so laptop sleep or a lost local connection
does not cancel the GPU workload:

```sh
uv run modal run --detach modal_app.py::main --config configs/baseline.json --background
uv run python -m inkling_bench.collect <printed-run-id> --full
uv run python analysis/report.py results
```

The launcher persists a local submission record and prints the run ID. The cloud
orchestrator writes `result.json` on the Modal Volume when finished, including errors.
The collector can be rerun for progress; without `--full` it fetches JSON summaries
and manifests. It does not label a missing final result as a successful run.

Three detached comparisons were submitted on November 30, 2026:

| Configuration | Run ID | Modal app |
|---|---|---|
| Baseline, OMP 8 | `6847acd4a3484ceeac000cd159c9fe8d` | `ap-RgiZUoy7Mz60ANS9jp6pk0` |
| OMP 1 | `5eedfa355a154ed7be7a41572d18c470` | `ap-fudsMrCQtIQbJmlT0qg5Ea` |
| OMP 1 + DSpark 7 | `b10c15f7d2a84c47be416a42e4232cef` | `ap-s5J539bNAKO6eGVJE6sKpe` |

Earlier attached baseline/thread runs were interrupted by a local network outage.
Recovered cells are retained separately; those runs are not complete sweeps.

## References

- Model: https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Model recipe: https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini
- Modal hardware selection: https://modal.com/docs/guide/gpu
- Dataset: https://huggingface.co/datasets/allenai/c4 (ODC-BY; source hashes retained)
- LongBench: https://huggingface.co/datasets/zai-org/LongBench

## First measured smoke test

Run `35372f4f7f054445932e1647f9d01761` used one NVIDIA H100 80GB HBM3,
vLLM `0.34.1rc1.dev337+g87d2ad0e7`, and the pinned official mixed-precision checkpoint.
All 16 requests succeeded and server-reported token counts matched preparation.

| Input / output tokens | Concurrency | Successful output tokens/s | Requests |
|---|---:|---:|---:|
| 512 / 128 | 1 | 155.62 | 8 |
| 512 / 128 | 2 | 195.30 | 8 |

Engine readiness took 128.1 seconds. The engine reported 18.24 GiB for model loading;
NVML observed about 66.1 GiB during measurement because the engine reserves a large
KV pool. Neither number establishes minimum practical VRAM. The concurrent smoke
cell included a first-use latency effect; subsequent sweeps warm each concurrency
before measurement. Eight samples are insufficient for reliable tail estimates.

## SGLang comparison

The pinned SGLang image is recorded in `configs/sglang-artifacts.json`. Its H100
smoke run `ee757ce2a6b94226a3b5389b84883e7f` completed both cells without request
failures: 168.93 output tokens/s at concurrency 1 and 285.62 at concurrency 2,
with 512 input / 128 output tokens and eight measured requests per cell. These
small smoke measurements do not establish a backend winner.

The matched plain-decoding sweep uses `configs/sglang-sweep.json`: the same pinned
model and C4 prompt pool as the vLLM OMP-1 sweep, six input lengths from 512 to
131072, 512 output tokens, concurrency 1–64, prefix caching disabled, and a
7200-second worker limit. SGLang's static memory fraction and vLLM's memory
utilization are both 0.9; their internal allocations can differ.

Submitted November 30, 2026: run `6f6bb330c57c46d79b04aed4f9f9ed62`,
[Modal app](https://modal.com/apps/seamless/main/ap-JakRhgdMxoPFwHK3eWIhvc).
Submission is not evidence that all sweep cells completed. Retrieve status and
measurements with:

```sh
.venv/bin/python -m inkling_bench.collect 6f6bb330c57c46d79b04aed4f9f9ed62
```

The initial SGLang sweep failed warmup: the server reported 32763 input tokens
for a prepared 32768-token chat prompt. No sweep cells were measured. SGLang's
built-in Inkling renderer differs from the Hugging Face preparation path; the
exact-count guard remains enforced.

A paired retry uses `/v1/completions` with explicit token-ID prompts rendered
from the pinned checkpoint. Each worker persists per-prompt token-ID SHA-256
hashes for cross-backend verification. Both backends use this API for the new
comparison; do not conflate it with the earlier chat-API sweep.

| Backend | Config | Submitted run |
|---|---|---|
| SGLang | `configs/sglang-token-ids.json` | `04691ca4659c4ab49cf78f84014b0c3c` |
| vLLM | `configs/vllm-token-ids.json` | `d93b05df94e547d9a6f2cc42fc38bf3b` |

The retry covers 2048 and 32768 input tokens, 512 output tokens, and concurrency
1, 16, and 64 on one H100 per run, with a one-hour worker limit each. Results
and input hashes must be collected and verified before drawing conclusions.

Both token-ID comparison runs completed all six cells with zero failed requests.
The 132 prompt hashes at each input length match across backends. Compact results
are retained in [reports/backend-comparison.csv](reports/backend-comparison.csv).

| Input tokens | Concurrency | SGLang output tokens/s | vLLM output tokens/s |
|---:|---:|---:|---:|
| 2048 | 1 | 171.03 | 165.04 |
| 2048 | 16 | 772.40 | 1155.18 |
| 2048 | 64 | 1517.71 | 2171.80 |
| 32768 | 1 | 104.44 | 112.18 |
| 32768 | 16 | 171.35 | 273.12 |
| 32768 | 64 | 180.05 | 287.02 |

These are single-pass screening measurements, plain decoding, one H100 per
backend, with 512 generated tokens per request. The configurations are matched
but internal memory allocation and scheduling differ; this is not an exhaustive
SGLang tuning study. Concurrency 1/16/64 used 8/32/128 measured requests,
respectively, so tail latency estimates are preliminary.

## FP8 KV-cache comparison

The matched FP8 E4M3 KV-cache experiment retains the original mixed-precision
weights and token-ID inputs. Configurations are `configs/sglang-fp8-kv.json` and
`configs/vllm-fp8-kv.json`, each bounded to one H100 and one hour.

| Backend | Submitted run | Baseline run |
|---|---|---|
| SGLang | `4e1e4b3e80164e60ae75444be667fe30` | `04691ca4659c4ab49cf78f84014b0c3c` |
| vLLM | `4a5f5b6415c5487aa91a1297c0b0cbcb` | `d93b05df94e547d9a6f2cc42fc38bf3b` |

Both pass `--kv-cache-dtype fp8_e4m3`. Backend-default scale handling is retained;
no offline KV-scale calibration is supplied. Confirm runtime support in logs
before interpreting performance. Token counts and prompt hashes are checked,
but these throughput runs do not establish quality parity with BF16 KV cache.

Both initial FP8 starts failed before measurement. SGLang allocated FP8 cache
but FA4 rejected head dimension 128 on SM90 and recommended FA3. vLLM rejected
the cache dtype: its Inkling H100 implementation permits only auto/BF16. The
newer nightly `94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1` has the same H100
restriction, so no newer-image GPU retry was launched.

The SGLang retry uses FA3 for both FP8 and a new BF16 control:

| KV cache | Config | Submitted run |
|---|---|---|
| FP8 E4M3 | `configs/sglang-fp8-kv-fa3.json` | `5aed5a4f16244499805e862b47387f87` |
| BF16 (auto) | `configs/sglang-bf16-kv-fa3.json` | `33aad96a1f374f078551f6ccb93ef4dc` |

These submissions are not yet measured results. The separate
[FP8 weight investigation](reports/fp8-weights-investigation.md) documents
conversion feasibility and the different Hopper expert-compute paths.

The FA3 retry and BF16 control both failed during startup with
`AssertionError: Inkling2 requires FA4 attention`; neither produced measured
cells. Thus the pinned SGLang model requires FA4, while its FA4 implementation
rejects H100 FP8 E4M3 cache at this model's head dimension 128. The generic
recommendation to use FA3 is not applicable to this model implementation.
Together with vLLM's explicit H100 dtype restriction, this prevents a supported
FP8 KV-cache comparison on the tested builds. No FP8 throughput or quality
result has been obtained. All four FP8-related jobs have terminated.

## Custom FA4 prototype

The stock-backend limitations above remain valid. An opt-in source overlay now
extends the H100 FP8 cache path to 128-wide heads and represents Inkling's bias
through its existing score modifier. Kernel tests and a full-model smoke test
passed; the small C4 log-probability diagnostic shows a small difference from
BF16. No performance gain has been established. The matched CUDA-graph-enabled
benchmark is pending. See [the experiment report](reports/fa4-prototype.md) for
raw numerical checks, limitations, and run configurations.

The custom FA4 graph-enabled FP8/BF16 comparison is now complete: all six
configurations per run succeeded, but FP8 was 4.6–14.9% slower than the matched
custom BF16 control. It is a working experimental integration, not a throughput
improvement. Results and quality limitations are in
[the completed report](reports/fa4-prototype.md) and
[CSV](reports/fa4-fp8-comparison.csv).

### Sustained FP8 analysis and profiling

The current measured comparison is documented in
[H100 performance analysis](reports/h100-performance-analysis.md), with
[phase timings](reports/vllm-phase-timings.json),
[steady results](reports/vllm-steady-results.csv), and an explicit
[MFU estimation implementation](analysis/steady_report.py).

Serving comparisons change KV-cache precision only. Native FP8 attention
arithmetic is a separate isolated kernel experiment; its full 8K/32K prefill
measurements must not be presented as model-serving throughput. Phase traces
are also separate from unprofiled sustained throughput runs.

The [V-layout optimization experiment](reports/native-attention-v-layout.md)
reduced native FP8 shared-store bank conflicts but regressed runtime through
increased global-load traffic and register spilling. It remains opt-in.
Reproduce timing with `modal run --detach modal_profile.py::optimize_layout`
and counters with the same command plus `--profile`.

The follow-up [packed-load and tile sweep](reports/native-attention-packed-tuning.md)
tests ten configurations while preserving the original KV cache layout for the
winning candidate. Reproduce with `modal run --detach modal_profile.py::tune`;
its counter comparison uses `--profile-config configs/profile-packed-attention.json`.
