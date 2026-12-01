# Sustained FP8/BF16 comparison

This follow-up addresses the short screening batches in the custom SGLang FA4
comparison. It retains the same pinned checkpoint, H100 hardware, prepared
token-ID prompts, 512 output tokens, and disabled prefix caching.

Each configuration gets a continuous closed-loop load generator. Every client
immediately starts another request when the previous request completes. Clients
continue unchanged across warmup and all three measurement windows; requests
are drained only after the last window closes.

| Input / concurrency | Minimum continuous warmup | Measured windows | Worker cap |
|---|---|---|---|
| 2K / 16 | 180 s | 3 × 300 s | 3600 s |
| 2K / 64 | 180 s | 3 × 300 s | 3600 s |
| 32K / 16 | 300 s | 3 × 600 s | 5400 s |
| 32K / 64 | 900 s | 3 × 600 s | 5400 s |

Both FP8 and matched BF16 configurations run separately. Warmup also requires
at least two complete 512-token requests from every client; exceeding the
warmup deadline fails the run. Window repetition measures variation during
one continuous run, not independent restarts or independent statistical samples.

Throughput counts validated output tokens observed on the streaming API inside
each window, including tokens from requests crossing its boundaries. The harness
requests token log probabilities to count tokens even when multiple tokens are
coalesced into one streaming event, and requires their total to match server
usage for every request. This extra response work is identical for both cache
precisions; absolute rates need not match the earlier harness without logprobs.

Request latency uses the cohort that starts within each window, waiting for
those requests to finish after the window if necessary. It is not a completed-
request-only cohort that would preferentially omit slow requests. Failed or
incompletely accounted requests invalidate the run. Five subwindow rates per
window, their coefficient of variation, and first/last ratios reveal changing
behavior; using a middle window does not by itself prove stationarity.

The launch script gates all eight submissions on a real-server short smoke
test. Local boundary, coalesced-token, and continuous-load tests pass. Results
will be recorded in `results/steady-campaign.json`; no sustained performance
conclusion is established until those jobs complete.
