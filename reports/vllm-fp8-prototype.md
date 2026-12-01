# Experimental vLLM FP8 KV cache on H100

Stock support remains disabled for this model/GPU combination. The pinned
vLLM implementation already contains FP8 E4M3 cache reads in its Hopper Triton
relative-attention kernels. The custom adapter permits that dtype on SM90
without changing the model weights or substituting SGLang kernels. It uses
unit KV scales; calibrated scales are not implemented by this prototype.

Before enabling full-model serving, an H100 probe tested interleaved K/V cache
strides, randomized page mappings, full/sliding-window attention, relative bias,
and gated decode with 1/2/4 KV splits at valid decode shapes. It also tested a
32-token prefill chunk through the prefill entrypoint. FP8 outputs matched the
explicitly dequantized BF16 cache reference exactly in all tested cases. The
maximum difference from independent dense float32 attention was below 0.00033.
See [raw kernel validation](vllm-fp8-kernel-validation.json).

Two earlier probe attempts exposed mistakes in the test itself: the gate tensor
was initially allocated per head instead of per feature, and a 32-token query
chunk was incorrectly sent to the bounded decode/verify entrypoint. The final
probe uses the actual tensor and dispatch contracts and passed all cases.

Full-model validation submissions:

| Cache | Config | Run ID |
|---|---|---|
| Custom FP8 | `configs/vllm-custom-fp8-quality.json` | `9ad159338fb94eb98444c39ad9e70e75` |
| BF16 | `configs/vllm-custom-bf16-quality.json` | `765c711c4a7f42e991309d7a63bc47b3` |

These runs use the same token-ID prompts, 2K input / 32 output tokens, eager
execution, and a small teacher-forced log-probability diagnostic. They are
validation runs, not sustained throughput measurements. No vLLM FP8 speedup or
full-model quality claim is established until their results are checked.

## Full-model validation result

Both runs completed on one H100 with 8/8 successful measured requests.
The eight teacher-forced C4 prompt hashes match between runs. Mean tail NLL
was 6.382034253849311 for FP8 and 6.397048743069919 for BF16. This small diagnostic does not establish broad quality equivalence.

Short eager-mode throughput was 15.58 versus 12.10 output tokens/s.
These 2K-input/32-output, concurrency-one smoke results do not establish a
steady-state speedup or predict graph-enabled batched serving performance.
