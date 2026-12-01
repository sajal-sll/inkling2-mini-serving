"""Render the scoped steady/phase/native-attention results without mixing experiments."""
import json
import os
from pathlib import Path
import statistics


def main():
    steady=json.loads(Path('reports/vllm-steady-results.json').read_text())
    phases=json.loads(Path('reports/vllm-phase-timings.json').read_text())
    lines=['# H100 steady serving and native FP8 attention analysis','',
        'All measurements use a single H100 per run. Serving changes only KV-cache precision; native FP8 attention remains an isolated kernel experiment. Model weights are unchanged.', '',
        '## Sustained vLLM serving','',
        'Continuous load, 512 output tokens, CUDA graphs enabled, prefix caching and speculation disabled. Three consecutive five-minute windows at 2K, or ten-minute windows at 32K, follow full-response warmup. These windows are correlated samples from one run, not independent restarts. Token-exact throughput counts emissions crossing request boundaries; failed or unaccounted requests invalidate a run.', '',
        '| Input | Concurrency | KV | Median output tok/s | Window range | GPU busy | Power W | Estimated MFU |',
        '|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in steady['rows']:
        lines.append(f"| {r['input_length']} | {r['concurrency']} | {r['kv_cache']} | {r['median_output_tokens_s']:.1f} | {r['min_output_tokens_s']:.1f}–{r['max_output_tokens_s']:.1f} | {r['mean_gpu_utilization']:.1f}% | {r['mean_power_w']:.0f} | {100*r['bf16_equivalent_estimated_mfu']:.1f}% |")
    lines += ['',f"Completed: {len(steady['rows'])}/8 configurations. Pending: {len(steady['pending'])}.", '',
        'GPU busy is nvidia-smi utilization, not Tensor Core occupancy or achieved FLOPs. MFU is a **BF16-equivalent useful model-matmul estimate** using completed-request rate and 989 TFLOPS dense peak for both KV types. It includes recurrent execution (48 layer visits: 40 local and 8 full), top-8 routed experts, attention projections, routing projection, relative projection, loop controllers, causal QK/PV, and output logits. It excludes scalar operations, short convolutions, AttnRes mixing, padding and recomputation. Completion-window boundaries introduce approximation. This is not instruction-level hardware utilization and does not justify claiming exact model MFU. See the explicit FLOP terms in `vllm-steady-results.json` and `analysis/steady_report.py`.', '',
        '## Phase timing: matched batch-16 decode steps','',
        'These are separate profiled runs at concurrency 16. The 32K BF16 trace includes mixed prefill/decode steps; the table below selects only annotations with zero prefill tokens and exactly 16 decode tokens. Other traces supply 100 such steps; 32K BF16 supplies 32. Each phase is summed kernel time divided by sampled steps, not end-to-end request latency. Sampling and logits outside the execute annotation are excluded here. Whole-trace accounting remains in `vllm-phase-timings.json`.', '',
        '| Input | KV | Expert GEMM ms/step | Attention ms/step | Other GEMM ms/step | Expert share | Attention share |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for r in phases:
        c=r['config']; groups=r['by_iteration_name']['execute_context_0(0)_generation_16(16)']['categories']
        e,a,o=[groups[k] for k in ['expert_gemm','attention_core','other_gemm_and_reduction']]
        lines.append(f"| {c['measure_input_lengths'][0]} | {c['kv_cache_dtype']} | {e['ms_per_iteration']:.3f} | {a['ms_per_iteration']:.3f} | {o['ms_per_iteration']:.3f} | {e['percent_kernel_time']:.1f}% | {a['percent_kernel_time']:.1f}% |")
    lines += ['', 'Other GEMMs include dense projections, low-rank controllers and reductions; they are not all expert work. Routing/dispatch/activation, short convolution, normalization/residuals, cache-write prologue and unclassified kernels are separate in the raw report. The previously quoted 44.5%/46.7% expert shares for 2K used all trace kernels including logits/sampling; the table here deliberately uses the matched execute-step scope.', '',
        'KV read, conversion, dot products and softmax overlap within attention kernels. Their additive time shares cannot be recovered from this trace. GPU activity interval unions are reported separately to avoid double-counting overlaps. A separate controlled Nsight Compute capture now measures native-attention hardware counters; see [counter results](native-attention-counters.md). Those are kernel-level measurements, not counters collected across model serving.', '',
        'Expert-only useful-matmul estimates are roughly 17–18 TFLOPS in the small-batch decode samples (about 1.7–1.8% of dense BF16 peak). In the 32K BF16 mixed-step subset, 525,203 processed tokens over 65 iterations and 6.885 seconds of expert kernel time imply approximately 466 TFLOPS (47% of BF16 peak). This counts 6 × hidden × intermediate × top-k × 48 useful expert FLOPs per processed token and excludes padding/quantization. It is a phase-local estimate, not end-to-end MFU. The workloads differ; it demonstrates batch-size sensitivity rather than a precision comparison.', '',
        '## Sustained native FP8 attention','',
        'The baseline and candidate read identical FP8 KV. The baseline dequantizes to BF16 for matrix products; the candidate uses native E4M3 QK and PV instructions verified in compiled PTX, with FP32 softmax and accumulation. These are batch-2 synthetic attention kernels with 24 query heads, 8 KV heads, head dimension 128, unit KV scales, randomized page mappings and one split. Fixed inputs stay warm in caches.', '',
        'Each path warms for 10 seconds, then three 10-second windows alternate ordering between paths. CUDA graphs contain 20 calls for small/chunked cases and one call for full 8K/32K prefills. Kernel latency is CUDA-event time; useful FLOPs/s and utilization percentages use elapsed wall time. The samples are not independent and do not establish thermal saturation.', '',
        '| Queries / KV / window | BF16 math ms | FP8 math ms | BF16 TFLOPS | FP8 TFLOPS | BF16 useful/peak | FP8 useful/peak |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for rid in ['c66fddd7d0864f72977bd135c83e29c7','dded4ab0f0f3453fa8687f382a4cbb72']:
        r=json.loads((Path('results')/rid/'probe.json').read_text())
        for c in r['cases']:
            windows=c['sustained']['windows']
            med=lambda i,k:statistics.median(w[k] for w in windows[i])
            lines.append(f"| {c['query_length']} / {c['kv_length']} / {c['window'] or 'full'} | {med(0,'cuda_ms_per_call'):.4f} | {med(1,'cuda_ms_per_call'):.4f} | {med(0,'useful_matmul_tflops'):.1f} | {med(1,'useful_matmul_tflops'):.1f} | {100*med(0,'matmul_mfu'):.2f}% | {100*med(1,'matmul_mfu'):.2f}% |")
    lines += ['', 'Useful attention FLOPs = 4 × batch × query heads × head dimension × visible causal query/key pairs. Softmax, bias, quantization and masked padding are excluded. Dense peak denominators are 989 TFLOPS for BF16 and 1,979 TFLOPS for FP8. This is attention-only useful-matmul utilization, not whole-model MFU.', '',
        'Full 32K prefill sustained about 100% GPU busy and 1,980 MHz in both paths, with approximately 483 W for BF16 math and 396 W for FP8 math. Useful throughput was about 165 versus 135 TFLOPS. The native FP8 prototype remains slower even at the larger workload. Lower power at the same clock is consistent with lower effective work throughput, but does not identify the bottleneck. Synthetic relative RMS error was roughly 2.4–2.7% against the same quantized-KV baseline; full-model quality and gated/split-decode integration are unvalidated.', '',
        '## Optimization opportunities ranked by evidence','',
        '1. **Expert GEMM efficiency at decode batch sizes.** Humming already uses indexed/grouped expert GEMM. Top-8 routing gives only 1 or 4 assignments per expert on average at decode batches 16 or 64 across 128 experts. Measure real routing histograms and padded rows, then tune expert tiles and scheduling; do not assume that adding grouped GEMM is a missing feature. Routing skew and padding costs have not yet been measured.',
        '2. **Long-context attention.** At batch-16 decode and 32K context, FP8 KV reduces sampled attention time from about 7.02 to 4.85 ms/step. Tune KV splits, page/layout choices and prefill/decode dispatch while retaining numerical validation. The existing cache-only path is currently more promising than the native-FP8 arithmetic prototype.',
        '3. **Native FP8 shared-memory layout and pipeline.** Nsight measures approximately 7x more shared-store bank conflicts, 33% more shared-memory load instructions, and 3.34x the MIO-throttle stall ratio for FP8. Both paths have only 12.5% achieved warp occupancy and roughly 240 registers/thread, without local spills. DRAM throughput is low. Prioritize layout/swizzle and operand-staging changes, then tile/warp/stage tuning that reduces register pressure. Validate each intervention; these measurements support a bottleneck hypothesis rather than proving a specific fix.',
        '4. **Batching and prefill scheduling.** Concurrency 64 improves aggregate throughput substantially at 2K, while increasing latency. Tune chunked-prefill budgets and concurrency against a latency target; keep prefill, decode and mixed-step profiles separate. Raw GPU busy utilization alone cannot select the optimum.',
        '5. **Dense projections/controllers and fusion.** They remain a material decode-time share. Use shape-specific GEMM selection and reduce small-kernel overhead where a trace identifies an opportunity. Preserve separate attribution from expert routing.', '',
        'These are measured bottlenecks and testable optimization candidates, not claims that a particular tuning change has already improved performance. Full-model native FP8 attention is not enabled by these experiments.', '',
        '## FLOP and execution references','',
        '- [Pinned model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/config.json)',
        '- [Pinned recurrent execution](https://github.com/vllm-project/vllm/blob/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c/vllm/models/inkling2/nvidia/loop.py)',
        '- [Pinned indexed expert GEMMs](https://github.com/vllm-project/vllm/blob/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c/vllm/models/inkling2/nvidia/ops/moe_sm90.py)',
        '- [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/): headline sparse numbers are twice the dense denominators used here.', '',
        '## Reproduction and artifacts','',
        '`python -m analysis.phase_report <four profile run IDs>`',
        '`python -m analysis.steady_report`',
        '`python -m analysis.performance_report`', '',
        'Campaign registries: `results/steady-vllm-campaign.json`, `results/profile-vllm-campaign.json`. Raw traces, requests and telemetry are retained locally under their run IDs and on the Modal volume. Public report artifacts: `vllm-phase-timings.json`, `vllm-steady-results.json`, `vllm-steady-results.csv`, and `native-attention-<run ID>.json`.']
    lines += ['', '## High-concurrency capacity evidence', '',
        'The 32K/concurrency-64 measured telemetry averages 58.92 running and 4.81 waiting requests for FP8 KV, versus 27.94 running and 35.83 waiting for BF16 KV. Mean KV occupancy is 93.1% versus 88.1%, peaking at 99.3% versus 98.2%. All eight sustained configurations have zero measured preemptions. Running requests include prefill and decode; these gauges are not pure decode batch sizes. See `vllm-capacity-metrics.json`. Greater capacity is established, but throughput does not scale proportionally with admitted requests.', '']
    extra=Path('reports/vllm-prefill-phase-timings.json')
    if extra.exists():
        ext=json.loads(extra.read_text())[0]
        base=next(r for r in phases if r['config']['measure_input_lengths']==[32768] and r['config']['kv_cache_dtype']=='bfloat16')
        label='execute_context_1(8178)_generation_14(14)'
        lines += ['## Extended FP8 prefill trace', '',
            'The original FP8 sample contained only decode. An 800-iteration extended trace includes 130 mixed prefill/decode steps. For the shared annotation of 8,178 prefill tokens plus 14 decode tokens:', '',
            '| KV | Samples | Expert GEMM ms/step | Attention ms/step |', '|---|---:|---:|---:|']
        for r in [base,ext]:
            step=r['by_iteration_name'][label];c=step['categories']
            lines.append(f"| {r['config']['kv_cache_dtype']} | {step['iterations']} | {c['expert_gemm']['ms_per_iteration']:.2f} | {c['attention_core']['ms_per_iteration']:.2f} |")
        lines += ['', 'The expert stage is similar while attention differs. However, these annotations do not record each query\'s KV prefix length, so equal token counts do not establish identical attention work. This supports investigating prefill separately; it does not isolate a causal cache-dtype slowdown. Controlled kernel profiles are needed for that attribution. Raw extended trace summary: `vllm-prefill-phase-timings.json`.', '']
    Path('reports/h100-performance-analysis.md').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/private/tmp/inkling-matplotlib')
    os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/inkling-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    labels=[]; columns=[]
    groups=['expert_gemm','attention_core','other_gemm_and_reduction','expert_routing_dispatch_activation','short_convolution','normalization_and_residual','attention_prologue_cache_write']
    for r in sorted(phases,key=lambda r:(r['config']['measure_input_lengths'][0],r['config']['kv_cache_dtype'])):
        c=r['config']; labels.append(f"{c['measure_input_lengths'][0]//1024}K / {'BF16' if c['kv_cache_dtype']=='bfloat16' else 'FP8'} KV")
        g=r['by_iteration_name']['execute_context_0(0)_generation_16(16)']['categories']
        columns.append([g.get(k,{}).get('ms_per_iteration',0) for k in groups])
    left=[0.]*len(columns)
    for j,k in enumerate(groups):
        values=[c[j] for c in columns];ax.barh(labels,values,left=left,label=k.replace('_',' '));left=[a+b for a,b in zip(left,values)]
    ax.set_xlabel('Summed GPU kernel milliseconds per batch-16 decode step')
    ax.set_title('H100 vLLM: profiled decode phases (small unclassified remainder omitted)')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8)
    fig.tight_layout();fig.savefig('reports/h100-decode-phases.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
