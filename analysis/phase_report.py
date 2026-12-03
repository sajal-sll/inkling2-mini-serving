"""Conservative kernel attribution and interval-union utilization from Torch traces."""
import argparse
import bisect
from collections import Counter
import gzip
import json
from pathlib import Path
import re


def category(name):
    if 'void humming<' in name:
        return 'expert_gemm'
    if any(s in name for s in ['_rel_attention_kernel','_rel_attention_native_fp8_kernel','_rel_decode_combine_kernel','_rel_verify_kernel']):
        return 'attention_core'
    if '_attn_prologue_kernel' in name:
        return 'attention_prologue_cache_write'
    if any(s in name for s in ['_qr_rel_kernel','_gate_sink_kernel']):
        return 'attention_relative_bias_and_output_gate'
    if any(s in name for s in ['nvjet_', 'cublas', 'cutlass', 'gemv', '_k_group_kernel', '_k_group_tma_kernel']):
        return 'other_gemm_and_reduction'
    if any(s in name for s in ['moe_align','count_and_sort_expert_tokens','_select_kernel','_combine_kernel','_swiglu_kernel']):
        return 'expert_routing_dispatch_activation'
    if 'convMixKernel' in name:
        return 'short_convolution'
    if any(s in name for s in ['norm','_attn_res_']):
        return 'normalization_and_residual'
    if any(s in name for s in ['softmax','sample','logit','topk']):
        return 'sampling_and_logprobs'
    return 'unclassified'


def union_duration(intervals):
    end=None
    total=0
    for a,b in sorted(intervals):
        if end is None or a>end:
            total+=b-a
            end=b
        elif b>end:
            total+=b-end
            end=b
    return total


def analyze(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f: events=json.load(f)['traceEvents']
    kernels=[e for e in events if e.get('cat')=='kernel' and e.get('ph')=='X']
    if not kernels: raise ValueError('Trace has no GPU kernels')
    names=Counter(); groups=Counter()
    for e in kernels:
        names[e['name']]+=e['dur']
        groups[category(e['name'])]+=e['dur']
    total=sum(names.values())
    activity=[e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('ph')=='X']
    start=min(e['ts'] for e in activity); end=max(e['ts']+e['dur'] for e in activity)
    active=union_duration([(e['ts'],e['ts']+e['dur']) for e in activity])
    annotations=Counter(e['name'] for e in events if e.get('cat')=='user_annotation')
    gpu_steps=sorted([e for e in events if e.get('cat')=='gpu_user_annotation'],key=lambda e:e['ts'])
    starts=[e['ts'] for e in gpu_steps]
    step_groups={}
    exact_steps={}
    for e in kernels:
        i=bisect.bisect_right(starts,e['ts'])-1
        step=gpu_steps[i] if i>=0 and e['ts']+e['dur']<=gpu_steps[i]['ts']+gpu_steps[i]['dur']+1 else None
        label='unassigned'
        if step:
            m=re.fullmatch(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)',step['name'])
            if m:
                label='decode_only' if int(m[2])==0 else ('mixed_prefill_decode' if int(m[4]) else 'prefill_only')
        step_groups.setdefault(label,Counter())[category(e['name'])]+=e['dur']
        if step:
            exact_steps.setdefault(step['name'],Counter())[category(e['name'])]+=e['dur']
    return dict(trace=str(path),kernel_count=len(kernels),summed_kernel_ms=total/1000,
        gpu_trace_span_ms=(end-start)/1000,gpu_active_union_ms=active/1000,
        gpu_active_fraction=active/(end-start),
        categories={k:dict(ms=v/1000,percent_kernel_time=100*v/total) for k,v in groups.most_common()},
        kernels=[dict(name=k,ms=v/1000,percent_kernel_time=100*v/total,category=category(k)) for k,v in names.most_common()],
        iterations=dict(annotations),
        by_step_type={label:{k:dict(ms=v/1000,percent_kernel_time=100*v/sum(counts.values())) for k,v in counts.most_common()} for label,counts in step_groups.items()},
        by_iteration_name={label:dict(iterations=annotations[label],categories={k:dict(ms=v/1000,ms_per_iteration=v/1000/annotations[label],percent_kernel_time=100*v/sum(counts.values())) for k,v in counts.most_common()}) for label,counts in exact_steps.items()},
        caveat='Profiled sample, not unprofiled throughput. Shares use summed kernel durations; GPU activity uses interval union. Memory reads and arithmetic overlap inside attention. Unclassified kernels are retained.')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('run_ids',nargs='+')
    parser.add_argument('--output',default='reports/vllm-phase-timings.json')
    args=parser.parse_args()
    output=[]
    for run in args.run_ids:
        root=Path('results')/run/'raw'
        for path in (root/'traces').glob('*.pt.trace.json.gz'):
            r=analyze(path); r['run_id']=run
            r['config']=json.loads((root/'config.json').read_text())
            output.append(r)
    Path(args.output).write_text(json.dumps(output,indent=2))
    for r in output:
        print(r['run_id'],r['iterations'],r['categories'],'active_fraction',r['gpu_active_fraction'])


if __name__=='__main__':main()
