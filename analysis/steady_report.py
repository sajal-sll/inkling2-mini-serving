"""Matched sustained windows, resource statistics and explicit model matmul estimate."""
import csv
import json
from pathlib import Path
import statistics


def request_flops(length, output):
    c=json.loads(Path('configs/model-architecture.json').read_text())['text_config']
    h,heads,kv,d=c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],c['head_dim']
    loop=c['loop_config']; core=loop['core_end']-loop['core_start']
    visits=c['num_hidden_layers']+(loop['num_passes']-1)*core
    local=sum((loop['num_passes'] if loop['core_start']<=i<loop['core_end'] else 1) for i in c['local_layer_ids'])
    full=visits-local
    experts=6*h*c['intermediate_size']*c['num_experts_per_tok']*visits
    projection=2*h*(3*heads*d+2*kv*d+heads*c['d_rel']+heads)*visits
    router=2*h*c['n_routed_experts']*visits
    rel=2*heads*c['d_rel']*c['rel_extent']*visits
    controllers=(loop['num_passes']-1)*core*4*8*h*loop['gate_rank']
    # Prompt predicts the first output; O-1 additional transformer tokens follow.
    tokens=length+output-1
    window=c['sliding_window_size']; n=min(tokens,window)
    local_pairs=n*(n+1)//2+max(0,tokens-window)*window
    full_pairs=tokens*(tokens+1)//2
    attention=4*heads*d*(local*local_pairs+full*full_pairs)
    logits=2*h*c['vocab_size']*output
    return dict(total=(experts+projection+router+rel+controllers)*tokens+attention+logits,
        effective_layers=visits,local_layers=local,full_layers=full,
        expert_flops_per_transformer_token=experts,projection_flops_per_transformer_token=projection,
        router_flops_per_transformer_token=router,relative_projection_flops_per_transformer_token=rel,
        controller_flops_per_transformer_token=controllers,attention_flops_per_request=attention,
        logits_flops_per_request=logits)


def main():
    registry=json.loads(Path('results/steady-vllm-campaign.json').read_text())
    rows=[]; pending=[]
    for run in registry['runs']:
        root=Path('results')/run['run_id']/'raw'
        state=root/'result.json'
        if not state.exists() or json.loads(state.read_text())['status']!='completed':
            pending.append(run); continue
        cfg=json.loads(Path(run['config']).read_text())
        windows=[json.loads(p.read_text()) for p in sorted(root.glob('*.summary.json'))]
        assert len(windows)==3 and all(not w['failed_requests'] and w['emitted_output_tokens']>0 for w in windows)
        resources=json.loads((root/'resources.json').read_text())['resources']
        stats=[resources[p.name] for p in sorted(root.glob('*.summary.json'))]
        rates=[w['output_tokens_per_s'] for w in windows]
        sample_total=sum(s['samples'] for s in stats)
        duration=sum(w['finished_at']-w['started_at'] for w in windows)
        length=cfg['measure_input_lengths'][0]
        flops=request_flops(length,512)
        rps=sum(w['completed_requests_in_window'] for w in windows)/duration
        tflops=rps*flops['total']/1e12
        row=dict(run_id=run['run_id'],input_length=length,concurrency=cfg['concurrencies'][0],
            kv_cache=cfg['kv_cache_dtype'],median_output_tokens_s=statistics.median(rates),
            min_output_tokens_s=min(rates),max_output_tokens_s=max(rates),
            last_first_window_ratio=rates[-1]/rates[0],max_subwindow_cv=max(w['subwindow_cv'] for w in windows),
            mean_gpu_utilization=sum(s['mean_gpu_utilization']*s['samples'] for s in stats)/sample_total,
            mean_power_w=sum(s['mean_total_power_w']*s['samples'] for s in stats)/sample_total,
            peak_gpu_memory_mib=max(s['peak_gpu_memory_mib'] for s in stats),
            peak_kv_cache_usage_fraction=max(s.get('peak_kv_cache_usage_fraction',0) for s in stats),
            measured_preemptions=sum(s['preemptions_delta'] for s in stats) if all(s.get('preemptions_delta') is not None for s in stats) else None,
            completion_equivalent_matmul_tflops=tflops,bf16_equivalent_estimated_mfu=tflops/989,
            completed_requests=sum(w['completed_requests_in_window'] for w in windows),
            p95_latency_s_median=statistics.median(w['latency_s_p95'] for w in windows))
        rows.append(row)
    report=dict(rows=rows,pending=pending,flop_examples={str(n):request_flops(n,512) for n in [2048,32768]},
        mfu_convention='Estimated useful model matmul FLOPs per completed request times completion rate / 989e12 dense BF16 FLOPs/s. Same denominator for FP8 KV, which does not change math. Includes 48 layer visits (40 local, 8 full), 8 routed experts, projections, router, relative projection, loop controllers, causal attention and output logits. Excludes scalar ops, short convolutions, AttnRes mixing, kernel padding and recomputation. Completion-based window boundary estimate, not exact instruction-level HFU or exact model MFU.')
    Path('reports/vllm-steady-results.json').write_text(json.dumps(report,indent=2))
    if rows:
        with Path('reports/vllm-steady-results.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
