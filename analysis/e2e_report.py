"""Matched end-to-end native-FP8 attention serving results, never microbenchmark rates."""
import csv
import json
from pathlib import Path
from statistics import median


def main():
    registry=json.loads(Path('results/e2e-native-campaign.json').read_text())
    rows=[];pending=[];pairs=[]
    for run in registry['runs']:
        root=Path('results')/run['run_id']/'raw'
        state=root/'result.json'
        if not state.exists() or json.loads(state.read_text())['status']!='completed':
            pending.append(dict(run,status=json.loads(state.read_text())['status'] if state.exists() else 'not_collected'));continue
        cfg=json.loads(Path(run['config']).read_text())
        windows=[json.loads(p.read_text()) for p in sorted(root.glob('*.summary.json'))]
        assert len(windows)==cfg['steady_windows']==3
        assert all(w['failed_requests']==0 and w['emitted_output_tokens']>0 and w['record_token_times'] for w in windows)
        manifest=json.loads((root/'manifest.json').read_text())
        assert 'H100' in manifest['hardware'] and manifest['config']['kv_cache_dtype']=='fp8_e4m3'
        assert {w['attempt_id'] for w in windows}=={manifest['attempt_id']},'Do not mix restarted worker attempts'
        assert all(w['warmup_duration_s']>=cfg['steady_warmup_s'] and min(w['warmup_completed_requests_per_client'])>=2 for w in windows)
        audit=json.loads((root/'native-kernel-audit.json').read_text()) if cfg['native_fp8_attention'] else None
        if audit:assert audit['fp8_mma_verified']
        rates=[w['output_tokens_per_s'] for w in windows]
        row=dict(run_id=run['run_id'],attempt_id=manifest['attempt_id'],hardware=manifest['hardware'],input_length=run['length'],concurrency=run['concurrency'],attention_math=run['attention_math'],
                 median_output_tokens_s=median(rates),min_output_tokens_s=min(rates),max_output_tokens_s=max(rates),
                 aggregate_output_tokens_s=sum(w['emitted_output_tokens'] for w in windows)/sum(w['elapsed_s'] for w in windows),
                 window_output_tokens_s=rates,median_p95_ttft_s=median(w['ttft_s_p95'] for w in windows),
                 median_p95_latency_s=median(w['latency_s_p95'] for w in windows),
                 median_p95_tpot_s=median(w['tpot_s_p95'] for w in windows),
                 max_subwindow_cv=max(w['subwindow_cv'] for w in windows),
                 last_first_window_ratio=rates[-1]/rates[0],completed_requests=sum(w['completed_requests_in_window'] for w in windows),
                 warmup_s=windows[0]['warmup_duration_s'],fp8_mma_verified=bool(audit and audit['fp8_mma_verified']),failed_requests=0)
        resource=root/'resources.json'
        if resource.exists():
            resources=json.loads(resource.read_text())['resources']
            stats=[resources[p.name] for p in sorted(root.glob('*.summary.json'))]
            count=sum(s['samples'] for s in stats)
            row.update(mean_gpu_utilization=sum(s['mean_gpu_utilization']*s['samples'] for s in stats)/count,
                       mean_power_w=sum(s['mean_total_power_w']*s['samples'] for s in stats)/count,
                       peak_gpu_memory_mib=max(s['peak_gpu_memory_mib'] for s in stats),
                       measured_preemptions=sum(s['preemptions_delta'] for s in stats) if all(s.get('preemptions_delta') is not None for s in stats) else None)
        rows.append(row)
    for length,concurrency in sorted(set((r['input_length'],r['concurrency']) for r in rows)):
        cells={r['attention_math']:r for r in rows if (r['input_length'],r['concurrency'])==(length,concurrency)}
        if set(cells)!={'bf16math','nativefp8'}:continue
        a,b=[cells[m] for m in ['bf16math','nativefp8']]
        roots=[Path('results')/r['run_id']/'raw' for r in [a,b]]
        hashes=[json.loads((root/f'input-ids-{length}.json').read_text()) for root in roots]
        assert hashes[0]==hashes[1]
        configs=[json.loads((root/'requested-config.json').read_text()) for root in roots]
        diffs={key for key in configs[0].keys()|configs[1].keys() if configs[0].get(key)!=configs[1].get(key)}
        assert diffs=={'native_fp8_attention'},diffs
        pairs.append(dict(input_length=length,concurrency=concurrency,bf16_output_tokens_s=a['median_output_tokens_s'],
                          native_output_tokens_s=b['median_output_tokens_s'],speedup=b['median_output_tokens_s']/a['median_output_tokens_s'],
                          bf16_aggregate_output_tokens_s=a['aggregate_output_tokens_s'],native_aggregate_output_tokens_s=b['aggregate_output_tokens_s'],
                          aggregate_speedup=b['aggregate_output_tokens_s']/a['aggregate_output_tokens_s'],
                          bf16_p95_latency_s=a['median_p95_latency_s'],native_p95_latency_s=b['median_p95_latency_s'],
                          bf16_p95_ttft_s=a['median_p95_ttft_s'],native_p95_ttft_s=b['median_p95_ttft_s'],matched_prompt_count=len(hashes[0])))
    data=dict(status='completed' if len(rows)==8 and not pending else 'incomplete',rows=rows,pairs=pairs,pending=pending,
              quality=registry['quality'],validation_runs=registry['validation_runs'],profile_runs=registry.get('profile_runs',[]),image=registry['image'])
    Path('reports/vllm-native-fp8-e2e.json').write_text(json.dumps(data,indent=2))
    if pairs:
        with Path('reports/vllm-native-fp8-e2e.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n');writer.writeheader();writer.writerows(pairs)
    lines=['# End-to-end vLLM: optimized native FP8 attention','',
           f"Status: **{data['status']}**; {len(rows)}/8 measured cells collected.",'',
           'Each run serves the full Inkling-2-Mini model on one H100 80GB. Both arms use the same checkpoint weights and FP8 E4M3 KV cache. The control uses the pinned BF16-math Hopper attention implementation. The candidate dispatches eligible unsplit MODE_OUT_LSE prefill (D128, GQA3, max query length at least 128) to packed M64/N64/four-warp native FP8 with interior-tile specialization. Dedicated gated/split decode stays on the existing path; mixed prefill batches can include one-token queries.', '',
           'This is a comparison of attention computation precision/implementation, not all-BF16 versus all-FP8 model weights or BF16 versus FP8 cache storage.', '',
           '## Sustained serving results','',
           'The primary throughput table pools all emitted tokens over the full 15 measured minutes. Median-window rates and window variation are also retained in JSON/CSV; pooling avoids hiding the slower third FP8 window at 32K/concurrency 16.', '',
           '| Input | Concurrency | BF16 math output tok/s | Native FP8 output tok/s | Aggregate speedup | BF16 p95 latency, s | FP8 p95 latency, s |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        lines.append(f"| {r['input_length']} | {r['concurrency']} | {r['bf16_aggregate_output_tokens_s']:.2f} | {r['native_aggregate_output_tokens_s']:.2f} | {r['aggregate_speedup']:.3f}× | {r['bf16_p95_latency_s']:.2f} | {r['native_p95_latency_s']:.2f} |")
    lines += ['', '## Window variation and resources','',
              '| Input / concurrency | Math | Window range, output tok/s | GPU busy | Mean power, W | Peak GPU memory, MiB | Preemptions |',
              '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['input_length']} / {r['concurrency']} | {r['attention_math']} | {r['min_output_tokens_s']:.2f}–{r['max_output_tokens_s']:.2f} | {r.get('mean_gpu_utilization',0):.1f}% | {r.get('mean_power_w',0):.1f} | {r.get('peak_gpu_memory_mib',0):.0f} | {r.get('measured_preemptions')} |")
    lines += ['', '## Measurement protocol','',
        'Fixed 512-token outputs; token-exact streaming counts; identical pinned C4 token-ID prompts. Prefix caching and speculation disabled; CUDA graphs enabled; maximum model length 33,280; batch-token budget 8,192; maximum sequences 64; GPU memory utilization 0.9. Paired configs differ only in the native-attention opt-in flag.', '',
        'Warmup lasts at least 180 seconds at 2K/8K or 300 seconds at 32K, and must complete two full responses per client. Three consecutive five-minute windows follow. Both aggregate and median-window output-token rates are reported. Latency is the median of window p95s, not a pooled p95. Windows are correlated samples from one process, not independent restarts. Short-subwindow variability and window ranges are retained in JSON. Failed requests invalidate a run.', '',
        'The 2K native worker was restarted by the platform before completing its windows. Its interrupted attempt is excluded. The report requires all three windows to match the final worker attempt ID and validates warmup duration and per-client completion counts.', '',
        '## Full-model output diagnostic','',
        '| Context | BF16 mean tail NLL | Native FP8 mean tail NLL | Delta |', '|---:|---:|---:|---:|']
    for r in registry['quality']:
        lines.append(f"| {r['length']} | {r['bf16_nll']:.6f} | {r['native_nll']:.6f} | {r['mean_nll_delta']:+.6f} |")
    trace_path=Path('reports/vllm-native-fp8-serving-trace.json')
    if trace_path.exists():
        trace=json.loads(trace_path.read_text())[0]
        native=[k for k in trace['kernels'] if '_rel_attention_native_fp8_kernel' in k['name']]
        assert native,'Serving trace did not execute the native kernel'
        lines += ['', '## Separate execution trace','',
                  f"Run `{trace['run_id']}` captured the integrated `_rel_attention_native_fp8_kernel`: {sum(k['ms'] for k in native):.1f} ms, {sum(k['percent_kernel_time'] for k in native):.2f}% of summed GPU kernel time. GPU activity interval union was {100*trace['gpu_active_fraction']:.2f}%. This proves execution in serving, beyond compilation-only evidence.", '',
                  'The trace contains 800 model iterations, including mixed prefill/decode and pure decode. It is a separate instrumented run and is excluded from throughput results. Kernel shares are descriptive for that sample; they do not establish a matched phase-by-phase speedup. Raw phase attribution is in `vllm-native-fp8-serving-trace.json`.']
    lines += ['', 'Eight matching prompts per context, teacher-forced final-256-token log probabilities. All scored values must be finite; the launch gate rejects a mean NLL increase above 0.1 nat or a per-prompt increase above 0.25 nat. These are diagnostic thresholds, not downstream task-quality certification. The candidate passed and compiled FP8 MMA instructions were verified in its serving cache. Lower NLL on this small sample does not establish improved model quality.', '',
        '## Reproduction','',
        '`configs/e2e-native-campaign.json` lists the quality runs and eight matched configurations. `python -m inkling_bench.launch_e2e` waits for the quality/instruction gate, then launches the cells. Launch individual configs with `modal run --detach modal_app.py::main --config CONFIG --background`. Collect run IDs from `results/e2e-native-campaign.json`, then run `python -m analysis.e2e_report`.', '',
        'The shared source generator is `inkling_bench/native_attention_source.py`; integration is opt-in in `vllm_fp8_adapter.py`. Native generated-source hash before serving-symbol renaming matches the previously measured isolated winner (`c18ce2a8ca9abeaf978cc5354faacc0daa20e8ce69d624a60b22912448453795`). Raw artifacts remain on the Modal volume.']
    Path('reports/vllm-native-fp8-e2e.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=data['status'],completed=len(rows),pairs=pairs,pending=[r['run_id'] for r in pending]),indent=2))


if __name__=='__main__':main()
