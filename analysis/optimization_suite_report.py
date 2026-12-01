"""Publish compact, reproducible summaries of the expanded optimization suite."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from analysis.counter_report import METRICS


def compact(entry):
    resources=entry.get('compiled_resources',[])
    return dict(status=entry['status'],cases=entry.get('cases',[]),
        fp8_mma_verified=entry.get('fp8_mma_verified',bool(entry.get('fp8_mma_instructions'))),
        matrix_instruction_types=entry.get('matrix_instruction_types',[]),
        tma_instruction_count=len(entry.get('tma_instructions',[])),
        compiled_resources=resources,error_tail=entry.get('error_tail',entry.get('traceback',''))[-4000:])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_ids',nargs='+')
    parser.add_argument('--counters')
    args=parser.parse_args()
    data=dict(campaigns=[],counters=[],counter_run_id=args.counters)
    lines=['# Expanded attention optimization suite','',
        'Single H100 per campaign; campaigns run independently. All variants are isolated from production serving. The prefill/structure control is packed V loads, M64/N64, four warps, two pipeline stages. Decode has a separate single-split, automatic-tile control.', '']
    for run_id in args.run_ids:
        root=Path('results')/run_id/'raw'
        r=json.loads((root/'result.json').read_text())
        entry=dict(run_id=run_id,screen_run_id=r.get('screen_run_id',run_id),group=r['group'],status=r['status'],winner=r.get('winner'),configs=r['configs'])
        for section in ['screen','finalists','validation','steady']:
            entry[section]={n:compact(e) for n,e in r.get(section,{}).items()}
        data['campaigns'].append(entry)
        lines += [f"## {r['group'].capitalize()}",'',f"Run `{run_id}`; status **{r['status']}**; selected candidate `{r.get('winner','none')}`.",'',
                  '| Screen configuration | Kernel times, ms (case order) | FP8 MMA verified | Status |', '|---|---|---|---|']
        for name,e in entry['screen'].items():
            times=', '.join(f"{c['native_fp8_math_ms']:.4f}" if c.get('native_fp8_math_ms') else '—' for c in e['cases'])
            lines.append(f"| {name} | {times} | {e['fp8_mma_verified']} | {e['status']} |")
        lines += ['', 'Prefill/structure screen: batch 2, full 8K causal prefill. Decode screen: batch 16, one query token, KV lengths 2K then 32K. Short screening times are not steady-state measurements. Finalists use 8K/32K prefill or batch-64 decode.', '',
                  '| Sustained variant | Batch | Query / KV length | Window | BF16 control, ms | Candidate, ms | Relative RMS error |', '|---|---:|---|---:|---:|---:|---:|']
        for name,e in entry['steady'].items():
            for c in e['cases']:
                if 'sustained' not in c:continue
                a,b=[median(w['cuda_ms_per_call'] for w in ws) for ws in c['sustained']['windows']]
                lines.append(f"| {name} | {c['batch']} | {c['query_length']} / {c['kv_length']} | {c['window']} | {a:.4f} | {b:.4f} | {c['relative_rmse']:.6f} |")
        for name,e in entry['screen'].items():
            if e['status'] not in ['measured','instruction_verification_missing']:
                tail=e['error_tail']
                useful=[l.strip() for l in tail.splitlines() if any(s in l.lower() for s in ['error:','runtimeerror:','assertionerror:','failed to','unsupported'])]
                lines += ['',f"- `{name}` failed: "+' '.join(useful[-3:])]
    if args.counters:
        root=Path('results')/args.counters/'raw'
        r=json.loads((root/'result.json').read_text())
        values={}
        for e in r['runs']:
            path=root/(e['mode']+'.csv')
            if not path.exists():continue
            with path.open() as f:rows=list(csv.reader(f))
            assert len(rows)==3
            values[e['mode']]=dict(zip(rows[0],rows[2]));units=dict(zip(rows[0],rows[1]))
        lines += ['', '## Hardware counters','',f"Run `{args.counters}`: {r['status']}. Full 32K prefill; NCU replay timing is separate from sustained timing.",'',
                  '| Metric | '+' | '.join(values)+' | Unit |','|---|'+'---:|'*len(values)+'---|']
        metrics=dict(METRICS)
        metrics['smsp__inst_executed.sum']='Executed warp instructions'
        for key,label in metrics.items():
            row=dict(metric=key,label=label,unit=units[key],values={n:float(v[key].replace(',','')) for n,v in values.items()})
            data['counters'].append(row)
            lines.append('| '+label+' | '+' | '.join(f'{v:.6g}' for v in row['values'].values())+' | '+row['unit']+' |')
    lines += ['', '## Validation and limits','',
        'Selected candidates receive a second-seed validation on non-aligned lengths: query/KV pairs 1/2051, 7/2051, 128/32771 (1K sliding window), and 129/2051. Gated decode includes the split-merge kernel when splits exceed one. Acceptance checks finite outputs, relative RMS error below 5%, and no more than a 5% regression (plus 1e-6) in relative RMS or maximum log-sum-exp error versus the relevant baseline. These are synthetic screening checks, not model-quality certification.', '',
        'Sustained results use 10 seconds of warmup and three 10-second windows per path, alternating with a BF16-math reference. The decode BF16 reference remains single-split; speed differences involving split-K are not precision-only comparisons. Small decode tiles can lower to FP16 MMA even with quantized FP8 inputs; emitted instruction types distinguish this fallback.', '',
        'TMA prototypes preserve randomized paged-cache addressing and relative bias. The transposed TMA candidate excludes cache conversion cost. Automatic warp-specialization failures are compiler results, not evidence that manual warp specialization cannot work.', '',
        'No end-to-end serving integration or throughput improvement is established by these microbenchmarks. Larger query tiles, deeper pipelines and transposed layouts are not assumed improvements merely because they reduce one resource metric.']
    overview=['## Outcomes','',
        '- The 27-configuration tile/stage screen retained M64/N64, four warps, two stages. Larger query tiles and deeper pipelines did not improve the tested full-prefill workloads.',
        '- Interior-tile specialization delivered the additional prefill improvement. Register-lifetime changes alone were approximately neutral; the small difference between interior-only and interior-plus-lifetime is not evidence of a separate sustained benefit.',
        '- The interior-plus-lifetime candidate reduced executed warp instructions from 38.88 billion to 29.26 billion (24.8%), without changing the ordinary global-load sector count. It remains at 254 registers/thread and about 12.5% occupancy, with zero spilling. Aggregate shared-store conflicts increase somewhat relative to the packed control; this gain is not another bank-conflict reduction.',
        '- Both TMA variants emitted actual `cp.async.bulk.tensor` instructions and passed initial numerical checks. They did not beat the packed control. Transposed-cache conversion cost is excluded, so integration would not make that comparison more favorable.',
        '- All three automatic warp-specialization variants failed in the pinned Triton compiler. The transposed-TMA variant reports an assertion in `TaskIdPropagation.cpp:162`, `TaskIdBackwardPropagation::visitBranchOperand`, during `NVGPUWarpSpecialization`. This is a compiler-path limitation; manual producer/consumer specialization has not been implemented.',
        '- Decode tuning is workload-specific. The selected split-16 configuration uses FP16 MMA after FP8 conversion, not native FP8 MMA; compare its short- and long-context results separately. The successful native-FP8 M64 decode configurations were also screened and were slower than the selected fallback at the screening workload.', '',
        '| Group / workload | Sustained control, ms | Sustained selected, ms | Speedup |', '|---|---:|---:|---:|']
    for e in data['campaigns']:
        if e['winner'] not in e['steady'] or 'control' not in e['steady']:continue
        for a,b in zip(e['steady']['control']['cases'],e['steady'][e['winner']]['cases']):
            if 'sustained' not in a or 'sustained' not in b:continue
            x,y=[median(w['cuda_ms_per_call'] for w in c['sustained']['windows'][1]) for c in [a,b]]
            overview.append(f"| {e['group']}, batch {a['batch']}, Q{a['query_length']}/KV{a['kv_length']} | {x:.4f} | {y:.4f} | {x/y:.3f}× |")
    lines[4:4]=overview+['']
    Path('reports/attention-optimization-suite.json').write_text(json.dumps(data,indent=2))
    Path('reports/attention-optimization-suite.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps([dict(group=e['group'],status=e['status'],winner=e['winner']) for e in data['campaigns']]))


if __name__=='__main__':main()
