"""Summarize the packed-load/tile screen, sustained comparison and NCU captures."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
from statistics import median

from analysis.counter_report import METRICS


def store_attribution(path):
    lines = path.read_text().splitlines()
    spans = [(m.start(), m.end()) for m in re.finditer('-+', next(l for l in lines if l.startswith('---')))]
    result = collections.defaultdict(lambda: dict(instructions=0, excessive=0, actual=0, ideal=0))
    for line in lines:
        if not line.startswith('0x'):
            continue
        cells = [line[a:b].strip() for a, b in spans]
        op = cells[1].split()[0]
        if not op.startswith('STS'):
            continue
        row = result[op]
        row['instructions'] += 1
        for label, col in [('excessive',18), ('actual',19), ('ideal',20)]:
            row[label] += int(float(cells[col].replace(',','') or 0))
    return dict(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--counters', required=True)
    args = parser.parse_args()
    root = Path('results') / args.run_id / 'raw'
    result = json.loads((root/'result.json').read_text())
    assert result['status'] == 'completed'
    winner = result['winner']
    summary = dict(run_id=args.run_id, screen_run_id=result.get('screen_run_id',args.run_id), counter_run_id=args.counters, winner=winner,
                   config=result['variants'][winner], screen=[], steady=[], counters=[], stores={})
    for name, entry in result['screen'].items():
        summary['screen'].append(dict(name=name, status=entry['status'], cases=[
            {k:c.get(k) for k in ['query_length','native_fp8_math_ms','relative_rmse','finite','lse_max_abs']}
            for c in entry['cases']]))
    for name, entry in result['steady'].items():
        for case in entry['large']['cases']:
            windows = case['sustained']['windows']
            row = dict(name=name, length=case['query_length'], relative_rmse=case['relative_rmse'])
            for i, label in enumerate(['bf16','fp8']):
                row[label+'_ms'] = median(w['cuda_ms_per_call'] for w in windows[i])
                row[label+'_range_ms'] = [min(w['cuda_ms_per_call'] for w in windows[i]), max(w['cuda_ms_per_call'] for w in windows[i])]
                for metric in ['useful_matmul_tflops','matmul_mfu','mean_power_w','mean_gpu_utilization','mean_sm_clock_mhz']:
                    row[label+'_'+metric] = median(w[metric] for w in windows[i])
            summary['steady'].append(row)
    counter_root = Path('results') / args.counters / 'raw'
    counter_result = json.loads((counter_root/'result.json').read_text())
    assert counter_result['status'] == 'completed'
    values = {}
    for entry in counter_result['runs']:
        mode = entry['mode']
        with (counter_root/(mode+'.csv')).open() as f:
            rows = list(csv.reader(f))
        assert len(rows) == 3
        values[mode] = dict(zip(rows[0],rows[2]))
        units = dict(zip(rows[0],rows[1]))
        summary['stores'][mode] = store_attribution(counter_root/(mode+'-sass.txt'))
    metrics = dict(METRICS)
    metrics.update({'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum':'Global-load sectors',
                    'smsp__sass_inst_executed_op_global_ld.sum':'Executed global-load instructions',
                    'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio':'Long-scoreboard stalls per issued instruction'})
    for key, label in metrics.items():
        summary['counters'].append(dict(metric=key, label=label, unit=units[key],
            values={name:float(v[key].replace(',','')) for name,v in values.items()}))
    Path('reports/native-attention-packed-tuning.json').write_text(json.dumps(summary,indent=2))
    lines = ['# Packed V loads and attention tile tuning', '',
        'Isolated native-FP8 attention on a single H100 per run. Fixed random seed; identical FP8 KV values, relative biases, batch 2, H24/KV8/D128. The winner keeps the original interleaved KV layout. Four bytes are loaded as uint32 and unpacked by bit operations without a floating-point conversion.', '',
        '## Screening (short CUDA-graph timings)', '',
        '| Variant | 8K ms | 32K ms | Status |', '|---|---:|---:|---|']
    for r in summary['screen']:
        times=[f"{c['native_fp8_math_ms']:.3f}" if c['native_fp8_math_ms'] else '—' for c in r['cases']]
        lines.append('| '+r['name']+' | '+' | '.join(times)+' | '+r['status']+' |')
    lines += ['', '## Sustained comparison', '',
        '10-second warmup per path; three 10-second measurement windows per path, alternating with BF16 math. Baseline and winner suites run sequentially on the same GPU. Reported times are medians of window means, excluding host dispatch. No V-layout conversion is required by the winner.', '',
        '| Variant | Context | BF16 ms | FP8 ms | FP8 window range, ms | Relative RMS error |', '|---|---:|---:|---:|---|---:|']
    for r in summary['steady']:
        lo,hi=r['fp8_range_ms']
        lines.append(f"| {r['name']} | {r['length']} | {r['bf16_ms']:.3f} | {r['fp8_ms']:.3f} | {lo:.3f}–{hi:.3f} | {r['relative_rmse']:.6f} |")
    lines += ['', '## Full 32K Nsight Compute capture', '',
              '| Metric | '+' | '.join(values)+' | Unit |', '|---|'+'---:|'*len(values)+'---|']
    for r in summary['counters']:
        lines.append('| '+r['label']+' | '+' | '.join(f'{v:.6g}' for v in r['values'].values())+' | '+r['unit']+' |')
    lines += ['', '## Shared-store instruction attribution', '',
              '| Variant | Store | Static instructions | Excessive wavefronts | Actual / ideal |', '|---|---|---:|---:|---:|']
    for name, groups in summary['stores'].items():
        for op,r in groups.items():
            ratio=r['actual']/r['ideal'] if r['ideal'] else 0
            lines.append(f"| {name} | {op} | {r['instructions']} | {r['excessive']} | {ratio:.3f} |")
    lines += ['', '## Interpretation', '',
        'Packing alone preserves the global-load sector count and reduces the hot byte stores from eight-way to four-way serialization, with no local spilling. Combining packing with M64/N64/four warps removes STS.U8 instructions entirely: shared stores become STS.64/STS.128, with zero source-attributed excessive wavefronts for those stores. Aggregate shared-store conflicts drop from 5.757 billion to 146.15 million (97.46%); aggregate counters can include conflicts not attributed to individual instructions.', '',
        'The combined candidate keeps coalesced loading within tiles, but smaller query tiles repeat more KV loading: global-load sectors rise from 2.559 billion to 4.300 billion (68.0%). Despite that increase, profiled runtime improves from 99.60 to 70.62 ms. MIO-throttle stalls per issued instruction fall from 1.415 to 0.109, and local spilling remains zero. This supports reduced shared-memory serialization as a useful intervention.', '',
        'Registers/thread increase from 242 to 254; this is not an occupancy improvement. Warp occupancy stays near 12.5%. The promising next targets are reducing register pressure and KV reloads while preserving the packed/vectorized staging. The ten-point screen is not an exhaustive optimum search.', '',
        'The candidate is opt-in in the isolated probe; the production vLLM serving module is unchanged. End-to-end serving benefit remains unmeasured.']
    lines += ['', '## Numerical screening', '',
        'Candidates must produce finite outputs, relative RMS error below 5% versus BF16 math over the same FP8 cache, and no more than a 5% increase (plus 1e-6 tolerance) in relative RMS or maximum log-sum-exp error versus the native-FP8 baseline. These are experiment screening thresholds, not model-quality acceptance criteria.', '',
        'The initial run stopped before sustained timing because an absolute 0.01 log-sum-exp error threshold also rejected the unchanged baseline (0.01192 at 8K and 0.01609 at 32K). The completed screen was reused with the explicit baseline-relative regression check above; absolute errors remain in the JSON artifacts. Small validation cases cover one-token decode, 128-query partial prefill at 2K/32K and a 1K sliding window.', '',
        '## Limits and reproduction', '',
        'These are synthetic attention-kernel measurements, not model-serving throughput. Relative RMS errors use BF16 math over the same FP8 cache as reference. Unit KV scales; no model-quality or gated/split-decode validation. Warm caches, no independent GPU replication; NCU replay uses uncontrolled clocks/cache and is separate from the unprofiled timings. Stall ratios are per issued instruction, not fractions of wall time.', '',
        '`modal run --detach modal_profile.py::tune` screens ten variants and validates/times the winner. `modal run --detach modal_profile.py::tune --profile-config configs/profile-packed-attention.json` collects baseline, packed-load-only and combined-candidate counters.', '',
        f"Screen run `{summary['screen_run_id']}`; timing run `{args.run_id}`; counter run `{args.counters}`."]
    Path('reports/native-attention-packed-tuning.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
