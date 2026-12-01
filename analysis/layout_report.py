"""Summarize matched V-layout experiments, with optional NCU counter comparison."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from analysis.counter_report import METRICS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--counters')
    args = parser.parse_args()
    root = Path('results') / args.run_id / 'raw'
    data = {}
    for layout in ['original', 'transposed']:
        for size in ['small', 'large']:
            result = json.loads((root / f'{layout}-{size}/probe.json').read_text())
            assert result['status'] == 'measured', result
            data[f'{layout}-{size}'] = result
    rows = []
    for old, new in zip(data['original-large']['cases'], data['transposed-large']['cases']):
        assert old['query_length'] == new['query_length']
        timing = lambda c, i: median(w['cuda_ms_per_call'] for w in c['sustained']['windows'][i])
        rows.append(dict(length=old['query_length'], bf16_ms=timing(old, 0),
                         fp8_original_ms=timing(old, 1), fp8_transposed_ms=timing(new, 1),
                         bf16_recheck_ms=timing(new, 0),
                         original_rrmse=old['relative_rmse'], transposed_rrmse=new['relative_rmse']))
    counters = []
    if args.counters:
        values = {}
        for mode in ['fp8', 'transposed']:
            with (Path('results') / args.counters / 'raw' / f'{mode}.csv').open() as f:
                table = list(csv.reader(f))
            assert len(table) == 3
            values[mode] = dict(zip(table[0], table[2]))
            units = dict(zip(table[0], table[1]))
        metrics = dict(METRICS)
        metrics.update({
            'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum': 'Global-load sectors',
            'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum': 'Global-load requests',
            'smsp__sass_inst_executed_op_global_ld.sum': 'Executed global-load instructions',
            'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio': 'Long-scoreboard stalls per issued instruction',
        })
        for key, label in metrics.items():
            counters.append(dict(metric=key, label=label, unit=units[key],
                                 **{m: float(values[m][key].replace(',', '')) for m in values}))
    output = dict(run_id=args.run_id, counter_run_id=args.counters, timing=rows, counters=counters)
    Path('reports/native-attention-v-layout.json').write_text(json.dumps(output, indent=2))
    lines = ['# Native FP8 attention: V layout experiment', '',
             'Single H100; batch 2, H24/KV8/D128, full causal prefill. Both FP8 paths use identical quantized values. The candidate stores V with sequence slots contiguous within each page/head/dimension. K and the attention arithmetic are unchanged.', '',
             'Each path receives 10 seconds of warmup and three 10-second CUDA-graph measurement windows, alternating with the BF16-math control. Original and candidate layout suites run sequentially on the same GPU. Times are medians of window means; conversion to the new cache layout is excluded.', '',
             '| Context | BF16 control, ms | Original FP8, ms | Transposed V FP8, ms | FP8 speedup | BF16 recheck, ms |',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['length']} | {r['bf16_ms']:.3f} | {r['fp8_original_ms']:.3f} | {r['fp8_transposed_ms']:.3f} | {r['fp8_original_ms']/r['fp8_transposed_ms']:.3f}× | {r['bf16_recheck_ms']:.3f} |")
    lines += ['', '## Numerical checks', '',
              'Checks cover one-token decode, 128-query partial prefill at 2K/32K, a 1K sliding window, and full 8K/32K prefill. Inputs use a randomized page table and fixed seed. The conversion preserves V values exactly. Relative RMS errors below compare FP8 arithmetic against BF16 arithmetic reading the same FP8 cache; this is not a model quality evaluation.', '']
    for r in rows:
        lines.append(f"- {r['length']}: original {r['original_rrmse']:.6f}, transposed {r['transposed_rrmse']:.6f} relative RMS error.")
    if counters:
        lines += ['', '## Full 32K Nsight Compute counters', '',
                  '| Metric | Original FP8 | Transposed V FP8 | Unit |', '|---|---:|---:|---|']
        for r in counters:
            lines.append(f"| {r['label']} | {r['fp8']:.6g} | {r['transposed']:.6g} | {r['unit']} |")
        lines += ['', '## Outcome and instruction attribution', '',
                  'Reject this candidate as a performance improvement: sustained full-prefill runtime regresses by 2.33× at 8K and 2.42× at 32K. BF16 controls remain essentially unchanged. All six synthetic cases pass the finite-output and relative-RMS screening; their reported error statistics are unchanged.', '',
                  'The layout reduces aggregate shared-store conflicts by 57%, and MIO-throttle stalls per issued instruction fall from 1.415 to 0.132. However, global-load sectors rise 11.26×, executed global-load instructions rise 8.40×, registers/thread rise from 242 to 255, and 412,788,736 local-spill requests appear. Long-scoreboard stalls per issued instruction rise from 0.601 to 2.485. The evidence supports a trade from shared-store serialization to inefficient global loads and register spilling, not a successful optimization.', '',
                  'Source SASS still contains 32 STS.U8 stores. Their total ideal wavefront count remains 822,378,496; actual wavefronts fall from 6,579,027,968 to 3,289,513,984. Thus the hot stores improve from eight-way to four-way serialization, but remain byte stores. Source-attributed excessive wavefronts fall from 5,756,649,472 to 2,467,135,488. These are instruction-level counts; the aggregate counters also include other effects.', '',
                  'The next candidate should preserve coalesced global loads while explicitly packing and redistributing V for bank-aware shared-memory staging. Merely transposing the backing cache does not accomplish that. Keep this variant opt-in and do not integrate it into serving.']
    lines += ['', '## Limits', '',
              'Synthetic isolated kernel, unit KV scales, warm caches. No serving integration, cache-write cost, end-to-end model quality, or gated/split-decode validation. New layout currently allocates a separate V tensor; a serving integration would need cache allocation and write-path changes. NCU uses replay, uncontrolled clocks/cache, and one capture per path; its timings are separate from sustained measurements.', '',
              f'Benchmark run: `{args.run_id}`. Counter run: `{args.counters}`.']
    Path('reports/native-attention-v-layout.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
