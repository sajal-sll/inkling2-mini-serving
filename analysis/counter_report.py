"""Extract selected metrics from Nsight's wide raw CSV export."""
import csv
import json
from pathlib import Path

METRICS={
 'gpu__time_duration.sum':'Profiled kernel duration',
 'launch__registers_per_thread':'Registers per thread',
 'launch__shared_mem_per_block':'Shared memory per block',
 'sm__warps_active.avg.pct_of_peak_sustained_active':'Achieved warp occupancy',
 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed':'Tensor pipeline active',
 'smsp__warps_eligible.avg.per_cycle_active':'Eligible warps per scheduler cycle',
 'smsp__issue_active.avg.pct_of_peak_sustained_active':'Issue active',
 'dram__bytes.sum.per_second':'DRAM throughput',
 'lts__t_sector_hit_rate.pct':'L2 hit rate',
 'l1tex__throughput.avg.pct_of_peak_sustained_elapsed':'L1/TEX throughput',
 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum':'Shared-store bank conflicts',
 'smsp__inst_executed_op_ldsm.sum':'Shared-memory load instructions',
 'smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio':'MIO throttle per issued instruction',
 'derived__local_spilling_requests':'Local spill requests',
}


def main():
 root=Path('results/7a63d5236851441d9b2a07d0e7fa1c21/raw')
 data={};out=[]
 for mode in ['bf16','fp8']:
  rows=list(csv.reader((root/(mode+'.csv')).open()))
  assert len(rows)==3 and rows[2][4]=='_rel_attention_kernel'
  data[mode]=dict(zip(rows[0],rows[2]));units=dict(zip(rows[0],rows[1]))
 for metric,label in METRICS.items():
  a,b=[float(data[m][metric].replace(',','')) for m in ['bf16','fp8']]
  out.append(dict(metric=metric,label=label,unit=units[metric],bf16_math=a,fp8_math=b,ratio=b/a if a else None))
 result=dict(run_id=root.parent.name,metrics=out,
  workload='Identical batch-2 full causal 32768-token prefill, H24/KV8/D128, same FP8 KV, BF16 versus native FP8 matrix operands; 10-second warmup each, one profiled launch each, 38 replay passes, Nsight Compute 2025.3.1',
  caveats='One capture per path. Clocks/cache left uncontrolled; no CTC metrics. Nsight-replayed time is separate from unprofiled sustained timing. Stall ratios are per issued instruction, not percentages of wall time. Counters support a shared-memory/MIO bottleneck hypothesis; no tuning intervention has yet established causality.')
 Path('reports/native-attention-counters.json').write_text(json.dumps(result,indent=2))
 lines=['# Native attention: Nsight Compute hardware counters','',result['workload'],'',
  '| Metric | BF16 math | Native FP8 math | Unit |','|---|---:|---:|---|']
 for r in out:lines.append(f"| {r['label']} | {r['bf16_math']:.4g} | {r['fp8_math']:.4g} | {r['unit']} |")
 lines += ['', '## Interpretation','',
  'The matched native FP8 kernel is about 22% slower under Nsight (99.67 versus 81.46 ms), consistent with the separate sustained result (97.83 versus 80.09 ms). Shared-store bank conflicts increase from 0.823 billion to 5.757 billion (7.0x), shared-memory load instructions rise from 308 million to 411 million, and MIO-throttle stall ratio rises from 0.424 to 1.415 per issued instruction (3.34x). This is evidence of increased shared-memory/layout and memory-instruction pipeline pressure, rather than an HBM bandwidth ceiling.', '',
  'Both paths use 256 threads/block and approximately 240 registers/thread, with measured warp occupancy near 12.5%. Register allocation is sufficient to constrain residency to one such block per SM. Neither path spills locally. DRAM throughput is only 57.5/47.0 GB/s, and L2 hit rate is about 90%. Tensor pipeline active falls from 16.84% to 6.91%; this is pipeline activity, not model MFU, and FP8 also requires fewer tensor cycles for the same work.', '',
  'Prioritize shared-memory layouts/swizzles and the staging of FP8 Q/P/V operands; verify generated load/store patterns and bank conflicts. Then test tile/warp/stage choices that reduce register pressure without introducing spills. Preserve numerical checks and retest with identical workloads. These counters do not isolate a separate elapsed time for conversion, KV reads or softmax, and do not prove a particular code change will improve performance.', '',result['caveats'],'',
  'Raw reports are in `results/7a63d5236851441d9b2a07d0e7fa1c21/raw/{bf16,fp8}.ncu-rep`; complete CSV exports are beside them. Reproduce with `modal run --detach modal_profile.py`, then collect and run `python -m analysis.counter_report`.', '',
  '[NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) documents counter semantics and the serialization caused by shared-memory bank conflicts.']
 Path('reports/native-attention-counters.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
