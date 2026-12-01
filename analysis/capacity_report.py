"""Scheduler gauges restricted to measured sustained windows."""
import argparse
import json
from pathlib import Path
import re
import statistics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_ids',nargs='+');args=parser.parse_args()
    out=[]
    for rid in args.run_ids:
        root=Path('results')/rid/'raw'
        windows=[json.loads(p.read_text()) for p in root.glob('*.summary.json')]
        stats={k:[] for k in ['num_requests_running','num_requests_waiting','kv_cache_usage_perc']}
        for line in (root/'telemetry.jsonl').open():
            row=json.loads(line)
            if not any(w['started_at']<=row['timestamp']<w['finished_at'] for w in windows):continue
            for key,values in stats.items():
                matches=re.findall(r'^vllm:'+key+r'(?:\{[^\n]*\})?\s+([0-9.eE+-]+)$',row.get('engine_metrics',''),re.M)
                if matches:values.append(sum(map(float,matches)))
        out.append(dict(run_id=rid,metrics={k:dict(samples=len(v),mean=statistics.mean(v),min=min(v),max=max(v)) for k,v in stats.items() if v}))
    Path('reports/vllm-capacity-metrics.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
