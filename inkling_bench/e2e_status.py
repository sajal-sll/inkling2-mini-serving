"""Read compact live statuses without downloading entire campaign artifacts."""
import concurrent.futures
import json
from pathlib import Path
import time
import modal


def main():
    registry=json.loads(Path('results/e2e-native-campaign.json').read_text())
    rows=registry['runs']+registry.get('profile_runs',[])
    volume=modal.Volume.from_name('inkling2-mini-benchmark')
    def read(row):
        result={k:row[k] for k in ['run_id','attention_math','length','concurrency']}
        try:
            state=json.loads(b''.join(volume.read_file(f"results/{row['run_id']}/result.json")))
            result['status']=state['status']
            if state['status']!='running':
                result['windows']=len(state.get('summaries',[]))
                result['rates']=[r['output_tokens_per_s'] for r in state.get('summaries',[])]
            manifest=json.loads(b''.join(volume.read_file(f"results/{row['run_id']}/manifest.json")))
            result['worker_elapsed_s']=round(time.time()-manifest['started_at'])
            result['engine_ready_s']=manifest.get('engine_ready_s')
        except Exception as exc:result['read_error']=str(exc)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(read,rows):print(json.dumps(result),flush=True)


if __name__=='__main__':main()
