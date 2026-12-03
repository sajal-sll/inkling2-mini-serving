"""Gate paired end-to-end serving measurements on full-model diagnostics."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import modal


def main():
    plan=json.loads(Path('configs/e2e-native-campaign.json').read_text())
    volume=modal.Volume.from_name('inkling2-mini-benchmark')
    def read(run_id,name):
        return json.loads(b''.join(volume.read_file(f'results/{run_id}/{name}')))
    deadline=time.monotonic()+3600
    while True:
        states={name:read(rid,'result.json') for name,rid in plan['validation_runs'].items()}
        if all(r['status']=='completed' for r in states.values()):break
        failed={n:r for n,r in states.items() if r['status'] not in ['running','completed']}
        if failed:raise RuntimeError(f'Validation failed; no sustained runs launched: {failed}')
        if time.monotonic()>deadline:raise TimeoutError('Validation did not finish')
        print('Awaiting model validation:',{n:r['status'] for n,r in states.items()},flush=True)
        time.sleep(30)
    diagnostics=[]
    for length in [2048,8192,32768]:
        a,b=[read(plan['validation_runs'][n],f'quality-{length}.json') for n in ['bf16math','nativefp8']]
        assert len(a['records'])==len(b['records'])==8
        deltas=[]
        for x,y in zip(a['records'],b['records']):
            assert x['input_ids_sha256']==y['input_ids_sha256']
            assert all(math.isfinite(v) for v in y['tail_logprobs'])
            deltas.append(y['mean_tail_nll']-x['mean_tail_nll'])
        row=dict(length=length,bf16_nll=a['mean_tail_nll'],native_nll=b['mean_tail_nll'],
                 mean_nll_delta=b['mean_tail_nll']-a['mean_tail_nll'],max_prompt_nll_delta=max(deltas))
        diagnostics.append(row)
        # A diagnostic regression gate, not a downstream task-quality claim.
        if row['mean_nll_delta']>.1 or row['max_prompt_nll_delta']>.25:
            raise RuntimeError(f'Output diagnostic regression; no performance runs launched: {row}')
    native=plan['validation_runs']['nativefp8']
    audit=read(native,'native-kernel-audit.json')
    if not audit['fp8_mma_verified']:
        raise RuntimeError('No verified native FP8 MMA in serving compilation artifacts')
    image=json.loads(Path('configs/artifacts.json').read_text())['image']
    env=dict(os.environ,BENCH_IMAGE=image)
    registry=Path('results/e2e-native-campaign.json')
    state=json.loads(registry.read_text()) if registry.exists() else dict(validation_runs=plan['validation_runs'],quality=diagnostics,image=image,runs=[])
    registry.write_text(json.dumps(state,indent=2))
    print('Model diagnostic gate passed:',diagnostics,flush=True)
    for cell in plan['cells']:
        if any(r['config']==cell['config'] for r in state['runs']):continue
        cmd=['.venv/bin/modal','run','--detach','modal_app.py::main','--config',cell['config'],'--background']
        process=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=900)
        match=re.search(r'Run ID: ([0-9a-f]{32})',process.stdout)
        if process.returncode or not match:
            print(process.stdout,flush=True)
            raise RuntimeError('Submission failed; inspect existing registry before retrying')
        app=re.search(r'https://modal.com/apps/[^\s]+',process.stdout)
        row=dict(cell,run_id=match.group(1),app_url=app.group(0) if app else None,
                 config_sha256=hashlib.sha256(Path(cell['config']).read_bytes()).hexdigest())
        state['runs'].append(row);registry.write_text(json.dumps(state,indent=2))
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
