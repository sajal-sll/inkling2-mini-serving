"""Isolated-process screening of attention optimization families on H100."""
import json
import math
from pathlib import Path
import subprocess
import uuid
import modal
from modal_profile import image, volume

app=modal.App('inkling2-optimization-suite')
CONTROL=dict(packed_v=True,block_m=64,block_n=64,warps=4,stages=2)


def configurations(group):
    if group=='prefill':
        configs={'control':CONTROL}
        for m in [64,128,256]:
            for n in [64,128]:
                for w in [4,8]:
                    for s in [1,3]:
                        configs[f'm{m}n{n}w{w}s{s}']=dict(packed_v=True,block_m=m,block_n=n,warps=w,stages=s)
        for s in [4,5]:
            configs[f'control-s{s}']=dict(CONTROL,stages=s)
        return configs
    if group=='structure':
        configs={'control':CONTROL}
        for life in ['late_v','early_scale','both']:
            configs[life]=dict(CONTROL,lifetime=life)
        configs['interior']=dict(CONTROL,interior=True)
        configs['interior-lifetime']=dict(CONTROL,interior=True,lifetime='both')
        configs['warp-specialize']=dict(CONTROL,warp_specialize=True)
        for layout in ['original','transposed']:
            for ws in [False,True]:
                name='tma-'+layout+('-ws' if ws else '')
                configs[name]=dict(CONTROL,packed_v=False,tma=True,v_layout=layout,warp_specialize=ws)
        return configs
    if group=='decode':
        configs={'control':dict(packed_v=True,decode=True,splits=1)}
        for m,n,w in [(16,128,4),(32,64,4),(32,128,4),(64,64,4)]:
            for split in [1,4,16,64]:
                configs[f'm{m}n{n}w{w}-split{split}']=dict(packed_v=True,decode=True,block_m=m,block_n=n,warps=w,splits=split,stages=2)
        return configs
    raise ValueError(group)


def valid(entry, reference=None):
    if entry.get('status')!='measured' or not entry.get('cases'):
        return False
    if not all(c.get('finite') and c['relative_rmse']<.05 and (c['lse_max_abs'] is None or math.isfinite(c['lse_max_abs'])) for c in entry['cases']):
        return False
    if reference:
        if len(entry['cases'])!=len(reference['cases']):return False
        for c,r in zip(entry['cases'],reference['cases']):
            if c['relative_rmse']>r['relative_rmse']*1.05+1e-6:return False
            if c['lse_max_abs'] is not None and c['lse_max_abs']>r['lse_max_abs']*1.05+1e-6:return False
    return True


@app.function(image=image,gpu='H100!',cpu=8,memory=65536,volumes={'/data':volume},timeout=7200,retries=0,single_use_containers=True)
def campaign(run_id, group, resume_id=''):
    root=Path('/data/results')/run_id
    root.mkdir(parents=True,exist_ok=True)
    result=dict(status='running',group=group,configs=configurations(group),screen={},finalists={},steady={},validation={})
    if resume_id:
        volume.reload()
        oldroot=Path('/data/results')/resume_id
        prior=json.loads((oldroot/'result.json').read_text())
        assert prior['group']==group and prior['configs']==result['configs']
        result['screen']=prior['screen']
        result['screen_run_id']=resume_id
        if group=='decode':
            for name,e in result['screen'].items():
                if e['status']=='instruction_verification_missing':
                    ptx=(oldroot/('screen-'+name)/'native_fp8_attention.ptx').read_text()
                    instructions=sorted(set(line.strip().split()[0] for line in ptx.splitlines() if 'mma.sync' in line or 'wgmma.mma_async' in line))
                    if instructions:
                        e.update(status='measured',fp8_mma_verified=False,matrix_instruction_types=instructions,
                            arithmetic_note='Compiler lowered quantized operands to non-FP8 matrix instructions; not native FP8 arithmetic.')
    result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True)
    def save():
        (root/'result.json').write_text(json.dumps(result,indent=2));volume.commit()
    def run(name, config):
        path=root/name
        path.mkdir(exist_ok=True)
        (path/'config.json').write_text(json.dumps(config))
        with (path/'run.log').open('w') as log:
            try:
                p=subprocess.run(['python','-m','inkling_bench.fp8_attention_probe',str(path),'--config-file',str(path/'config.json')],
                    stdout=log,stderr=subprocess.STDOUT,timeout=600)
                entry=json.loads((path/'probe.json').read_text()) if (path/'probe.json').exists() else dict(status='process_failed',returncode=p.returncode)
            except subprocess.TimeoutExpired:
                entry=dict(status='timeout')
        if entry['status']!='measured':
            log_text=(path/'run.log').read_text()
            entry['error_head']=log_text[:4000]
            entry['error_tail']=log_text[-5000:]
        print(group,name,entry['status'],[(c['query_length'],c['kv_length'],c.get('native_fp8_math_ms')) for c in entry.get('cases',[])],flush=True)
        return entry
    shapes=[[8192,8192,0]] if group!='decode' else [[1,2048,0],[1,32768,0]]
    for name,cfg in result['configs'].items():
        if name in result['screen']:continue
        result['screen'][name]=run('screen-'+name,dict(cfg,shapes_override=shapes,batch_size=16 if group=='decode' else 2))
        save()
    reference=result['screen']['control']
    passing=[name for name,e in result['screen'].items() if valid(e,reference)]
    result['passing']=passing
    if 'control' not in passing:
        result['status']='control_failed';save();return result
    ranked=sorted(passing,key=lambda name:result['screen'][name]['cases'][-1]['native_fp8_math_ms'])
    # Full-context finalist checks (decode also checks a larger batch).
    finalists=list(dict.fromkeys(['control']+ranked[:3]))
    for name in finalists:
        cfg=result['configs'][name]
        result['finalists'][name]=run('finalist-'+name,dict(cfg,large=group!='decode',shapes_override=None if group!='decode' else shapes,batch_size=64 if group=='decode' else 2))
        save()
    finalists=[n for n in finalists if valid(result['finalists'][n],result['finalists']['control'])]
    if not finalists:
        result['status']='finalist_validation_failed';save();return result
    winner=min(finalists,key=lambda n:result['finalists'][n]['cases'][-1]['native_fp8_math_ms'])
    result['winner']=winner
    for name in dict.fromkeys(['control',winner]):
        cfg=result['configs'][name]
        validation_shapes=[[1,2051,0],[7,2051,0],[128,32771,1024],[129,2051,0]]
        result['validation'][name]=run('validation-'+name,dict(cfg,shapes_override=validation_shapes,batch_size=16 if group=='decode' else 2,seed=123))
        if not valid(result['validation'][name],result['validation']['control']):
            result['status']='validation_failed';save();return result
        result['steady'][name]=run('steady-'+name,dict(cfg,sustained=True,large=group!='decode',shapes_override=None if group!='decode' else shapes,batch_size=64 if group=='decode' else 2))
        if not valid(result['steady'][name],result['finalists']['control']):
            result['status']='steady_validation_failed';save();return result
        save()
    result['status']='completed';save();return result


@app.local_entrypoint()
def main(group: str, resume_id: str=''):
    configurations(group)
    run_id=uuid.uuid4().hex
    print('Experiment run ID:',run_id,flush=True)
    if resume_id and (len(resume_id)!=32 or any(c not in '0123456789abcdef' for c in resume_id)):
        raise ValueError('Invalid run ID')
    result=campaign.remote(run_id,group,resume_id)
    path=Path('results')/run_id
    path.mkdir(parents=True,exist_ok=True)
    (path/'experiment-result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(run_id=run_id,status=result['status'],winner=result.get('winner'))))
