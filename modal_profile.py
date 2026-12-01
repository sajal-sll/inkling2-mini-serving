"""Nsight Compute counters on the pinned serving image; never used for throughput."""
import json
from pathlib import Path
import subprocess
import uuid
import modal
IMAGE='vllm/vllm-openai@sha256:8d9ecb2413bc35d32ab21e5369aa989d1833803ab88811ba1a9e7e81070de5a0'
volume=modal.Volume.from_name('inkling2-mini-benchmark')


def install_ncu():
    import hashlib
    import urllib.request
    path=Path('/tmp/nsight-compute.deb')
    urllib.request.urlretrieve('https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-compute-2025.3.1_2025.3.1.4-1_amd64.deb',path)
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()=='e2d393e1a0ba7ae1c983b1062f6494a8e85a98c987503f71bb73cc615aafe512'
    subprocess.run(['dpkg','-x',str(path),'/opt/ncu'],check=True)
    path.unlink()


app=modal.App('inkling2-attention-counters')
image=(modal.Image.from_registry(IMAGE).entrypoint([])
       .run_commands("if ! command -v python; then ln -s /usr/bin/python3 /usr/local/bin/python; fi")
       .run_function(install_ncu).add_local_python_source('inkling_bench'))


@app.function(image=image,gpu='H100!',cpu=8,memory=65536,volumes={'/data':volume},timeout=1200,retries=0,single_use_containers=True)
def counters(run_id, optimize=False, variants=None):
    import glob
    output=Path('/data/results')/run_id
    output.mkdir(parents=True,exist_ok=True)
    result={'status':'running','runs':[]}
    try:
        ncu=glob.glob('/opt/ncu/opt/nvidia/nsight-compute/*/ncu')[0]
        result['ncu_version']=subprocess.check_output([ncu,'--version'],text=True)
        result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True)
        for mode in (variants if variants else ['fp8','transposed'] if optimize else ['bf16','fp8']):
            prefix=output/mode
            cmd=[ncu,'--profile-from-start','off','--target-processes','all','--kernel-name','regex:.*_rel_attention_kernel.*',
                 '--launch-count','1','--set','full','--clock-control','none','--cache-control','none',
                 '--replay-mode','kernel','--force-overwrite','--export',str(prefix),
                 'python','-m','inkling_bench.fp8_attention_probe',str(output/(mode+'-target')),'--counter-mode','bf16' if mode=='bf16' else 'fp8']
            if variants:
                config_path=output/(mode+'-config.json')
                config_path.write_text(json.dumps(variants[mode]))
                cmd+=['--config-file',str(config_path)]
            elif mode=='transposed':
                cmd+=['--v-layout','transposed']
            with (output/(mode+'.log')).open('w') as log:
                process=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=450)
            entry=dict(mode=mode,returncode=process.returncode,command=cmd)
            result['runs'].append(entry)
            if process.returncode:
                result['status']='counter_capture_failed'
                result['error_tail']=(output/(mode+'.log')).read_text()[-6000:]
                break
            with (output/(mode+'.csv')).open('w') as report:
                subprocess.run([ncu,'--import',str(prefix)+'.ncu-rep','--page','raw','--csv'],stdout=report,check=True,timeout=120)
            if optimize or variants:
                with (output/(mode+'-sass.txt')).open('w') as report:
                    subprocess.run([ncu,'--import',str(prefix)+'.ncu-rep','--page','source','--print-source','sass'],stdout=report,check=True,timeout=120)
        else:
            result['status']='completed'
    except Exception as exc:
        result['status']='failed'
        result['error']=repr(exc)
    finally:
        (output/'result.json').write_text(json.dumps(result,indent=2))
        volume.commit()
    return result


@app.function(image=image,gpu='H100!',cpu=8,memory=65536,volumes={'/data':volume},timeout=2400,retries=0,single_use_containers=True)
def tune_benchmark(run_id, resume_id=''):
    import math
    from inkling_bench.fp8_attention_probe import probe
    root=Path('/data/results')/run_id
    root.mkdir(parents=True,exist_ok=True)
    variants={
        'baseline':{},
        'packed':{'packed_v':True},
        'transposed-packed':{'v_layout':'transposed','packed_v':True},
        'm64n64w4':{'block_m':64,'block_n':64,'warps':4},
        'm64n64w8':{'block_m':64,'block_n':64,'warps':8},
        'm128n64w4':{'block_m':128,'block_n':64,'warps':4},
        'm64n128w4':{'block_m':64,'block_n':128,'warps':4},
        'm128n128w8':{'block_m':128,'block_n':128,'warps':8},
        'packed-m64n64w4':{'packed_v':True,'block_m':64,'block_n':64,'warps':4},
        'transposed-packed-m64n64w4':{'v_layout':'transposed','packed_v':True,'block_m':64,'block_n':64,'warps':4},
    }
    result={'status':'running','variants':variants,'screen':{},'steady':{}}
    if resume_id:
        volume.reload()
        prior=json.loads((Path('/data/results')/resume_id/'result.json').read_text())
        assert prior['variants']==variants
        result['screen']=prior['screen']
        result['screen_run_id']=resume_id
    def valid(entry, reference=None):
        if entry['status']!='measured' or not all(c.get('finite') and c['relative_rmse']<.05 and math.isfinite(c['lse_max_abs']) for c in entry['cases']):
            return False
        if reference:
            return all(c['relative_rmse']<=r['relative_rmse']*1.05+1e-6 and c['lse_max_abs']<=r['lse_max_abs']*1.05+1e-6 for c,r in zip(entry['cases'],reference['cases']))
        return True
    def save():
        (root/'result.json').write_text(json.dumps(result,indent=2))
        volume.commit()
    for name,config in variants.items():
        if name in result['screen']:
            continue
        entry=probe(root/('screen-'+name),large=True,**config)
        result['screen'][name]=entry
        print(name,entry['status'],[(c['query_length'],c.get('native_fp8_math_ms'),c.get('relative_rmse')) for c in entry['cases']],flush=True)
        save()
    passing=[name for name,entry in result['screen'].items() if valid(entry,result['screen']['baseline'])]
    if not passing or 'baseline' not in passing:
        result['status']='validation_failed';save();return result
    winner=min(passing,key=lambda name:result['screen'][name]['cases'][-1]['native_fp8_math_ms'])
    result['winner']=winner
    for name in dict.fromkeys(['baseline',winner]):
        config=variants[name]
        small=probe(root/('validation-'+name),**config)
        result['steady'][name]={'validation':small}
        if not valid(small,result['steady']['baseline']['validation']):
            result['status']='validation_failed';save();return result
        steady=probe(root/('steady-'+name),large=True,sustained=True,**config)
        result['steady'][name]['large']=steady
        if not valid(steady,result['screen']['baseline']):
            result['status']='validation_failed';save();return result
        save()
    result['status']='completed';save();return result


@app.local_entrypoint()
def tune(profile_config: str='', resume_id: str=''):
    run_id=uuid.uuid4().hex
    print('Tune run ID:',run_id,flush=True)
    variants=json.loads(Path(profile_config).read_text()) if profile_config else None
    if resume_id and (len(resume_id)!=32 or any(c not in '0123456789abcdef' for c in resume_id)):
        raise ValueError('Invalid resume ID')
    result=counters.remote(run_id,variants=variants) if variants else tune_benchmark.remote(run_id,resume_id)
    local=Path('results')/run_id
    local.mkdir(parents=True,exist_ok=True)
    (local/'tune-result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'run_id':run_id,'status':result['status'],'winner':result.get('winner')}))


@app.function(image=image,gpu='H100!',cpu=8,memory=65536,volumes={'/data':volume},timeout=1200,retries=0,single_use_containers=True)
def layout_benchmark(run_id):
    from inkling_bench.fp8_attention_probe import probe
    root=Path('/data/results')/run_id
    root.mkdir(parents=True,exist_ok=True)
    result={'status':'running','runs':[]}
    for layout in ['original','transposed']:
        for large in [False,True]:
            entry=probe(root/(layout+('-large' if large else '-small')),sustained=large,large=large,v_layout=layout)
            result['runs'].append(entry)
            volume.commit()
            if entry['status']!='measured' or any(not c.get('finite') or c['relative_rmse']>.05 for c in entry['cases']):
                result['status']='validation_failed'
                break
        if result['status']=='validation_failed':
            break
    else:
        result['status']='completed'
    (root/'result.json').write_text(json.dumps(result,indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def optimize_layout(profile: bool=False):
    run_id=uuid.uuid4().hex
    print('Layout run ID:',run_id,flush=True)
    result=counters.remote(run_id,True) if profile else layout_benchmark.remote(run_id)
    local=Path('results')/run_id
    local.mkdir(parents=True,exist_ok=True)
    (local/'layout-result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


@app.local_entrypoint()
def main():
    run_id=uuid.uuid4().hex
    print('Counter run ID:',run_id,flush=True)
    result=counters.remote(run_id)
    local=Path('results')/run_id
    local.mkdir(parents=True,exist_ok=True)
    (local/'counter-result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


@app.function(image=image,cpu=2,memory=4096,volumes={'/data':volume},timeout=300)
def source_reports(run_id):
    import glob
    volume.reload()
    root=Path('/data/results')/run_id
    ncu=glob.glob('/opt/ncu/opt/nvidia/nsight-compute/*/ncu')[0]
    for mode in ['bf16','fp8']:
        for view in ['sass','ptx','details']:
            cmd=[ncu,'--import',str(root/(mode+'.ncu-rep'))]
            cmd+=['--page','details'] if view=='details' else ['--page','source','--print-source',view]
            with (root/(mode+'-'+view+'.txt')).open('w') as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
    volume.commit()
    return 'exported source and details'


@app.local_entrypoint()
def inspect_source(run_id: str):
    if len(run_id)!=32 or any(c not in '0123456789abcdef' for c in run_id):
        raise ValueError('Invalid run ID')
    print(source_reports.remote(run_id))
