#!/usr/bin/env python3
import argparse,csv,hashlib,json,os,re,subprocess as sp,sys,zipfile,fcntl,concurrent.futures,datetime
from pathlib import Path
import numpy as np
from dual_common import (ROOT,gpu_guard,check_receipt,finish_candidate,tag)
from driver import (B,R,ASSETS,WORK,SOURCE,VAL,PY,LEGACY,REF,BASE,BASE_SHA,RECIPE,COMMIT,NORM,req,sha,js,save,norm,manifest,source_hashes,extended,selftest)
K=ROOT
HERE=Path(__file__).resolve().parent
TRANSFER=K.parent/'job6271818_transfer'
OUT=K/'results/c6aa57c24628437e'
LOGDIR=Path.home()/'robotics_thesis/logs/xr1_science/job6271818'
def preflight_readonly():
    req(Path('/mnt/robotics_ssd').is_mount(),'SSD not mounted')
    req(Path.home().name=='ktt_rc','Wrong workstation user')
    for p in [PY,LEGACY,REF,BASE,SOURCE/'mibot/models/VLA/XR1.py',SOURCE/'mibot/data/datasets/doosan_json_dataset.py']:
        req(p.is_file() and p.stat().st_size>0,'Missing '+str(p))
    for p in [VAL,WORK/'processor/processor/Qwen3-VL-4B-Instruct',B/'xr1_inference_workspace_v1/hf_cache']:
        req(p.is_dir(),'Missing '+str(p))
    for p in [LEGACY,REF]: norm(js(p)['data']['params']['train_datasets'])
    req(sha(K/'selection476.json')=='90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96','Selection drift')
    s=js(K/'selection476.json'); req(s['split']=='val' and len(s['windows'])==476,'Selection mismatch')
    episodes={}
    for w in s['windows']+js(K/'selection_alignment72.json')['windows']:
        p=VAL/w['episode_relative'];req(p.resolve().is_relative_to(VAL.resolve()),'Invalid path')
        if p not in episodes:episodes[p]=(int(js(p)['num_frames']),sha(p))
        req(0<=w['frame_index']<episodes[p][0],'Frame out of bounds')
    req(len(episodes)==34,'Wrong validation episode count')
    selftest()
    snap={'source_sha256':source_hashes(),'validation_json_sha256':{str(p.relative_to(VAL)):v[1] for p,v in episodes.items()},'legacy_config_sha256':sha(LEGACY),'reference_config_sha256':sha(REF),'base_path':str(BASE),'base_sha256_expected':BASE_SHA,'base_bytes':BASE.stat().st_size,'base_bytes_hash_checked':False,'selection_sha256':sha(K/'selection476.json')}
    pre=K/'local_preflight.json'
    if pre.exists():req(js(pre)==snap,'Local input drift: preserve previous preparation and review')
    else:raise RuntimeError("Missing original preflight receipt")
    return snap
def verify_evidence(transfer):
    zpath=transfer/'XR1_6271818_EVERY4K_EVIDENCE.zip';side=zpath.with_name(zpath.name+'.sha256');req(manifest(side.read_text())=={zpath.name:sha(zpath)},'Evidence outer hash mismatch')
    with zipfile.ZipFile(zpath) as z:
        req(z.testzip() is None,'ZIP CRC failure'); ms=manifest(z.read('SHA256SUMS').decode());req(set(ms)==set(z.namelist())-{'SHA256SUMS'},'Evidence member mismatch')
        for n,h in ms.items():req(hashlib.sha256(z.read(n)).hexdigest()==h,'Evidence hash '+n)
        blobs={n:z.read(n) for n in ('alignment_recipe.json','effective_model_data_config.json','export_summary.json')}
    recipe=json.loads(blobs['alignment_recipe.json']);config=json.loads(blobs['effective_model_data_config.json']);summary=json.loads(blobs['export_summary.json'])
    req(hashlib.sha256(blobs['alignment_recipe.json']).hexdigest()==RECIPE and recipe['source_commit']==COMMIT and recipe['last_n']==1 and recipe['async_train'] is True,'Unexpected recipe')
    req(config['recipe_sha256']==RECIPE and summary['job_id']==6271818 and summary['source_commit']==COMMIT and summary['recipe_sha256']==RECIPE,'Evidence identity mismatch')
    req(summary['effective_config_sha256']==hashlib.sha256(blobs['effective_model_data_config.json']).hexdigest(),'Effective config mismatch')
    norm(config['data']['params']['train_datasets']);req(recipe['normalization_sha256']==NORM,'Recipe normalization drift')
    # Match the historical architecture; only the declared training-only knobs may differ.
    legacy_model=js(LEGACY)['model']['params']['model'];new_model=config['model']['params']['model'];ignore={'async_train','motion_focus_loss','freq_excluded_dims'}
    req({k:v for k,v in legacy_model.items() if k not in ignore}=={k:v for k,v in new_model.items() if k not in ignore},'Architecture/eval settings changed')
    req(new_model['async_train'] is True and new_model['motion_focus_loss']=={'first_5':2.5,'next_5':1.5,'remaining_20':.75} and new_model['freq_excluded_dims']==[6,17,18,19],'Effective training knobs mismatch')
    req(config['data']['params']['train_datasets']['action_length']==30 and config['data']['params']['train_datasets']['use_wrench'] is False,'Action/state contract drift')
    rows=summary['checkpoint_records']; cm=manifest((transfer/'CHECKPOINTS.sha256').read_text());req(len(rows)==len(cm) and len(rows)>0,'Checkpoint inventory mismatch')
    for r in rows:
        path=r['relative_transfer_path']; req(re.fullmatch(r'checkpoints/motion-\d{6}(?:-graceful)?\.ckpt',path) is not None and cm[path]==r['sha256'],'Unexpected checkpoint record')
        req((transfer/path).is_file() and (transfer/path).stat().st_size==r['bytes'],'Checkpoint absent or truncated: '+path)
    req(sorted(int(r["step"]) for r in rows)==list(range(4000,40001,4000)),"Unexpected checkpoint inventory")
    return rows,blobs,zpath

def verify_installed():
    expected=js(HERE/'original_hashes.json')
    for n,h in expected.items():req(sha(K/n)==h,'Installed file differs from reviewed source/reference: '+n)
    print('ORIGINAL_EVALUATOR_AND_REFERENCE_HASHES=PASS',flush=True)

def entry(r):
    return dict(step=int(r['step']),sha256=r['sha256'],path=str(TRANSFER/r['relative_transfer_path']))

def make_env(uuid,e):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HOME=str(B/'xr1_inference_workspace_v1/hf_cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MAX_LENGTH='12288',PYTHONPATH=str(SOURCE),XR1_EVAL_CHECKPOINT=e['path'],XR1_EVAL_EFFECTIVE_CONFIG=str(OUT/'effective_model_data_config.json'),XR1_EVAL_RECIPE=str(OUT/'alignment_recipe.json'),XR1_EVAL_LEGACY_CONFIG=str(LEGACY),XR1_EVAL_STEP=str(e['step']),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    for k in ('XR1_DOOSAN_ZIP_CACHE_ROOT','XR1_DOOSAN_OFFLINE_FRAME_ROOT'):env.pop(k,None)
    return env

def evaluate_args(e,stage):
    return [tag(e['step']),str(K/'selection476.json'),str(VAL),str(ASSETS),str(WORK),str(stage)]

def worker(gpu,entries,parity,attempt,lockfd,force_legacy=False):
    if not entries:return
    stage=attempt/f'gpu{gpu}';stage.mkdir()
    plan={'gpu':gpu,'entries':entries,'parity':parity,'stage':str(stage),'finalroot':str(OUT)}
    pp=stage/'plan.json';save(pp,plan)
    uuid=gpu_guard(gpu)
    env=make_env(uuid,parity[0]);env['XR1_DUAL_PLAN']=str(pp)
    print(f'GPU_{gpu}_ASSIGNED={[e["step"] for e in entries]} LOG={stage/"worker.log"}',flush=True)
    with (stage/'worker.log').open('x') as log:
        if force_legacy:rc=42
        else:
            rc=sp.run([str(PY),'-B','-u',str(HERE/'persistent_worker.py'),*evaluate_args(parity[0],stage)],env=env,stdout=log,stderr=sp.STDOUT,pass_fds=(lockfd,)).returncode
        if rc==42:
            # Exact prediction or cached-input parity failed. Revert to actual original evaluator.
            print('PERSISTENT_PARITY_FALLBACK_TO_ORIGINAL_EVALUATOR',file=log,flush=True)
            print(f'GPU_{gpu}_FALLBACK=ORIGINAL_EVALUATOR',flush=True)
            legacy=stage/'legacy';legacy.mkdir()
            for e in entries:
                if check_receipt(e,OUT):continue
                uuid=gpu_guard(gpu);req(sha(Path(e['path']))==e['sha256'],'Checkpoint digest mismatch')
                name=tag(e['step'])
                with (legacy/(name+'.log')).open('x') as lf:
                    sp.run([str(PY),'-B','-u',str(K/'evaluate_one.py'),*evaluate_args(e,legacy)],env=make_env(uuid,e),stdout=lf,stderr=sp.STDOUT,pass_fds=(lockfd,),check=True)
                finish_candidate(e,legacy,OUT)
        else:req(rc==0,f'GPU {gpu} worker failed rc={rc}; see {stage/"worker.log"}')
    for e in entries:req(check_receipt(e,OUT),'Missing finished receipt '+tag(e['step']))
    print(f'GPU_{gpu}_WORKER=PASS',flush=True)

def comparison(rows):
    out=OUT
    # Small comparison table; each metric is paired by the frozen validation selection.
    comparison=[]
    for label in ('muon48','adamw36'):
        m=js(K/f'{label}_metrics.json'); d=js(K/'baseline_reports'/f'{label}_trajectory_summary.json');comparison.append(dict(model=label,step=48000 if label=='muon48' else 36000,**{k:float(np.mean([r[k] for r in m])) for k in ('first5_normalized_motion_mae','first5_translation_error_mm','first5_rotation_error_deg','net_translation_error_mm')},false_open_action_count=sum(r['false_open_action_count'] for r in m),**extended(d)))
    for r in sorted(rows,key=lambda x:x['step']):
        step=int(r['step']);name=f'alignment_async_muon_l1_s{step}';a=js(out/f'{name}_audit.json');d=js(out/f'{name}_trajectory_summary.json');comparison.append(dict(model=name,step=step,**a['legacy_metrics'],false_open_action_count=a['false_open_action_count'],**extended(d)))
    fields=list(comparison[0]);f=out/'checkpoint_comparison.csv'
    tmp=out/('.checkpoint_comparison_'+str(os.getpid())+'.tmp')
    with tmp.open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(comparison)
    if f.exists():
        req(f.read_bytes()==tmp.read_bytes(),'Existing comparison differs; review '+str(tmp));tmp.unlink()
    else:tmp.rename(f)
    print('CHECKPOINT_COMPARISON='+str(f));print('RESULTS='+str(out));print('ALL_SELECTED_CHECKPOINTS=PASS')

def main(attempt,force_legacy=False):
    req(Path.home().name=='ktt_rc' and Path('/mnt/robotics_ssd').is_mount(),'Wrong workstation or mount')
    req(attempt.parent==OUT and attempt.is_dir(),'Unsafe attempt root')
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_installed()
        snap=preflight_readonly();rows,blobs,zpath=verify_evidence(TRANSFER.resolve(strict=True))
        req(sha(zpath)[:16]==OUT.name,'Wrong result root')
        for n,b in blobs.items():req((OUT/n).read_bytes()==b,'Existing campaign evidence drift '+n)
        completed=[];pending=[]
        for r in sorted(rows,key=lambda x:x['step']):
            e=entry(r);name=tag(e['step'])
            if check_receipt(e,OUT):completed.append(e);print('REUSE='+name,flush=True)
            else:
                for n in (name,name+'.log',name+'_trajectory_summary.json',name+'_trajectory_windows.csv',name+'_audit.json'):
                    req(not (OUT/n).exists(),'Uncommitted canonical result exists; inspect before resume: '+n)
                pending.append(e)
        if not pending:comparison(rows);return
        req({16000,20000}.issubset({e['step'] for e in completed}),'Required audited parity checkpoints absent')
        # Reserve both devices cooperatively; do not terminate or bypass other users' jobs.
        for g in (0,1):print(f'GPU_{g}_AVAILABLE={gpu_guard(g)}',flush=True)
        avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/2**20
        print(f'HOST_AVAILABLE_GIB={avail:.2f}',flush=True)
        req(avail>=40,'Less than 40 GiB host RAM available: concurrent model construction not approved')
        print('VERIFYING_RELEASED_BASE_SHA256=START',flush=True);req(sha(BASE)==BASE_SHA,'Released base mismatch');print('RELEASED_BASE_SHA256=PASS',flush=True)
        req(source_hashes()==snap['source_sha256'],'Source changed since preflight')
        parity=[next(e for e in completed if e['step']==s) for s in (16000,20000,16000)]
        pending.sort(key=lambda e:e['step'],reverse=True)
        allocations=[pending[::2],pending[1::2]]
        # Separate staging dirs, one supervisor and global advisory lock. No competing driver instances.
        errors=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(worker,g,es,parity,attempt,lock.fileno(),force_legacy) for g,es in enumerate(allocations) if es]
            for f in concurrent.futures.as_completed(futures):
                try:f.result()
                except Exception as e:errors.append(str(e));print('WORKER_ERROR='+str(e),flush=True)
        req(not errors,'One or more workers failed: '+str(errors))
        for r in rows:req(check_receipt(entry(r),OUT),'Final receipt absent')
        comparison(rows)
        print('DUAL_CAMPAIGN=PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',type=Path,required=True);p.add_argument('--legacy-only',action='store_true');a=p.parse_args();main(a.attempt.resolve(strict=True),a.legacy_only)
