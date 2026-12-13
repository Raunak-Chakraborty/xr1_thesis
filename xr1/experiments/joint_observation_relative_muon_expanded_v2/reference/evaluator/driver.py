#!/usr/bin/env python3
"""Read-only preparation and explicitly opted-in offline evaluation for Job 6271818."""
import argparse,csv,hashlib,json,os,re,subprocess as sp,sys,zipfile,fcntl
from pathlib import Path
import numpy as np
from metrics import calculate,write_report,selftest
K=Path(__file__).resolve().parent
B=Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis')
R=B/'xr1_motion_job1_5614826'
ASSETS=B/'xr1_inference_assets/xr1_two_successful_inference_v1'
WORK=B/'xr1_inference_workspace_v1/restore_inputs'
SOURCE=R/'results/five_models_20261111_203437/isolated_xr1_source'
VAL=Path.home()/'robotics_thesis/xr1_lab/datasets/doosan_xr1_force_free_language_v2/splits/val'
PY=Path.home()/'miniforge3/envs/xr1_inference_py311/bin/python'
LEGACY=R/'incoming/job1_5614826/checkpoint_transfer/config/resolved_compact_config.json'
REF=WORK/'metadata/metadata/last_one/resolved_compact_config.json'
BASE=ASSETS/'shared/pretrained/model_states.pt'
BASE_SHA='94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7'
RECIPE='2f5b4c8d382be1bdb54693cf038e38ecde43c78f56728e3ca1b19e9764d00901'
COMMIT='3803b1f5211c3257ad691d79c11f57f39f6cf15f'
NORM={'mean':'45a9eca22f1aad531bf819d1a92b5b0f8e516ab40bb78730e78b59728bbd0485','std':'db6bd8b7dff12de91ccbed93758127d83c1915b9243456461b1d0fcf2cc19aff','q01':'bc6f2f66ffd59c0fc51a964fc1143f7eadad4e7944c9bda90000915a42fd1b9f','q99':'df1cbd7bf0ce45254fc93f21976a80d6cc6e1013c0c7c59365155c65bcb298b8'}
def req(c,m):
    if not c:raise RuntimeError(m)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text())
def save(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
def norm(data):
    for key,h in NORM.items():
        a=np.ascontiguousarray(data[key],dtype='<f4');req(a.shape==((30,60) if key in ('mean','std') else (1,60)) and hashlib.sha256(a.tobytes()).hexdigest()==h,'Normalization mismatch '+key)
def manifest(s):
    d={}
    for line in s.splitlines():
        h,n=line.split(None,1);n=n.strip();p=Path(n);req(re.fullmatch('[a-f0-9]{64}',h) and not p.is_absolute() and '..' not in p.parts and n not in d,'Unsafe manifest');d[n]=h
    return d
def source_hashes():
    return {p.relative_to(SOURCE).as_posix():sha(p) for p in sorted((SOURCE/'mibot').rglob('*.py')) if p.is_file()}
def preflight():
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
    else:save(pre,snap)
    out=K/'baseline_reports';out.mkdir(exist_ok=True)
    with np.load(K/'reference476.npz',allow_pickle=False) as a:
        for label in ('muon48','adamw36'):
            rows=calculate(label,a[label+'_prediction_physical'],a[label+'_target_physical'],a[label+'_action_mask'],s['windows']);summary=write_report(out,label,rows)
            print(label.upper()+'_H8_XY='+str(summary['legacy_full']['vertical_square_peg'].get('h8_xy_endpoint_mm')),flush=True)
    print('OFFLINE_PREPARATION=PASS\nGPU_MODELS_LOADED=0\nROBOT_COMMANDS_SENT=0\nBASE_HASH_DEFERRED_UNTIL_EVAL=YES',flush=True)
    print('BASELINE_REPORTS='+str(out));print('ALIGNMENT72_PLAN='+str(K/'selection_alignment72.json'))
    return snap

def gpu_guard(index):
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines(); g=[r.split(',') for r in rows];match=[r for r in g if r[0].strip()==str(index)];req(len(match)==1,'Unknown GPU')
    _,uuid,mem=map(str.strip,match[0]);req(int(mem)>=16384,'Less than 16 GiB free GPU memory')
    processes=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True);req(not any(line.split(',')[0].strip()==uuid for line in processes.splitlines()),'Selected GPU already in use; no T2 restart attempted')
    return uuid

def extended(d):
    result={}
    for scope in ('legacy_full','held_target_prefix'):
        for group in ('all','vertical_square_peg'):
            for k in ('h3_xyz_endpoint_mm','h6_xyz_endpoint_mm','h8_xyz_endpoint_mm','h8_xy_endpoint_mm','h8_rotation_endpoint_deg','h30_xyz_endpoint_mm','h30_rotation_endpoint_deg','h8_waypoint_xyz_mm'):
                rec=d[scope][group].get(k,{});prefix=f'{scope}_{group}_{k}';result[prefix]=rec.get('mean');result[prefix+'_n']=rec.get('n',0)
    return result

def run(transfer,index):
    snap=preflight(); transfer=transfer.resolve(strict=True)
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
    out=K/'results'/sha(zpath)[:16];out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for n,b in blobs.items():
        p=out/n
        if p.exists():req(p.read_bytes()==b,'Local evidence drift')
        else:p.write_bytes(b)
    print('VERIFYING_RELEASED_BASE_SHA256=START',flush=True);req(sha(BASE)==BASE_SHA,'Released base mismatch');print('RELEASED_BASE_SHA256=PASS',flush=True)
    req(source_hashes()==snap['source_sha256'],'Source changed since preflight')
    windows=js(K/'selection476.json')['windows'];refrows=js(K/'muon48_metrics.json')
    with np.load(K/'reference476.npz',allow_pickle=False) as ar:
        refmask=ar['muon48_action_mask'];reftruth=ar['muon48_target_physical']
        for r in sorted(rows,key=lambda x:x['step']):
            step=int(r['step']); name=f'alignment_async_muon_l1_s{step}'; ck=transfer/r['relative_transfer_path']; target=out/name; receipt=out/f'{name}_audit.json'; log=out/f'{name}.log'
            if receipt.exists():
                done=js(receipt);req(done['checkpoint_sha256']==r['sha256'] and done['metrics_sha256']==sha(target/'metrics.json') and done['trajectory_summary_sha256']==sha(out/f'{name}_trajectory_summary.json') and all(sha(target/n)==h for n,h in done['prediction_sha256'].items()),'Completed results changed'); print('REUSE='+name,flush=True);continue
            req(not target.exists() and not log.exists(),'Partial output exists: inspect '+name)
            req(sha(ck)==r['sha256'],'Checkpoint digest mismatch: '+name);uuid=gpu_guard(index)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HOME=str(B/'xr1_inference_workspace_v1/hf_cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MAX_LENGTH='12288',PYTHONPATH=str(SOURCE),XR1_EVAL_CHECKPOINT=str(ck),XR1_EVAL_EFFECTIVE_CONFIG=str(out/'effective_model_data_config.json'),XR1_EVAL_RECIPE=str(out/'alignment_recipe.json'),XR1_EVAL_LEGACY_CONFIG=str(LEGACY),XR1_EVAL_STEP=str(step))
            for k in ('XR1_DOOSAN_ZIP_CACHE_ROOT','XR1_DOOSAN_OFFLINE_FRAME_ROOT'):env.pop(k,None)
            with log.open('x') as f:sp.run([str(PY),'-B','-u',str(K/'evaluate_one.py'),name,str(K/'selection476.json'),str(VAL),str(ASSETS),str(WORK),str(out)],env=env,stdout=f,stderr=sp.STDOUT,check=True)
            mrows=js(target/'metrics.json')['windows'];req(len(mrows)==476,'Missing windows'); pp=[]; tt=[]; mm=[]; hashes={}
            for i,(w,m,ref) in enumerate(zip(windows,mrows,refrows,strict=True),1):
                for key in ('frame_index','sample_index','seed','suite','input_token_sha256','input_pixel_sha256','episode'):req(m[key]==ref[key],f'Input drift {name} {i} {key}')
                p=target/f'window_{i:02d}.npz';hashes[p.name]=sha(p)
                with np.load(p,allow_pickle=False) as a:
                    req(int(a['sample_index'])==w['sample_index'] and int(a['seed'])==w['seed'],'NPZ identity mismatch');pred=a['prediction_physical'];truth=a['target_physical'];mask=a['action_mask'].astype(bool);req(pred.shape==truth.shape==mask.shape==(30,60) and np.isfinite(pred).all() and np.array_equal(mask,refmask[i-1].astype(bool)) and np.allclose(truth,reftruth[i-1],rtol=0,atol=1e-8),'Target/mask drift');pp.append(pred);tt.append(truth);mm.append(mask)
            report=write_report(out,name,calculate(name,np.stack(pp),np.stack(tt),np.stack(mm),windows));save(receipt,{'checkpoint_sha256':r['sha256'],'metrics_sha256':sha(target/'metrics.json'),'trajectory_summary_sha256':sha(out/f'{name}_trajectory_summary.json'),'prediction_sha256':hashes,'windows':476,'test_used':False,'legacy_metrics':{k:float(np.mean([m[k] for m in mrows])) for k in ('first5_normalized_motion_mae','first5_translation_error_mm','first5_rotation_error_deg','net_translation_error_mm')},'false_open_action_count':sum(m['false_open_action_count'] for m in mrows)})
            print('EVALUATION_AUDIT=PASS '+name,flush=True)
    # Small comparison table; each metric is paired by the frozen validation selection.
    comparison=[]
    for label in ('muon48','adamw36'):
        m=js(K/f'{label}_metrics.json'); d=js(K/'baseline_reports'/f'{label}_trajectory_summary.json');comparison.append(dict(model=label,step=48000 if label=='muon48' else 36000,**{k:float(np.mean([r[k] for r in m])) for k in ('first5_normalized_motion_mae','first5_translation_error_mm','first5_rotation_error_deg','net_translation_error_mm')},false_open_action_count=sum(r['false_open_action_count'] for r in m),**extended(d)))
    for r in sorted(rows,key=lambda x:x['step']):
        step=int(r['step']);name=f'alignment_async_muon_l1_s{step}';a=js(out/f'{name}_audit.json');d=js(out/f'{name}_trajectory_summary.json');comparison.append(dict(model=name,step=step,**a['legacy_metrics'],false_open_action_count=a['false_open_action_count'],**extended(d)))
    fields=list(comparison[0]);f=out/'checkpoint_comparison.csv'
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(comparison)
    print('CHECKPOINT_COMPARISON='+str(f));print('RESULTS='+str(out));print('ALL_SELECTED_CHECKPOINTS=PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('--transfer',type=Path);p.add_argument('--gpu',type=int);a=p.parse_args()
    if a.mode=='prepare':preflight()
    else:req(a.transfer is not None and a.gpu is not None,'Explicit transfer and free GPU required');run(a.transfer,a.gpu)
