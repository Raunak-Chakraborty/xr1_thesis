"""Offline-only dual campaign helpers. No robot, no process termination, no training."""
import os,sys,json,hashlib,subprocess as sp, shutil, tempfile
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/job6271818_v1')
sys.path.insert(0,str(ROOT))
import driver as d
from metrics import calculate,write_report
req=d.req; sha=d.sha; js=d.js

def gpu_guard(index,own_pid=None,min_free=16384):
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
    match=[list(map(str.strip,r.split(','))) for r in rows if r.split(',')[0].strip()==str(index)]
    req(len(match)==1,'Unknown GPU '+str(index)); _,uuid,mem=match[0]
    req(int(mem)>=min_free,f'GPU {index} insufficient free VRAM: {mem} MiB')
    apps=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    for row in apps.splitlines():
        if not row.strip(): continue
        fields=list(map(str.strip,row.split(',',3)))
        if fields[0]!=uuid: continue
        req(len(fields)==4,'Unexpected compute process record')
        _,pid,exe,used=fields
        if own_pid is not None and pid==str(own_pid):continue
        # Narrow exception for the already-observed remote desktop service, not Python/ROS or training.
        if exe=='/usr/libexec/gnome-remote-desktop-daemon' and used.isdigit() and int(used)<=512:
            try:
                p=Path('/proc')/pid
                if p.stat().st_uid==os.getuid() and os.readlink(p/'exe')==exe:continue
            except OSError:pass
        raise RuntimeError(f'GPU {index} occupied by {row}; no process stopped')
    return uuid

def tag(step):return f'alignment_async_muon_l1_s{int(step)}'

def check_receipt(entry,out):
    name=tag(entry['step']); target=out/name; receipt=out/(name+'_audit.json')
    if not receipt.is_file():return False
    rec=js(receipt)
    req(rec['windows']==476 and rec['test_used'] is False and rec['checkpoint_sha256']==entry['sha256'],'Receipt identity mismatch '+name)
    req(rec['metrics_sha256']==sha(target/'metrics.json') and rec['trajectory_summary_sha256']==sha(out/(name+'_trajectory_summary.json')),'Receipt report mismatch '+name)
    req(set(rec['prediction_sha256'])=={f'window_{i:02d}.npz' for i in range(1,477)},'Receipt window set mismatch '+name)
    for n,h in rec['prediction_sha256'].items():req(sha(target/n)==h,'Completed prediction changed '+name+'/'+n)
    return True

class ParityMismatch(RuntimeError):pass
class Tee:
    def __init__(self,a,b):self.a=a;self.b=b
    def write(self,s):self.a.write(s);self.b.write(s);return len(s)
    def flush(self):self.a.flush();self.b.flush()

def verify_inputs(prepared,dataset,denormalize_action):
    refs=js(ROOT/'muon48_metrics.json')
    with np.load(ROOT/'reference476.npz',allow_pickle=False) as ar:
        truth=ar['muon48_target_physical'];mask=ar['muon48_action_mask']
        req(len(prepared)==len(refs)==476,'Prepared window count drift')
        for (i,w,s,b,th,ph),ref in zip(prepared,refs,strict=True):
            if not (th==ref['input_token_sha256'] and ph==ref['input_pixel_sha256']):
                raise ParityMismatch(f'Frozen token/pixel hash drift at {i+1}')
            req(np.array_equal(s['action_mask'].numpy().astype(bool),mask[i].astype(bool)),'Prepared mask drift')
            req(np.allclose(denormalize_action(s['action'].numpy(),dataset.mean,dataset.std),truth[i],rtol=0,atol=1e-8),'Prepared target drift')
    print('ALL_476_INPUT_HASHES_TARGETS_MASKS=PASS',flush=True)

def parity_check(entry,prepared,predict,out):
    name=tag(entry['step']);rec=js(out/(name+'_audit.json')); refs=js(out/name/'metrics.json')['windows']
    # Spread across all selection suites. Strict exact match: fallback on ANY drift.
    for idx in (0,67,135,271,339,475):
        i,w,s,b,th,ph=prepared[idx];ref=refs[i];req(ref['input_token_sha256']==th and ref['input_pixel_sha256']==ph,'Parity reference input mismatch')
        p=out/name/f'window_{i+1:02d}.npz';req(sha(p)==rec['prediction_sha256'][p.name],'Parity reference digest mismatch')
        pred,_=predict(w,b)
        with np.load(p,allow_pickle=False) as z:old=z['prediction_normalized']
        req(pred.shape==old.shape,'Parity shape mismatch')
        err=float(np.max(np.abs(pred-old)))
        print(f'PARITY step={entry["step"]} window={i+1} max_abs_normalized={err:.9g}',flush=True)
        if not np.array_equal(pred,old):raise ParityMismatch(f'{name} window {i+1}: max abs normalized difference {err:.9g}')

def finish_candidate(entry,stage,finalroot):
    # Reuse original audit logic, no weakening of target, identity or mask checks.
    r=entry;name=tag(r['step']);out=stage;target=out/name;receipt=out/(name+'_audit.json')
    windows=js(ROOT/'selection476.json')['windows'];refrows=js(ROOT/'muon48_metrics.json')
    with np.load(ROOT/'reference476.npz',allow_pickle=False) as ar:
        refmask=ar['muon48_action_mask'];reftruth=ar['muon48_target_physical']
        mrows=js(target/'metrics.json')['windows'];req(len(mrows)==476,'Missing windows'); pp=[]; tt=[]; mm=[]; hashes={}
        for i,(w,m,ref) in enumerate(zip(windows,mrows,refrows,strict=True),1):
            for key in ('frame_index','sample_index','seed','suite','input_token_sha256','input_pixel_sha256','episode'):req(m[key]==ref[key],f'Input drift {name} {i} {key}')
            p=target/f'window_{i:02d}.npz';hashes[p.name]=sha(p)
            with np.load(p,allow_pickle=False) as a:
                req(int(a['sample_index'])==w['sample_index'] and int(a['seed'])==w['seed'],'NPZ identity mismatch');pred=a['prediction_physical'];truth=a['target_physical'];mask=a['action_mask'].astype(bool);req(pred.shape==truth.shape==mask.shape==(30,60) and np.isfinite(pred).all() and np.array_equal(mask,refmask[i-1].astype(bool)) and np.allclose(truth,reftruth[i-1],rtol=0,atol=1e-8),'Target/mask drift');pp.append(pred);tt.append(truth);mm.append(mask)
        write_report(out,name,calculate(name,np.stack(pp),np.stack(tt),np.stack(mm),windows));d.save(receipt,{'checkpoint_sha256':r['sha256'],'metrics_sha256':sha(target/'metrics.json'),'trajectory_summary_sha256':sha(out/f'{name}_trajectory_summary.json'),'prediction_sha256':hashes,'windows':476,'test_used':False,'legacy_metrics':{k:float(np.mean([m[k] for m in mrows])) for k in ('first5_normalized_motion_mae','first5_translation_error_mm','first5_rotation_error_deg','net_translation_error_mm')},'false_open_action_count':sum(m['false_open_action_count'] for m in mrows)})
    req(check_receipt(entry,stage),'Staging audit missing')
    # Publish only fully audited checkpoint. Receipt last. Never replace existing output.
    names=[name,name+'_trajectory_summary.json',name+'_trajectory_windows.csv',name+'.log',name+'_audit.json']
    for n in names:req((stage/n).exists() and not (finalroot/n).exists(),'Publication conflict '+n)
    for n in names:(stage/n).rename(finalroot/n)
    print('EVALUATION_AUDIT=PASS '+name,flush=True)
