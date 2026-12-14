#!/usr/bin/env python3
"""CPU-only compact evidence export of completed, receipt-verified evaluations; no model weights or raw inputs."""
import argparse,hashlib,io,json,re,zipfile,datetime,os
from pathlib import Path
import numpy as np
DEFAULT=Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/job6271818_v1')
RESULT='c6aa57c24628437e'
STEPS=list(range(4000,40001,4000))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def h(b):return hashlib.sha256(b).hexdigest()
def js(p):return json.loads(p.read_text())
def req(ok,m):
    if not ok:raise RuntimeError(m)
def collect(root,output,dual_attempt=None):
    out=root/'results'/RESULT;req(out.is_dir(),'Results directory missing; evaluation not started?')
    # Acquire same advisory lock as driver: avoid inconsistent concurrent export.
    import fcntl
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        req(not output.exists() and not output.with_name(output.name+'.sha256').exists(),'Output already exists')
        output.parent.mkdir(parents=True,exist_ok=True)
        tmp=output.with_name(output.name+'.tmp');req(not tmp.exists(),'Temporary output exists')
        digests={}; completed=[]; incomplete=[]
        try:
            with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                def put(name,b):
                    req(name not in digests,'Duplicate '+name);z.writestr(name,b);digests[name]=h(b)
                def add(path,name=None):
                    if path.is_file():put(name or path.relative_to(root).as_posix(),path.read_bytes())
                for n in ['README.md','driver.py','evaluate_one.py','historical_evaluator.py','metrics.py','selection476.json','selection_alignment72.json','local_preflight.json','muon48_metrics.json','adamw36_metrics.json']:
                    add(root/n)
                add(root/'SHA256SUMS','provenance/original_kit_SHA256SUMS')
                for p in (root/'baseline_reports').glob('*'):add(p)
                if dual_attempt is not None:
                    req(dual_attempt.parent.resolve()==out.resolve() and dual_attempt.name.startswith('.dual_attempt_'),'Invalid dual attempt path')
                    for p in sorted(dual_attempt.rglob('*')):
                        if p.is_file() and (p.name in ('plan.json','worker.log','campaign.log','inference.exit_code','SHA256SUMS') or (p.parent.name=='provenance' and p.suffix in ('.py','.sh','.json','.md'))):
                            add(p,'dual_provenance/'+p.relative_to(dual_attempt).as_posix())
                for n in ['alignment_recipe.json','effective_model_data_config.json','export_summary.json','checkpoint_comparison.csv']:
                    add(out/n)
                inventory=js(out/'export_summary.json');req(inventory['job_id']==6271818 and inventory['selected_steps']==STEPS,'Unexpected job inventory')
                expected={r['step']:r['sha256'] for r in inventory['checkpoint_records']}
                for step in STEPS:
                    name=f'alignment_async_muon_l1_s{step}';receipt=out/(name+'_audit.json');target=out/name;log=out/(name+'.log');add(log)
                    if not receipt.is_file():
                        incomplete.append(dict(step=step,log_present=log.exists(),partial_directory=target.exists()));continue
                    rec=js(receipt);req(rec['windows']==476 and rec['checkpoint_sha256']==expected[step] and not rec['test_used'],'Invalid audit '+name)
                    req(sha(target/'metrics.json')==rec['metrics_sha256'],'Metrics changed '+name)
                    summary=out/(name+'_trajectory_summary.json');req(sha(summary)==rec['trajectory_summary_sha256'],'Trajectory summary changed '+name)
                    req(set(rec['prediction_sha256'])=={f'window_{i:02d}.npz' for i in range(1,477)},'Prediction inventory mismatch')
                    values={}
                    for i in range(1,477):
                        n=f'window_{i:02d}.npz';p=target/n;req(sha(p)==rec['prediction_sha256'][n],'Prediction changed '+n)
                        with np.load(p,allow_pickle=False) as a:
                            for k in a.files:
                                x=a[k];values.setdefault(k,[]).append(x[:,:7] if x.ndim==2 and x.shape==(30,60) else x)
                    b=io.BytesIO();np.savez_compressed(b,**{k:np.stack(v) for k,v in values.items()});put(f'results/{RESULT}/{name}/all476_first7.npz',b.getvalue())
                    for p in [receipt,target/'metrics.json',summary,out/(name+'_trajectory_windows.csv')]:add(p)
                    completed.append(step);print('RECEIPT_AND_476_PREDICTIONS=PASS step='+str(step),flush=True)
                logdir=Path.home()/'robotics_thesis/logs/xr1_science/job6271818';latest=logdir/'latest_val476_log.txt'
                if latest.is_file():
                    p=Path(latest.read_text().strip());req(p.resolve().is_relative_to(logdir.resolve()),'Unexpected log pointer');add(p,'campaign_logs/'+p.name);add(Path(str(p)+'.exit_code'),'campaign_logs/'+p.name+'.exit_code')
                put('RESULT_EXPORT.json',(json.dumps(dict(job_id=6271818,source_training_state='NODE_FAIL',completed_steps=completed,incomplete_steps=incomplete,all_ten_evaluation_receipts_verified=len(completed)==10,prediction_records=476*len(completed),prediction_storage='first seven active channels, original dtypes; original per-window SHA verified before reduction; original full 60D results remain on SSD',test_used=False),indent=2)+'\n').encode())
                z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(digests.items())))
            with zipfile.ZipFile(tmp) as z:
                req(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(digests)|{'SHA256SUMS'},'Duplicate or unexpected ZIP entries');req(z.testzip() is None,'ZIP CRC failure');req(all(h(z.read(k))==v for k,v in digests.items()),'Internal checksum mismatch')
            tmp.rename(output);output.with_name(output.name+'.sha256').write_text(f'{sha(output)}  {output.name}\n')
        except BaseException:
            if tmp.exists():tmp.unlink()
            raise
    print('COMPLETED_STEPS='+str(completed));print('INCOMPLETE_STEPS='+str(incomplete));print('UPLOAD_ZIP='+str(output.resolve()));print('UPLOAD_SHA256='+str(output.with_name(output.name+'.sha256').resolve()));print('EXPORT='+('COMPLETE' if len(completed)==10 else 'PARTIAL'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--output',type=Path,default=Path.home()/'Downloads'/'XR1_6271818_WORKSTATION_VAL476_RESULTS.zip');p.add_argument('--dual-attempt',type=Path);a=p.parse_args();collect(a.root,a.output,a.dual_attempt)
