"""New combined recipe, using the verified long-run trainer and optimizer."""
import hashlib,json,os
from pathlib import Path
from tools import run_natural_longrun as original
base=original.base
ROOT=base.ROOT
recipe=json.loads((ROOT/'alignment_recipe.json').read_text())
recipe_sha=hashlib.sha256((ROOT/'alignment_recipe.json').read_bytes()).hexdigest()
assert os.environ['XR1_SOURCE_COMMIT']==recipe['source_commit']
assert original.STEPS==48284 and original.BATCH==24
base.SOURCE_CONFIG=ROOT/'inherited_resolved_config.json'
assert base.sha256(base.SOURCE_CONFIG)==recipe['inherited_config_sha256']
name='motion_alignment_async_muon_l1'
profile=dict(base.PROFILE_NAMES[original.MODEL])
profile.update(name=name,kind='hybrid_muon',adamw_lr=2e-5,muon_lr=7.5e-5,last_n=1,sampler='natural')
base.PROFILE_NAMES[name]=profile
original.MODEL=name
old_settings=base.motion_settings
old_build=base.build_model_and_data

def settings(profile):
    d=old_settings(profile)
    assert d['initialization']=='released_pretrained_only'
    assert d['optimizer_kind']=='hybrid_muon' and d['trainable_last_n']==1
    assert d['schedule_sha256']==recipe['sample_schedule_sha256']
    assert d['warmup_steps']==500 and d['schedule_total_steps']==48284
    d['alignment_recipe_sha256']=recipe_sha
    return d

def build(conf, profile, resume_step):
    model,data=old_build(conf,profile,resume_step)
    p=model['params']; d=data['params']['train_datasets']
    p['model'].update(async_train=True,motion_focus_loss=dict(first_5=2.5,next_5=1.5,remaining_20=.75),freq_excluded_dims=[6,17,18,19])
    assert p['model']['freq_coefficient']==1.0 and p['compact_fp32']['last_n']==1
    assert p['motion_experiment']==settings(profile)
    assert d['batch_size']==24 and d['action_length']==30 and not d['use_wrench']
    assert Path(d['motion_focus_plan_dir']).resolve()==(ROOT/'schedules/natural').resolve()
    import numpy as np
    for k,h in recipe['normalization_sha256'].items():
        a=np.ascontiguousarray(d[k],dtype='<f4')
        assert a.shape==((30,60) if k in ('mean','std') else (1,60))
        assert hashlib.sha256(a.tobytes()).hexdigest()==h
    record=dict(model=model.to_dict(),data=data.to_dict(),recipe_sha256=recipe_sha)
    path=ROOT/'effective_model_data_config.json'
    with path.open('x') as f: json.dump(record,f,sort_keys=True,indent=2,default=str);f.write('\n')
    print('XR1_COMBINED_EFFECTIVE_CONFIG=PASS',flush=True)
    return model,data
base.motion_settings=settings
base.build_model_and_data=build
if __name__=='__main__':
    print('XR1_ALIGNMENT_FRESH_LAST1=PASS recipe_sha256='+recipe_sha,flush=True)
    original.main()
