"""CPU metrics: endpoint and waypoint errors using spatial SO(3) composition."""
import argparse,json,csv
from pathlib import Path
import numpy as np

def qmul(a,b):
    aw, av = a[0], a[1:]; bw,bv=b[0],b[1:]
    q=np.r_[aw*bw-np.dot(av,bv),aw*bv+bw*av+np.cross(av,bv)]
    return q/np.linalg.norm(q)
def qrot(r):
    a=np.linalg.norm(r)
    return np.r_[np.cos(a/2),r*(np.sin(a/2)/a if a else .5)]
def angle(a,b):
    q=qmul(a,np.r_[b[0],-b[1:]])
    return np.degrees(2*np.arctan2(np.linalg.norm(q[1:]),abs(q[0])))
def rotation_path(p,t):
    a=b=np.array([1.,0,0,0]); errs=[]
    for rp,rt in zip(p,t):
        a=qmul(qrot(rp),a); b=qmul(qrot(rt),b);errs.append(angle(a,b))
    return np.array(errs)
def row_metrics(p,t,m,pre=False):
    valid=m[:,:6].all(axis=1)
    if pre:
        # Only known held-target rows before the first release. No claim about true contact/phase.
        open_rows=np.flatnonzero(m[:,6] & (t[:,6]>=.5))
        if len(open_rows): valid[open_rows[0]:]=False
    # Only contiguous rows starting from the observation for trajectory integration.
    n=int(np.cumprod(valid.astype(int)).sum());p=p[:n];t=t[:n]
    result={'valid_contiguous_motion_rows':n}
    for k in (3,5,6,8,30):
        if n<k: continue
        delta=(p[:k,:3]-t[:k,:3])*1000
        path=np.cumsum(delta,axis=0); ang=rotation_path(p[:k,3:6],t[:k,3:6]); pp=p[:k,:3].sum(0)*1000;tt=t[:k,:3].sum(0)*1000
        result.update({f'h{k}_xyz_endpoint_mm':float(np.linalg.norm(path[-1])),f'h{k}_xy_endpoint_mm':float(np.linalg.norm(path[-1,:2])),f'h{k}_rotation_endpoint_deg':float(ang[-1]),f'h{k}_waypoint_xyz_mm':float(np.linalg.norm(path,axis=1).mean()),f'h{k}_waypoint_rotation_deg':float(ang.mean()),f'h{k}_pred_z_mm':float(pp[2]),f'h{k}_target_z_mm':float(tt[2]),f'h{k}_pred_motion_mm':float(np.linalg.norm(pp)),f'h{k}_target_motion_mm':float(np.linalg.norm(tt))})
        for axis,i in [('x',0),('y',1)]:
            if abs(tt[i])>.1: result[f'h{k}_{axis}_correct_sign']=float(np.sign(pp[i])==np.sign(tt[i]))
    if n>=10:
        result['rows6_10_xyz_endpoint_mm']=float(np.linalg.norm((p[5:10,:3]-t[5:10,:3]).sum(0))*1000)
    return result

def summarize(rows):
    keys=sorted({k for r in rows for k in r if k not in ('episode','suite','frame','model','scope')})
    return {k:{'mean':float(np.mean([r[k] for r in rows if k in r])), 'n':sum(k in r for r in rows)} for k in keys}

def calculate(label,p,t,m,windows):
    rows=[]
    for i,w in enumerate(windows):
        for scope in ('legacy_full','held_target_prefix'):
            r=row_metrics(p[i],t[i],m[i].astype(bool),scope!='legacy_full');r.update(model=label,scope=scope,episode=w['episode_relative'],frame=w['frame_index'],suite=w['suite']);rows.append(r)
    return rows

def write_report(root, label, rows):
    groups={}
    for scope in ('legacy_full','held_target_prefix'):
        a=[r for r in rows if r['scope']==scope]; groups[scope]={'all':summarize(a),'vertical_square_peg':summarize([r for r in a if '/vertical_insertion/square_peg/' in r['episode']])}
        # Episode-level means, not treating correlated windows as independent episodes.
        groups[scope]['by_episode']={e:summarize([r for r in a if r['episode']==e]) for e in sorted({r['episode'] for r in a})}
    (root/f'{label}_trajectory_summary.json').write_text(json.dumps(groups,indent=2)+'\n')
    fields=sorted({k for r in rows for k in r})
    with (root/f'{label}_trajectory_windows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return groups

def selftest():
    p=np.zeros((30,60));t=p.copy();m=np.zeros_like(p,dtype=bool);m[:,:7]=True;p[:,0]=.001;p[:,5]=np.pi/180
    r=row_metrics(p,t,m);assert abs(r['h8_xyz_endpoint_mm']-8)<1e-10 and abs(r['h8_rotation_endpoint_deg']-8)<1e-9
    t[6:,6]=1;assert row_metrics(p,t,m,True)['valid_contiguous_motion_rows']==6
    assert 'h8_xyz_endpoint_mm' not in row_metrics(p,t,m,True)
    # Noncommutative rotations: order must matter.
    a=np.array([[.4,0,0],[0,.5,0]]);assert rotation_path(a,a[::-1])[-1]>0
if __name__=='__main__':selftest();print('TRAJECTORY_METRIC_FIXTURES=PASS')
