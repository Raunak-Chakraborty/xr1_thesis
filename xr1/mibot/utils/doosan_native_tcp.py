"""Single-arm observation-relative XR-1 geometry; NumPy only, no robot I/O."""
import numpy as np

SCHEMA = "doosan_native_tcp_motion6_v1"
HORIZON = 30
DIM = 60
EPS = 1e-6

def quat(v):
    v=np.asarray(v,dtype=np.float64)
    t=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.concatenate((.5*np.sinc(t/(2*np.pi))*v,np.cos(t/2)),axis=-1)

def unit(q):
    q=np.asarray(q,dtype=np.float64)
    n=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(~np.isfinite(n)) or np.any(n<=0):
        raise ValueError("invalid quaternion")
    return q/n

def inv(q):
    return q*np.array([-1.,-1.,-1.,1.])

def mul(a,b):
    av,aw=a[...,:3],a[...,3:4]
    bv,bw=b[...,:3],b[...,3:4]
    return unit(np.concatenate((aw*bv+bw*av+np.cross(av,bv),
                                aw*bw-np.sum(av*bv,axis=-1,keepdims=True)),axis=-1))

def apply(q,v):
    u=2*np.cross(q[...,:3],v)
    return v+q[...,3:4]*u+np.cross(q[...,:3],u)

def log(q):
    q=unit(q)
    q=np.where(q[...,3:4]<0,-q,q)
    s=np.linalg.norm(q[...,:3],axis=-1,keepdims=True)
    factor=np.divide(2*np.arctan2(s,q[...,3:4]),s,out=np.full_like(s,2.),where=s>1e-12)
    return q[...,:3]*factor

def angle(q):
    return np.linalg.norm(log(q),axis=-1)

def pack_state(joints,gripper):
    x=np.asarray(joints,dtype=np.float32)
    g=np.asarray(gripper,dtype=np.float32).reshape(x.shape[:-1])
    if x.shape[-1]!=6 or not np.isfinite(x).all() or not np.isfinite(g).all() or np.any((g<0)|(g>1)):
        raise ValueError("invalid single-arm state")
    out=np.zeros(x.shape[:-1]+(DIM,),np.float32)
    out[...,:6]=x
    out[...,7]=g
    return out

def links(traj):
    m=traj["xr1_export"]
    r=np.asarray(m["reference_indices"],dtype=np.int64)
    t=np.asarray(m["action_target_reference_indices"],dtype=np.int64)
    n=int(traj["num_frames"])
    if r.shape!=(n,) or t.shape!=(n,) or np.any(np.diff(r)<=0) or np.any(t!=r+1):
        raise ValueError("invalid reference index contract")
    return t[:-1]==r[1:]

def lengths(traj):
    link=links(traj)
    out=np.zeros(len(link)+1,np.int32)
    for i in range(len(link)-1,-1,-1):
        if link[i]:
            out[i]=min(HORIZON,1+out[i+1])
    return out

def steps_at(traj,frame):
    n=int(traj["num_frames"])
    if not 0<=frame<n: raise ValueError("frame range")
    m=traj["xr1_export"]; r=m["reference_indices"]; t=m["action_target_reference_indices"]
    steps=0
    for j in range(frame,min(n-1,frame+HORIZON)):
        if t[j]!=r[j]+1: raise ValueError("invalid action reference")
        if t[j]!=r[j+1]: break
        steps+=1
    return steps

def encode(origin_p,origin_q,target_p,target_q):
    """Fixed observed TCP frame for the whole chunk; identity reframe v1."""
    return np.concatenate((apply(inv(origin_q),target_p-origin_p),
                           log(mul(inv(origin_q),target_q))),axis=-1)

def window(traj,frame,steps):
    if not 1<=steps<=HORIZON or steps!=steps_at(traj,frame):
        raise ValueError("window must use exactly the verified contiguous prefix")
    pr=traj["proprios"]
    p=np.asarray(pr["tcp_pos"][frame:frame+steps+1],np.float64)
    q=quat(pr["tcp_rotvec"][frame:frame+steps+1])
    out=np.zeros((HORIZON,DIM),np.float32)
    out[:steps,:6]=encode(p[0],q[0],p[1:],q[1:])
    return out

def mask(steps):
    if not 1<=int(steps)<=HORIZON: raise ValueError("empty motion window")
    out=np.zeros((HORIZON,DIM),np.int32)
    out[:steps,:6]=1
    return out

def normalize_state(raw,q01,q99):
    raw=np.asarray(raw,np.float32); lo=np.asarray(q01,np.float32); hi=np.asarray(q99,np.float32)
    # Native Xiaomi formula, including epsilon and fixed padding.
    out=np.zeros_like(raw)
    valid=np.broadcast_to(hi>lo,raw.shape)
    low=np.broadcast_to(lo,raw.shape); high=np.broadcast_to(hi,raw.shape)
    out[valid]=2*(raw[valid]-low[valid])/(high[valid]+EPS-low[valid])-1
    return np.clip(out,-1,1)

def normalize_action(a,mean,std,steps):
    a=np.asarray(a,np.float32)
    out=(a-np.asarray(mean,np.float32))/(np.asarray(std,np.float32)+EPS)
    out[steps:]=0; out[:,6:]=0
    return out.astype(np.float32)

def validate_stats(mean,std,q01,q99):
    a,b,c,d=[np.asarray(z,np.float32) for z in (mean,std,q01,q99)]
    if a.shape!=(30,60) or b.shape!=(30,60) or c.shape!=(1,60) or d.shape!=(1,60):
        raise ValueError("native stats shape mismatch")
    if not all(np.isfinite(z).all() for z in (a,b,c,d)): raise ValueError("nonfinite stats")
    if np.any(b[:,:6]<=0) or np.any(a[:,6:]!=0) or np.any(b[:,6:]!=1): raise ValueError("bad inactive actions")
    inactive=[6]+list(range(8,60))
    if np.any(c[:,inactive]!=0) or np.any(d[:,inactive]!=0) or np.any(d[:,:6]<=c[:,:6]) or c[0,7]!=0 or d[0,7]!=1:
        raise ValueError("bad state stats")
    return a,b,c,d

def decode_absolute(anchor_p,anchor_rotvec,actions6):
    """Physical actions (metres/radians), using original observation anchor."""
    p=np.asarray(anchor_p,np.float64); q=quat(anchor_rotvec)
    a=np.asarray(actions6,np.float64)
    if p.shape!=(3,) or q.shape!=(4,) or a.ndim!=2 or a.shape[1]!=6 or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("bad decoded input")
    return p+apply(q,a[:,:3]),mul(q,quat(a[:,3:]))

def decode_base_increments(anchor_p,anchor_rotvec,normalized,mean,std):
    """Pure computation, NO robot I/O; six motion channels, never gripper."""
    a=np.asarray(normalized,np.float32)
    if a.shape!=(30,60): raise ValueError("expected native 30x60 output")
    a=a[:,:6]*(np.asarray(std,np.float32)[:,:6]+EPS)+np.asarray(mean,np.float32)[:,:6]
    p,q=decode_absolute(anchor_p,anchor_rotvec,a)
    pp=np.concatenate((np.asarray(anchor_p,np.float64)[None],p),axis=0)
    qq=np.concatenate((quat(anchor_rotvec)[None],q),axis=0)
    return np.concatenate((np.diff(pp,axis=0),log(mul(qq[1:],inv(qq[:-1])))),axis=-1)
