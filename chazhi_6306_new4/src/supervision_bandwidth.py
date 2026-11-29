"""固定输入的逐事件高斯XYZ监督；概率质量而非密度。"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr

VERSION="supervision_bandwidth_v1";RHO=.25
def axis_mass(edges,center,sigma):
    e=np.asarray(edges,np.float64);q=np.diff(ndtr((e-center)/sigma));s=q.sum()
    if not np.isfinite(q).all() or s<=0:raise ValueError("invalid finite-domain Gaussian mass")
    q/=s;return q
def event_axes(event,edges,sxy,sz):
    return (axis_mass(edges[0],event[6],sxy),axis_mass(edges[1],event[7],sxy),axis_mass(edges[2],event[8],sz))
def dense_q(events,edges,sxy,sz,shape=None):
    shape=shape or (4,len(edges[2])-1,len(edges[1])-1,len(edges[0])-1);q=np.zeros(shape,np.float64)
    for e in events:
        kx,ky,kz=event_axes(e,edges,sxy,sz);q[e[0]]+=e[4]*np.einsum("z,y,x->zyx",kz,ky,kx,optimize=True)
    return q
def precompute_axes(day_events,edges,sxy,sz):
    return {str(e[5]):tuple(x.astype(np.float32) for x in event_axes(e,edges,sxy,sz)) for day in day_events for e in day}
def soft_parts(lxy,lrz,day_events,edges,sxy,sz,kernels=None):
    """按日×能级返回精确三维高斯CE；用可分离核收缩，不构造稠密Q。"""
    b,g,_,Y,X=lrz.shape;out=torch.zeros((b,g),device=lrz.device,dtype=torch.float32)
    for bi,events in enumerate(day_events):
      for e in events:
        kx,ky,kz=(kernels or {}).get(str(e[5]),event_axes(e,edges,sxy,sz));kx=torch.as_tensor(kx,device=lrz.device,dtype=torch.float32);ky=torch.as_tensor(ky,device=lrz.device,dtype=torch.float32);kz=torch.as_tensor(kz,device=lrz.device,dtype=torch.float32);w=float(e[4]);out[bi,e[0]]-=w*(torch.einsum("y,x,yx->",ky,kx,lxy[bi,e[0]].float())+torch.einsum("z,y,x,zyx->",kz,ky,kx,lrz[bi,e[0]].float()))
    return out
def mixed_objective(parts,soft,rho=RHO):return parts["count"]+(1-rho)*parts["xyz"]+rho*soft
def config_id(x,z):return f"g_xy{int(x):02d}_z{'02p5' if z==2.5 else '10'}"
def protocol(base,config,seed,initial_sha):
    q={"base_protocol_sha256":base["protocol_sha256"],"config":config,"seed":seed,"rho":RHO,"loss":VERSION,"initial_state_sha256":initial_sha};q["protocol_sha256"]=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest();return q
def state_sha(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()