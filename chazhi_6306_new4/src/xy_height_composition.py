"""XY历史高度组成有限对照：稀疏日特征、匹配初始化与34通道ConvGRU。"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vertical_mining_ablation import load_borehole170_layers

METHODS=("P_capacity","P_height","P_layer")

def equal_height_intervals(z_min,z_max,n=15):
    e=np.linspace(float(z_min),float(z_max),n+1)
    return [{"group":i,"bottom_z_m":float(e[i]),"top_z_m":float(e[i+1])} for i in range(n)]

def assign_half_open(z,intervals,tol=1e-10):
    """升序区间：[bottom,top)，最顶端闭合；返回unknown=len(intervals)。"""
    z=np.asarray(z,float);out=np.full(z.shape,len(intervals),np.int16)
    for j,L in enumerate(intervals):
        lo,hi=float(L["bottom_z_m"]),float(L["top_z_m"])
        hit=(z>=lo-tol)&((z<hi-tol) if j<len(intervals)-1 else (z<=hi+tol))
        out[(out==len(intervals))&hit]=j
    return out

def geology_intervals_ascending(path=None):
    q=load_borehole170_layers() if path is None else load_borehole170_layers(path)
    return list(reversed(q))

def build_sparse_groups(data,method,z_min,z_max,layers=None):
    """每日日志只保留(group,level2,iy,ix,value)，不复制九日窗口。"""
    if method not in METHODS:raise ValueError(method)
    intervals=equal_height_intervals(z_min,z_max) if method=="P_height" else (geology_intervals_ascending() if layers is None else list(reversed(layers)))
    daily=[];unknown=0;total=0
    for ev in data.events:
        acc={}
        for e in ev:
            g,iy,ix=e[0],e[1],e[2]
            lev=0 if g<2 else 1;total+=1
            if method=="P_capacity":
                for j in range(15):acc[(j,lev,iy,ix)]=acc.get((j,lev,iy,ix),0.)+1/15
            else:
                j=int(assign_half_open([e[6]],intervals)[0]);unknown+=j==15
                acc[(j,lev,iy,ix)]=acc.get((j,lev,iy,ix),0.)+1
        daily.append([(j,l,y,x,v) for (j,l,y,x),v in acc.items()])
    return daily,{"method":method,"intervals":intervals,"unknown_events":int(unknown),"events":int(total)}

def grouped_raw(daily,ids,shape):
    out=np.zeros((len(ids),16,2,*shape),np.float32)
    for a,i in enumerate(ids):
        for j,l,y,x,v in daily[int(i)]:out[a,j,l,y,x]+=v
    return out

def raw_conservation(data,daily,shape):
    err=0.
    for i in range(len(data.days)):
        q=grouped_raw(daily,[i],shape)[0].sum(0)
        ref=np.stack((data.counts[i,:2].sum(0),data.counts[i,2:].sum(0)))
        err=max(err,float(np.max(np.abs(q-ref))))
    return err

def make_windows(base_frames,daily,target_ids,mean,std,device,dtype=torch.float16):
    ids=np.asarray(target_ids,int);hist=(ids[:,None]+np.arange(-9,0)[None]).reshape(-1)
    base=np.asarray(base_frames[hist],np.float32).reshape(len(ids),9,2,*base_frames.shape[-2:])
    raw=grouped_raw(daily,hist,base_frames.shape[-2:]).reshape(len(ids),9,16,2,*base_frames.shape[-2:])
    extra=(np.log1p(raw)-np.asarray(mean)[None,None,None,:,None,None])/np.asarray(std)[None,None,None,:,None,None]
    extra=extra.transpose(0,1,3,2,4,5).reshape(len(ids),9,32,*base_frames.shape[-2:])
    x=np.concatenate((base,extra),2).astype(np.float16,copy=False)
    return torch.as_tensor(x,device=device,dtype=dtype)

class HeightHistory(nn.Module):
    def __init__(self):
        super().__init__();self.stem=nn.Conv2d(34,8,3,padding=1);self.gates=nn.Conv2d(16,16,3,padding=1);self.candidate=nn.Conv2d(16,8,3,padding=1)
    def forward(self,x):
        h=torch.zeros((len(x),8,*x.shape[-2:]),device=x.device,dtype=x.dtype)
        for t in range(9):
            f=F.silu(self.stem(x[:,t]));r,z=self.gates(torch.cat((f,h),1)).chunk(2,1);r,z=r.sigmoid(),z.sigmoid();n=torch.tanh(self.candidate(torch.cat((f,r*h),1)));h=(1-z)*h+z*n
        return h

class HeightXYModel(nn.Module):
    def __init__(self):
        super().__init__();self.history=HeightHistory();self.fusion=nn.Conv2d(28,16,3,padding=1);self.head=nn.Conv2d(16,1,1)
    def forward(self,x,log_area,mining):
        h=torch.cat((self.history(x),mining),1);s=self.head(F.silu(self.fusion(h))).squeeze(1).float()+log_area
        return F.log_softmax(s.flatten(1),1).reshape_as(s)

def expanded_state(old_state):
    out={k:v.clone() for k,v in old_state.items()};w=old_state["history.stem.weight"]
    out["history.stem.weight"]=torch.zeros((w.shape[0],34,*w.shape[2:]),dtype=w.dtype)
    out["history.stem.weight"][:,:2]=w
    return out

def state_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def fixed_area_selection(probability,fraction):
    p=np.asarray(probability,float);n=int(np.floor(p.size*fraction));rem=p.size*fraction-n
    order=np.lexsort((np.arange(p.size),-p.ravel()));mask=np.zeros(p.size,bool);mask[order[:n]]=True
    if rem>1e-12:mask[order[n]]=True
    return mask.reshape(p.shape)