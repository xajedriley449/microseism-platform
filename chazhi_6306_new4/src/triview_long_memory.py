"""Fixed-capacity recent/long AB memory branch for the tri-view joint field."""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn

ARMS=("T0","TR","TL")
WINDOWS={"TR":((1,4),(5,9)),"TL":((10,30),(31,60))}

class MemoryBranch(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(4,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)

def shared_memory_branches(seed:int):
    with torch.random.fork_rng():
        torch.manual_seed(seed+91000);base=nn.ModuleList([MemoryBranch() for _ in range(3)])
    st=copy.deepcopy(base.state_dict());out={}
    for arm in ARMS:
        q=nn.ModuleList([MemoryBranch() for _ in range(3)]);q.load_state_dict(st);out[arm]=q
    return out

def projected_ab_counts(xy_counts,events,z_edges,nx,ny):
    """Return raw daily AB count planes XY/XZ/YZ; exact projection conservation."""
    ab=xy_counts[:,:2].sum(1,dtype=np.int64);nd=len(ab);xz=np.zeros((nd,len(z_edges)-1,nx),np.int32);yz=np.zeros((nd,len(z_edges)-1,ny),np.int32)
    for d,ee in enumerate(events):
        for e in ee:
            if e[0]>=2:continue
            iz=min(len(z_edges)-2,max(0,int(np.searchsorted(z_edges,e[6],side='right')-1)));xz[d,iz,e[2]]+=1;yz[d,iz,e[1]]+=1
    return {'xy':ab.astype(np.int32),'xz':xz,'yz':yz}

def memory_features(counts,windows,train_days):
    """Causal features at day d use only d-lag. Rate channels normalized on train days; availability untouched."""
    n=len(counts);raw=np.zeros((n,4,*counts.shape[1:]),np.float32)
    for d in range(n):
        for j,(lo,hi) in enumerate(windows):
            a=max(0,d-hi);b=max(0,d-lo+1);ex=max(0,b-a);rate=counts[a:b].sum(0,dtype=np.float64)/ex if ex else 0
            raw[d,j]=np.log1p(rate);raw[d,j+2]=ex/(hi-lo+1)
    fit=raw[np.asarray(train_days),:2];mean=fit.mean((0,2,3),dtype=np.float64).astype(np.float32);std=fit.std((0,2,3),dtype=np.float64).astype(np.float32);std[std==0]=1
    out=raw.copy();out[:,:2]=(out[:,:2]-mean[None,:,None,None])/std[None,:,None,None]
    return out.astype(np.float16),mean,std,raw