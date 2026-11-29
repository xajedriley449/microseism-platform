"""Shared tri-view probability/count field used only by new6_joint_count_field_v1."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
try:  # 支持 ``python -m unittest`` 的包导入，也兼容既有 runner 的 src 路径导入。
    from .triview_joint_field import JointFieldDecoder
    from .xy_clean_legacy_protocol import XYModel
    from .vertical_projection_baseline import VerticalProjectionModel
except ImportError:
    from triview_joint_field import JointFieldDecoder
    from xy_clean_legacy_protocol import XYModel
    from vertical_projection_baseline import VerticalProjectionModel

ARMS=("SEP","JOINT","JOINT_NO_MINING")

class JointCountField(nn.Module):
    """All arms have exactly the same parameters; only gradient/masking semantics differ."""
    def __init__(self, arm:str):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        self.views=nn.ModuleDict({"xy":XYModel(True),"xz":VerticalProjectionModel(),"yz":VerticalProjectionModel()})
        self.decoder=JointFieldDecoder("T")
        self.count_head=nn.Sequential(nn.Linear(134,32),nn.SiLU(),nn.Linear(32,1))
    @property
    def no_mining(self): return self.arm=="JOINT_NO_MINING"
    def features(self,b):
        out=[]
        for name in ("xy","xz","yz"):
            seq,mine=b[name]; mine=torch.zeros_like(mine) if self.no_mining else mine
            m=self.views[name]
            out.append(F.silu(m.fusion(torch.cat((m.history(seq),mine),1))))
        return tuple(out)
    @staticmethod
    def pool(feature,measure):
        w=measure.to(device=feature.device,dtype=torch.float32); w=w/w.sum()
        mean=(feature.float()*w[None,None]).sum((-2,-1)); maximum=feature.float().amax((-2,-1))
        return torch.cat((mean,maximum),1)
    def forward(self,b,history_mining,measures,static,chunk=5,checkpoint=True,spatial=True):
        fs=self.features(b); pooled=torch.cat([self.pool(f,w) for f,w in zip(fs,measures)],1)
        if self.arm=="SEP": pooled=pooled.detach()
        hm=history_mining.float().clone()
        if self.no_mining: hm[:,18:]=0
        mu=F.softplus(self.count_head(torch.cat((pooled,hm),1)).squeeze(-1))+1e-6
        logp=self.decoder.log_mass(fs,*static,chunk,checkpoint) if spatial else None
        return mu,logp,fs

def joint_daily_loss(mu,logp,events,projection_weight=1.0):
    """events=[batch,z,y,x,multiplicity]; returns sums over batch days."""
    if events.numel()==0:
        zero=mu.sum()*0
        return mu.sum(),{"count":mu.sum(),"space":zero,"projection":zero,"events":0.}
    e=events.long(); b,z,y,x=e[:,:4].T; w=events[:,4].to(logp); totals=torch.zeros(len(mu),device=mu.device).scatter_add_(0,b,w)
    count=(mu-totals*torch.log(mu)).sum(); space=-(w*logp[b,z,y,x]).sum()
    lxy=torch.logsumexp(logp,1);lxz=torch.logsumexp(logp,2);lyz=torch.logsumexp(logp,3)
    projection=-(w*(lxy[b,y,x]+lxz[b,z,x]+lyz[b,z,y])).sum()/3
    return count+space+projection_weight*projection,{"count":count,"space":space,"projection":projection,"events":float(w.sum())}

def full_voxel_poisson(mu,logp,events):
    """Full criterion including voxel lgamma; summed over days."""
    if events.numel()==0:return mu.sum()
    e=events.long();b,z,y,x=e[:,:4].T;w=events[:,4].to(logp);tot=torch.zeros(len(mu),device=mu.device).scatter_add_(0,b,w)
    return (mu-tot*torch.log(mu)).sum()-(w*logp[b,z,y,x]).sum()+torch.lgamma(w+1).sum()