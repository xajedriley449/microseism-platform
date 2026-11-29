"""Frozen-spatial multiview count head: pure model, losses and identities."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS=("Sxy","Sxz","Syz","D","T","H")
ACTIVE={"Sxy":(1,0,0),"Sxz":(0,1,0),"Syz":(0,0,1),"D":(1,1,0),"T":(1,1,1),"H":(0,0,0)}

class CountHead(nn.Module):
    def __init__(self, mean_count: float):
        super().__init__(); self.net=nn.Sequential(nn.Linear(134,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        mean=max(float(mean_count),1e-6); self.net[-1].bias.data.fill_(np.log(np.expm1(mean)) if mean<20 else mean)
    def forward(self,x): return F.softplus(self.net(x.float()).squeeze(-1))+1e-6

def state_hash(state):
    h=hashlib.sha256()
    for k in sorted(state):h.update(k.encode());h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def poisson_core(mu,n): return (mu-n*torch.log(mu)).mean()
def poisson_full(mu,n): return (mu-n*torch.log(mu)+torch.lgamma(n+1)).mean()

def joint_poisson_decomposition(mu, probability, voxel_counts):
    """Per-day exact voxel Poisson NLL; repeated same-cell events are accumulated."""
    mu=mu.double(); p=probability.double(); n=voxel_counts.double()
    total=mu-n.sum()*torch.log(mu)-(n*torch.log(p.clamp_min(1e-300))).sum()+torch.lgamma(n+1).sum()
    return total

def pooled_feature(feature, measure):
    """Area-weighted mean and channel maximum of [B,16,A,B] -> [B,32]."""
    w=torch.as_tensor(measure,device=feature.device,dtype=feature.dtype);w=w/w.sum()
    mean=(feature*w[None,None]).sum((-2,-1)); maximum=feature.amax((-2,-1));return torch.cat((mean,maximum),1)

def assemble_features(view_features, history38, active):
    b=len(history38);z=history38.new_zeros((b,32));slots=[]
    for name,on in zip(("xy","xz","yz"),active):slots.append(view_features[name] if on else z)
    return torch.cat((*slots,history38),1)

def factorized_lambda(mu,p): return mu[...,None,None,None]*p
