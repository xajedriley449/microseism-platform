"""纯XY九日CD历史热点先验与固定幅度输出修正。"""
from __future__ import annotations
import math
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F
from xy_clean_legacy_protocol import History, XYModel

A = math.log(4.0)

def history_prior(counts, areas):
    """逐日H_CD：严格D-9..D-1，sigma16格，99%核+1%面积背景。"""
    n=counts.shape[0]; bg=np.asarray(areas,dtype=np.float64);bg/=bg.sum();out=np.empty((n,*bg.shape),np.float32)
    for i in range(n):
        raw=counts[max(0,i-9):i,2:4].sum((0,1),dtype=np.int64)
        q=gaussian_filter(raw.astype(np.float64),16,mode='constant',truncate=4)
        p=.99*q/q.sum()+.01*bg if q.sum() else bg
        out[i]=p.astype(np.float32)
    return out

def limited_log_probability(score, log_prior, a=A):
    r=a*torch.tanh(score.float()/a)
    z=log_prior.float()+r
    return z-torch.logsumexp(z.flatten(1),1).reshape(-1,1,1)

class HistoryPriorModel(nn.Module):
    def __init__(self,mining=False):
        super().__init__();self.mining=mining;self.history=History();self.fusion=nn.Conv2d(28 if mining else 8,16,3,padding=1);self.head=nn.Conv2d(16,1,1)
    def forward(self,x,log_prior,mining=None):
        h=self.history(x);h=torch.cat([h,mining],1) if self.mining else h
        score=self.head(F.silu(self.fusion(h))).squeeze(1)
        return limited_log_probability(score,log_prior)
    def correction(self,x,mining=None):
        h=self.history(x);h=torch.cat([h,mining],1) if self.mining else h
        s=self.head(F.silu(self.fusion(h))).squeeze(1).float()
        return A*torch.tanh(s/A)

def from_direct_state(state,mining=False):
    m=HistoryPriorModel(mining);m.load_state_dict(state,strict=True);return m

def direct_parameter_match(direct,prior):
    return all(torch.equal(v,prior.state_dict()[k]) for k,v in direct.state_dict().items())