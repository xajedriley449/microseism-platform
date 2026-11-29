"""冻结表示上的历史热点保留XY残差头。"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

LOG4 = math.log(4.0)

class HistoryPreservingXYResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(36,8,3,padding=1)
        self.conv2=nn.Conv2d(8,2,3,padding=1)
        nn.init.zeros_(self.conv2.weight);nn.init.zeros_(self.conv2.bias)
    def residual(self,u):
        return LOG4*torch.tanh(self.conv2(F.silu(self.conv1(u))))
    def forward(self,u,history_logp,valid):
        r=self.residual(u)
        with torch.cuda.amp.autocast(enabled=False):
            z=(history_logp.float()+r.float()).masked_fill(~valid[None,None],-torch.inf)
            logp=F.log_softmax(z.flatten(2),dim=2).reshape_as(z)
        return logp,r

def weighted_event_loss(logp,day_index,level_index,y_index,x_index,weight,n_days):
    if not len(day_index): return logp.sum()*0
    value=logp[day_index,level_index,y_index,x_index]
    return -(value*weight).sum()/float(n_days)

def conditional_height_logp(bx,cy,log_thickness):
    """由可分离高度logits构造[Z,Y,X]条件分布；Z轴为dim=0。"""
    if bx.ndim!=2 or cy.ndim!=2:
        raise ValueError("bx/cy must be [Z,X] and [Z,Y]")
    if bx.shape[0]!=cy.shape[0] or bx.shape[0]!=len(log_thickness):
        raise ValueError("height Z dimensions do not match")
    logits=bx[:,None,:]+cy[:,:,None]+log_thickness[:,None,None]
    return F.log_softmax(logits,dim=0)

def mix_level_probabilities(mu_c,p_c,mu_d,p_d):
    """按冻结预测总量合并C+D；不把两个条件概率简单平均。"""
    total=mu_c+mu_d
    if torch.is_tensor(p_c):
        if float(total)<=0: return (p_c+p_d)/2
        return (mu_c*p_c+mu_d*p_d)/total
    p_c,p_d=map(lambda x: __import__('numpy').asarray(x,float),(p_c,p_d))
    return (p_c+p_d)/2 if float(total)<=0 else (float(mu_c)*p_c+float(mu_d)*p_d)/float(total)

def weighted_mean(rows,value_key,weight_key="weight"):
    """按原始事件计数聚合，避免把聚合体素行误当作一个事件。"""
    den=sum(float(r[weight_key]) for r in rows)
    return float("nan") if den==0 else sum(float(r[value_key])*float(r[weight_key]) for r in rows)/den

def tie_fraction_selections(prob,measure,budgets):
    """一张场只排序一次，按密度tie比例派生多个物理预算选择分数。"""
    import numpy as np
    shape=np.asarray(prob).shape;p=np.asarray(prob,float).ravel();v=np.asarray(measure,float).ravel();valid=np.flatnonzero(v>0)
    if not len(valid): raise ValueError("no valid cells")
    density=p[valid]/v[valid];order=np.argsort(-density,kind="stable");ordered=valid[order];ordered_density=density[order];cum=np.cumsum(v[ordered]);total=float(cum[-1]);out={}
    for budget in budgets:
        target=float(budget)*total;k=min(int(np.searchsorted(cum,target,"left")),len(ordered)-1);boundary=ordered_density[k];higher=valid[density>boundary];tied=valid[density==boundary];score=np.zeros_like(p);score[higher]=1.;remain=max(0.,target-float(v[higher].sum()));score[tied]=min(1.,remain/float(v[tied].sum()));out[budget]=score.reshape(shape)
    return out