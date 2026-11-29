"""高分负格排序辅助监督：固定K=1626、T=1、无margin。"""
from __future__ import annotations
import torch
import torch.nn.functional as F

def stable_hard_negative_indices(scores, counts, k=1626):
    """按detach分数降序、flatten索引升序稳定选当日负格。"""
    flat=scores.reshape(-1);neg=(counts.reshape(-1)==0).nonzero(as_tuple=False).flatten()
    if neg.numel()==0:return neg
    order=torch.argsort(flat.detach()[neg].float(),descending=True,stable=True)
    return neg[order[:min(k,neg.numel())]]

def rank_numerator(logp,counts,k=1626,chunk=256):
    """返回sum_d R_d、有效pair数、初态最高分并列比例。"""
    total=logp.new_zeros((),dtype=torch.float32);pairs=0;ties=[]
    for d in range(len(logp)):
        s=logp[d].reshape(-1);c=counts[d].reshape(-1).float();pos=(c>0).nonzero(as_tuple=False).flatten();neg=stable_hard_negative_indices(s,c,k)
        if not pos.numel() or not neg.numel():continue
        ties.append(float((s.detach()==s.detach().max()).float().mean()))
        sn=s[neg].float();day=s.new_zeros((),dtype=torch.float32)
        for a in range(0,pos.numel(),chunk):
            pi=pos[a:a+chunk];day=day+(c[pi,None]*F.softplus(sn[None,:]-s[pi,None].float()).mean(1,keepdim=True)).sum()
        total=total+day;pairs+=int(pos.numel()*neg.numel())
    return total,pairs,(sum(ties)/len(ties) if ties else 0.)

def total_loss(logp,counts,weight=.1,k=1626):
    den=counts.sum().float();xy=-(counts.float()*logp).sum().float();rank,pairs,tie=rank_numerator(logp,counts,k)
    return xy/den,rank/den,(xy+weight*rank)/den,den,pairs,tie