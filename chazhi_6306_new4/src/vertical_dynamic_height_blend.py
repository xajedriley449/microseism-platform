"""冻结剖面按动态Z边缘作凸组合重分配的纯函数。"""
from __future__ import annotations
import numpy as np

LAMBDAS=(0.,.25,.5,.75,1.)

def blend_height(probability,q_z,lam):
    p=np.asarray(probability,np.float64);q=np.asarray(q_z,np.float64)
    if p.ndim<2 or q.shape!=p.shape[:-1]:raise ValueError((p.shape,q.shape))
    pz=p.sum(-1);zero=pz<=0
    cond=np.divide(p,pz[...,None],out=np.zeros_like(p),where=~zero[...,None])
    if np.any(zero):cond[zero]=1./p.shape[-1]
    target=(1.-lam)*pz+lam*q
    out=cond*target[...,None]
    return out,{'zero_rows':int(zero.sum()),'zero_row_mass':float(pz[zero].sum()),'mass_error':float(np.max(abs(out.sum(axis=(-2,-1))-1))) if out.ndim==3 else float(abs(out.sum()-1))}

def select_lambda(rows,tol=1e-8):
    """rows含lambda/cd_nll/d_nll；D不退化后最小CD，平局取小lambda。"""
    base=next(r for r in rows if float(r['lambda'])==0.)
    feasible=[r for r in rows if float(r['d_nll'])<=float(base['d_nll'])+tol]
    return min(feasible,key=lambda r:(round(float(r['cd_nll'])/tol) if tol else float(r['cd_nll']),float(r['lambda'])))

def event_nll(probability,events):
    tiny=np.finfo(float).tiny
    return float(np.mean([-np.log(max(float(probability[e['z_index'],e['horizontal_index']]),tiny)) for e in events]))