"""动态层位衰减记忆：纯CPU、因果、无神经模型组件。"""
from __future__ import annotations
import math
import numpy as np

TAUS=(3,14,60)

def assign_intervals(z, intervals):
    z=np.asarray(z,float); out=np.full(z.shape,-1,int)
    for j,L in enumerate(intervals):
        hit=(z>=L['bottom_z_m']-1e-10)&(z<=L['top_z_m']+1e-10)
        out[(out<0)&hit]=j
    if np.any(out<0): raise ValueError('z outside interval coverage')
    return out

def interval_to_grid(q, intervals, z_edges):
    q=np.asarray(q,float); out=np.zeros(len(z_edges)-1,float)
    for j,L in enumerate(intervals):
        thick=L['top_z_m']-L['bottom_z_m']
        overlap=np.maximum(0,np.minimum(z_edges[1:],L['top_z_m'])-np.maximum(z_edges[:-1],L['bottom_z_m']))
        out += q[j]*overlap/thick
    if not np.isclose(out.sum(),1,atol=1e-10): raise AssertionError(out.sum())
    return out

def smooth_q(counts, thickness):
    counts=np.asarray(counts,float); base=np.asarray(thickness,float); base/=base.sum()
    q=counts/counts.sum() if counts.sum()>0 else base
    return .99*q+.01*base

def causal_predictions(daily_counts, thickness):
    """预测在更新前产生；返回static及tau/mix动态段质量。"""
    x=np.asarray(daily_counts,float); static=smooth_q(x.sum(0),thickness)
    states={t:np.zeros(x.shape[1],float) for t in TAUS}; pred={t:[] for t in TAUS}; mix=[]
    for today in x:
        qs=[]
        for t in TAUS:
            q=smooth_q(states[t],thickness); pred[t].append(q); qs.append(q)
        mix.append(np.mean(qs,axis=0))
        for t in TAUS:
            a=math.exp(-1/t); states[t]=a*states[t]+(1-a)*today
    return static,{**{str(t):np.asarray(pred[t]) for t in TAUS},'mix':np.asarray(mix)},states

def center_w1(p, truth, z_edges):
    p=np.asarray(p,float); q=np.asarray(truth,float)
    if q.sum()==0:return math.nan
    p/=p.sum();q/=q.sum();centers=(z_edges[:-1]+z_edges[1:])/2
    return float(np.sum(np.abs(np.cumsum(p)[:-1]-np.cumsum(q)[:-1])*np.diff(centers)))

def height_prefix(p,z_edges,fraction):
    dz=np.diff(z_edges); order=np.lexsort((np.arange(len(p)),-np.asarray(p)/dz));target=dz.sum()*fraction
    n=int(np.searchsorted(np.cumsum(dz[order]),target,side='right'));mask=np.zeros(len(p),bool);mask[order[:n]]=1
    return mask,float(dz[mask].sum())

def point_distance(z,mask,z_edges):
    ids=np.flatnonzero(mask)
    if not len(ids):return math.nan
    return float(np.min(np.maximum.reduce([z_edges[ids]-z,np.zeros(len(ids)),z-z_edges[ids+1]])))