"""冻结模型与无拟合历史热点参照的定位诊断纯函数。"""
from __future__ import annotations
import numpy as np

BUDGETS=(.005,.01,.025,.05,.10)

def history_indices(target_index, unique_days=9, last_frame_days=3):
    """旧7张重叠三日帧的并集D-9:D-1及末帧D-3:D-1。"""
    i=int(target_index)
    if i<unique_days: raise ValueError("目标日前历史不足9日")
    return np.arange(i-unique_days,i),np.arange(i-last_frame_days,i)

def tie_rank_interval(prob,measure,index):
    """返回事件格达到的最小预算区间[严格更高, 高于等于]，按p/物理量排名。"""
    p=np.asarray(prob,float);v=np.asarray(measure,float);valid=v>0
    d=np.divide(p,v,out=np.full_like(p,-np.inf),where=valid);q=float(d[index]);total=float(v[valid].sum())
    return float(v[(d>q)&valid].sum()/total),float(v[(d>=q)&valid].sum()/total)

def tie_fraction_selection(prob,measure,budget):
    """固定预算下边界同密度格按物理量同比例纳入。"""
    p=np.asarray(prob,float).ravel();v=np.asarray(measure,float).ravel();ids=np.flatnonzero(v>0)
    if not len(ids): raise ValueError("无有效单元")
    d=p[ids]/v[ids];order=np.argsort(-d,kind="stable");ids=ids[order];d=d[order]
    target=float(budget)*float(v[ids].sum());k=min(int(np.searchsorted(np.cumsum(v[ids]),target,"left")),len(ids)-1)
    boundary=d[k];before=d>boundary;tied=d==boundary;out=np.zeros_like(p)
    out[ids[before]]=1.;remain=max(0.,target-float(v[ids[before]].sum()))
    out[ids[tied]]=min(1.,remain/float(v[ids[tied]].sum()))
    return out.reshape(np.asarray(prob).shape)

def expected_coverage(events,fractions):
    f=np.asarray(fractions)
    return float(sum(float(e[4])*float(f[e[1:4]] if f.ndim==3 else f[e[2:4]]) for e in events))

def nearest_selected_distance_xy(event_xy, fractions, x_edges, y_edges):
    ids=np.argwhere(np.asarray(fractions)>0)
    if not len(ids):return np.nan
    xy=np.c_[(np.asarray(x_edges)[ids[:,1]]+np.asarray(x_edges)[ids[:,1]+1])/2,
             (np.asarray(y_edges)[ids[:,0]]+np.asarray(y_edges)[ids[:,0]+1])/2]
    q=np.asarray(event_xy,float);return float(np.sqrt(((xy-q)**2).sum(1)).min())

def nearest_distance(point,points,dimensions=3):
    if not points:return np.nan
    a=np.asarray(point[:dimensions],float);b=np.asarray([q[:dimensions] for q in points],float)
    return float(np.sqrt(((b-a)**2).sum(1)).min())

def weighted_spearman(a,b,valid):
    """无拟合描述量；平场返回NA。"""
    from scipy.stats import rankdata
    x=np.asarray(a,float)[valid];y=np.asarray(b,float)[valid]
    if np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])

def top_overlap(a,b,measure,budget):
    fa=tie_fraction_selection(a,measure,budget);fb=tie_fraction_selection(b,measure,budget)
    w=np.asarray(measure,float);inter=np.minimum(fa,fb)*w;union=np.maximum(fa,fb)*w
    return float(inter.sum()/union.sum()) if union.sum() else np.nan