"""论文冻结主模型200日图集的纯函数；不训练、不加载权重。"""
from __future__ import annotations
import hashlib, json, math
from datetime import date, timedelta
import numpy as np

R80 = {"back_m":170., "front_m":245., "low_y_m":0., "high_y_m":165.}
FIXED_BUDGETS = (100_000., 500_000., 1_000_000.)

def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()

def select_200(day_count, first_index=9, stride=5, count=200):
    candidates=np.arange(first_index, day_count, stride, dtype=int)
    if len(candidates)<count: raise ValueError("候选不足200")
    pos=np.rint(np.linspace(0,len(candidates)-1,count)).astype(int)
    out=candidates[pos]
    if len(np.unique(out))!=count or out[0]!=candidates[0] or out[-1]!=candidates[-1]:
        raise AssertionError("均匀索引采样失败")
    return candidates,out

def period(day):
    y=int(str(day)[:4])
    return "训练期回顾" if y<=2021 else "2022开发验证" if y==2022 else "既有历史评价"

def roi_slices(xe,ye,face):
    if not face.get("valid",False): return None
    xlo=face["face_u_m"]-R80["back_m"]; xhi=face["face_u_m"]+R80["front_m"]
    ylo=face["v_min_m"]-R80["low_y_m"]; yhi=face["v_max_m"]+R80["high_y_m"]
    xm=(xe[:-1]<=xhi)&(xe[1:]>=xlo); ym=(ye[:-1]<=yhi)&(ye[1:]>=ylo)
    xi=np.flatnonzero(xm); yi=np.flatnonzero(ym)
    if not len(xi) or not len(yi): return None
    return (int(yi[0]),int(yi[-1]+1),int(xi[0]),int(xi[-1]+1))

def combine_cd(mu,p4):
    lam=np.asarray(mu)[2,None,None,None]*np.asarray(p4)[2]+np.asarray(mu)[3,None,None,None]*np.asarray(p4)[3]
    return lam, float(np.asarray(mu)[2]+np.asarray(mu)[3])

def projections(field,roi=None):
    a=np.asarray(field)
    if roi is not None:
        y0,y1,x0,x1=roi; a=a[:,y0:y1,x0:x1]
    return {"XY":a.sum(0),"XZ":a.sum(1),"YZ":a.sum(2)}

def density_budget(prob,volume,budget):
    p=np.asarray(prob,float).ravel(); v=np.asarray(volume,float).ravel()
    ids=np.flatnonzero(v>0); den=p[ids]/v[ids]; order=np.argsort(-den,kind="stable")
    ids=ids[order]; den=den[order]; cum=np.cumsum(v[ids]); k=min(np.searchsorted(cum,budget,"left"),len(ids)-1)
    boundary=den[k]; take=den>boundary; tied=den==boundary
    frac=np.zeros_like(p); frac[ids[take]]=1
    remain=max(0.,budget-v[ids[take]].sum()); frac[ids[tied]]=min(1.,remain/v[ids[tied]].sum())
    return frac.reshape(np.asarray(prob).shape)

def event_metrics(lam,mu_cd,event,z_edges,volume):
    _,z,y,x,n,*_=event; p=lam/max(mu_cd,1e-300); cell=float(p[z,y,x])
    col=lam[:,y,x]; cond=col/max(float(col.sum()),1e-300)
    dens=cond/np.diff(z_edges); peak=int(np.argmax(dens)); true_z=float(event[8])
    near=(z_edges[:-1]<true_z+10)&(z_edges[1:]>true_z-10)
    return {"p_cell":cell,"nll":-math.log(max(cell,1e-300)),
            "peak_z_m":float((z_edges[peak]+z_edges[peak+1])/2),
            "peak_error_signed_m":float((z_edges[peak]+z_edges[peak+1])/2-true_z),
            "true_z_pm10_mass":float(cond[near].sum())}
