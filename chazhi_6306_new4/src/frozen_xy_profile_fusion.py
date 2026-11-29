"""冻结XY与剖面概率质量重组的纯NumPy函数；无导入副作用。"""
from __future__ import annotations
import math
import numpy as np

ALPHAS=(0.,.10,.25,.50)

def normalize_mass(x):
    q=np.asarray(x,np.float64)
    if np.any(~np.isfinite(q)) or np.any(q<0) or q.sum()<=0:raise ValueError('invalid probability mass')
    return q/q.sum()

def candidate_a(p_xy,a_xz):
    """qA(y,x)=p(y|x) aX(x)，零pX列回退全局pY。"""
    p=normalize_mass(p_xy);a=normalize_mass(a_xz)
    if p.ndim!=2 or a.ndim!=2 or p.shape[1]!=a.shape[1]:raise ValueError((p.shape,a.shape))
    px=p.sum(0);ax=a.sum(0);py=p.sum(1);zero=px<=0
    cond=np.divide(p,px[None],out=np.zeros_like(p),where=px[None]>0)
    if np.any(zero):cond[:,zero]=py[:,None]
    q=cond*ax[None]
    return normalize_mass(q),{'zero_columns':int(zero.sum()),'fallback_target_mass':float(ax[zero].sum())}

def candidate_b(a_xz,b_yz):
    """qB(y,x)=sum_z a(z,x)b(y|z)，不构造[z,y,x]数组。"""
    a=normalize_mass(a_xz);b=normalize_mass(b_yz)
    if a.ndim!=2 or b.ndim!=2 or a.shape[0]!=b.shape[0]:raise ValueError((a.shape,b.shape))
    bz=b.sum(1);by=b.sum(0);zero=bz<=0
    cond=np.divide(b,bz[:,None],out=np.zeros_like(b),where=bz[:,None]>0)
    if np.any(zero):cond[zero]=by[None]
    q=cond.T@a
    return normalize_mass(q),{'zero_rows':int(zero.sum()),'fallback_anchor_mass':float(a[zero].sum())}

def fuse(p,q,alpha):
    p=normalize_mass(p)
    if float(alpha)==0:return p.copy()
    if alpha<0 or alpha>.5:raise ValueError(alpha)
    q=normalize_mass(q)
    if q.shape!=p.shape:raise ValueError((p.shape,q.shape))
    return normalize_mass((1-float(alpha))*p+float(alpha)*q)

def select_alpha(rows,tol=1e-8):
    """最小CD密度NLL，约束5%覆盖不低于base且D密度NLL不高于base。"""
    base=next(r for r in rows if float(r['alpha'])==0.)
    ok=[r for r in rows if float(r['coverage_5pct'])>=float(base['coverage_5pct'])-tol and float(r['d_density_nll'])<=float(base['d_density_nll'])+tol]
    if not ok:return base
    best=min(float(r['cd_density_nll']) for r in ok)
    return min((r for r in ok if float(r['cd_density_nll'])<=best+tol),key=lambda r:float(r['alpha']))

def event_metrics(field,events,x_edges,y_edges,mask=None):
    p=normalize_mass(field);tiny=np.finfo(float).tiny;vals=[]
    for e in events:
        ix=min(len(x_edges)-2,max(0,int(np.searchsorted(x_edges,e['x_m'],side='right')-1)))
        iy=min(len(y_edges)-2,max(0,int(np.searchsorted(y_edges,e['y_m'],side='right')-1)))
        vals.append((float(p[iy,ix]),iy,ix))
    if not vals:return {'events':0,'mass_nll':math.nan,'density_nll':math.nan}
    mass=np.array([v[0] for v in vals]);out={'events':len(vals),'mass_nll':float(-np.log(np.maximum(mass,tiny)).mean()),'density_nll':float(-np.log(np.maximum(mass/25.,tiny)).mean())}
    if mask is not None:out['hits']=int(sum(bool(mask[y,x]) for _,y,x in vals));out['coverage']=out['hits']/len(vals)
    return out

def paired_month_bootstrap(records,method,baseline,metric,months,resamples=2000,seed=20261115):
    """共享月份抽样；每次逐seed求方法差再平均，空月自然保留。"""
    rng=np.random.default_rng(seed);draws=rng.integers(0,len(months),size=(resamples,len(months)));out=[]
    for ids in draws:
        sampled=[months[i] for i in ids];sd=[]
        for s in (42,43,44):
            def value(name):
                q=[r for mo in sampled for r in records if r['month']==mo and r['seed']==s and r['method']==name]
                if metric=='density_nll':return np.mean([r[metric] for r in q]) if q else math.nan
                den=sum(r['events'] for r in q);return sum(r['hits'] for r in q)/den if den else math.nan
            sd.append(value(method)-value(baseline))
        valid=[x for x in sd if np.isfinite(x)]
        out.append(float(np.mean(valid)) if valid else math.nan)
    z=np.asarray(out,float);z=z[np.isfinite(z)]
    return {'effective_resamples':len(z),'q025':float(np.quantile(z,.025)) if len(z) else math.nan,'median':float(np.median(z)) if len(z) else math.nan,'q975':float(np.quantile(z,.975)) if len(z) else math.nan}