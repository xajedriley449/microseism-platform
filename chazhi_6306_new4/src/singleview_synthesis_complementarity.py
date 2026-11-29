"""冻结三视图只读互补性统计纯函数。"""
from __future__ import annotations
import math
import numpy as np

def safe_ratio(num, den):
    return math.nan if den == 0 else float(num) / float(den)

def hit_pattern(xy, xz, yz):
    return f"{int(bool(xy))}{int(bool(xz))}{int(bool(yz))}"

def summarize_hits(rows):
    n=len(rows);patterns={f"{i:03b}":0 for i in range(8)}
    for r in rows:patterns[r['pattern']]+=1
    xy_miss=[r for r in rows if not r['xy_hit']];xy_hit=[r for r in rows if r['xy_hit']]
    out={'events':n,**{f'pattern_{k}':v for k,v in patterns.items()},'xy_miss':len(xy_miss),'xy_hit':len(xy_hit)}
    for name,test in [('xz_hit',lambda r:r['xz_hit']),('yz_hit',lambda r:r['yz_hit']),('profile_any_hit',lambda r:r['xz_hit'] or r['yz_hit']),('profile_both_hit',lambda r:r['xz_hit'] and r['yz_hit'])]:
        count=sum(test(r) for r in xy_miss);out[f'xy_miss_{name}_count']=count;out[f'xy_miss_{name}_rate']=safe_ratio(count,len(xy_miss))
    for name,test in [('xz_miss',lambda r:not r['xz_hit']),('yz_miss',lambda r:not r['yz_hit']),('profile_any_miss',lambda r:not(r['xz_hit'] and r['yz_hit'])),('profile_both_miss',lambda r:not r['xz_hit'] and not r['yz_hit'])]:
        count=sum(test(r) for r in xy_hit);out[f'xy_hit_{name}_count']=count;out[f'xy_hit_{name}_rate']=safe_ratio(count,len(xy_hit))
    out['xy_xz_intersection']=sum(r['xy_hit'] and r['xz_hit'] for r in rows);out['xy_xz_union']=sum(r['xy_hit'] or r['xz_hit'] for r in rows)
    out['xy_yz_intersection']=sum(r['xy_hit'] and r['yz_hit'] for r in rows);out['xy_yz_union']=sum(r['xy_hit'] or r['yz_hit'] for r in rows)
    return out

def js_divergence(p,q):
    p=np.asarray(p,float);q=np.asarray(q,float)
    if p.shape!=q.shape:raise ValueError('axis grids differ')
    if p.sum()<=0 or q.sum()<=0:return math.nan
    p=p/p.sum();q=q/q.sum();m=(p+q)/2
    def kl(a):
        z=a>0
        return float(np.sum(a[z]*np.log(a[z]/m[z])))
    return .5*(kl(p)+kl(q))

def mass_marginals(field,view):
    p=np.asarray(field,float)
    if view=='XY':return {'X':p.sum(0),'Y':p.sum(1)}
    if view=='XZ':return {'X':p.sum(0),'Z':p.sum(1)}
    if view=='YZ':return {'Y':p.sum(0),'Z':p.sum(1)}
    raise ValueError(view)
