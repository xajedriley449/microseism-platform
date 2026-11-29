"""高度表示退化诊断的纯NumPy聚合组件。"""
from __future__ import annotations
import math
import numpy as np

def weighted_and_daily(rows, value, weight="events"):
    """同时返回日等权与事件加权，禁止混名。"""
    vals=np.asarray([r[value] for r in rows],float);weights=np.asarray([r[weight] for r in rows],float)
    good=np.isfinite(vals)&np.isfinite(weights)&(weights>0)
    if not good.any():return math.nan,math.nan
    return float(vals[good].mean()),float(np.average(vals[good],weights=weights[good]))

def layer_mass(pz, overlap, thickness):
    """按格-层真实交叠分配Z质量，并返回单位厚度质量。"""
    mass=np.asarray(overlap,float)@np.asarray(pz,float)
    if not np.isclose(mass.sum(),np.asarray(pz).sum(),atol=2e-6):raise AssertionError("layer mass conservation")
    t=np.asarray(thickness,float);density=np.divide(mass,t,out=np.full_like(mass,np.nan),where=t>0)
    return mass,density

def event_pair_status(event, masks):
    """返回P/A/B命中及B-A、A-P、B-P的身份变化。"""
    z,x=event['z_index'],event['horizontal_index'];hit={k:int(np.asarray(v,bool)[z,x]) for k,v in masks.items()}
    def pair(new,old):
        return "rescued" if hit[new] and not hit[old] else "lost" if hit[old] and not hit[new] else "both_hit" if hit[new] else "common_miss"
    return {**{f'{k}_hit':v for k,v in hit.items()},'B_vs_A':pair('B','A'),'A_vs_P':pair('A','P'),'B_vs_P':pair('B','P')}

def empirical_cdf(z, samples):
    s=np.sort(np.asarray(samples,float));return np.searchsorted(s,np.asarray(z,float),side='right')/len(s) if len(s) else np.full(len(z),np.nan)