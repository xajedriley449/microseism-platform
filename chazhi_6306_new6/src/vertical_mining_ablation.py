"""XZ/YZ无采动匹配消融与170号孔静态层序代理的纯组件。"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

ROOT=Path(__file__).resolve().parents[1]

def z_w1_center(probability,counts,z_edges):
    """把每个Z格质量置于真实格中心的一维W1。"""
    p=np.asarray(probability,float);q=np.asarray(counts,float);z=np.asarray(z_edges,float)
    if p.sum()<=0 or q.sum()<=0:return float('nan')
    p=p/p.sum();q=q/q.sum();c=(z[:-1]+z[1:])/2
    direct=float(np.sum(np.abs(np.cumsum(p-q)[:-1])*np.diff(c)))
    independent=float(wasserstein_distance(c,c,u_weights=p,v_weights=q))
    if not np.isclose(direct,independent,rtol=1e-12,atol=1e-12):raise AssertionError((direct,independent))
    return direct

def load_borehole170_layers(path=ROOT/'stratified_count_reconstruction/profile_excerpt.csv'):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    rows=[r for r in rows if r['borehole_id']=='170' and r['bank']=='drilling'][5:20]
    if len(rows)!=15:raise AssertionError(f'170号孔L06-L20数量={len(rows)}')
    return [{'layer':f'L{i+6:02d}','lithology':r['raw_lithology'],'top_z_m':float(r['conditional_top_z_m']),'bottom_z_m':float(r['conditional_bottom_z_m']),'interval_id':r['interval_id'],'source_sha256':r['source_sha256'],'is_observed_3d_truth':r['is_observed_3d_truth']} for i,r in enumerate(rows)]

def borehole170_proxy(z_edges,horizontal_edges,layers=None):
    """层段与Z格真实厚度交叠后水平广播；域外部分进入unknown。"""
    layers=load_borehole170_layers() if layers is None else layers
    ze=np.asarray(z_edges,float);nh=len(horizontal_edges)-1;nz=len(ze)-1
    f=np.zeros((16,nz,nh),np.float32)
    for iz,(lo,hi) in enumerate(zip(ze[:-1],ze[1:])):
        dz=hi-lo
        for il,L in enumerate(layers):
            overlap=max(0.,min(hi,L['top_z_m'])-max(lo,L['bottom_z_m']))
            f[il,iz,:]=overlap/dz
        f[-1,iz,:]=max(0.,1.-float(f[:-1,iz,0].sum()))
    if np.max(abs(f.sum(0)-1))>2e-6 or np.any(f<0):raise AssertionError('地质占比不守恒')
    return f

def matched_zero_conditions(shape):
    q=np.zeros(shape,dtype=np.float16)
    if np.count_nonzero(q):raise AssertionError('无采动条件非零')
    return q