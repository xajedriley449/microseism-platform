"""冻结XZ/YZ预测的纯离线形态、层序和配对诊断组件。"""
from __future__ import annotations
import math
import numpy as np
from scipy.ndimage import label

FOUR=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=np.uint8)

def components(mask,areas,z_edges):
    """固定4邻域；面积与垂向跨度使用真实非等厚格。"""
    m=np.asarray(mask,bool);a=np.broadcast_to(np.asarray(areas,float),m.shape)
    lab,n=label(m,structure=FOUR);parts=[]
    for k in range(1,n+1):
        q=lab==k;iz=np.flatnonzero(q.any(1));area=float(a[q].sum())
        parts.append((area,float(z_edges[iz[-1]+1]-z_edges[iz[0]])))
    total=float(a[m].sum());largest=max((x[0] for x in parts),default=0.)
    weighted=sum(x[0]*x[1] for x in parts)/total if total else math.nan
    return {'components':int(n),'largest_area_fraction':largest/total if total else math.nan,
            'area_weighted_vertical_span_m':weighted,'selected_area_m2':total}

def longest_vertical(mask,z_edges):
    """每水平列最长连续选中Z长度及全域最大位置。"""
    m=np.asarray(mask,bool);ze=np.asarray(z_edges,float);per=[]
    for col in m.T:
        best=run=0.;start=None
        for i,on in enumerate(np.r_[col,False]):
            if on and start is None:start=i
            if not on and start is not None:
                run=float(ze[i]-ze[start]);best=max(best,run);start=None
        per.append(best)
    per=np.asarray(per);j=int(np.argmax(per)) if len(per) else -1
    return per,float(per[j]) if j>=0 else math.nan,j

def layer_overlap(z_edges,layers):
    """返回[layer+unknown,z]真实厚度占比。"""
    ze=np.asarray(z_edges,float);out=np.zeros((len(layers)+1,len(ze)-1),float)
    for j,(lo,hi) in enumerate(zip(ze[:-1],ze[1:])):
        for i,L in enumerate(layers):out[i,j]=max(0.,min(hi,L['top_z_m'])-max(lo,L['bottom_z_m']))/(hi-lo)
        out[-1,j]=max(0.,1-out[:-1,j].sum())
    if not np.allclose(out.sum(0),1,atol=2e-6):raise AssertionError('layer overlap')
    return out

def continuous_layer(z,layers):
    for i,L in enumerate(layers):
        if L['bottom_z_m']<=z<=L['top_z_m']:return i
    return len(layers)

def common_miss(events,mask_n,mask_p):
    """以event_id保持身份，返回共同漏、P救回、P损失。"""
    n={e['event_id'] for e in events if mask_n[e['z_index'],e['horizontal_index']]}
    p={e['event_id'] for e in events if mask_p[e['z_index'],e['horizontal_index']]}
    ids={e['event_id'] for e in events}
    return ids-n-p,p-n,n-p

def conditional_w1(prob,truth,z_centers):
    p=np.asarray(prob,float);q=np.asarray(truth,float)
    if p.sum()<=0 or q.sum()<=0:return math.nan
    return float(np.sum(np.abs(np.cumsum(p/p.sum()-q/q.sum())[:-1])*np.diff(z_centers)))
