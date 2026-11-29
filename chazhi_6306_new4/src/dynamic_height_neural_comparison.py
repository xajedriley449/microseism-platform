"""冻结动态高度与神经XZ/YZ预测的同Z网格只读比较组件。"""
from __future__ import annotations
import math
import numpy as np
try:
 from .dynamic_layer_memory import center_w1,height_prefix,point_distance
except ImportError:
 from dynamic_layer_memory import center_w1,height_prefix,point_distance

def z_marginal(probability):
 p=np.asarray(probability,float)
 if p.ndim!=3:raise ValueError('expected [day,z,horizontal]')
 z=p.sum(2);s=z.sum(1)
 if np.any(~np.isfinite(z)) or np.any(abs(s-1)>2e-5):raise AssertionError('probability normalization')
 return z/s[:,None]

def event_metrics(p,events,z_edges,fractions=(.05,.10,.20)):
 p=np.asarray(p,float);dz=np.diff(z_edges);density=p/dz;out=[]
 for e in events:
  i=e['z_index'];r={'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'z_m':e['z_m'],'probability':p[i],'probability_nll':-math.log(max(p[i],np.finfo(float).tiny)),'density_nll':-math.log(max(density[i],np.finfo(float).tiny))}
  for f in fractions:
   m,a=height_prefix(p,z_edges,f);tag=str(f).replace('.','p');r[f'hit_{tag}']=int(m[i]);r[f'distance_{tag}_m']=point_distance(e['z_m'],m,z_edges);r[f'thickness_{tag}_m']=a
  out.append(r)
 return out

def daily_metrics(p,events,z_edges,levels=(2,3)):
 ev=[e for e in events if e['level_index'] in levels]
 if not ev:return None
 rows=event_metrics(p,ev,z_edges);truth=np.zeros(len(p));
 for e in ev:truth[e['z_index']]+=1
 r={'events':len(ev),'probability_nll':float(np.mean([x['probability_nll'] for x in rows])),'density_nll':float(np.mean([x['density_nll'] for x in rows])),'center_w1_m':center_w1(p,truth,z_edges)}
 for f in (.05,.10,.20):
  tag=str(f).replace('.','p');r[f'coverage_{tag}']=float(np.mean([x[f'hit_{tag}'] for x in rows]));r[f'distance_{tag}_m']=float(np.mean([x[f'distance_{tag}_m'] for x in rows]));r[f'thickness_{tag}_m']=rows[0][f'thickness_{tag}_m']
 return r

def layer_overlap(z_edges,layers):
 dz=np.diff(z_edges)
 return np.stack([np.maximum(0,np.minimum(z_edges[1:],x['top_z_m'])-np.maximum(z_edges[:-1],x['bottom_z_m']))/dz for x in layers])
