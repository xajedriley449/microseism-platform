"""共享CD直接XY排序器的固定特征与评价原语。"""
from datetime import date,timedelta
import numpy as np,torch
from scipy.ndimage import gaussian_filter
class Ranker(torch.nn.Module):
 def __init__(self):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(21,16),torch.nn.SiLU(),torch.nn.Linear(16,1));torch.nn.init.zeros_(self.net[2].weight);torch.nn.init.zeros_(self.net[2].bias)
 def forward(self,x,area):
  s=self.net(x.float()).squeeze(-1);return torch.log_softmax(s+torch.log(area.float()),dim=-1)
def smooth_count(a,sigma_cells=16.):
 b=gaussian_filter(np.asarray(a,np.float32),sigma_cells,mode='constant',truncate=4.);return b*(a.sum()/b.sum()) if b.sum()>0 else b
def activity6(counts,i):
 if i<9:raise ValueError('need D-9..D-1')
 ab=counts[:,0:2].sum(1,dtype=np.float32);cd=counts[:,2:4].sum(1,dtype=np.float32);out=[]
 for x in (ab,cd):out.append(np.log1p(x[i-9:i].sum(0)))
 for sl,n in ((slice(i-3,i),3),(slice(i-9,i-3),6)):
  for x in (ab,cd):out.append(np.log1p(smooth_count(x[sl].sum(0))/n))
 return np.stack(out,-1).astype(np.float32)
def face_dminus2(day,rows):
 d=(date.fromisoformat(str(day))-timedelta(days=2)).isoformat();r=rows.get(d)
 if not r or r.get('chainage_status')!='reported_valid':return None,d
 try:q=tuple(map(float,(r['face_u_m'],r['v_min_m'],r['v_max_m'])))
 except (ValueError,KeyError):return None,d
 return (q if np.isfinite(q).all() and q[2]>q[1] else None),d
def top_selection(p,fraction):
 p=np.asarray(p);v=np.sort(p.ravel())[::-1];k=max(1,int(np.ceil(fraction*p.size)));cut=v[k-1];return p>=cut
def rectangle_distance(x,y,mask,xe,ye):
 iy,ix=np.nonzero(mask)
 if not len(ix):return np.nan
 dx=np.maximum.reduce([xe[ix]-x,np.zeros(len(ix)),x-xe[ix+1]]);dy=np.maximum.reduce([ye[iy]-y,np.zeros(len(iy)),y-ye[iy+1]])
 return float(np.sqrt(dx*dx+dy*dy).min())