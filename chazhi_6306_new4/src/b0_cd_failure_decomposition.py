"""B0只读漏点支持分组与历史距离。"""
import numpy as np
def support_group(xy5,mass10,threshold=.1):
 return ('XY强' if xy5 else 'XY弱')+'+'+('Z强' if mass10>=threshold else 'Z弱')
def history_stats(events,target,day):
 # events columns day,x,y,z,level; strict D-9..D-1.
 e=[r for r in events if day-np.timedelta64(9,'D')<=r[0]<day];out={}
 for name,keep in [('all',lambda r:True),('AB',lambda r:r[4] in 'AB'),('CD',lambda r:r[4] in 'CD')]:
  q=[r for r in e if keep(r)];d3=[np.linalg.norm(np.asarray(r[1:4],float)-target) for r in q];out[name+'_count40']=sum(x<=40 for x in d3);out[name+'_nearest3d']=min(d3) if d3 else np.nan
 return out