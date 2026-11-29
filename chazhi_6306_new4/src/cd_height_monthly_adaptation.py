"""因果月度滚动辅助：时间池、事件抽样与月块配对区间。"""
from __future__ import annotations
import numpy as np

def month_starts(start='2023-01-01',stop='2024-01-01'):
 a=np.datetime64(start,'M');b=np.datetime64(stop,'M');return np.arange(a,b+np.timedelta64(1,'M'),dtype='datetime64[M]').astype('datetime64[D]')

def causal_pools(samples,days,cutoff,window_days=90):
 t=np.datetime64(cutoff,'D');lo=t-np.timedelta64(window_days,'D');recent=[];old=[]
 for j,s in enumerate(samples):
  d=np.datetime64(days[int(s['id'])],'D')
  if d>=t:continue
  (recent if d>=lo else old).append(j)
 return np.asarray(recent,np.int64),np.asarray(old,np.int64)

def sample_slots(recent,old,rng,n=16):
 if not len(recent):return np.empty(0,np.int64),np.empty(0,np.float32)
 if len(old):
  a=rng.choice(recent,n,replace=True);b=rng.choice(old,n,replace=True);return np.r_[a,b],np.r_[np.full(n,.5/n),np.full(n,.5/n)].astype(np.float32)
 a=rng.choice(recent,2*n,replace=True);return a,np.full(2*n,1/(2*n),np.float32)

def paired_month_bootstrap(rows,a,b,metric,seed=42,nboot=1000):
 months=sorted(set(r['date'][:7] for r in rows));lookup={(r['date'],r['source_row'],r['model']):float(r[metric]) for r in rows};rng=np.random.default_rng(seed);vals=[]
 for _ in range(nboot):
  draw=rng.choice(months,len(months),replace=True);d=[]
  for m in draw:
   for r in rows:
    if r['model']==a and r['date'].startswith(m):d.append(float(r[metric])-lookup[r['date'],r['source_row'],b])
  if d:vals.append(np.mean(d))
 point=np.mean([float(r[metric])-lookup[r['date'],r['source_row'],b] for r in rows if r['model']==a])
 return point,float(np.quantile(vals,.025)),float(np.quantile(vals,.975)),len(vals)