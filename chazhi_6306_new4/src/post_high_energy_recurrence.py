"""高能事件后局部复发的固定尺度只读统计工具。"""
from __future__ import annotations
import csv,hashlib,json,math
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'data/source/events_local.csv';DOMAIN=ROOT/'config/domain.json'
LEVELS=('A','B','C','D');RADII=(10.,20.,40.,80.);WINDOWS=(1.,3.,7.,14.,30.);TZ=timezone(timedelta(hours=8))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def level(e):return 0 if e<1e3 else 1 if e<1e4 else 2 if e<1e5 else 3
def split_at(t):
 d=t.date().isoformat();return 'train' if d<='2021-12-31' else 'validation' if d<='2022-12-31' else 'evaluation'
def split_bounds(s):
 return {'train':(datetime(2020,2,14,tzinfo=TZ),datetime(2022,1,1,tzinfo=TZ)),'validation':(datetime(2022,1,1,tzinfo=TZ),datetime(2023,1,1,tzinfo=TZ)),'evaluation':(datetime(2023,1,1,tzinfo=TZ),datetime(2024,1,19,tzinfo=TZ))}[s]
def load_events():
 cfg=json.loads(DOMAIN.read_text(encoding='utf8'));rows=[]
 with SOURCE.open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   x,y,z,e=map(float,(r['local_x_m'],r['local_y_m'],r['z_m'],r['energy_j']))
   if not(cfg['x_min_m']<=x<=cfg['x_max_m'] and cfg['y_min_m']<=y<=cfg['y_max_m'] and cfg['z_min_m']<=z<=cfg['z_max_m']):continue
   t=datetime.fromisoformat(r['timestamp']);rows.append({'source_row':r['source_row'],'event_id':r['event_id'],'timestamp':r['timestamp'],'t':t,'sec':t.timestamp(),'x':x,'y':y,'z':z,'energy':e,'g':level(e),'split':split_at(t)})
 rows.sort(key=lambda r:r['sec']);return rows
def load_context():
 prod={};face={}
 with (ROOT/'data/reference/production_daily.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   valid=r['opinion_valid']=='1';op=r['production_opinion'];prod[r['source_day']]='正常生产' if valid and op=='正常生产' else '停产/未生产' if valid else '未知'
 with (ROOT/'data/reference/mining_positions_calibrated.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   if r['chainage_status']=='reported_valid':face[r['source_day']]=float(r['face_u_m'])
 return prod,face
def mask_group(g,name):return g==3 if name=='D' else g==2 if name=='C' else g>=2 if name=='CD' else g<2 if name=='AB' else np.ones_like(g,dtype=bool)
def interval_mask(dt,days,post=True):
 lim=days*86400.;return (dt>0)&(dt<=lim) if post else (dt>=-lim)&(dt<0)
def pre_complete(t,days,split):
 lo,_=split_bounds(split);return t-timedelta(days=days)>=lo
def post_complete(t,days,split):
 _,hi=split_bounds(split);return t+timedelta(days=days)<hi
def pair_complete(t,days,split):return pre_complete(t,days,split) and post_complete(t,days,split)
def complete(t,days,split,both=True):
 """旧调用兼容；both=False现在正确表示完整后窗。"""
 return pair_complete(t,days,split) if both else post_complete(t,days,split)
class Catalogue:
 def __init__(self,rows):
  self.rows=rows;self.xyz=np.array([[r['x'],r['y'],r['z']] for r in rows]);self.xy=self.xyz[:,:2];self.sec=np.array([r['sec'] for r in rows]);self.g=np.array([r['g'] for r in rows]);self.energy=np.array([r['energy'] for r in rows]);self.tree3=cKDTree(self.xyz);self.tree2=cKDTree(self.xy)
 def local(self,center,t,radius,days,group,post=True,projection='3D',exclude_source_row=None):
  tree=self.tree3 if projection=='3D' else self.tree2;point=np.asarray(center)[:3 if projection=='3D' else 2];ids=np.asarray(tree.query_ball_point(point,radius),int);dt=self.sec[ids]-t.timestamp();m=interval_mask(dt,days,post)&mask_group(self.g[ids],group)
  if exclude_source_row is not None:m&=np.array([self.rows[i].get('source_row')!=str(exclude_source_row) for i in ids])
  return ids[m]
 def stats(self,center,t,radius,days,group,post=True,projection='3D',exclude_source_row=None):
  ids=self.local(center,t,radius,days,group,post,projection,exclude_source_row);return {'count':len(ids),'energy_sum':float(self.energy[ids].sum()),'energy_max':float(self.energy[ids].max()) if len(ids) else 0.,'ids':ids}
def summarize(values):
 a=np.asarray(values,float);return {'mean':float(a.mean()) if len(a) else None,'median':float(np.median(a)) if len(a) else None,'sum':float(a.sum()) if len(a) else 0.}
def bootstrap_month(rows,key_a,key_b,n=1000,seed=42):
 months=sorted({r['month'] for r in rows});rng=np.random.default_rng(seed);vals=[]
 for _ in range(n):
  sample=rng.choice(months,len(months),replace=True);z=[r for m in sample for r in rows if r['month']==m]
  if z:vals.append(float(np.mean([r[key_a]-r[key_b] for r in z])))
 return {'point':float(np.mean([r[key_a]-r[key_b] for r in rows])) if rows else None,'low':float(np.quantile(vals,.025)) if vals else None,'high':float(np.quantile(vals,.975)) if vals else None,'valid_replicates':len(vals),'months':len(months)}