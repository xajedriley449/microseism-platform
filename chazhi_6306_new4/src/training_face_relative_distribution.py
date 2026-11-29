"""训练期工作面相对分布统计；仅处理点表与一维网格边界。"""
from __future__ import annotations
import csv,hashlib,json,math
from datetime import date,timedelta
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TRAIN_START="2020-02-14";TRAIN_END="2021-12-31"
LEVELS=("A","B","C","D")

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def energy_level(e):return 0 if e<1e3 else 1 if e<1e4 else 2 if e<1e5 else 3
def cell_index(v,e):
 i=int(np.searchsorted(e,v,side="right")-1)
 return len(e)-2 if v==e[-1] else i
def empirical_quantile(a,q):
 a=np.sort(np.asarray(a,float));return float(a[max(0,min(len(a)-1,math.ceil(q*len(a))-1))])
def round5(x):return float(math.ceil(max(0,float(x))/5)*5)
def distances(dx,y,vmin,vmax):
 return max(-dx,0),max(dx,0),max(vmin-y,0),max(y-vmax,0)

def dminus1(day,rows):
 key=(date.fromisoformat(day)-timedelta(days=1)).isoformat();r=rows.get(key)
 if r is None:return None,"missing_D_minus_1_row",key
 if r.get("chainage_status")!="reported_valid":return None,"D_minus_1_not_reported_valid",key
 try:u,lo,hi=map(float,(r["face_u_m"],r["v_min_m"],r["v_max_m"]))
 except (ValueError,KeyError):return None,"D_minus_1_geometry_non_numeric",key
 if not np.isfinite([u,lo,hi]).all() or hi<=lo:return None,"D_minus_1_geometry_invalid",key
 return {"u":u,"vmin":lo,"vmax":hi,"source_day":key},None,key

def strict_cells(edges,lo,hi,point=None):
 """正长度相交；零宽时只取包含point的单格。"""
 e=np.asarray(edges,float);lo=max(lo,e[0]);hi=min(hi,e[-1])
 if hi<lo:return np.zeros(len(e)-1,bool)
 if hi==lo:
  if point is None or point<e[0] or point>e[-1]:return np.zeros(len(e)-1,bool)
  m=np.zeros(len(e)-1,bool);m[cell_index(point,e)]=True;return m
 return (e[:-1]<hi)&(e[1:]>lo)

def grid_window(xe,ye,face,b,f,l,r):
 xm=strict_cells(xe,face["u"]-b,face["u"]+f,face["u"])
 ym=strict_cells(ye,face["vmin"]-l,face["vmax"]+r)
 if not xm.any() or not ym.any():return {"empty":True,"xm":xm,"ym":ym,"volume":0.}
 xi=np.flatnonzero(xm);yi=np.flatnonzero(ym)
 return {"empty":False,"xm":xm,"ym":ym,"x0":float(xe[xi[0]]),"x1":float(xe[xi[-1]+1]),
         "y0":float(ye[yi[0]]),"y1":float(ye[yi[-1]+1]),
         "volume":float((xe[xi[-1]+1]-xe[xi[0]])*(ye[yi[-1]+1]-ye[yi[0]]))}

def candidate_ranges(events,q):
 return tuple(round5(empirical_quantile([e[k] for e in events],q)) for k in ("r_back","r_front","r_low","r_high"))

def event_in_grid(e,w):return bool(w["xm"][e["ix"]] and w["ym"][e["iy"]])
def event_in_cont(e,b,f,l,r):return -b<=e["dx"]<=f and -l<=e["y_rel_low"] and e["y_rel_high"]<=r

def weighted_coverage(events,inside,day_equal=False):
 if not events:return math.nan
 if not day_equal:return sum(bool(x) for x in inside)/len(events)
 counts={}
 for e in events:counts[e["date"]]=counts.get(e["date"],0)+1
 return sum(bool(x)/counts[e["date"]] for e,x in zip(events,inside))/len(counts)

def summarize(a,qs=(.01,.05,.1,.25,.5,.75,.9,.95,.99)):
 a=np.asarray(a,float);o={"n":len(a),"min":float(a.min()),"max":float(a.max()),"mean":float(a.mean())}
 for q in qs:o[f"q{100*q:g}"]=empirical_quantile(a,q)
 return o

def write_csv(path,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));p=Path(path);t=Path(str(p)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as h:
  w=csv.DictWriter(h,fields,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(p)
def atomic(path,obj):
 p=Path(path);t=Path(str(p)+".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8");t.replace(p)