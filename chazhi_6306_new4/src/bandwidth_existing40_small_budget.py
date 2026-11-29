"""已有带宽权重的小体积预算覆盖评价；无训练路径。"""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/bandwidth_existing40_small_budget_v1"
PARENT=ROOT/"results/input_target_factorial_v1"
RATIOS=(.001,.0025,.005,.01,.025,.05,.10)
FIXED=(100_000.,500_000.,1_000_000.)
LEVELS=("C","D","C+D")

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def atomic_json(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=Path(str(p)+".tmp")
 t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8");t.replace(p)

def write_csv(path,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=Path(str(p)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fields,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(p)

def expected_hits_numpy(density,volume,event_indices,budgets):
 """按实际浮点相等组，在边界密度组内返回随机体积选择的期望命中。"""
 d=np.asarray(density).ravel();v=np.broadcast_to(volume,np.shape(density)).ravel();idx=np.asarray(event_indices,int)
 out=np.empty((len(idx),len(budgets)),float)
 for j,k in enumerate(idx):
  gt=d>d[k];eq=d==d[k];vg=float(v[gt].sum());ve=float(v[eq].sum())
  out[j]=np.clip((np.asarray(budgets,float)-vg)/ve,0,1)
 return out

def expected_hits_torch(density,volume,event_indices,budgets):
 import torch
 d=density.flatten();v=torch.broadcast_to(volume,density.shape).flatten();order=torch.argsort(d,descending=True,stable=True);sd=d[order];sv=v[order]
 vals,counts=torch.unique_consecutive(sd,return_counts=True);gv=torch.segment_reduce(sv,"sum",lengths=counts);before=torch.cat((torch.zeros(1,device=d.device),torch.cumsum(gv,0)[:-1]));inv=torch.empty_like(order);inv[order]=torch.arange(len(order),device=d.device);ends=torch.cumsum(counts,0);group=torch.searchsorted(ends,inv[event_indices],right=True)
 b=torch.as_tensor(budgets,device=d.device,dtype=gv.dtype);return torch.clamp((b[None]-before[group,None])/gv[group,None],0,1)

def manifests():
 import input_target_factorial as f
 expected=[];check=[]
 for inp in f.INPUTS:
  for target in f.TARGETS:
   candidate=f"{inp}__{target}";expected.append({"stage":"S20","candidate":candidate,"input":inp,"target":target,"seed":42})
 for candidate in ("I_80_0__G_20_5","I_80_0__R"):
  inp,target=candidate.split("__")
  for seed in (42,43,44):expected.append({"stage":"F50","candidate":candidate,"input":inp,"target":target,"seed":seed})
 for r in expected:
  prefix="screen" if r["stage"]=="S20" else "final";p=PARENT/"checkpoints"/f'{prefix}_{r["candidate"]}_seed{r["seed"]}.pt'
  check.append({**r,"checkpoint":str(p.relative_to(ROOT)),"exists":p.exists(),"sha256":sha256(p) if p.exists() else "NA"})
 return expected,check

def validate_uniform():
 d=np.ones((2,3));v=np.ones_like(d)*2;h=expected_hits_numpy(d,v,[0],[1.2,6.])
 return float(h[0,0]),float(h[0,1])