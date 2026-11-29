"""spatial_fidelity_review_v1：只推理峰、多峰与局部频次诊断。"""
from __future__ import annotations
import csv,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/spatial_fidelity_review_v1";PARENT=ROOT/"results/input_target_factorial_v1"
SCALES=(20.,40.,80.);KS=(1,3,5);TOLS=(10.,20.,40.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,x):p=Path(p);t=Path(str(p)+".tmp");t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");t.replace(p)
def write_csv(p,rows):
 rows=list(rows);fs=list(dict.fromkeys(k for r in rows for k in r));t=Path(str(p)+".tmp")
 with t.open("w",encoding="utf-8-sig",newline="") as h:w=csv.DictWriter(h,fs,restval="NA");w.writeheader();w.writerows(rows)
 t.replace(p)
def centers(edges):return torch.as_tensor((np.asarray(edges[:-1])+np.asarray(edges[1:]))/2)
def peaks_gpu(lam,volume,xc,yc,zc,maxk=5,nms=20.):
 d=lam.float()/volume
 if float(d.max()-d.min())<=1e-12:return []
 pooled=torch.nn.functional.max_pool3d(d[None,None],3,1,1)[0,0];valid=(d==pooled)&(d>0);score=torch.where(valid,d,torch.tensor(-torch.inf,device=d.device));out=[]
 # 仅需前5峰：在GPU上逐次argmax并做物理20m抑制，避免把成千局部极大搬CPU再逐点NMS。
 for _ in range(maxk):
  flat=torch.argmax(score);value=score.flatten()[flat]
  if not torch.isfinite(value):break
  iz=flat//(d.shape[1]*d.shape[2]);rem=flat%(d.shape[1]*d.shape[2]);iy=rem//d.shape[2];ix=rem%d.shape[2];xyz=torch.stack((xc[ix],yc[iy],zc[iz]));u=(int(iz),int(iy),int(ix));p=xyz.cpu().numpy().tolist();out.append({"index":u,"xyz":p,"density":float(value)});score=torch.where((zc[:,None,None]-xyz[2])**2+(yc[None,:,None]-xyz[1])**2+(xc[None,None,:]-xyz[0])**2<nms**2,torch.tensor(-torch.inf,device=d.device),score)
 return out
def match(truth,pred,tol):
 if not truth or not pred:return []
 a=np.asarray([q[:3] for q in truth]);b=np.asarray([q["xyz"] for q in pred]);dist=np.linalg.norm(a[:,None]-b[None],axis=2);big=1e6;cost=np.where(dist<=tol,dist,big);r,c=linear_sum_assignment(cost);return [(int(i),int(j),float(dist[i,j])) for i,j in zip(r,c) if dist[i,j]<=tol]
def clusters(events,diam=20.):
 """稳定贪心complete-linkage；按source_row顺序，每点加入首个满足全距离约束的团。"""
 ev=sorted(events,key=lambda e:str(e[5]));groups=[]
 for e in ev:
  p=np.asarray(e[6:9],float);hit=None
  for j,g in enumerate(groups):
   if all(np.linalg.norm(p-np.asarray(q[6:9],float))<=diam for q in g):hit=j;break
  (groups[hit] if hit is not None else groups.append([]) or groups[-1]).append(e)
 out=[]
 for j,g in enumerate(groups):
  w=np.asarray([e[4] for e in g],float);xyz=np.asarray([e[6:9] for e in g],float);out.append({"cluster":j,"xyz":np.average(xyz,axis=0,weights=w).tolist(),"count":float(w.sum()),"events":g})
 return out
def partition_indices(xe,ye,ze,L,shift,device):
 xyz=[];ns=[]
 for edges in (ze,ye,xe):
  c=centers(edges).to(device);lo=float(edges[0]);q=torch.floor((c-lo+(L/2 if shift else 0))/L).long();xyz.append(q);ns.append(int(q.max())+1)
 iz,iy,ix=xyz;nz,ny,nx=ns;flat=iz[:,None,None]*ny*nx+iy[None,:,None]*nx+ix[None,None,:];return flat.flatten(),nz*ny*nx
def true_bins(events,xe,ye,ze,L,shift,n,device):
 out=torch.zeros(n,device=device)
 for e in events:
  ids=[]
  for x,edges in ((e[8],ze),(e[7],ye),(e[6],xe)):
   ids.append(max(0,int(math.floor((x-float(edges[0])+(L/2 if shift else 0))/L))))
  nzny=None;# n shape inferred from voxel mapping not needed; derive axis counts
  nz=int(torch.floor((centers(ze)-float(ze[0])+(L/2 if shift else 0))/L).max())+1;ny=int(torch.floor((centers(ye)-float(ye[0])+(L/2 if shift else 0))/L).max())+1;nx=int(torch.floor((centers(xe)-float(xe[0])+(L/2 if shift else 0))/L).max())+1
  idx=min(n-1,ids[0]*ny*nx+ids[1]*nx+ids[2]);out[idx]+=float(e[4])
 return out
def local_metrics(lam,events,xe,ye,ze,maps):
 rows=[];mu=lam.sum()
 for (L,shift),(flat,n) in maps.items():
  pred=torch.zeros(n,device=lam.device).scatter_add_(0,flat,lam.flatten());true=true_bins(events,xe,ye,ze,L,shift,n,lam.device);nz=true>0;N=true.sum();nll=(pred-true*torch.log(pred.clamp_min(1e-12))+torch.lgamma(true+1)).sum();tv=float(.5*torch.abs(pred/mu.clamp_min(1e-12)-true/N.clamp_min(1)).sum()) if N>0 else None
  rows.append({"scale_m":L,"offset":"half" if shift else "origin","regions":n,"absolute_error_sum":float(torch.abs(pred-true).sum()),"poisson_nll_sum":float(nll),"recorded_signed_bias":float((pred[nz]-true[nz]).sum()) if nz.any() else None,"recorded_absolute_error":float(torch.abs(pred[nz]-true[nz]).sum()) if nz.any() else None,"empty_region_expected":float(pred[~nz].sum()),"mu_partition":float(pred.sum()),"N_partition":float(N),"shape_tv":tv})
 return rows
def summarize(rows,keys,group):
 out=[]
 for g in dict.fromkeys(tuple(r[k] for k in group) for r in rows):
  z=[r for r in rows if tuple(r[k] for k in group)==g];q=dict(zip(group,g));q["days"]=len(z)
  for k in keys:
   a=np.asarray([float(r[k]) for r in z if r.get(k) not in (None,"NA")]);q[k+"_mean"]=float(a.mean()) if len(a) else "NA";q[k+"_median"]=float(np.median(a)) if len(a) else "NA"
  out.append(q)
 return out