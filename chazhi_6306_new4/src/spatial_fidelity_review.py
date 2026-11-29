"""spatial_fidelity_review_v1：只推理峰、多峰与局部频次诊断。"""
from __future__ import annotations
import csv,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import label as connected_label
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
 # 精确常数检测；不以绝对幅值阈值吞掉低总量但非恒定的形状。
 if bool(torch.all(d==d.flatten()[0])):return []
 pooled=torch.nn.functional.max_pool3d(d[None,None],3,1,1)[0,0];valid=(d==pooled)&(d>0)
 # 候选布尔掩膜和候选密度只轻量转CPU；26邻接且同密度的相连平顶合并。
 mask=valid.cpu().numpy();labels,n=connected_label(mask,structure=np.ones((3,3,3),dtype=np.uint8));cand=[]
 # 相邻局部极大若值不同，较低者不可能满足局部极大；故候选掩膜的每个26连通分量天然是精确等高平顶。
 flat_labels=labels.ravel();flat_density=d.flatten()
 for lab in range(1,n+1):
  flat=np.flatnonzero(flat_labels==lab);idx=int(flat[0]);cand.append((float(flat_density[idx]),idx,int(flat.size)))
 cand.sort(key=lambda q:(-q[0],q[1]));out=[]
 # 候选排序/坐标一次批量回GPU，恢复高效物理NMS；只把最终<=5峰搬CPU。
 if cand:
  idx=torch.as_tensor([q[1] for q in cand],device=d.device);iz=idx//(d.shape[1]*d.shape[2]);rem=idx%(d.shape[1]*d.shape[2]);iy=rem//d.shape[2];ix=rem%d.shape[2];xyz=torch.stack((xc[ix],yc[iy],zc[iz]),1);keep=torch.ones(len(cand),dtype=torch.bool,device=d.device)
  for _ in range(maxk):
   available=torch.nonzero(keep,as_tuple=False).flatten()
   if not len(available):break
   j=int(available[0]);p=xyz[j];value,flat,plateau_size=cand[j];u=np.unravel_index(flat,d.shape);out.append({"index":tuple(map(int,u)),"xyz":p.cpu().tolist(),"density":value,"plateau_voxels":plateau_size});keep &= torch.sum((xyz-p)**2,dim=1)>=nms**2;keep[j]=False
 return out
def match(truth,pred,tol):
 if not truth or not pred:return []
 a=np.asarray([q[:3] for q in truth]);b=np.asarray([q["xyz"] for q in pred]);dist=np.linalg.norm(a[:,None]-b[None],axis=2);big=1e6;cost=np.where(dist<=tol,dist,big);r,c=linear_sum_assignment(cost);return [(int(i),int(j),float(dist[i,j])) for i,j in zip(r,c) if dist[i,j]<=tol]
def clusters(events,diam=20.):
 """确定性complete-linkage凝聚：最小团间距离优先，合并后最大团内距须<=diam。"""
 ev=sorted(events,key=lambda e:str(e[5]));groups=[]
 groups=[[e] for e in ev]
 while True:
  choices=[]
  for i in range(len(groups)):
   for j in range(i+1,len(groups)):
    ds=[np.linalg.norm(np.asarray(a[6:9],float)-np.asarray(b[6:9],float)) for a in groups[i] for b in groups[j]]
    if max(ds)<=diam:choices.append((min(ds),str(groups[i][0][5]),str(groups[j][0][5]),i,j))
  if not choices:break
  _,_,_,i,j=min(choices);groups[i]=sorted(groups[i]+groups[j],key=lambda e:str(e[5]));groups.pop(j)
 out=[]
 for j,g in enumerate(groups):
  w=np.asarray([e[4] for e in g],float);xyz=np.asarray([e[6:9] for e in g],float);out.append({"cluster":j,"xyz":np.average(xyz,axis=0,weights=w).tolist(),"count":float(w.sum()),"events":g})
 return out
def nearest_rows(truth,pred,K):
 """全部真值到同一TopK峰的最近距离及XYZ分解；无峰保留NA。"""
 out=[]
 for i,t in enumerate(truth):
  if not pred[:K]:out.append({"truth_index":i,"peak_index":None,"distance_xyz":None,"distance_xy":None,"abs_dz":None,"dx":None,"dy":None,"dz":None});continue
  delta=np.asarray([p["xyz"] for p in pred[:K]],float)-np.asarray(t[:3],float);j=int(np.argmin(np.linalg.norm(delta,axis=1)));d=delta[j];out.append({"truth_index":i,"peak_index":j,"distance_xyz":float(np.linalg.norm(d)),"distance_xy":float(np.linalg.norm(d[:2])),"abs_dz":float(abs(d[2])),"dx":float(d[0]),"dy":float(d[1]),"dz":float(d[2])})
 return out
def multipeak_pairs(cluster_truth,pred,K,tol=20.,separation=40.):
 """基于全局一对一团簇匹配判定每个>=40m团对的双/单/零命中。"""
 mm=match(cluster_truth,pred[:K],tol);hit={i:j for i,j,_ in mm};rows=[]
 for i in range(len(cluster_truth)):
  for j in range(i+1,len(cluster_truth)):
   sep=float(np.linalg.norm(np.asarray(cluster_truth[i][:3])-cluster_truth[j][:3]))
   if sep<separation:continue
   n=int(i in hit)+int(j in hit);rows.append({"cluster_i":i,"cluster_j":j,"separation_m":sep,"status":("both" if n==2 and hit[i]!=hit[j] else "one" if n==1 else "none")})
 return rows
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