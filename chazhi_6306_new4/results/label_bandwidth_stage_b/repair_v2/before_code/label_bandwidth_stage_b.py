"""stage_b_input_target_bandwidth_v1：受控输入×监督带宽训练。"""
from __future__ import annotations
import csv,hashlib,json,math,os,random,subprocess,time
from pathlib import Path
import numpy as np,torch
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
from fouryear_data import build_data,count_history_features,prior_recent_rate
from run_fouryear_threeview import build_projections,rolling_views
from run_fouryear_xyz_projection import make_model,dense_prob
from kde_borehole170 import load_layers,assign_layer

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b"
TASK="stage_b_input_target_bandwidth_v1";INPUTS=("I0","I1");TARGETS=("R","G_narrow","G_mid","T_mid");SEEDS=(42,43,44)
SOURCE_SHA="5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108"

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.use_deterministic_algorithms(True,warn_only=True)
def lock_gpu():
 q=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total","--format=csv,noheader,nounits"],text=True,encoding="utf8");rows=[[x.strip() for x in z.split(",")] for z in q.splitlines()];h=[r for r in rows if "RTX 4080 SUPER" in r[0]]
 if len(h)!=1:raise RuntimeError(f"必须唯一找到RTX 4080 SUPER: {rows}")
 os.environ["CUDA_VISIBLE_DEVICES"]=h[0][1];return {"name":h[0][0],"uuid":h[0][1],"memory_total_MiB":float(h[0][2])}
def axis_mass(edges,x,s):
 a=np.diff(ndtr((np.asarray(edges)-x)/s));z=a.sum()
 if not z>0:raise FloatingPointError("有限域核质量为零")
 return (a/z).astype(np.float32)
def protocol(data,gpu):
 p={"task_id":TASK,"source_sha256":data.metadata["source_sha256"],"domain":"config/domain.json complete rectangle","grid_m":5,"splits":{k:[str(data.days[v[0]]),str(data.days[v[-1]]),len(v)] for k,v in data.splits.items()},"inputs":{"I0":"raw XY duplicated; raw XZ/YZ","I1":"raw XY + finite-domain eventwise G(2.5m) XY; raw XZ/YZ"},"targets":{"R":"raw","G_narrow":[2.5,1.25],"G_mid":[5.,2.5],"T_mid":[5.,2.5,"canonical-layer-conditioned Z then formal-5m"]},"loss":"mean_day sum_g(mu-Nlogmu-sum Qlogp)","model":"StructuredXYZModel 5092 parameters","fit_check":{"seed":42,"updates":300,"days":"first 8 train C/D nonzero with full history + first train C/D zero","criteria":{"count_relative_mae":.2,"kl_drop":.5,"micro_f1_1pct_10m":.8}},"formal":{"seeds":list(SEEDS),"max_epochs":50,"patience":8,"effective_batch":32,"microbatch":4},"gpu":gpu,"pending":["Z absolute datum","monitoring completeness","unknown geology"]}
 p["protocol_sha256"]=hashlib.sha256(json.dumps(p,sort_keys=True,ensure_ascii=False).encode()).hexdigest();return p

class Cache:
 def __init__(self,data,xz,yz,w,ze,device):
  t=time.perf_counter();raw=np.log1p(data.counts.astype(np.float32));smooth=np.zeros_like(raw)
  for i,evs in enumerate(data.events):
   for e in evs:
    g,x,y=e[0],e[6],e[7];smooth[i,g]+=np.outer(axis_mass(data.y_edges,y,2.5),axis_mass(data.x_edges,x,2.5))
  # Daily fields are rolled into three-day frames before seven-frame sequence indexing.
  def roll(a):
   o=np.zeros_like(a)
   for i in range(2,len(a)):o[i]=np.log1p(a[i-2:i+1].sum(0))
   return o
  rr=roll(data.counts.astype(np.float32));gg=roll(smooth);i0=np.concatenate((rr,rr),1);i1=np.concatenate((rr,gg),1)
  _,rx,ry=rolling_views(data,xz,yz,w,False);dt=torch.float16
  self.xy={"I0":torch.from_numpy(i0).to(device,dtype=dt),"I1":torch.from_numpy(i1).to(device,dtype=dt)};self.xz=torch.from_numpy(rx).to(device,dtype=dt);self.yz=torch.from_numpy(ry).to(device,dtype=dt)
  h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"]);self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(device);self.base=torch.from_numpy(base.astype(np.float32)).to(device);self.device=device;self.seconds=time.perf_counter()-t
 def batch(self,kind,ids):
  q=torch.as_tensor(np.asarray(ids),device=self.device);seq=lambda a:torch.stack([a.index_select(0,q-o) for o in range(7,0,-1)],1)
  return seq(self.xy[kind]),seq(self.xz),seq(self.yz),self.hist[q],self.base[q]

class Targets:
 def __init__(self,data,ze):self.data=data;self.ze=ze;self.layers=load_layers();self.cache={}
 def axes(self,e,target):
  key=(e[5],target)
  if key in self.cache:return self.cache[key]
  if target=="R":q=(e[3],e[2],e[1])
  else:
   sxy,sz=(2.5,1.25) if target=="G_narrow" else (5.,2.5);px=axis_mass(self.data.x_edges,e[6],sxy);py=axis_mass(self.data.y_edges,e[7],sxy);pz=axis_mass(self.ze,e[8],sz)
   if target=="T_mid":
    li=assign_layer(e[8],self.layers);zc=(self.ze[:-1]+self.ze[1:])/2;keep=np.array([assign_layer(z,self.layers)==li for z in zc]);pz*=keep;pz/=pz.sum()
   q=(px,py,pz)
  self.cache[key]=q;return q
 def loss(self,mu,lxy,lrz,ids,target):
  # A/B remain raw; C/D use selected Q. Each level has unit weight.
  n=torch.zeros((len(ids),4),device=mu.device);pos=torch.zeros_like(n)
  for b,i in enumerate(map(int,ids)):
   for e in self.data.events[i]:
    g,w=e[0],float(e[4]);n[b,g]+=w
    if g<2 or target=="R":pos[b,g]-=w*(lxy[b,g,e[2],e[3]]+lrz[b,g,e[1],e[2],e[3]])
    else:
     px,py,pz=self.axes(e,target);tx=torch.as_tensor(px,device=mu.device);ty=torch.as_tensor(py,device=mu.device);tz=torch.as_tensor(pz,device=mu.device);qxy=ty[:,None]*tx[None,:];pos[b,g]-=w*((qxy*lxy[b,g]).sum()+torch.einsum("z,y,x,zyx->",tz,ty,tx,lrz[b,g]))
  count=mu.float()-n*mu.float().log();return count,pos,n

def peaks(field,xe,ye,ze,relative=.01):
 den=field/(np.diff(ze)[:,None,None]*25.);m=maximum_filter(den,3,mode="constant",cval=-1);mask=(den==m)&(den>0)&(den>=relative*den.max() if den.max()>0 else False);lab,k=label(mask,np.ones((3,3,3),int));xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;out=[]
 for j in range(1,k+1):
  a=np.argwhere(lab==j);v=den[tuple(a.T)];u=a[np.lexsort((a[:,2],a[:,1],a[:,0],-v))[0]];out.append((xc[u[2]],yc[u[1]],zc[u[0]],float(field[tuple(u)])))
 return sorted(out,key=lambda r:-r[3])
def f1_days(data,ids,mu,p,ze):
 tp=fp=fn=0
 for b,i in enumerate(map(int,ids)):
  pred=peaks(mu[b,2]*p[b,2]+mu[b,3]*p[b,3],data.x_edges,data.y_edges,ze);truth=[e for e in data.events[i] if e[0] in (2,3)];pairs=[]
  if pred and truth:
   c=np.array([[np.linalg.norm(np.array(e[6:9])-np.array(x[:3])) for x in pred] for e in truth]);r,z=linear_sum_assignment(c);pairs=[(a,b) for a,b in zip(r,z) if c[a,b]<=10]
  tp+=len(pairs);fp+=len(pred)-len(pairs);fn+=len(truth)-len(pairs)
 return 2*tp/max(1,2*tp+fp+fn),tp,fp,fn
def fit_ids(data):
 nz=[int(i) for i in data.splits["train"] if i>=9 and data.counts[i,2:].sum()>0][:8];zero=next(int(i) for i in data.splits["train"] if i>=9 and data.counts[i,2:].sum()==0);return nz+[zero]
def predict(model,cache,kind,ids):
 model.eval()
 with torch.inference_mode(),torch.cuda.amp.autocast(True):mu,lxy,lrz=model(*cache.batch(kind,ids));mu,p=dense_prob(mu,lxy,lrz)
 return mu.cpu().numpy(),p.cpu().numpy(),lxy,lrz
def fit_check_one(data,cache,targets,ze,agg,target,updates=300):
 ids=fit_ids(data);seed_all(42);m=make_model(data,ze,agg,cache.device);init=copy_state(m);opt=torch.optim.Adam(m.parameters(),lr=.001);history=[]
 def stats(step):
  mu,p,lxy,lrz=predict(m,cache,"I0",ids);n=np.array([[data.counts[i,g].sum() for g in range(4)] for i in ids]);mae=np.abs(mu[:,2:].sum(1)-n[:,2:].sum(1)).mean()/max(1,n[:,2:].sum(1).mean());_,pos,_=targets.loss(torch.as_tensor(mu,device=cache.device),lxy,lrz,ids,target);kl=float(pos[:,2:].sum().item()/max(1,n[:,2:].sum()));f,*rest=f1_days(data,ids,mu,p,ze);return {"step":step,"count_relative_mae":float(mae),"cd_cross_entropy_per_event":kl,"micro_f1":f,"tp_fp_fn":rest}
 a=stats(0)
 for step in range(1,updates+1):
  m.train();opt.zero_grad(set_to_none=True)
  with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(*cache.batch("I0",ids));c,s,n=targets.loss(mu,lxy,lrz,ids,target);loss=(c+s).sum()/len(ids)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
  if step%50==0:history.append(stats(step));print("fit",target,step,history[-1],flush=True)
 b=stats(updates);b["kl_drop_fraction"]=1-b["cd_cross_entropy_per_event"]/a["cd_cross_entropy_per_event"];b["passed"]=b["count_relative_mae"]<=.2 and b["kl_drop_fraction"]>=.5 and b["micro_f1"]>=.8
 return {"target":target,"dates":[str(data.days[i]) for i in ids],"initial":a,"final":b,"history":history,"initial_state_sha256":state_hash(init)}
def copy_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def state_hash(s):
 h=hashlib.sha256()
 for k,v in s.items():h.update(k.encode());h.update(v.numpy().tobytes())
 return h.hexdigest()

def setup():
 gpu=lock_gpu();import torch as _t
 if not _t.cuda.is_available() or "RTX 4080 SUPER" not in _t.cuda.get_device_name(0):raise RuntimeError("CUDA不可用或目标卡未锁定")
 data=build_data();assert data.metadata["source_sha256"]==SOURCE_SHA;xz,yz,ze,th,w,cuts,agg,rows=build_projections(data);dev=torch.device("cuda");cache=Cache(data,xz,yz,w,ze,dev);targets=Targets(data,ze);m=make_model(data,ze,agg,dev);assert sum(p.numel() for p in m.parameters())==5092;return gpu,data,ze,agg,cache,targets
def preflight():
 OUT.mkdir(parents=True,exist_ok=True);gpu,data,ze,agg,c,t=setup();ids=fit_ids(data);assert torch.equal(c.xy["I0"][:,:4],c.xy["I1"][:,:4]) and torch.equal(c.xz,c.xz);assert not torch.equal(c.xy["I0"][:,4:],c.xy["I1"][:,4:]);m=make_model(data,ze,agg,c.device)
 with torch.cuda.amp.autocast(True):x=m(*c.batch("I0",ids[:2]));loss=t.loss(*x,ids[:2],"G_narrow");z=(loss[0]+loss[1]).sum()
 z.backward();assert torch.isfinite(z) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None);q={"status":"preflight_passed","gpu":gpu,"cache_seconds":c.seconds,"fit_dates":[str(data.days[i]) for i in ids],"parameter_count":5092,"source_sha256":data.metadata["source_sha256"],"finite_loss_gradient":True};(OUT/"preflight.json").write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding="utf8");(OUT/"protocol.json").write_text(json.dumps(protocol(data,gpu),ensure_ascii=False,indent=2),encoding="utf8");return q
def fit_check():
 OUT.mkdir(parents=True,exist_ok=True);gpu,data,ze,agg,c,t=setup();rows=[];start=time.perf_counter()
 for target in TARGETS:rows.append(fit_check_one(data,c,t,ze,agg,target));(OUT/"fit_check.json").write_text(json.dumps({"task_id":TASK,"elapsed_seconds":time.perf_counter()-start,"results":rows},ensure_ascii=False,indent=2),encoding="utf8")
 status="fit_check_passed" if all(r["final"]["passed"] for r in rows) else "stage_b_fit_check_blocked";return status,rows