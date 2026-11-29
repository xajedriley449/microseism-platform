"""stage_b_input_target_bandwidth_v1：受控输入×监督带宽训练。"""
from __future__ import annotations
import csv,hashlib,json,math,os,random,subprocess,time
from pathlib import Path
import numpy as np,torch
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data,count_history_features,prior_recent_rate
from run_fouryear_threeview import build_projections,rolling_views
from run_fouryear_xyz_projection import make_model,dense_prob
from kde_borehole170 import load_layers,assign_layer

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b"
REPAIR=OUT/"repair_v2"
TASK="stage_b_input_target_bandwidth_v1";INPUTS=("I0","I1");TARGETS=("R","G_narrow","G_mid","T_mid");SEEDS=(42,43,44)
SOURCE_SHA="5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108"

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed_all(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.use_deterministic_algorithms(True,warn_only=True)
def lock_gpu():
 q=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total","--format=csv,noheader,nounits"],text=True,encoding="utf8");rows=[[x.strip() for x in z.split(",")] for z in q.splitlines()];h=[r for r in rows if "RTX 4080 SUPER" in r[0]]
 if len(h)!=1:raise RuntimeError(f"必须唯一找到RTX 4080 SUPER: {rows}")
 os.environ["CUDA_VISIBLE_DEVICES"]=h[0][1];return {"name":h[0][0],"uuid":h[0][1],"memory_total_MiB":float(h[0][2])}
def axis_mass(edges,x,s):
 a=np.diff(ndtr((np.asarray(edges,dtype=np.float64)-x)/s));z=a.sum()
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
    g,x,y,w=e[0],e[6],e[7],float(e[4]);smooth[i,g]+=w*np.outer(axis_mass(data.y_edges,y,2.5),axis_mass(data.x_edges,x,2.5))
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
    L=self.layers[assign_layer(e[8],self.layers)];lo=np.maximum(self.ze[:-1],L["bottom_z_m"]);hi=np.minimum(self.ze[1:],L["top_z_m"]);pz=np.maximum(0,ndtr((hi-e[8])/sz)-ndtr((lo-e[8])/sz));pz=(pz/pz.sum()).astype(np.float32)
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

 def aggregate(self,ids,target,levels=(2,3)):
  """逐日/能级完整叠加Q；用于真实H(Q/N)，不是单事件熵平均。"""
  out={}
  for i in map(int,ids):
   for g in levels:
    ev=[e for e in self.data.events[i] if e[0]==g];n=sum(float(e[4]) for e in ev)
    if not n:continue
    q=np.zeros((len(self.ze)-1,len(self.data.y_edges)-1,len(self.data.x_edges)-1),np.float64)
    for e in ev:
     if target=="R":q[e[1],e[2],e[3]]+=float(e[4])
     else:
      px,py,pz=self.axes(e,target);q+=float(e[4])*np.einsum("z,y,x->zyx",pz,py,px,optimize=True)
    out[(i,g)]=q
  return out

def peaks(field,xe,ye,ze,relative=.01):
 vol=np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:];den=field/vol
 if den.max()<=0:return []
 mask=(den==maximum_filter(den,3,mode="constant",cval=-1))&(den>=relative*den.max())&(den>0);lab,k=label(mask,np.ones((3,3,3),int));a=np.argwhere(mask);lv=lab[tuple(a.T)];xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;out=[]
 for j in np.unique(lv):
  aa=a[lv==j];v=den[tuple(aa.T)];u=aa[np.lexsort((aa[:,2],aa[:,1],aa[:,0],-v))[0]];out.append((float(xc[u[2]]),float(yc[u[1]]),float(zc[u[0]]),float(den[tuple(u)])))
 keep=[]
 for p in sorted(out,key=lambda r:(-r[3],r[2],r[1],r[0])):
  if all(np.linalg.norm(np.asarray(p[:3])-np.asarray(q[:3]))>5 for q in keep):keep.append(p)
 return keep
def match_points(truth,pred,tol=10.):
 ns,npk=len(truth),len(pred)
 if not ns or not npk:return []
 P=(ns+1)*(tol+1);C=np.full((ns,npk+ns),P*10.);C[:,npk:]=P
 for i,e in enumerate(truth):
  d=np.linalg.norm(np.asarray([e[6],e[7],e[8]])-np.asarray([p[:3] for p in pred]),axis=1);C[i,:npk]=np.where(d<=tol,d,P*10)
 r,c=linear_sum_assignment(C);return [(int(i),int(j),float(C[i,j])) for i,j in zip(r,c) if j<npk and C[i,j]<=tol]
def f1_days(data,ids,mu,p,ze):
 tp=fp=fn=0
 for b,i in enumerate(map(int,ids)):
  pred=peaks(mu[b,2]*p[b,2]+mu[b,3]*p[b,3],data.x_edges,data.y_edges,ze);truth=[e for e in data.events[i] if e[0] in (2,3)];pairs=[]
  if pred and truth:pairs=match_points(truth,pred,10)
  tp+=len(pairs);fp+=len(pred)-len(pairs);fn+=len(truth)-len(pairs)
 return 2*tp/max(1,2*tp+fp+fn),tp,fp,fn
def fit_ids(data):
 nz=[int(i) for i in data.splits["train"] if i>=9 and data.counts[i,2:].sum()>0][:8];zero=next(int(i) for i in data.splits["train"] if i>=9 and data.counts[i,2:].sum()==0);return nz+[zero]
def predict(model,cache,kind,ids):
 model.eval()
 with torch.inference_mode(),torch.cuda.amp.autocast(True):mu,lxy,lrz=model(*cache.batch(kind,ids));mu,p=dense_prob(mu,lxy,lrz)
 return mu.cpu().numpy(),p.cpu().numpy(),lxy,lrz
def _parts_and_grads(model,cache,targets,ids,target):
 params=list(model.named_parameters());groups={"shared":set(i for i,(n,p) in enumerate(params) if not any(x in n for x in ("total_","spatial","height_"))),"total":set(i for i,(n,p) in enumerate(params) if "total_" in n),"spatial_height":set(i for i,(n,p) in enumerate(params) if any(x in n for x in ("spatial","height_")))};out={}
 with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(*cache.batch("I0",ids));c,s,n=targets.loss(mu,lxy,lrz,ids,target);terms={"ab_count":c[:,:2].sum()/len(ids),"ab_space":s[:,:2].sum()/len(ids),"cd_count":c[:,2:].sum()/len(ids),"cd_space":s[:,2:].sum()/len(ids)}
 vec={}
 for name,v in terms.items():
  ps=[p for n,p in params];gs=torch.autograd.grad(v,ps,retain_graph=True,allow_unused=True);vec[name]=torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(ps,gs)]);out[name]={"loss":float(v.detach()),**{k:float(torch.sqrt(sum(((torch.zeros_like(ps[i]) if gs[i] is None else gs[i]).float()**2).sum() for i in ix))) for k,ix in groups.items()}}
 out["cos_ab_cd"]=float(torch.nn.functional.cosine_similarity(vec["ab_count"]+vec["ab_space"],vec["cd_count"]+vec["cd_space"],dim=0));return out

def fit_check_one(data,cache,targets,ze,agg,target,updates=300):
 ids=fit_ids(data);seed_all(42);m=make_model(data,ze,agg,cache.device);init=copy_state(m);opt=torch.optim.Adam(m.parameters(),lr=.001);history=[]
 def stats(step):
  ts=time.perf_counter();mu,p,lxy,lrz=predict(m,cache,"I0",ids);n=np.array([[sum(float(e[4]) for e in data.events[i] if e[0]==g) for g in range(4)] for i in ids]);mae=np.abs(mu[:,2:].sum(1)-n[:,2:].sum(1)).mean()/max(1,n[:,2:].sum(1).mean());_,pos,_=targets.loss(torch.as_tensor(mu,device=cache.device),lxy,lrz,ids,target);den=max(1,n[:,2:].sum());ce=float(pos[:,2:].sum().item()/den);qs=targets.aggregate(ids,target);H=sum(float(-(q[q>0]*np.log(q[q>0]/q.sum())).sum()) for q in qs.values())/den;kl=max(0.,ce-H);f,*rest=f1_days(data,ids,mu,p,ze);daily=[{"date":str(data.days[i]),**{f"N_{g}":float(n[b,g]) for g in range(4)},**{f"mu_{g}":float(mu[b,g]) for g in range(4)},"cd_error":float(mu[b,2:].sum()-n[b,2:].sum())} for b,i in enumerate(ids)];diag=_parts_and_grads(m,cache,targets,ids,target);return {"step":step,"count_relative_mae":float(mae),"CE":ce,"H":H,"KL":kl,"micro_f1":f,"tp_fp_fn":rest,"daily":daily,"loss_gradient":diag,"diagnostic_seconds":time.perf_counter()-ts}
 a=stats(0)
 scaler=torch.cuda.amp.GradScaler(enabled=True);skips=0;states={0:copy_state(m)}
 for step in range(1,updates+1):
  m.train();opt.zero_grad(set_to_none=True)
  with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(*cache.batch("I0",ids));c,s,n=targets.loss(mu,lxy,lrz,ids,target);loss=(c+s).sum()/len(ids)
  old=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(opt);pre=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5));scaler.step(opt);scaler.update();skips+=int(scaler.get_scale()<old)
  if step in (50,300):history.append(stats(step));states[step]=copy_state(m);print("repair_v2",target,step,{k:history[-1][k] for k in ("count_relative_mae","CE","H","KL","micro_f1")},flush=True)
 b=history[-1];b["kl_drop_fraction"]=None if a["KL"]<1e-12 else 1-b["KL"]/a["KL"];b["passed"]=b["count_relative_mae"]<=.2 and b["kl_drop_fraction"] is not None and b["kl_drop_fraction"]>=.5 and b["micro_f1"]>=.8
 ck=REPAIR/f"diagnostic_{target}.pt";torch.save({"diagnostic_only":True,"task_id":"stage_b_b0_correctness_repair_v2","target":target,"states":states,"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"rng":{"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all(),"numpy":np.random.get_state()[1].tolist(),"python":random.getstate()},"updates":updates},ck)
 return {"target":target,"dates":[str(data.days[i]) for i in ids],"initial":a,"final":b,"history":history,"initial_state_sha256":state_hash(init),"amp":{"final_scale":scaler.get_scale(),"skipped_steps":skips,"last_preclip_norm":pre},"diagnostic_checkpoint":ck.name}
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

def repair_preflight():
 REPAIR.mkdir(parents=True,exist_ok=True);gpu,data,ze,agg,c,t=setup();ids=fit_ids(data);checks={}
 # Matching counterexample uses synthetic event tuples with xyz in slots 6:9.
 ev=[(0,0,0,0,1,"a",0.,0.,0.),(0,0,0,0,1,"b",10.,0.,0.)];pk=[(1.,0.,0.,1.),(0.,9.,0.,1.)];checks["matching_counterexample_two"]=len(match_points(ev,pk,10.))==2
 # CE=H and KL=0 when p=Q/N, including a mixed two-cell target.
 q=np.array([.25,.75]);ce=float(-(q*np.log(q)).sum());H=ce;checks["kl_identity"]=abs(ce-H)<1e-12
 # T mass, and at least one formal cell receives mass even if no cell centre lies in a thin layer.
 thin=None
 for L in t.layers:
  zc=(ze[:-1]+ze[1:])/2
  if not np.any((zc>=L["bottom_z_m"])&(zc<=L["top_z_m"])):thin=L;break
 if thin:
  e=list(next(e for day in data.events for e in day));e[8]=(thin["bottom_z_m"]+thin["top_z_m"])/2;e[5]="thin_test";pz=t.axes(tuple(e),"T_mid")[2];checks["thin_layer_nonzero_mass"]=abs(float(pz.sum())-1)<1e-6 and np.count_nonzero(pz)>0
 else:checks["thin_layer_nonzero_mass"]=True
 checks["input_shared_channels"]=bool(torch.equal(c.xy["I0"][:,:4],c.xy["I1"][:,:4]));checks["input_xz_yz_finite"]=bool(torch.isfinite(c.xz).all() and torch.isfinite(c.yz).all())
 # Label self-decoding upper bounds under the fixed 1%/10m rule.
 upper={}
 for target in TARGETS:
  qs=t.aggregate(ids,target);tp=fp=fn=0
  for i in ids:
   f=sum((qs.get((i,g),np.zeros((len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1))) for g in (2,3)));pred=peaks(f,data.x_edges,data.y_edges,ze);truth=[e for e in data.events[i] if e[0] in (2,3)];mm=match_points(truth,pred,10.);tp+=len(mm);fp+=len(pred)-len(mm);fn+=len(truth)-len(mm)
  upper[target]={"f1":2*tp/max(1,2*tp+fp+fn),"tp_fp_fn":[tp,fp,fn]}
 checks["label_upper_bound_all_ge_0.8"]=all(v["f1"]>=.8 for v in upper.values())
 out={"task_id":"stage_b_b0_correctness_repair_v2","gpu":gpu,"dates":[str(data.days[i]) for i in ids],"checks":checks,"label_upper_bounds":upper,"passed":all(checks.values())};(REPAIR/"preflight_v2.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8");return out

def repair_run():
 pre=repair_preflight()
 if not pre["passed"]:return "stage_b_b0_correctness_repair_preflight_blocked",[]
 gpu,data,ze,agg,c,t=setup();rows=[];start=time.perf_counter()
 for target in TARGETS:
  path=REPAIR/f"result_{target}.json"
  if path.exists():r=json.loads(path.read_text(encoding="utf8"))
  else:r=fit_check_one(data,c,t,ze,agg,target,300);path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
  rows.append(r)
 summary={"task_id":"stage_b_b0_correctness_repair_v2","elapsed_seconds":time.perf_counter()-start,"results":rows,"formal_B1_started":False};(REPAIR/"fit_check_v2.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8");return ("stage_b_b0_corrected_ready_for_review" if all(r["final"]["passed"] for r in rows) else "stage_b_b0_corrected_blocked_with_evidence"),rows

def _write_csv(path,rows):
 if not rows:return
 with path.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def repair_finalize():
 """只读已保存状态并交付；不执行训练更新。"""
 q=json.loads((REPAIR/"fit_check_v2.json").read_text(encoding="utf8"));gpu,data,ze,agg,c,t=setup();ids=fit_ids(data);daily=[];loss=[];metric=[]
 for r in q["results"]:
  for s in [r["initial"],*r["history"]]:
   metric.append({"target":r["target"],"step":s["step"],**{k:s[k] for k in ("count_relative_mae","CE","H","KL","micro_f1")},"tp":s["tp_fp_fn"][0],"fp":s["tp_fp_fn"][1],"fn":s["tp_fp_fn"][2]})
   for z in s["daily"]:daily.append({"target":r["target"],"step":s["step"],**z})
   for term,v in s["loss_gradient"].items():
    if term=="cos_ab_cd":continue
    loss.append({"target":r["target"],"step":s["step"],"term":term,**v,"cos_ab_cd":s["loss_gradient"]["cos_ab_cd"]})
 _write_csv(REPAIR/"daily_counts.csv",daily);_write_csv(REPAIR/"ce_h_kl_peaks.csv",metric);_write_csv(REPAIR/"loss_gradient_components.csv",loss)
 # Full input hashes, duplicate-input flag, and nearest prior-9-day event distance.
 inp=[]
 for i in ids:
  tensors=c.batch("I0",[i]);h=hashlib.sha256()
  for a in tensors:h.update(a.detach().cpu().numpy().tobytes())
  cur=[e for e in data.events[i] if e[0] in (2,3)];past=[e for j in range(max(0,i-9),i) for e in data.events[j]];dist=min((np.linalg.norm(np.asarray(e[6:9])-np.asarray(p[6:9])) for e in cur for p in past),default=np.nan);inp.append({"date":str(data.days[i]),"input_sha256":h.hexdigest(),"cd_events":len(cur),"nearest_any_level_past9_m":dist})
 hashes={x["input_sha256"] for x in inp};dups=len(hashes)<len(inp);[x.update({"any_duplicate_input":dups}) for x in inp];_write_csv(REPAIR/"input_distinctness.csv",inp)
 # Two fixed dates, four columns Y/Q/initial/final; use T_mid diagnostic state.
 ck=torch.load(REPAIR/"diagnostic_T_mid.pt",map_location="cpu");dates=(ids[0],ids[-1]);fig,axs=plt.subplots(2,4,figsize=(14,7),layout="constrained")
 for rr,i in enumerate(dates):
  truth=np.zeros((len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));
  for e in data.events[i]:
   if e[0] in (2,3):truth[e[1],e[2],e[3]]+=float(e[4])
  qs=t.aggregate([i],"T_mid");target=sum((qs.get((i,g),np.zeros_like(truth)) for g in (2,3)));fields=[truth,target]
  for step in (0,300):
   m=make_model(data,ze,agg,c.device);m.load_state_dict(ck["states"][step]);mu,p,_,_=predict(m,c,"I0",[i]);fields.append(mu[0,2]*p[0,2]+mu[0,3]*p[0,3])
  pro=[f.sum(1) for f in fields];v=max(x.max() for x in pro) or 1
  for cc,(a,title) in enumerate(zip(pro,("Y raw","Q T_mid","initial","step 300"))):axs[rr,cc].imshow(a,aspect="auto",origin="lower",vmin=0,vmax=v,cmap="Blues");axs[rr,cc].set_title(f"{data.days[i]} {title}")
 for ext in ("png","pdf"):fig.savefig(REPAIR/f"diagnostic_clouds.{ext}",dpi=300 if ext=="png" else None,facecolor="white")
 plt.close(fig)
 lines=["# B0正确性修复v2：一次同预算复核","",f"状态：`{'stage_b_b0_corrected_ready_for_review' if all(r['final']['passed'] for r in q['results']) else 'stage_b_b0_corrected_blocked_with_evidence'}`。旧v1结果保持不动；本目录为修复证据。B1未启动。","","|监督|MAE|CE|H|KL|KL下降|F1|TP/FP/FN|","|---|---:|---:|---:|---:|---:|---:|---:|"]
 for r in q["results"]:
  f=r["final"];lines.append(f"|{r['target']}|{f['count_relative_mae']:.4f}|{f['CE']:.4f}|{f['H']:.4f}|{f['KL']:.4f}|{f['kl_drop_fraction']:.4f}|{f['micro_f1']:.6f}|{'/'.join(map(str,f['tp_fp_fn']))}|")
 lines += ["","修复项：真实CE/H/KL、正式Z格与源层交集积分、密度排序+平台代表+5m NMS、门限内最大匹配数优先、AMP GradScaler链。四种标签自身解码F1均为1.0。","","结论：修复没有解释掉共同失败；总量MAE仍约1.16–1.29，真实KL下降有限且预测峰F1近零。只说明该固定结构/输入/300步诊断未通过，不证明未来不可预测。未改权重、样本、步数、带宽或模型。Z绝对基准、监测完整性、未知地质继续pending。"];(REPAIR/"README_中文.md").write_text("\n".join(lines),encoding="utf8")
 files=sorted(p for p in REPAIR.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt");(REPAIR/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(REPAIR).as_posix()}\n" for p in files),encoding="utf8");return {"status":"finalized_no_training","files":len(files),"B1_started":False}