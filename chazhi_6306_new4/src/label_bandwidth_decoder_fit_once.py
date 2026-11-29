"""Fixed nine-day, one-group decoder fit diagnostic; never starts formal B1."""
from __future__ import annotations
import csv,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data,count_history_features,prior_recent_rate
from run_fouryear_threeview import z_geometry
from run_fouryear_xyz_projection import dense_prob
from label_bandwidth_stage_b import Targets,peaks,match_points,state_hash,lock_gpu
from label_bandwidth_decoder_v2 import LabelBandwidthDecoderV2,parameter_counts
from mining_features import build as mining_build

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt";OLD=ROOT/"results/label_bandwidth_stage_b/loss_isolation_v1";INIT=ROOT/"results/label_bandwidth_stage_b/repair_v2/diagnostic_G_narrow.pt"
TASK="decoder_nine_day_fit_hashfix_once";INIT_SHA="48bb2256e6490807c539693597fe2a43eb17d03059261a6e6a2f191d65faddf2";EXPECTED_INPUT="9cf61e93ab59698d63b5c3d1cba979c42e9287c2fc6faad74b34e87e33738ea4"
def atomic(p,x):q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 if not rows:return
 with p.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed(s=42):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def copy_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

class Cache:
 def __init__(self,data,ids,ze,device):
  self.ids=list(map(int,ids));self.pos={i:k for k,i in enumerate(self.ids)};Z=len(ze)-1;Y,X=data.counts.shape[2:];xy=[];xz=[];yz=[]
  for i in self.ids:
   aa=[];bb=[];cc=[]
   for j in range(i-7,i):
    a=data.counts[j-2:j+1].sum(0,dtype=np.int64).astype(np.float32);bx=np.zeros((4,Z,X),np.float32);by=np.zeros((4,Z,Y),np.float32)
    for d in range(j-2,j+1):
     for e in data.events[d]:g,iz,iy,ix,n=e[:5];bx[g,iz,ix]+=n;by[g,iz,iy]+=n
    r=np.log1p(a);aa.append(np.concatenate((r,r),0));bb.append(np.log1p(bx));cc.append(np.log1p(by))
   xy.append(aa);xz.append(bb);yz.append(cc)
  h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"])
  arrays=[np.asarray(xy).astype(np.float16),np.asarray(xz).astype(np.float16),np.asarray(yz).astype(np.float16),np.log1p(h[self.ids]).astype(np.float32),base[self.ids].astype(np.float32)]
  self.t=[torch.from_numpy(a).to(device).float() for a in arrays];dig=hashlib.sha256();components=[]
  for name,tensor in zip(("xy","xz","yz","hist","base"),self.t):
   a=tensor.detach().cpu().contiguous().numpy();payload=a.tobytes(order="C");dig.update(payload);components.append({"name":name,"shape":list(a.shape),"dtype":str(a.dtype),"nbytes":int(a.nbytes),"sha256":hashlib.sha256(payload).hexdigest()})
  self.input_sha=dig.hexdigest();self.input_components=components
 def batch(self,ids,mining):
  k=torch.as_tensor([self.pos[int(i)] for i in ids],device=self.t[0].device);return tuple(a[k] for a in self.t)+(mining[k],)

def truth_counts(data,ids):return np.array([[sum(float(e[4]) for e in data.events[i] if e[0]==g) for g in range(4)] for i in ids],np.float64)
def evaluate(model,cache,mining,target,data,ze,ids,step,plot=False):
 model.eval();truth=truth_counts(data,ids);daily=[];ce_sum=H_sum=Nsum=0.;tp1=fp1=fn1=tp2=fp2=fn2=0;plot_data=None
 with torch.no_grad():
  for b,i in enumerate(ids):
   mu,lxy,lrz=model(*cache.batch([i],mining));mu,p=dense_prob(mu,lxy,lrz);_,s,n=target.loss(mu,lxy,lrz,[i],"G_narrow");m=mu[0].cpu().numpy();pp=p[0].cpu().numpy();ce_sum+=float(s[0,2:].sum());Nsum+=float(n[0,2:].sum());qs=target.aggregate([i],"G_narrow")
   for g in (2,3):
    q=qs.get((i,g));
    if q is not None:H_sum+=float(-(q[q>0]*np.log(q[q>0]/q.sum())).sum())
   ev=[e for e in data.events[i] if e[0] in (2,3)];pa=peaks(m[2]*pp[2]+m[3]*pp[3],data.x_edges,data.y_edges,ze);po=peaks(truth[b,2]*pp[2]+truth[b,3]*pp[3],data.x_edges,data.y_edges,ze);ma=match_points(ev,pa,10.);mo=match_points(ev,po,10.);tp1+=len(ma);fp1+=len(pa)-len(ma);fn1+=len(ev)-len(ma);tp2+=len(mo);fp2+=len(po)-len(mo);fn2+=len(ev)-len(mo)
   daily.append({"step":step,"date":str(data.days[i]),**{f"N_{g}":truth[b,g] for g in range(4)},**{f"mu_{g}":float(m[g]) for g in range(4)},**{f"abs_error_{g}":abs(float(m[g])-truth[b,g]) for g in (2,3)},"N_CD":truth[b,2:].sum(),"mu_CD":float(m[2:].sum()),"abs_error_CD":abs(float(m[2:].sum())-truth[b,2:].sum())})
   if plot and str(data.days[i])=="2020-04-15":plot_data=(sum(qs.get((i,g),0) for g in (2,3)),m[2]*pp[2]+m[3]*pp[3],ev)
 CE=ce_sum/max(1,Nsum);H=H_sum/max(1,Nsum);KL=CE-H;cd=np.array([r["abs_error_CD"] for r in daily]);rel=float(cd.mean()/max(1,truth[:,2:].sum(1).mean()));metric={"step":step,"count_mae_C":float(np.mean([r["abs_error_2"] for r in daily])),"count_mae_D":float(np.mean([r["abs_error_3"] for r in daily])),"count_mae_CD":float(cd.mean()),"count_relative_mae_CD":rel,"event_weighted_CE":CE,"label_entropy_H":H,"true_KL_CE_minus_H":KL,"KL_negative_tolerance_only":bool(-1e-6<=KL<0),"actual_count_peak":{"tp":tp1,"fp":fp1,"fn":fn1,"f1":2*tp1/max(1,2*tp1+fp1+fn1)},"oracle_count_peak":{"tp":tp2,"fp":fp2,"fn":fn2,"f1":2*tp2/max(1,2*tp2+fp2+fn2)}};return metric,daily,plot_data
def plot_case(data,ze,label3,pred3,events,path):
 fig,ax=plt.subplots(3,2,figsize=(12,12));views=[(label3.sum(0),pred3.sum(0),"XY",data.x_edges,data.y_edges,6,7),(label3.sum(1),pred3.sum(1),"XZ",data.x_edges,ze,6,8),(label3.sum(2),pred3.sum(2),"YZ",data.y_edges,ze,7,8)]
 for r,(a,b,name,xe,ye,xi,yi) in enumerate(views):
  vmax=max(float(a.max()),float(b.max()),1e-12)
  for c,z in enumerate((a,b)):
   im=ax[r,c].pcolormesh(xe,ye,z,shading="flat",vmin=0,vmax=vmax,cmap="viridis");ax[r,c].set_title(f"{name} {'G_narrow label' if c==0 else 'actual predicted intensity'}");ax[r,c].scatter([e[xi] for e in events],[e[yi] for e in events],s=12,facecolors="none",edgecolors="r");ax[r,c].set(xlim=(xe[0],xe[-1]),ylim=(ye[0],ye[-1]),xlabel=f"{name[0]} (m)",ylabel=f"{name[1]} (m)")
  fig.colorbar(im,ax=ax[r].tolist(),label="count per projected cell")
 fig.suptitle("2020-04-15 nine-day training-sample fit diagnostic (not future prediction)");fig.savefig(path,dpi=180,facecolor="white");plt.close(fig)

def run():
 OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();budget=float(os.environ.get("RUN_BUDGET_SECONDS","870"));successful_updates=0;progress={"task_id":TASK,"stage":"setup","successful_updates":successful_updates,"formal_B1_started":False};atomic(OUT/"progress.json",progress)
 try:
  gpu=lock_gpu();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision("highest");seed();data=build_data();ze,thick,w,cuts,agg=z_geometry(data);oldp=json.loads((OLD/"protocol.json").read_text(encoding="utf8"));daystr=np.asarray(data.days,dtype=str);ids=[]
  for d in oldp["dates"]:
   q=np.flatnonzero(daystr==d)
   if len(q)!=1:raise RuntimeError(f"protocol date mismatch: {d}")
   ids.append(int(q[0]))
  dev=torch.device("cuda");cache=Cache(data,ids,ze,dev)
  source_ok=data.metadata["source_sha256"]==oldp["source_sha256"];input_ok=cache.input_sha==oldp["input_sha256"]==EXPECTED_INPUT;atomic(OUT/"input_check.json",{"task_id":TASK,"expected":EXPECTED_INPUT,"actual":cache.input_sha,"pass":input_ok,"components":cache.input_components,"source_expected":oldp["source_sha256"],"source_actual":data.metadata["source_sha256"],"source_pass":source_ok,"optimizer_steps":0})
  if not source_ok:raise RuntimeError("source_sha256 mismatch")
  if not input_ok:raise RuntimeError(f"input_sha256 mismatch old={oldp['input_sha256']} new={cache.input_sha}")
  mf,mtrace,mmeta=mining_build(data.days,data.splits["train"]);mine_np=mf[ids].astype(np.float32);mh=hashlib.sha256(mine_np.tobytes()).hexdigest();mining=torch.from_numpy(mine_np).to(dev);daily=data.counts.sum((2,3),dtype=np.float64);means=daily[np.asarray(data.splits["train"],int)].mean(0);initial=torch.load(INIT,map_location="cpu")["states"][0]
  if state_hash(initial)!=INIT_SHA:raise RuntimeError("initial state hash mismatch")
  seed();xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2;model=LabelBandwidthDecoderV2(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,thick>0,agg,thick,xc,yc,zc,means,"direct","on",42).to(dev);model.load_legacy_state(initial)
  proto={"task_id":TASK,"dates":oldp["dates"],"input":"I0","target":{"name":"G_narrow","sigmaXY_m":2.5,"sigmaZ_m":1.25},"loss":"(c[:,2:]+s[:,2:]).sum()/9; three microbatches then one update","seed":42,"precision":"FP32; AMP/TF32 disabled; input quantised FP16 then promoted","optimizer":"Adam lr=0.001 clip_grad_norm=5","microbatch":3,"effective_batch":9,"max_successful_updates":1000,"record_steps":[0,300,1000],"source_sha256":data.metadata["source_sha256"],"input_sha256":cache.input_sha,"mining_sha256":mh,"mining_feature_order":list(mmeta["feature_order"]),"initial_legacy_state_sha256":state_hash(initial),"gpu":gpu,"parameter_counts":parameter_counts(model),"formal_B1_started":False};atomic(OUT/"protocol.json",proto)
  metrics=[];daily_rows=[];snaps={};m0,d0,_=evaluate(model,cache,mining,Targets(data,ze),data,ze,ids,0);metrics.append(m0);daily_rows+=d0;snaps[0]=copy_state(model);opt=torch.optim.Adam(model.parameters(),lr=.001);trace=[];target=Targets(data,ze)
  log=OUT/"training_trace.csv";fields=["step","count_loss","space_CE_loss","total_loss","preclip_grad_norm","successful_updates","elapsed_seconds"]
  with log.open("w",encoding="utf-8-sig",newline="") as f:
   writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();f.flush()
   for step in range(1,1001):
    if time.perf_counter()-start>budget:raise TimeoutError(f"internal execution budget exceeded at {step-1} updates")
    model.train();opt.zero_grad(set_to_none=True);cl=sl=0.
    for j in range(0,9,3):
     ii=ids[j:j+3];mu,lxy,lrz=model(*cache.batch(ii,mining));c,s,n=target.loss(mu,lxy,lrz,ii,"G_narrow");lc=c[:,2:].sum()/9;ls=s[:,2:].sum()/9;loss=lc+ls
     if not torch.isfinite(loss):raise FloatingPointError(f"nonfinite loss before update {step}")
     loss.backward();cl+=float(lc);sl+=float(ls)
    pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
    if not np.isfinite(pre) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError(f"nonfinite gradient before update {step}")
    opt.step();successful_updates+=1
    if step%50==0:
     row={"step":step,"count_loss":cl,"space_CE_loss":sl,"total_loss":cl+sl,"preclip_grad_norm":pre,"successful_updates":successful_updates,"elapsed_seconds":time.perf_counter()-start};writer.writerow(row);f.flush();os.fsync(f.fileno());trace.append(row);atomic(OUT/"progress.json",{"task_id":TASK,"stage":"training","successful_updates":successful_updates,"elapsed_seconds":row["elapsed_seconds"],"formal_B1_started":False});print("decoder_fit",step,cl+sl,flush=True)
    if step in (300,1000):
     mm,dd,pd=evaluate(model,cache,mining,target,data,ze,ids,step,step==1000);metrics.append(mm);daily_rows+=dd;snaps[step]=copy_state(model)
  base=metrics[0]["true_KL_CE_minus_H"]
  for m in metrics:m["relative_initial_KL_drop"] = None if base<=1e-12 else 1-m["true_KL_CE_minus_H"]/base
  old=json.loads((OLD/"result_B_cd_joint.json").read_text(encoding="utf8"))["metrics"][-1];final=metrics[-1];metrics_out={"task_id":TASK,"status":"completed_and_stopped","successful_updates":1000,"metrics":metrics,"old_B_cd_joint_step300":{k:v for k,v in old.items() if k!="daily"},"criteria_at_1000":{"count_relative_mae_le_0.2":final["count_relative_mae_CD"]<=.2,"KL_drop_ge_0.5":final["relative_initial_KL_drop"] is not None and final["relative_initial_KL_drop"]>=.5,"actual_peak_f1_ge_0.8":final["actual_count_peak"]["f1"]>=.8,"oracle_peak_f1_ge_0.8":final["oracle_count_peak"]["f1"]>=.8},"interpretation_limit":"nine training-day joint-repair fit diagnostic only; no causal isolation, bandwidth optimality, or future validity claim","formal_B1_started":False};atomic(OUT/"metrics.json",metrics_out);write_csv(OUT/"daily_counts.csv",daily_rows);torch.save({"diagnostic_only":True,"task_id":TASK,"states":snaps,"optimizer":opt.state_dict(),"successful_updates":1000,"formal_B1_started":False},OUT/"diagnostic.pt")
  try:
   if pd is not None:plot_case(data,ze,*pd,OUT/"case_2020-04-15.png")
  except Exception:atomic(OUT/"plot_error.json",{"traceback":traceback.format_exc()})
  atomic(OUT/"progress.json",{"task_id":TASK,"stage":"complete","successful_updates":1000,"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False});return "completed_and_stopped"
 except Exception:
  p=OUT/"progress.json";old=json.loads(p.read_text(encoding="utf8")) if p.exists() else {};old.update(status="failed_and_stopped",successful_updates=successful_updates,traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-start,formal_B1_started=False);atomic(p,old);raise