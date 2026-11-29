"""stage_b_loss_isolation_v1：固定九日、G_narrow、FP32的四损失隔离诊断。"""
from __future__ import annotations
import csv,hashlib,json,os,random,time
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data,count_history_features,prior_recent_rate
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model,dense_prob
from label_bandwidth_stage_b import Targets,fit_ids,peaks,match_points,state_hash,lock_gpu

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/loss_isolation_v1";TASK="stage_b_loss_isolation_v1"
MODES=("A_all_joint","B_cd_joint","C_cd_count","D_cd_space");INIT_SHA="48bb2256e6490807c539693597fe2a43eb17d03059261a6e6a2f191d65faddf2"

def atomic_json(p,x):
 q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 if not rows:return
 with p.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed(s=42):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

class NineDayCache:
 def __init__(self,data,xz,yz,ids,device):
  self.ids=list(map(int,ids));self.device=device;h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"])
  xy=[];xx=[];yy=[]
  for i in self.ids:
   sx=[];sa=[];sb=[]
   for j in range(i-7,i):
    r=np.log1p(data.counts[j-2:j+1].sum(0).astype(np.float32));sx.append(np.concatenate((r,r),0));sa.append(np.log1p(xz[j-2:j+1].sum(0).astype(np.float32)));sb.append(np.log1p(yz[j-2:j+1].sum(0).astype(np.float32)))
   xy.append(sx);xx.append(sa);yy.append(sb)
  # Preserve v2 input quantisation, then explicitly promote model inputs to FP32.
  self.xy=torch.as_tensor(np.asarray(xy),dtype=torch.float16,device=device).float();self.xz=torch.as_tensor(np.asarray(xx),dtype=torch.float16,device=device).float();self.yz=torch.as_tensor(np.asarray(yy),dtype=torch.float16,device=device).float();self.hist=torch.as_tensor(np.log1p(h[self.ids]),dtype=torch.float32,device=device);self.base=torch.as_tensor(base[self.ids],dtype=torch.float32,device=device);self.pos={i:k for k,i in enumerate(self.ids)}
 def batch(self,ids):
  k=torch.as_tensor([self.pos[int(i)] for i in ids],device=self.device);return self.xy[k],self.xz[k],self.yz[k],self.hist[k],self.base[k]
 def digest(self):
  h=hashlib.sha256()
  for a in (self.xy,self.xz,self.yz,self.hist,self.base):h.update(a.cpu().numpy().tobytes())
  return h.hexdigest()

def terms(model,cache,target,ids):
 mu,lxy,lrz=model(*cache.batch(ids));c,s,n=target.loss(mu,lxy,lrz,ids,"G_narrow");return mu,lxy,lrz,c,s,n
def objective(c,s,mode):
 if mode=="A_all_joint":return (c+s).sum()
 if mode=="B_cd_joint":return (c[:,2:]+s[:,2:]).sum()
 if mode=="C_cd_count":return c[:,2:].sum()
 return s[:,2:].sum()

def metrics(model,cache,target,data,ze,ids,mode,step):
 model.eval();mus=[];ps=[];ce=0.;N=0.
 with torch.no_grad():
  for j in range(0,9,3):
   ii=ids[j:j+3];mu,lxy,lrz,c,s,n=terms(model,cache,target,ii);_,p=dense_prob(mu,lxy,lrz);mus.append(mu.cpu().numpy());ps.append(p.cpu().numpy());ce+=float(s[:,2:].sum());N+=float(n[:,2:].sum())
 mu=np.concatenate(mus);p=np.concatenate(ps);qs=target.aggregate(ids,"G_narrow");H=sum(float(-(q[q>0]*np.log(q[q>0]/q.sum())).sum()) for q in qs.values())/max(1,N);CE=ce/max(1,N);truth=np.array([[sum(float(e[4]) for e in data.events[i] if e[0]==g) for g in range(4)] for i in ids]);daily=[];tp=fp=fn=0
 for b,i in enumerate(ids):
  pred=peaks(truth[b,2]*p[b,2]+truth[b,3]*p[b,3],data.x_edges,data.y_edges,ze);ev=[e for e in data.events[i] if e[0] in (2,3)];mm=match_points(ev,pred,10.);tp+=len(mm);fp+=len(pred)-len(mm);fn+=len(ev)-len(mm);daily.append({"mode":mode,"step":step,"date":str(data.days[i]),**{f"N_{g}":truth[b,g] for g in range(4)},**{f"base_{g}":float(cache.base[b,g]) for g in range(4)},**{f"mu_{g}":float(mu[b,g]) for g in range(4)},"cd_error":float(mu[b,2:].sum()-truth[b,2:].sum())})
 mae=float(np.abs(mu[:,2:].sum(1)-truth[:,2:].sum(1)).mean()/max(1,truth[:,2:].sum(1).mean()));return {"mode":mode,"step":step,"cd_relative_mae":mae,"CE":CE,"H":H,"KL":max(0,CE-H),"shape_f1_given_N":2*tp/max(1,2*tp+fp+fn),"tp_fp_fn":[tp,fp,fn],"daily":daily}

def correctness(model,cache,target,ids):
 out={};state={k:v.detach().clone() for k,v in model.state_dict().items()}
 for mode in MODES:
  model.load_state_dict(state);model.zero_grad(set_to_none=True);_,_,_,c,s,n=terms(model,cache,target,ids);L=objective(c,s,mode)/9;L.backward();gn={n:0 if p.grad is None else float(p.grad.norm()) for n,p in model.named_parameters()};out[mode]={"loss":float(L),"finite":bool(torch.isfinite(L)),"total_head_grad":sum(v for k,v in gn.items() if "total_" in k),"space_head_grad":sum(v for k,v in gn.items() if "spatial" in k or "height_" in k)}
 out["masks"]={"count_only_space_zero":out["C_cd_count"]["space_head_grad"]==0,"space_only_total_zero":out["D_cd_space"]["total_head_grad"]==0,"count_target_nonzero":out["C_cd_count"]["total_head_grad"]>0,"space_target_nonzero":out["D_cd_space"]["space_head_grad"]>0};out["passed"]=all(out["masks"].values()) and all(out[m]["finite"] for m in MODES);return out

def run():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/"summary.json").exists():return json.loads((OUT/"summary.json").read_text(encoding="utf8"))["status"]
 lock=OUT/"task.lock"
 if lock.exists():raise RuntimeError("matching task lock exists")
 lock.write_text(json.dumps({"task_id":TASK,"pid":os.getpid(),"command":"run_label_bandwidth_loss_isolation.py"}),encoding="utf8")
 start=time.perf_counter();gpu=lock_gpu();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;data=build_data();xz,yz,ze,th,w,cuts,agg,rows=build_projections(data);ids=fit_ids(data);dev=torch.device("cuda");cache=NineDayCache(data,xz,yz,ids,dev);target=Targets(data,ze);ck=torch.load(ROOT/"results/label_bandwidth_stage_b/repair_v2/diagnostic_G_narrow.pt",map_location="cpu");initial=ck["states"][0]
 if state_hash(initial)!=INIT_SHA:raise RuntimeError("initial state hash mismatch")
 proto={"task_id":TASK,"modes":MODES,"dates":[str(data.days[i]) for i in ids],"source_sha256":data.metadata["source_sha256"],"input_sha256":cache.digest(),"initial_state_sha256":state_hash(initial),"precision":"FP32; TF32 off; v2 FP16 input quantisation retained then promoted","optimizer":"Adam lr=.001 clip5","microbatch":3,"effective_batch":9,"max_steps":300,"formal_B1_started":False,"gpu":gpu};atomic_json(OUT/"protocol.json",proto)
 m=make_model(data,ze,agg,dev);m.load_state_dict(initial);check=correctness(m,cache,target,ids);atomic_json(OUT/"correctness.json",check)
 if not check["passed"]:raise RuntimeError("correctness checks failed")
 results=[];trace=[];daily=[]
 for mode in MODES:
  rp=OUT/f"result_{mode}.json"
  if rp.exists():r=json.loads(rp.read_text(encoding="utf8"));results.append(r);continue
  seed();m=make_model(data,ze,agg,dev);m.load_state_dict(initial);opt=torch.optim.Adam(m.parameters(),lr=.001);snaps={0:{k:v.cpu().clone() for k,v in m.state_dict().items()}};mets=[metrics(m,cache,target,data,ze,ids,mode,0)];success=0
  for step in range(1,301):
   m.train();opt.zero_grad(set_to_none=True);ls=0.
   for j in range(0,9,3):
    _,_,_,c,s,n=terms(m,cache,target,ids[j:j+3]);L=objective(c,s,mode)/9
    if not torch.isfinite(L):raise FloatingPointError(f"{mode} nonfinite loss")
    L.backward();ls+=float(L)
   pre=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5.));finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
   if not finite:raise FloatingPointError(f"{mode} nonfinite gradient")
   opt.step();success+=1
   if step%50==0:
    trace.append({"mode":mode,"step":step,"loss":ls,"preclip_grad_norm":pre,"clip_coefficient":min(1,5/max(pre,1e-30)),"finite":finite,"successful_updates":success});atomic_json(OUT/"progress.json",{"task_id":TASK,"mode":mode,"step":step,"completed":[x["mode"] for x in results],"elapsed_seconds":time.perf_counter()-start});print(mode,step,ls,flush=True)
   if step in (50,300):mets.append(metrics(m,cache,target,data,ze,ids,mode,step));snaps[step]={k:v.cpu().clone() for k,v in m.state_dict().items()}
   if time.perf_counter()-start>2700:raise TimeoutError("45 minute wall-clock budget exhausted")
  path=OUT/f"diagnostic_{mode}.pt";tmp=path.with_suffix(".tmp");torch.save({"diagnostic_only":True,"task_id":TASK,"mode":mode,"states":snaps,"optimizer":opt.state_dict(),"successful_updates":success,"protocol":proto},tmp);tmp.replace(path);r={"mode":mode,"successful_updates":success,"metrics":mets,"weight":path.name};atomic_json(rp,r);results.append(r);daily += [z for x in mets for z in x["daily"]]
 write_csv(OUT/"daily_counts.csv",daily);write_csv(OUT/"training_trace.csv",trace);shape=[{k:v for k,v in x.items() if k!="daily"} for r in results for x in r["metrics"]];write_csv(OUT/"shape_metrics.csv",shape)
 # Count comparison; one compact static figure in PNG/PDF.
 fig,ax=plt.subplots(figsize=(10,5));xx=np.arange(9);truth=np.array([sum(e[4] for e in data.events[i] if e[0] in (2,3)) for i in ids]);ax.plot(xx,truth,"ko-",label="N C+D")
 for r in results:
  z=r["metrics"][-1]["daily"];ax.plot(xx,[q["mu_2"]+q["mu_3"] for q in z],marker="o",label=r["mode"])
 ax.set(xlabel="fixed diagnostic day index",ylabel="count",title="Nine-day C+D count isolation (training diagnostic)");ax.legend(fontsize=7);fig.tight_layout()
 for ext in ("png","pdf"):fig.savefig(OUT/f"count_comparison.{ext}",dpi=300 if ext=="png" else None,facecolor="white")
 plt.close(fig);status="loss_isolation_completed_and_stopped";summary={"task_id":TASK,"status":status,"elapsed_seconds":time.perf_counter()-start,"groups":[{"mode":r["mode"],"steps":r["successful_updates"],"final":{k:v for k,v in r["metrics"][-1].items() if k!="daily"}} for r in results],"diagnostic_weights":4,"formal_checkpoints":0,"formal_B1_started":False,"next_action":"await_analysis"};atomic_json(OUT/"summary.json",summary);(OUT/"README_中文.md").write_text("# 固定小带宽损失隔离诊断\n\n四组各完成300次FP32 optimizer.step；仅九日训练内诊断，B1未启动。结果见summary.json、daily_counts.csv、training_trace.csv和shape_metrics.csv。无论结果好坏，本任务已停止，等待分析。\n",encoding="utf8");lock.unlink(missing_ok=True);return status