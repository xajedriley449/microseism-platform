"""triplane_local_interaction_v1：六次训练、分块评价、纯缓存收尾。"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt

import input_target_factorial as f
import spatial_fidelity_review as s
import triplane_local_interaction as t
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model as make_base,sequences
from thesis_plot_style import configure_thesis_style,save_figure,projection_labels,add_cd_events

OUT=ROOT/"results/triplane_local_interaction_v1"; PARENT=ROOT/"results/input_target_factorial_v1"
SEEDS=(42,43,44); METHODS=("baseline",*t.KINDS); LEVELS={"C":(2,),"D":(3,),"C+D":(2,3)}
CASES=("2022-08-12","2022-09-04","2022-05-15"); ALGO="triplane_eval_v1"

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):p=Path(p);q=Path(str(p)+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 rows=list(rows);fs=list(dict.fromkeys(k for r in rows for k in r));q=Path(str(p)+".tmp")
 with q.open("w",encoding="utf-8-sig",newline="") as h:w=csv.DictWriter(h,fs,restval="NA");w.writeheader();w.writerows(rows)
 q.replace(p)
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/"run.lock"
 if p.exists():
  pid=int(p.read_text());alive=False
  try:os.kill(pid,0);alive=True
  except OSError:pass
  if alive:raise RuntimeError(f"本任务已有进程 PID={pid}")
  p.unlink()
 p.write_text(str(os.getpid()));return p
def gpu():
 if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("必须使用RTX 4080 SUPER")
 return {"name":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,"total_MiB":torch.cuda.get_device_properties(0).total_memory/2**20,"logical_device":"cuda:0"}
def progress(**q):q={"pid":os.getpid(),"updated":time.strftime("%Y-%m-%dT%H:%M:%S"),**q};atomic(OUT/"progress.json",q);print("progress",json.dumps(q,ensure_ascii=False),flush=True)

def protocol(data,g,micro,eval_batch):
 base_paths={str(seed):str(PARENT/"checkpoints"/f"final_I_80_0__R_seed{seed}.pt") for seed in SEEDS}
 return {"task_id":"triplane_local_interaction_v1","source_sha256":data.metadata["source_sha256"],"domain":"config/domain.json complete cuboid, 5m nominal grid","input":"I_80_0","target":"R raw four-level voxel counts","methods":list(t.KINDS),"rank":4,"new_parameters":256,"expected_total_parameters":5348,"residual":{"A":"sum w*(a+b+c)","B":"sum w*((1+a)*(1+b)*(1+c)-1)","gate":"0.5*tanh(P(feature))","w_initial":0},"normalization":"global XYZ tilt preserving log_area/log_thickness once","training":{"seeds":list(SEEDS),"max_epochs":50,"minimum_epochs":20,"patience":8,"Adam_lr":.001,"effective_batch":32,"microbatch":micro,"AMP":True,"clip":5,"epoch_selection":"A/B/C/D raw validation joint/day without factorial constant"},"evaluation":{"split":"2022 validation only","batch":eval_batch,"levels":LEVELS,"peaks":"density,26-neighbor plateau, NMS20m, TopK1/3/5,tol10/20/40","local_scales_m":[20,40,80],"offsets":["origin","half"],"chunk_days":50,"algorithm":ALGO},"baseline":{"paths":base_paths,"selection_sha256":sha(PARENT/"selection.json"),"read_only":True},"case_dates":CASES,"noninferiority":"1% relative raw spatial NLL, descriptive only","pending":["Z absolute datum","monitoring completeness","unknown geology"]}

def benchmark(data,ze,agg,cache,sup,dev,gpu_info):
 p=OUT/"benchmark.json"
 code_sha=sha(ROOT/"src/triplane_local_interaction.py")
 if p.exists():
  old=json.loads(p.read_text(encoding="utf8"))
  if old.get("model_code_sha256")==code_sha:return old
 pair,baseh,fullh=t.initialize_pair(data,ze,agg,dev,999);ids=np.asarray([i for i in data.splits["train"] if i>=9])[:32];rows=[];start=time.perf_counter()
 for micro in (4,8,16):
  ok=True;times=[];peak=0
  for kind in t.KINDS:
   try:
    m=t.make_model(data,ze,agg,dev,kind);m.load_state_dict(pair[kind]);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True);torch.cuda.reset_peak_memory_stats()
    for step in range(5):
     torch.cuda.synchronize();a=time.perf_counter();opt.zero_grad(set_to_none=True)
     for j in range(0,32,micro):
      ii=ids[j:j+micro];x,u,z,y,h,r=sequences(cache,ii)
      with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,u,z,h,r);c,pos,_=sup.loss(mu,lxy,lrz,ii,"R");loss=(c+pos).sum()/32
      sc.scale(loss).backward()
     sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();torch.cuda.synchronize()
     if step>=1:times.append(time.perf_counter()-a)
    peak=max(peak,torch.cuda.max_memory_allocated()/2**20);del m,opt,sc;torch.cuda.empty_cache()
   except torch.cuda.OutOfMemoryError:ok=False;torch.cuda.empty_cache();break
  rows.append({"microbatch":micro,"usable_both":ok,"mean_update_seconds":float(np.mean(times)) if times else None,"peak_GPU_MiB":peak})
 usable=[q for q in rows if q["usable_both"] and q["peak_GPU_MiB"]<14800];best=min(usable,key=lambda q:q["mean_update_seconds"])
 # 一个真实模型日含三level评价；只作短推理估计。
 m=t.make_model(data,ze,agg,dev,t.KINDS[0]);m.load_state_dict(pair[t.KINDS[0]]);idsv=list(map(int,data.splits["validation"][:16]));torch.cuda.synchronize();q0=time.perf_counter()
 with torch.inference_mode():
  for j in range(0,len(idsv),4):
   x,u,z,y,h,r=sequences(cache,idsv[j:j+4]);
   with torch.cuda.amp.autocast(True):m(x,u,z,h,r)
 torch.cuda.synchronize();forward_per_day=(time.perf_counter()-q0)/len(idsv)
 estimate=best["mean_update_seconds"]*107*50*6 + forward_per_day*365*6 + 6*240
 out={"gpu":gpu_info,"model_code_sha256":code_sha,"candidates":rows,"selected_microbatch":best["microbatch"],"selected_eval_batch":4,"forward_seconds_per_day":forward_per_day,"estimated_total_seconds_including_eval_cpu_allowance":estimate,"benchmark_seconds":time.perf_counter()-start,"within_120min_estimate":estimate<=7200};atomic(p,out);return out

def load_model(method,seed,data,ze,agg,dev):
 if method=="baseline":
  p=PARENT/"checkpoints"/f"final_I_80_0__R_seed{seed}.pt";q=torch.load(p,map_location=dev,weights_only=False);m=make_base(data,ze,agg,dev);m.load_state_dict(q["state_dict"],strict=True);return m,p,q
 p=OUT/"checkpoints"/f"{method}_seed{seed}.pt";q=torch.load(p,map_location=dev,weights_only=False);m=t.make_model(data,ze,agg,dev,method);m.load_state_dict(q["state_dict"],strict=True);return m,p,q

def evaluate_chunk(method,seed,model,data,ze,cache,dev,maps,b0):
 ids=list(map(int,data.splits["validation"]));subset=ids[b0:b0+50];vol=torch.as_tensor(np.diff(ze)[:,None,None]*data.areas[None],device=dev,dtype=torch.float32);xc=s.centers(data.x_edges).to(dev);yc=s.centers(data.y_edges).to(dev);zc=s.centers(ze).to(dev);totvol=vol.sum();rows={k:[] for k in ("daily","peaks","matches","nearest","pairs","local")};cases={};t0=time.perf_counter()
 model.eval()
 with torch.inference_mode():
  for q0 in range(0,len(subset),4):
   batch=subset[q0:q0+4];x,a,z,y,h,r=sequences(cache,batch)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,r)
   for bb,i in enumerate(batch):
    date=str(data.days[i]);fields={}
    for level,egs in LEVELS.items():
     parts=[torch.log(mu[bb,g].float().clamp_min(1e-30))+lxy[bb,g].float()[None]+lrz[bb,g].float() for g in egs];loglam=torch.logsumexp(torch.stack(parts),0);lam=loglam.exp();rate=lam.sum();lp=loglam-torch.log(rate.clamp_min(1e-30));ev=[e for e in data.events[i] if e[0] in egs];N=float(sum(e[4] for e in ev));count=float(rate-N*torch.log(rate.clamp_min(1e-30))+torch.lgamma(torch.tensor(N+1,device=dev)));pos=-sum(e[4]*float(lp[e[1],e[2],e[3]]) for e in ev);pk=t.fast_peaks(lam,vol,xc,yc,zc);fields[level]=(lam,pk)
     density=(lam/rate.clamp_min(1e-30)/vol).flatten();order=torch.argsort(density,descending=True,stable=True);cumv=torch.cumsum(vol.flatten()[order],0);inv=torch.empty_like(order);inv[order]=torch.arange(len(order),device=dev);truthidx=[e[1]*lam.shape[1]*lam.shape[2]+e[2]*lam.shape[2]+e[3] for e in ev];coverage={}
     for pct in (.01,.025,.05,.1):coverage[f"coverage_{pct:g}"]=sum(e[4] for e,rr in zip(ev,inv[torch.as_tensor(truthidx,device=dev)]) if float(cumv[rr]/totvol)<=pct)/max(N,1) if N else None
     rows["daily"].append({"method":method,"seed":seed,"date":date,"level":level,"condition":"event_days" if N else "no_record_days","N":N,"mu":float(rate),"count_nll":count,"position_nll":pos,"joint_nll":count+pos,"mae":abs(float(rate)-N),**coverage})
     for rank,p in enumerate(pk,1):rows["peaks"].append({"method":method,"seed":seed,"date":date,"level":level,"rank":rank,**p})
     truth=[e[6:9] for e in ev]
     for K in s.KS:
      for nr in s.nearest_rows(truth,pk,K):rows["nearest"].append({"method":method,"seed":seed,"date":date,"level":level,"K":K,**nr})
      for tol in s.TOLS:
       mm=s.match(truth,pk[:K],tol);rows["matches"].append({"method":method,"seed":seed,"date":date,"level":level,"condition":"event_days" if N else "no_record_days","K":K,"tolerance_m":tol,"tp":len(mm),"fp":len(pk[:K])-len(mm),"fn":len(ev)-len(mm),"events":N})
      cl=s.clusters(ev);rows["pairs"] += [{"method":method,"seed":seed,"date":date,"level":level,"K":K,**q} for q in s.multipeak_pairs([c["xyz"] for c in cl],pk,K)]
     rows["local"] += [{"method":method,"seed":seed,"date":date,"level":level,"condition":"event_days" if N else "no_record_days",**q} for q in s.local_metrics(lam,ev,data.x_edges,data.y_edges,ze,maps)]
    if date in CASES and seed==42:
     lam,pk=fields["C+D"];cases[date]={"xy":lam.sum(0).cpu().numpy(),"xz":lam.sum(1).cpu().numpy(),"yz":lam.sum(2).cpu().numpy(),"mu":float(lam.sum()),"events":np.asarray([e for e in data.events[i] if e[0] in (2,3)],dtype=object)}
   done=q0+len(batch)
   if done==len(subset) or done%24<4:progress(stage="evaluation",method=method,seed=seed,chunk_start=b0,chunk_dates=done,chunk_total=len(subset),elapsed_seconds=time.perf_counter()-t0)
 return rows,cases,time.perf_counter()-t0

def summaries(allrows):
 daily=allrows["daily"];near=allrows["nearest"];match=allrows["matches"];local=allrows["local"];metrics=[]
 for key in dict.fromkeys((r["method"],r["seed"],r["level"]) for r in daily):
  z=[r for r in daily if (r["method"],r["seed"],r["level"])==key];ev=[r for r in z if r["N"]>0];q={"method":key[0],"seed":key[1],"level":key[2],"days":len(z),"event_days":len(ev),"events":sum(r["N"] for r in z)}
  for k in ("count_nll","position_nll","joint_nll","mae"):q[k+"_per_day"]=float(np.mean([r[k] for r in z]))
  for k in ("coverage_0.01","coverage_0.025","coverage_0.05","coverage_0.1"):
   a=[r[k] for r in z if r[k] is not None];q[k]=float(np.average(a,weights=[r["N"] for r in ev])) if a else None
  nr=[r for r in near if (r["method"],r["seed"],r["level"],r["K"])==(*key,5) and r["distance_xyz"] is not None];ds=[r["distance_xyz"] for r in nr];q["nearest_top5_median"]=float(np.median(ds)) if ds else None;q["nearest_top5_p90"]=float(np.percentile(ds,90)) if ds else None
  mm=[r for r in match if (r["method"],r["seed"],r["level"],r["K"],r["tolerance_m"])==(*key,5,20.)];tp=sum(r["tp"] for r in mm);fp=sum(r["fp"] for r in mm);fn=sum(r["fn"] for r in mm);q.update(top5_tol20_tp=tp,top5_tol20_fp=fp,top5_tol20_fn=fn,top5_tol20_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None);metrics.append(q)
 local_summary=[]
 for key in dict.fromkeys((r["method"],r["seed"],r["level"],r["scale_m"],r["offset"]) for r in local):
  base=[r for r in local if (r["method"],r["seed"],r["level"],r["scale_m"],r["offset"])==key]
  for cond,z in (("all_days",base),("event_days",[r for r in base if r["condition"]=="event_days"]),("no_record_days",[r for r in base if r["condition"]=="no_record_days"])):
   q=dict(zip(("method","seed","level","scale_m","offset"),key));q.update(condition=cond,days=len(z))
   for k in ("absolute_error_sum","poisson_nll_sum","empty_region_expected","shape_tv"):a=[r[k] for r in z if r[k] is not None];q[k+"_mean"]=float(np.mean(a)) if a else None
   local_summary.append(q)
 return metrics,local_summary

def finalize():
 blocks=sorted((OUT/"cache").glob("*.json"));expected=3*3*8
 if len(blocks)!=expected:raise RuntimeError(f"缺评价块 expected={expected}, actual={len(blocks)}")
 allrows={k:[] for k in ("daily","peaks","matches","nearest","pairs","local")}
 for p in blocks:
  q=json.loads(p.read_text(encoding="utf8"));
  if q["algorithm"]!=ALGO:raise RuntimeError(f"算法错配 {p}")
  for k in allrows:allrows[k]+=q["rows"][k]
 for k,v in allrows.items():write_csv(OUT/f"{k}.csv",v)
 metrics,local=summaries(allrows);write_csv(OUT/"metrics_by_seed.csv",metrics);write_csv(OUT/"local_condition_summary.csv",local)
 summary=[]
 for key in dict.fromkeys((r["method"],r["level"]) for r in metrics):
  z=[r for r in metrics if (r["method"],r["level"])==key];q={"method":key[0],"level":key[1],"seeds":len(z)}
  for k in ("count_nll_per_day","position_nll_per_day","joint_nll_per_day","mae_per_day","coverage_0.01","coverage_0.025","coverage_0.05","coverage_0.1","nearest_top5_median","nearest_top5_p90","top5_tol20_f1"):
   a=[r[k] for r in z if r[k] is not None];q[k+"_mean"]=float(np.mean(a));q[k+"_min"]=float(np.min(a));q[k+"_max"]=float(np.max(a))
  summary.append(q)
 write_csv(OUT/"seed_summary.csv",summary)
 dif=[]
 for seed in SEEDS:
  for level in ("C","C+D"):
   z={(r["method"]):r for r in metrics if r["seed"]==seed and r["level"]==level}
   for a,b in (("multiplicative_residual","additive_residual"),("multiplicative_residual","baseline"),("additive_residual","baseline")):
    q={"seed":seed,"level":level,"contrast":f"{a}_minus_{b}"}
    for k in ("position_nll_per_day","joint_nll_per_day","nearest_top5_median","nearest_top5_p90","top5_tol20_f1","coverage_0.05"):q[k]=z[a][k]-z[b][k]
    dif.append(q)
 write_csv(OUT/"paired_differences.csv",dif)
 plot(metrics,local);training=[]
 for kind in t.KINDS:
  for seed in SEEDS:
   q=torch.load(OUT/"checkpoints"/f"{kind}_seed{seed}.pt",map_location="cpu",weights_only=False);training.append({"method":kind,"seed":seed,"best_epoch":q["best_epoch"],"last_epoch":q["last_epoch"],"updates":q["updates"],"amp_skips":q["skips"],"elapsed_seconds":q["elapsed_seconds"],"peak_gpu_MiB":q["peak_gpu_MiB"]})
 write_csv(OUT/"training_runs.csv",training);basehash=sha(PARENT/"selection.json")
 numeric={"training_runs":6,"epochs":sum(r["last_epoch"] for r in training),"optimizer_updates":sum(r["updates"] for r in training),"amp_skips":sum(r["amp_skips"] for r in training),"new_evaluated_model_days":6*365,"baseline_model_days":3*365,"blocks":len(blocks),"validation_CD_events":36,"parent_selection_sha256":basehash};atomic(OUT/"numeric_checks.json",numeric)
 cd={r["method"]:r for r in summary if r["level"]=="C+D"};best=min(cd.values(),key=lambda r:r["position_nll_per_day_mean"]);conclusion="乘性交互" if best["method"]=="multiplicative_residual" else "加性残差" if best["method"]=="additive_residual" else "原模型"
 readme=f"# 局部三平面交互受控实验\n\n固定I_80_0、原始计数监督和2022验证期；新增A/B各三种子，原模型只读。按C+D原始空间NLL三种子均值，最低的是 **{conclusion}**（baseline={cd['baseline']['position_nll_per_day_mean']:.6f}, A={cd['additive_residual']['position_nll_per_day_mean']:.6f}, B={cd['multiplicative_residual']['position_nll_per_day_mean']:.6f}）。Top5最近峰中位距离分别为 {cd['baseline']['nearest_top5_median_mean']:.2f}/{cd['additive_residual']['nearest_top5_median_mean']:.2f}/{cd['multiplicative_residual']['nearest_top5_median_mean']:.2f}m。结果是反复使用的2022开发验证证据，不是独立测试；D仅6次，Z绝对基准、监测完整性和未知地质仍pending。A/B同参数，若二者同向同幅不能归因于乘性交互；图像外观不替代NLL、距离和局部计数。未修改父selection。\n"
 (OUT/"README_中文.md").write_text(readme,encoding="utf8");atomic(OUT/"completion.json",{"status":"completed_and_stopped",**numeric,"lowest_cd_spatial_nll":best["method"]});return numeric

def plot(metrics,local):
 configure_thesis_style();(OUT/"figures").mkdir(exist_ok=True);names={"baseline":"原模型","additive_residual":"加性A","multiplicative_residual":"乘性B"}
 fig,ax=plt.subplots(figsize=(15.8/2.54,8/2.54),layout="constrained")
 for method in METHODS:
  z=[r for r in metrics if r["method"]==method and r["level"]=="C+D"];ax.scatter([r["position_nll_per_day"] for r in z],[r["nearest_top5_median"] for r in z],label=names[method])
 ax.set_xlabel("C+D原始空间NLL/日（低好）");ax.set_ylabel("真实事件到Top5峰中位距离（m，低好）");ax.legend();save_figure(fig,OUT/"figures/seed_tradeoff",600);plt.close(fig)
 fig,ax=plt.subplots(figsize=(15.8/2.54,8/2.54),layout="constrained")
 x=np.arange(3);w=.24
 for j,method in enumerate(METHODS):
  vals=[]
  for L in (20.,40.,80.):vals.append(np.mean([r["absolute_error_sum_mean"] for r in local if r["method"]==method and r["level"]=="C+D" and r["scale_m"]==L and r["offset"]=="origin" and r["condition"]=="event_days"]))
  ax.bar(x+(j-1)*w,vals,w,label=names[method])
 ax.set_xticks(x,["20m","40m","80m"]);ax.set_ylabel("有事件日局部绝对误差和");ax.legend();save_figure(fig,OUT/"figures/local_error",600);plt.close(fig)
 manifest=[]
 for date in CASES:
  arr=[]
  for method in METHODS:
   p=OUT/"cases"/f"{method}_seed42_{date}.npz";arr.append(np.load(p,allow_pickle=True))
  fig,axs=plt.subplots(3,3,figsize=(15.8/2.54,14/2.54),layout="constrained")
  for col,pr in enumerate(("xy","xz","yz")):
   vmax=max(float(q[pr].max()) for q in arr);edges=((arr[0]["xe"],arr[0]["ye"]),(arr[0]["xe"],arr[0]["ze"]),(arr[0]["ye"],arr[0]["ze"]))[col]
   for row,(method,q) in enumerate(zip(METHODS,arr)):
    ax=axs[row,col];im=ax.pcolormesh(*edges,q[pr],vmin=0,vmax=vmax,cmap="Blues",shading="flat",rasterized=True);projection_labels(ax,pr.upper());add_cd_events(ax,q["events"].tolist(),pr.upper());ax.set_title(f"{names[method]} {pr.upper()} μ={float(q['mu']):.3f}",fontsize=7)
   fig.colorbar(im,ax=axs[:,col],shrink=.7,label="期望次数/投影格")
  png,pdf=save_figure(fig,OUT/"figures"/f"case_{date}",600);plt.close(fig);manifest.append({"date":date,"png":str(png),"pdf":str(pdf),"methods":";".join(METHODS)})
 write_csv(OUT/"figure_manifest.csv",manifest);(OUT/"captions_中文.md").write_text("案例图同日期同投影跨方法使用共同线性色标；格值为次日期望次数投影，不做后平滑。圆/三角为原始C/D点。\n",encoding="utf8")

def main(preflight=False,finalize_only=False):
 if finalize_only:
  os.environ["CUDA_VISIBLE_DEVICES"]="";print("finalize_only",finalize(),flush=True);return
 lk=lock();started=time.perf_counter()
 try:
  g=gpu();data=build_data();assert data.metadata["source_sha256"]==f.SOURCE_SHA;assert sum(len(x) for x in data.events)==13332 and len(data.splits["validation"])==365;assert sum(e[4] for i in data.splits["validation"] for e in data.events[int(i)] if e[0]==2)==30;assert sum(e[4] for i in data.splits["validation"] for e in data.events[int(i)] if e[0]==3)==6
  xz,yz,ze,th,w,cuts,agg,_=build_projections(data);dev=torch.device("cuda");cache=f.InputCache(data,xz,yz,w,dev,"I_80_0");sup=f.Supervision(data,ze,dev);bench=benchmark(data,ze,agg,cache,sup,dev,g);atomic(OUT/"protocol.json",protocol(data,g,bench["selected_microbatch"],bench["selected_eval_batch"]));
  if not bench["within_120min_estimate"]:raise RuntimeError(f"benchmark估计超过120分钟: {bench['estimated_total_seconds_including_eval_cpu_allowance']:.1f}s")
  for d in ("checkpoints","cache","cases","figures"):(OUT/d).mkdir(exist_ok=True)
  # 初始化哈希必须匹配父payload，且A/B完全相同。
  initials={}
  for seed in SEEDS:
   states,bh,fh=t.initialize_pair(data,ze,agg,dev,seed);parent=torch.load(PARENT/"checkpoints"/f"final_I_80_0__R_seed{seed}.pt",map_location="cpu",weights_only=False);assert bh==parent["spec"]["initial_hash"],(seed,bh,parent["spec"]["initial_hash"]);initials[seed]=(states,bh,fh)
  if preflight:return
  train_start=time.perf_counter();completed=0
  def heartbeat(kind,seed,epoch,updates,epochsec,best,stale):progress(stage="training",method=kind,seed=seed,epoch=epoch,total_epochs=50,updates=updates,epoch_seconds=epochsec,best_validation=best,stale=stale,completed_runs=completed,total_runs=6,elapsed_seconds=time.perf_counter()-train_start)
  for kind in t.KINDS:
   for seed in SEEDS:
    cp=OUT/"checkpoints"/f"{kind}_seed{seed}.pt";print("group_start",kind,seed,flush=True)
    if cp.exists():q=torch.load(cp,map_location=dev,weights_only=False);m=t.make_model(data,ze,agg,dev,kind);m.load_state_dict(q["state_dict"]);source="reused"
    else:m,q=t.train_model(data,ze,agg,cache,sup,kind,seed,bench["selected_microbatch"],cp,*initials[seed],heartbeat=heartbeat);source="new"
    completed+=1;print("group_done",kind,seed,"source",source,"epochs",q["last_epoch"],"seconds",q["elapsed_seconds"],flush=True);del m;torch.cuda.empty_cache()
  maps={(L,shift):s.partition_indices(data.x_edges,data.y_edges,ze,L,shift,dev) for L in s.SCALES for shift in (False,True)}
  for method in METHODS:
   for seed in SEEDS:
    model,cp,q=load_model(method,seed,data,ze,agg,dev);cph=sha(cp)
    for b0 in range(0,365,50):
     p=OUT/"cache"/f"{method}_seed{seed}_{b0:03d}.json"
     if p.exists():old=json.loads(p.read_text(encoding="utf8"));
     else:old=None
     if old and old.get("algorithm")==ALGO and old.get("checkpoint_sha256")==cph:continue
     rows,cases,sec=evaluate_chunk(method,seed,model,data,ze,cache,dev,maps,b0);atomic(p,{"algorithm":ALGO,"checkpoint_sha256":cph,"date_start":b0,"date_stop":min(365,b0+50),"seconds":sec,"rows":rows})
     for date,z in cases.items():np.savez_compressed(OUT/"cases"/f"{method}_seed42_{date}.npz",xy=z["xy"],xz=z["xz"],yz=z["yz"],mu=z["mu"],events=z["events"],xe=data.x_edges,ye=data.y_edges,ze=ze)
    del model;torch.cuda.empty_cache();gc.collect()
  numeric=finalize();atomic(OUT/"runtime_summary.json",{"device":g,"elapsed_seconds":time.perf_counter()-started,"benchmark":bench,**numeric});print("completed_and_stopped",numeric,flush=True)
 except Exception as e:
  atomic(OUT/"failure.json",{"status":"failed_and_stopped_without_restart","error_type":type(e).__name__,"error":str(e),"elapsed_seconds":time.perf_counter()-started});raise
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.preflight,a.finalize_only)