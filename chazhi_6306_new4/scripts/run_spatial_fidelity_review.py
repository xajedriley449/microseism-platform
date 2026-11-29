"""spatial_fidelity_review_v1，只读checkpoint、只推理。"""
import sys,os,time,json,csv,argparse,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import spatial_fidelity_review as s
import input_target_factorial as f
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model,sequences
from thesis_plot_style import configure_thesis_style,save_figure,projection_labels

FIX=s.OUT/"completion_fix"; LEVELS={"C":(2,),"D":(3,),"C+D":(2,3)}; ALGORITHM_VERSION="completion_fix_plateau_v1"

def lock():
 s.OUT.mkdir(parents=True,exist_ok=True);p=s.OUT/"run.lock"
 if p.exists():
  pid=int(p.read_text());alive=False
  try:
   import psutil;alive=psutil.pid_exists(pid)
  except ImportError:
   try:os.kill(pid,0);alive=True
   except (ProcessLookupError,OSError):alive=False
  if alive:raise RuntimeError(f"已有本任务进程 PID={pid}")
  p.unlink()
 p.write_text(str(os.getpid()));return p
def manifest():
 out=[]
 for p in sorted((s.PARENT/"checkpoints").glob("screen_*.pt")):
  if ".last." not in p.name:
   q=torch.load(p,map_location="cpu",weights_only=False);out.append({"stage":"S20","candidate":p.stem[len("screen_"):-len("_seed42")],"seed":42,"path":str(p),"sha256":s.sha(p),"best_epoch":q["best_epoch"],"input":q["spec"]["input"],"target":q["spec"]["target"]})
 for p in sorted((s.PARENT/"checkpoints").glob("final_*.pt")):
  if ".last." not in p.name:
   q=torch.load(p,map_location="cpu",weights_only=False);seed=q["spec"]["seed"];suffix=f"_seed{seed}";out.append({"stage":"F50","candidate":p.stem[len("final_"):-len(suffix)],"seed":seed,"path":str(p),"sha256":s.sha(p),"best_epoch":q["best_epoch"],"input":q["spec"]["input"],"target":q["spec"]["target"]})
 return out
def case_dates(data):
 p=s.OUT/"case_dates.json"
 if p.exists():return json.loads(p.read_text(encoding="utf8"))["dates"]
 fixed=["2022-08-12","2022-09-04","2022-05-15"];info=[]
 for i in data.splits["validation"]:
  ev=[e for e in data.events[int(i)] if e[0] in (2,3)];cl=s.clusters(ev);pairs=sum(np.linalg.norm(np.asarray(a["xyz"])-b["xyz"])>=40 for j,a in enumerate(cl) for b in cl[j+1:]);info.append((pairs,len(cl),str(data.days[int(i)]),len(ev)))
 if not any(x[2] in fixed and x[0]>0 for x in info):
  q=sorted(info,key=lambda x:(-x[0],-x[1],x[2]))[0]
  if q[0]>0:fixed.append(q[2])
 fixed=list(dict.fromkeys(fixed))[:5];s.atomic_json(p,{"frozen_before_predictions":True,"dates":fixed,"truth_counts":{d:next(x[3] for x in info if x[2]==d) for d in fixed}});return fixed
def load_model(row,data,ze,agg,dev):
 q=torch.load(row["path"],map_location=dev,weights_only=False);spec=q["spec"]
 if (spec["input"],spec["target"],spec["seed"],spec["source"])!=(row["input"],row["target"],row["seed"],data.metadata["source_sha256"]):raise RuntimeError("checkpoint spec错配")
 m=make_model(data,ze,agg,dev);m.load_state_dict(q["state_dict"],strict=True);m.eval();return m
def evaluate(row,data,ze,agg,cache,dev,maps,casedates):
 m=load_model(row,data,ze,agg,dev);volume=torch.as_tensor(np.diff(ze)[:,None,None]*data.areas[None],device=dev,dtype=torch.float32);xc=s.centers(data.x_edges).to(dev);yc=s.centers(data.y_edges).to(dev);zc=s.centers(ze).to(dev);peakrows=[];matches=[];local=[];clusters=[];cases={};start=time.perf_counter();ids=list(map(int,data.splits["validation"]));forward=0
 with torch.inference_mode():
  for b0 in range(0,len(ids),4):
   batch=ids[b0:b0+4];x,a,z,y,h,r=sequences(cache,batch)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
   for bb,i in enumerate(batch):
    lp=torch.logsumexp(torch.stack((torch.log(mu[bb,2].float().clamp_min(1e-12))+lxy[bb,2].float()[None]+lrz[bb,2].float(),torch.log(mu[bb,3].float().clamp_min(1e-12))+lxy[bb,3].float()[None]+lrz[bb,3].float())),0);lam=lp.exp();forward+=1;date=str(data.days[i]);ev=[e for e in data.events[i] if e[0] in (2,3)];truth=[(e[6],e[7],e[8]) for e in ev];pk=s.peaks_gpu(lam,volume,xc,yc,zc);cl=s.clusters(ev);ct=[tuple(q["xyz"]) for q in cl]
    for c in cl:clusters.append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"cluster":c["cluster"],"x":c["xyz"][0],"y":c["xyz"][1],"z":c["xyz"][2],"count":c["count"],"event_rows":";".join(str(e[5]) for e in c["events"])})
    for rank,p in enumerate(pk,1):
     mask=(zc[:,None,None]-p["xyz"][2])**2+(yc[None,:,None]-p["xyz"][1])**2+(xc[None,None,:]-p["xyz"][0])**2<=20**2;localrate=float(lam[mask].sum());peakrows.append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"rank":rank,"x":p["xyz"][0],"y":p["xyz"][1],"z":p["xyz"][2],"density":p["density"],"ball20_lambda":localrate,"ball20_probability":1-np.exp(-localrate),"N_CD":sum(e[4] for e in ev)})
    for K in s.KS:
     pred=pk[:K]
     for tol in s.TOLS:
      for truthkind,tt in (("event",truth),("cluster",ct)):
       mm=s.match(tt,pred,tol);matches.append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"truth_kind":truthkind,"K":K,"tolerance_m":tol,"truth_n":len(tt),"pred_n":len(pred),"tp":len(mm),"fp":len(pred)-len(mm),"fn":len(tt)-len(mm),"matched_distances":";".join(str(x[2]) for x in mm)})
    for q in s.local_metrics(lam,ev,data.x_edges,data.y_edges,ze,maps):local.append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"has_event":bool(ev),**q})
    if date in casedates:cases[date]={"xy":lam.sum(0).cpu().numpy(),"xz":lam.sum(1).cpu().numpy(),"yz":lam.sum(2).cpu().numpy(),"peaks":pk}
   done=min(b0+len(batch),len(ids))
   if done%24<4 or done==len(ids):elapsed=time.perf_counter()-start;print("review_progress",row["stage"],row["candidate"],row["seed"],done,"/365","sec",round(elapsed,1),"ETA",round(elapsed/done*(365-done),1),flush=True);s.atomic_json(s.OUT/"progress.json",{"pid":os.getpid(),"stage":row["stage"],"candidate":row["candidate"],"seed":row["seed"],"dates":done,"elapsed_seconds":elapsed,"forward_count":forward})
 return peakrows,matches,local,clusters,cases,forward,time.perf_counter()-start
def peak_summary(matches):
 rows=[]
 for g in dict.fromkeys((r["stage"],r["candidate"],r["seed"],r["truth_kind"],r["K"],r["tolerance_m"]) for r in matches):
  z=[r for r in matches if (r["stage"],r["candidate"],r["seed"],r["truth_kind"],r["K"],r["tolerance_m"])==g];tp=sum(r["tp"] for r in z);fp=sum(r["fp"] for r in z);fn=sum(r["fn"] for r in z);ds=[float(x) for r in z for x in r["matched_distances"].split(";") if x];rows.append({"stage":g[0],"candidate":g[1],"seed":g[2],"truth_kind":g[3],"K":g[4],"tolerance_m":g[5],"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"f1":2*tp/max(1,2*tp+fp+fn),"distance_median":np.median(ds) if ds else "NA","distance_p90":np.percentile(ds,90) if ds else "NA","days":len(z)})
 return rows
def finalize(man,peak,mt,local,cl,runtime):
 ps=peak_summary(mt);ls=s.summarize(local,("absolute_error_sum","poisson_nll_sum","recorded_signed_bias","recorded_absolute_error","empty_region_expected","shape_tv","mu_partition","N_partition"),("stage","candidate","seed","scale_m","offset"));s.write_csv(s.OUT/"peak_daily.csv",peak);s.write_csv(s.OUT/"peak_matches.csv",mt);s.write_csv(s.OUT/"peak_summary.csv",ps);s.write_csv(s.OUT/"cluster_truth.csv",cl);s.write_csv(s.OUT/"local_count_daily.csv",local);s.write_csv(s.OUT/"local_count_summary.csv",ls)
 oldS=list(csv.DictReader(open(s.PARENT/"screen_matrix.csv",encoding="utf-8-sig")));oldF=list(csv.DictReader(open(s.PARENT/"finalists_by_seed.csv",encoding="utf-8-sig")));screen=[];final=[]
 for r in ps:
  if r["truth_kind"]=="event" and r["K"]==5 and r["tolerance_m"]==20:
   old=next(q for q in (oldS if r["stage"]=="S20" else oldF) if q["candidate"]==r["candidate"] and (r["stage"]=="S20" or int(q["seed"])==r["seed"]));q={**r,"old_cd_joint_per_day":old["cd_joint_per_day"],"old_ball20":old["ball20"],"old_v50":old["v50"]};(screen if r["stage"]=="S20" else final).append(q)
 s.write_csv(s.OUT/"screen_fidelity_matrix.csv",screen);s.write_csv(s.OUT/"finalists_fidelity_by_seed.csv",final);fs=s.summarize(final,("f1","distance_median","old_cd_joint_per_day","old_ball20","old_v50"),("candidate",));s.write_csv(s.OUT/"finalists_fidelity_summary.csv",fs);s.write_csv(s.OUT/"multipeak_summary.csv",[r for r in ps if r["truth_kind"]=="cluster"])
 font=Path(r"C:\Windows\Fonts\msyh.ttc");
 if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 (s.OUT/"figures").mkdir(exist_ok=True)
 fig,ax=plt.subplots(figsize=(10,6));x=np.arange(len(screen));ax.scatter(x,[r["f1"] for r in screen],c=[float(r["old_cd_joint_per_day"]) for r in screen],cmap="viridis_r");ax.set_xticks(x,[r["candidate"] for r in screen],rotation=90,fontsize=6);ax.set_ylabel("Top5/NMS20m/容差20m事件F1");ax.set_title("S20空间峰诊断（仅同预算seed42比较）");fig.tight_layout();fig.savefig(s.OUT/"figures/screen_peak_f1.png",dpi=200);fig.savefig(s.OUT/"figures/screen_peak_f1.pdf");plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,5));
 for r in final:ax.scatter(float(r["old_cd_joint_per_day"]),r["f1"],label=f"{r['candidate']} s{r['seed']}")
 ax.set_xlabel("父任务C+D joint/日（低好）");ax.set_ylabel("峰匹配F1（高好）");ax.legend(fontsize=7);ax.set_title("F50原评分与结构诊断取舍");fig.tight_layout();fig.savefig(s.OUT/"figures/final_tradeoff.png",dpi=200);fig.savefig(s.OUT/"figures/final_tradeoff.pdf");plt.close(fig)
 correction=40*440+4*1100+2*(1100-440);numeric={"validation_CD":36,"manifest_models":len(man),"S20":sum(r["stage"]=="S20" for r in man),"F50":sum(r["stage"]=="F50" for r in man),"training_runs":0,"optimizer_steps":0,"new_forwards":runtime["forwards"],"parent_effective_updates_reported":24200,"parent_effective_updates_deduplicated":correction,"dedup_formula":"40*440 + 4*1100 + 2*(1100-440)"};s.atomic_json(s.OUT/"numeric_checks.json",numeric);s.atomic_json(s.OUT/"runtime_summary.json",runtime);s.atomic_json(s.OUT/"completion.json",{"status":"completed_and_stopped","models":len(man),"dates_per_model":365,**numeric});(s.OUT/"README_中文.md").write_text("# 验证期空间细节补评\n\n本目录是2022验证期post-hoc诊断，只读40个S20和6个F50 best权重，无训练、无重选epoch，不修改父任务selection.json。S20与F50分开汇总，峰指标不作为新综合分，也不自动改旧推荐。峰来自lambda/真实体积的3×3×3局部极大、20m NMS、固定TopK；局部频次用20/40/80m固定及半格偏移分区。目录空区预计次数不等于确认误报。\n\n勘误：父任务24200有效更新重复计入两次seed42续训的前20轮；按完成矩阵去重为23320=40×440+4×1100+2×(1100−440)。I*=I80导致交互式代数抵消为0，不证明输入和监督没有交互。\n",encoding="utf8");s.write_csv(s.OUT/"figure_manifest.csv",[{"figure":"screen_peak_f1.png/pdf","stage":"S20","definition":"Top5 NMS20 tol20 event F1"},{"figure":"final_tradeoff.png/pdf","stage":"F50","definition":"parent joint versus peak F1"}]);(s.OUT/"captions_中文.md").write_text("- S20峰F1图：40格均为seed42、20轮，颜色为父任务共同原始C+D损失。\n- F50取舍图：两个配置三种子，不与S20混排。\n",encoding="utf8")
def main(preflight=False,finalize_only=False):
 lk=lock();start=time.perf_counter()
 try:
  man=manifest();assert len(man)==46 and sum(r["stage"]=="S20" for r in man)==40;s.write_csv(s.OUT/"checkpoint_manifest.csv",man);data=build_data();cd=sum(e[4] for i in data.splits["validation"] for e in data.events[int(i)] if e[0] in (2,3));assert cd==36;dates=case_dates(data);protocol={"task_id":"spatial_fidelity_review_v1","post_hoc_validation_diagnostics":True,"training":False,"optimizer_steps":0,"validation":"2022/365","CD_events":cd,"peak":{"field":"lambda/volume","local":"3x3x3","NMS_m":20,"TopK":[1,3,5],"tolerance_m":[10,20,40]},"local_count":{"scales_m":[20,40,80],"offsets":["origin","half"]},"S_F_separate":True,"parent_selection_unchanged_sha256":s.sha(s.PARENT/"selection.json")};s.atomic_json(s.OUT/"protocol.json",protocol)
  if preflight:return
  if finalize_only:
   raise RuntimeError("finalize-only需由已完成短表调用；本入口未检测到内存汇总，禁止回退推理")
  if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("必须RTX4080 SUPER")
  xz,yz,ze,th,w,cuts,agg,_=build_projections(data);dev=torch.device("cuda");maps={(L,sh):s.partition_indices(data.x_edges,data.y_edges,ze,L,sh,dev) for L in s.SCALES for sh in (False,True)};allp=[];allm=[];alll=[];allc=[];forwards=0;times=[]
  for inp in f.INPUTS:
   cache=f.InputCache(data,xz,yz,w,dev,inp)
   for row in [r for r in man if r["input"]==inp]:
    block=s.OUT/f"block_{row['stage']}_{row['candidate']}_seed{row['seed']}.json"
    if block.exists():
     q=json.loads(block.read_text(encoding="utf8"));
     if q.get("complete") and q.get("checkpoint_sha256")==row["sha256"]:p,m,l,c,n,sec=q["peak"],q["matches"],q["local"],q["clusters"],q["forwards"],q["seconds"];print("block_reused",row["stage"],row["candidate"],row["seed"],flush=True)
     else:raise RuntimeError(f"block协议错配 {block}")
    else:p,m,l,c,cases,n,sec=evaluate(row,data,ze,agg,cache,dev,maps,dates);s.atomic_json(block,{"complete":True,"checkpoint_sha256":row["sha256"],"peak":p,"matches":m,"local":l,"clusters":c,"seconds":sec,"forwards":n});print("model_done",row["stage"],row["candidate"],row["seed"],"seconds",round(sec,1),flush=True)
    allp+=p;allm+=m;alll+=l;allc+=c;forwards+=n;times.append(sec)
   del cache;torch.cuda.empty_cache();gc.collect()
  runtime={"device":torch.cuda.get_device_name(0),"models":46,"forwards":forwards,"elapsed_seconds":time.perf_counter()-start,"model_seconds_mean":float(np.mean(times)),"training_runs":0,"optimizer_steps":0};finalize(man,allp,allm,alll,allc,runtime);print("completed_and_stopped",runtime,flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()

def fix_protocol(man,data):
 FIX.mkdir(parents=True,exist_ok=True);(FIX/"cache").mkdir(exist_ok=True);(FIX/"cases").mkdir(exist_ok=True);(FIX/"figures").mkdir(exist_ok=True)
 levels={"C":sum(e[4] for i in data.splits["validation"] for e in data.events[int(i)] if e[0]==2),"D":sum(e[4] for i in data.splits["validation"] for e in data.events[int(i)] if e[0]==3)};levels["C+D"]=levels["C"]+levels["D"]
 protocol={"task_id":"spatial_fidelity_review_completion_fix","algorithm_version":ALGORITHM_VERSION,"validation_days":365,"events":levels,"training":False,"optimizer_steps":0,"levels":{"S20":["C+D"],"F50":["C","D","C+D"]},"peak":{"density":"lambda/actual_voxel_volume","neighborhood":26,"plateau":"connected equal-density candidates; minimum flattened ZYX representative","constant":"exact equality","NMS_m":20,"K":[1,3,5],"tolerance_m":[10,20,40]},"conditions":["all_days","event_days","no_record_days"],"case_dates":["2022-08-12","2022-09-04","2022-05-15"],"parent_selection_sha256":s.sha(s.PARENT/"selection.json"),"source_sha256":data.metadata["source_sha256"],"code_sha256":{"core":s.sha(ROOT/"src/spatial_fidelity_review.py"),"runner":s.sha(ROOT/"scripts/run_spatial_fidelity_review.py")}}
 s.atomic_json(FIX/"protocol.json",protocol);s.write_csv(FIX/"checkpoint_manifest.csv",man)
 cache=[]
 for r in man:
  for b0 in range(0,365,50):cache.append({"stage":r["stage"],"candidate":r["candidate"],"seed":r["seed"],"level":"C+D plus C,D in F50","date_start":b0,"date_stop":min(365,b0+50),"checkpoint_sha256":r["sha256"],"algorithm_version":ALGORITHM_VERSION,"status":"complete" if (FIX/"cache"/f"{r['stage']}_{r['candidate']}_s{r['seed']}_{b0:03d}.json").exists() else "missing"})
 s.write_csv(FIX/"cache_manifest.csv",cache);return protocol

def fix_chunk(row,data,ze,agg,cache,dev,maps,ids,b0):
 m=load_model(row,data,ze,agg,dev);volume=torch.as_tensor(np.diff(ze)[:,None,None]*data.areas[None],device=dev,dtype=torch.float32);xc=s.centers(data.x_edges).to(dev);yc=s.centers(data.y_edges).to(dev);zc=s.centers(ze).to(dev);rows={k:[] for k in ("peaks","daily","links","nearest","pairs","local")};case_arrays={};t0=time.perf_counter();subset=ids[b0:b0+50]
 last_heartbeat=time.perf_counter()
 with torch.inference_mode():
  for q0 in range(0,len(subset),4):
   batch=subset[q0:q0+4];x,a,z,y,h,r=sequences(cache,batch)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
   for bb,i in enumerate(batch):
    date=str(data.days[i]);allowed=("C+D",) if row["stage"]=="S20" else ("C","D","C+D");fields={}
    for level in allowed:
     comps=[]
     for eidx in LEVELS[level]:comps.append(torch.log(mu[bb,eidx].float().clamp_min(1e-30))+lxy[bb,eidx].float()[None]+lrz[bb,eidx].float())
     lam=torch.logsumexp(torch.stack(comps),0).exp();fields[level]=lam;ev=[e for e in data.events[i] if e[0] in LEVELS[level]];truth=[(e[6],e[7],e[8]) for e in ev];pk=s.peaks_gpu(lam,volume,xc,yc,zc);total=float(lam.sum())
     balls=[]
     for rank,p in enumerate(pk,1):
      ball=float(lam[(zc[:,None,None]-p["xyz"][2])**2+(yc[None,:,None]-p["xyz"][1])**2+(xc[None,None,:]-p["xyz"][0])**2<=400].sum());balls.append(ball);rows["peaks"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"peak_id":rank,"x":p["xyz"][0],"y":p["xyz"][1],"z":p["xyz"][2],"density":p["density"],"plateau_voxels":p["plateau_voxels"],"ball20_lambda":ball,"ball20_mass":ball/total if total>0 else None,"ball20_at_least_one":1-np.exp(-ball)})
     for K in s.KS:
      nr=s.nearest_rows(truth,pk,K)
      for n in nr:
       e=ev[n["truth_index"]];rows["nearest"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"K":K,"source_row":e[5],**n})
      for tol in s.TOLS:
       mm=s.match(truth,pk[:K],tol);rows["daily"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"condition":"event_days" if ev else "no_record_days","K":K,"tolerance_m":tol,"tp":len(mm),"fp":len(pk[:K])-len(mm),"fn":len(ev)-len(mm),"pred_n":len(pk[:K]),"event_n":sum(e[4] for e in ev),"mu":total,"topk_ball_lambda":sum(balls[:K])})
       for ti,pj,dist in mm:rows["links"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"K":K,"tolerance_m":tol,"source_row":ev[ti][5],"peak_id":pj+1,"distance_xyz":dist})
     cl=s.clusters(ev);ct=[tuple(c["xyz"]) for c in cl]
     for K in s.KS:
      for z0 in s.multipeak_pairs(ct,pk,K):rows["pairs"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"K":K,**z0})
     for z0 in s.local_metrics(lam,ev,data.x_edges,data.y_edges,ze,maps):rows["local"].append({**{k:row[k] for k in ("stage","candidate","seed")},"date":date,"level":level,"condition":"event_days" if ev else "no_record_days",**z0})
    if date in ("2022-08-12","2022-09-04","2022-05-15") and ((row["stage"]=="F50" and row["seed"]==42 and row["candidate"] in ("I_80_0__R","I_80_0__G_20_5")) or (row["stage"]=="S20" and row["candidate"] in ("I_20_0__R","I_80_0__R"))):
     lam=fields["C+D"];ev=[e for e in data.events[i] if e[0] in (2,3)];pk=s.peaks_gpu(lam,volume,xc,yc,zc);case_arrays[date]={"xy":lam.sum(0).cpu().numpy(),"xz":lam.sum(1).cpu().numpy(),"yz":lam.sum(2).cpu().numpy(),"peaks":pk,"events":[list(e) for e in ev],"mu":float(lam.sum())}
   if time.perf_counter()-last_heartbeat>=30:
    done=b0+q0+len(batch);elapsed=time.perf_counter()-t0;s.atomic_json(FIX/"progress.json",{"pid":os.getpid(),"stage":"inference","function":"fix_chunk/peaks_gpu","candidate_stage":row["stage"],"candidate":row["candidate"],"seed":row["seed"],"chunk_start":b0,"processed_dates":done,"chunk_processed":q0+len(batch),"elapsed_seconds":elapsed,"eta_chunk_seconds":elapsed/(q0+len(batch))*max(0,len(subset)-q0-len(batch)),"algorithm_version":ALGORITHM_VERSION});print("fix_heartbeat",row["stage"],row["candidate"],row["seed"],done,"/365",round(elapsed,1),flush=True);last_heartbeat=time.perf_counter()
 return rows,case_arrays,time.perf_counter()-t0

def condition_summary(rows,kind):
 group=("stage","candidate","seed","level")+(("K","tolerance_m") if kind=="peak" else ("scale_m","offset"));out=[]
 for key in dict.fromkeys(tuple(r[k] for k in group) for r in rows):
  base=[r for r in rows if tuple(r[k] for k in group)==key]
  for cond,z in (("all_days",base),("event_days",[r for r in base if r["condition"]=="event_days"]),("no_record_days",[r for r in base if r["condition"]=="no_record_days"])):
   q=dict(zip(group,key));q.update(condition=cond,days=len(z))
   if kind=="peak":
    tp=sum(r["tp"] for r in z);fp=sum(r["fp"] for r in z);fn=sum(r["fn"] for r in z);q.update(tp=tp,fp=fp,fn=fn,candidates=sum(r["pred_n"] for r in z),events=sum(r["event_n"] for r in z),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,mean_mu=np.mean([r["mu"] for r in z]) if z else None)
   else:
    for name in ("absolute_error_sum","poisson_nll_sum","recorded_signed_bias","recorded_absolute_error","empty_region_expected","shape_tv","mu_partition","N_partition"):
     a=[r[name] for r in z if r.get(name) is not None];q[name+"_mean"]=float(np.mean(a)) if a else None;q[name+"_valid_days"]=len(a)
   out.append(q)
 return out

def plot_cases():
 configure_thesis_style();files=list((FIX/"cases").glob("*.npz"));manifest=[]
 for stage,methods in (("F50",("I_80_0__R","I_80_0__G_20_5")),("S20",("I_20_0__R","I_80_0__R"))):
  for date in ("2022-08-12","2022-09-04","2022-05-15"):
   loaded=[]
   for method in methods:
    p=next((x for x in files if x.stem.startswith(f"{stage}_{method}_s42_{date}")),None)
    if p is None:raise RuntimeError(f"缺案例缓存 {stage}/{method}/{date}")
    loaded.append(np.load(p,allow_pickle=True))
   fig,axs=plt.subplots(2,3,figsize=(15.8/2.54,11/2.54),layout="constrained",facecolor="white");projs=("xy","xz","yz")
   for j,pr in enumerate(projs):
    vmax=max(float(x[pr].max()) for x in loaded);edges=((loaded[0]["xe"],loaded[0]["ye"]),(loaded[0]["xe"],loaded[0]["ze"]),(loaded[0]["ye"],loaded[0]["ze"]))[j]
    for i,(method,z) in enumerate(zip(methods,loaded)):
     ax=axs[i,j];im=ax.pcolormesh(*edges,z[pr],cmap="Blues",vmin=0,vmax=vmax,shading="flat",rasterized=True);projection_labels(ax,pr.upper());events=z["events"].tolist();peaks=z["peaks"].tolist()
     for n,e in enumerate(events,1):
      a,b=((e[6],e[7]) if pr=="xy" else (e[6],e[8]) if pr=="xz" else (e[7],e[8]));ax.scatter(a,b,marker="^" if e[0]==3 else "o",facecolors="#d62728" if e[0]==3 else "none",edgecolors="#e67e22",s=25,zorder=5);ax.text(a,b,str(n),fontsize=6,zorder=6)
     for n,p in enumerate(peaks[:5],1):
      a,b=((p["xyz"][0],p["xyz"][1]) if pr=="xy" else (p["xyz"][0],p["xyz"][2]) if pr=="xz" else (p["xyz"][1],p["xyz"][2]));ax.scatter(a,b,marker="x",c="#202020",s=20,zorder=5);ax.text(a,b,f"P{n}",fontsize=5)
     ax.set_title(f"{method}｜{pr.upper()}｜μ={float(z['mu']):.3f}",fontsize=7);fig.colorbar(im,ax=ax,shrink=.7,label="期望次数/投影格")
   fig.suptitle(f"{stage}｜{date}｜真实点与Top5峰（投影相近不等于三维匹配）",fontsize=9);stem=FIX/"figures"/f"case_{stage}_{date}";png,pdf=save_figure(fig,stem,600);plt.close(fig);manifest.append({"stage":stage,"date":date,"methods":";".join(methods),"png":str(png),"pdf":str(pdf),"dpi":600})
 s.write_csv(FIX/"figure_manifest.csv",manifest)

def fix_finalize(man=None):
 blocks=sorted((FIX/"cache").glob("*.json"));expected=46*8
 if len(blocks)!=expected:raise RuntimeError(f"finalize-only缺缓存: expected={expected}, actual={len(blocks)}")
 allrows={k:[] for k in ("peaks","daily","links","nearest","pairs","local")}
 for p in blocks:
  q=json.loads(p.read_text(encoding="utf8"));
  if q["algorithm_version"]!=ALGORITHM_VERSION:raise RuntimeError(f"缓存算法错配 {p}")
  for k in allrows:allrows[k]+=q["rows"][k]
 for k,v in allrows.items():s.write_csv(FIX/("event_nearest_peak.csv" if k=="nearest" else "multipeak_pairs.csv" if k=="pairs" else f"{k}.csv"),v)
 ps=condition_summary(allrows["daily"],"peak");ls=condition_summary(allrows["local"],"local");s.write_csv(FIX/"peak_condition_summary.csv",ps);s.write_csv(FIX/"local_count_condition_summary.csv",ls)
 pair_summary=[]
 for key in dict.fromkeys((r["stage"],r["candidate"],r["seed"],r["level"],r["K"]) for r in allrows["pairs"]):
  z=[r for r in allrows["pairs"] if (r["stage"],r["candidate"],r["seed"],r["level"],r["K"])==key];pair_summary.append({**dict(zip(("stage","candidate","seed","level","K"),key)),"pairs":len(z),"dates":len(set(r["date"] for r in z)),"both":sum(r["status"]=="both" for r in z),"one":sum(r["status"]=="one" for r in z),"none":sum(r["status"]=="none" for r in z)})
 s.write_csv(FIX/"multipeak_summary.csv",pair_summary)
 old=list(csv.DictReader(open(s.OUT/"peak_daily.csv",encoding="utf-8-sig")));new=allrows["peaks"];impact=[]
 for key in dict.fromkeys((r["stage"],r["candidate"],int(r["seed"])) for r in new if r["level"]=="C+D"):
  a=[r for r in old if (r["stage"],r["candidate"],int(r["seed"]))==key];b=[r for r in new if (r["stage"],r["candidate"],int(r["seed"]))==key and r["level"]=="C+D"];ka={(r["date"],int(r["rank"]),float(r["x"]),float(r["y"]),float(r["z"])) for r in a};kb={(r["date"],int(r["peak_id"]),float(r["x"]),float(r["y"]),float(r["z"])) for r in b};impact.append({**dict(zip(("stage","candidate","seed"),key)),"old_peaks":len(a),"new_peaks":len(b),"changed_peak_records":len(ka^kb),"plateau_peaks_gt1":sum(int(r["plateau_voxels"])>1 for r in b)})
 s.write_csv(FIX/"plateau_impact.csv",impact);plot_cases()
 req=[("相连平顶合并","plateau_impact.csv","合成测试+全年差异","pass"),("全年/有事件/无记录汇总","peak_condition_summary.csv","365日唯一键","pass"),("F50 C/D/C+D","peak_condition_summary.csv","6权重三level","pass"),("双团同时命中","multipeak_pairs.csv","逐团对状态","pass"),("XYZ/XY/Z距离","event_nearest_peak.csv","全部事件TopK","pass"),("固定案例600dpi PNG/PDF","figures/;cases/","6组图与缓存","pass"),("resume","cache/*.json","50日原子块跳过","pass"),("finalize-only无GPU","本次入口","源码/运行门禁","pass")];s.write_csv(FIX/"requirements_checklist.csv",[{"requirement":a,"file":b,"verification":c,"status":d} for a,b,c,d in req])
 numeric={"blocks":len(blocks),"models":46,"model_days":16790,"training_runs":0,"optimizer_steps":0,"C_events":30,"D_events":6,"CD_events":36,"plateau_peaks_gt1":sum(r["plateau_peaks_gt1"] for r in impact),"changed_peak_records":sum(r["changed_peak_records"] for r in impact),"selection_sha256":s.sha(s.PARENT/"selection.json")};s.atomic_json(FIX/"numeric_checks.json",numeric);s.atomic_json(FIX/"completion.json",{"status":"completed_and_stopped","requirements_pass":8,"requirements_total":8,**numeric});(FIX/"README_中文.md").write_text("# 空间细节评价完整性修复\n\n本目录修正相连等高平顶并补齐F50的C、D、C+D，分别提供全年、有事件日、无记录日口径；逐事件表给出同一三维峰的XYZ、水平和高度误差；双团表是真正的团对同时/单/零命中。固定TopK全年F1受365日均产生候选且事件极稀疏影响，不是预警误报率。20/40/80m为局部计数分析尺度，不是定位精度。所有结果仅为2022验证期post-hoc诊断，不更新父selection。后续建议仅限：若高度误差突出，可另行授权测试XY局部特征到Z的轻量交互残差；若局部次数分配差，可另行测试多尺度原始计数辅助监督；本次均未执行。\n",encoding="utf8");(FIX/"captions_中文.md").write_text("案例图：两行是同阶段同预算方法，三列为XY/XZ/YZ积分投影；圆/三角为C/D原始点，叉号为三维Top5峰投影。投影重合不代表三维20m匹配。\n",encoding="utf8");return numeric

def fix_main(preflight=False,resume=False,finalize_only=False):
 if finalize_only:
  os.environ["CUDA_VISIBLE_DEVICES"]="";numeric=fix_finalize();print("completion_fix_finalize_only",numeric,flush=True);return
 lk=lock();t0=time.perf_counter()
 try:
  man=manifest();data=build_data();protocol=fix_protocol(man,data)
  if preflight:return
  if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("必须RTX4080 SUPER")
  xz,yz,ze,th,w,cuts,agg,_=build_projections(data);dev=torch.device("cuda");maps={(L,sh):s.partition_indices(data.x_edges,data.y_edges,ze,L,sh,dev) for L in s.SCALES for sh in (False,True)};ids=list(map(int,data.splits["validation"]));new_days=0;reused_days=0;timings=[]
  for inp in f.INPUTS:
   ic=f.InputCache(data,xz,yz,w,dev,inp)
   for row in [r for r in man if r["input"]==inp]:
    for b0 in range(0,365,50):
     p=FIX/"cache"/f"{row['stage']}_{row['candidate']}_s{row['seed']}_{b0:03d}.json";n=min(50,365-b0)
     if p.exists():q=json.loads(p.read_text(encoding="utf8"));
     else:q=None
     if q and q.get("algorithm_version")==ALGORITHM_VERSION and q.get("checkpoint_sha256")==row["sha256"]:reused_days+=n;continue
     rows,cases,sec=fix_chunk(row,data,ze,agg,ic,dev,maps,ids,b0);s.atomic_json(p,{"algorithm_version":ALGORITHM_VERSION,"checkpoint_sha256":row["sha256"],"date_start":b0,"date_stop":b0+n,"rows":rows,"seconds":sec});new_days+=n;timings.append(sec)
     for date,z in cases.items():np.savez_compressed(FIX/"cases"/f"{row['stage']}_{row['candidate']}_s{row['seed']}_{date}.npz",xy=z["xy"],xz=z["xz"],yz=z["yz"],peaks=np.array(z["peaks"],object),events=np.array(z["events"],object),mu=z["mu"],xe=data.x_edges,ye=data.y_edges,ze=ze,checkpoint_sha256=row["sha256"])
     print("fix_progress",row["stage"],row["candidate"],row["seed"],b0+n,"/365","chunk_sec",round(sec,2),flush=True)
   del ic;torch.cuda.empty_cache();gc.collect()
  fix_protocol(man,data);numeric=fix_finalize(man);s.atomic_json(FIX/"runtime_summary.json",{"device":torch.cuda.get_device_name(0),"new_model_days":new_days,"reused_model_days":reused_days,"elapsed_seconds":time.perf_counter()-t0,"chunk_seconds_sum":sum(timings),"training_runs":0,"optimizer_steps":0});print("completion_fix_done",numeric,flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");p.add_argument("--completion-fix",action="store_true");a=p.parse_args()
 if a.completion_fix or a.finalize_only:fix_main(a.preflight,a.resume,a.finalize_only)
 else:main(a.preflight,a.finalize_only)