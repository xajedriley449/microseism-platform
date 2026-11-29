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
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.preflight,a.finalize_only)