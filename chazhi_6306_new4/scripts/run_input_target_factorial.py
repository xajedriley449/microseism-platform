"""input_target_factorial_v1单进程可恢复入口。"""
import sys,os,json,time,argparse,hashlib,gc,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import input_target_factorial as f
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,make_model,sequences
from kde_borehole170 import load_layers

def lock():
 f.OUT.mkdir(parents=True,exist_ok=True);p=f.OUT/"run.lock"
 if p.exists():
  try:
   pid=int(p.read_text());os.kill(pid,0);raise RuntimeError(f"已有本任务进程 PID={pid}")
  except ProcessLookupError:p.unlink()
 p.write_text(str(os.getpid()));return p
def gpu_info():
 if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("必须使用RTX 4080 SUPER CUDA")
 return {"name":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,"memory_GiB":torch.cuda.get_device_properties(0).total_memory/2**30}
def benchmark(data,xz,yz,ze,w,agg,sup,dev):
 path=f.OUT/"benchmark.json"
 if path.exists():return json.loads(path.read_text(encoding="utf8"))
 cache=f.InputCache(data,xz,yz,w,dev,"I_80_0");ids=np.asarray([i for i in data.splits["train"] if i>=9])[:32];results=[]
 for micro in (4,8,16,32):
  ok=True;times=[];peak=0
  for target in ("R","G_80_10"):
   try:
    state,h=f.initial_state(data,ze,agg,dev,999);m=make_model(data,ze,agg,dev);m.load_state_dict(state);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True);torch.cuda.reset_peak_memory_stats()
    for step in range(12):
     t0=torch.cuda.Event(True);t1=torch.cuda.Event(True);t0.record();opt.zero_grad(set_to_none=True)
     for j in range(0,32,micro):
      ii=ids[j:j+micro];x,a,z,y,hh,r=sequences(cache,ii)
      with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,hh,r);c,p,n=sup.loss(mu,lxy,lrz,ii,target);loss=(c+p).sum()/32
      sc.scale(loss).backward()
     sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();t1.record();torch.cuda.synchronize()
     if step>=2:times.append(t0.elapsed_time(t1));
    peak=max(peak,torch.cuda.max_memory_allocated()/2**20);del m,opt,sc;torch.cuda.empty_cache()
   except torch.cuda.OutOfMemoryError:ok=False;torch.cuda.empty_cache();break
  results.append({"microbatch":micro,"usable_both_targets":ok,"mean_update_ms":float(np.mean(times)) if times else None,"peak_GPU_MiB":peak})
 usable=[r for r in results if r["usable_both_targets"] and r["peak_GPU_MiB"]<=14300];best=min(usable,key=lambda r:r["mean_update_ms"]);out={"gpu":gpu_info(),"candidates":results,"selected_microbatch":best["microbatch"],"criterion":"fastest common R/G80 with >=~1.5GiB reserve"};f.atomic_json(path,out);return out
def load_done(path,data,ze,agg,dev):
 q=torch.load(path,map_location=dev,weights_only=False);m=make_model(data,ze,agg,dev);m.load_state_dict(q["state_dict"]);return m,q
def save_cases(path,cases):
 arrays={};meta=[]
 for j,(date,q) in enumerate(cases.items()):
  row={"date":date}
  for a in ("xy","xz","yz"):row[a]=f"{a}_{j}";arrays[row[a]]=q[a]
  meta.append(row)
 arrays["metadata_json"]=np.asarray(json.dumps(meta,ensure_ascii=False));tmp=Path(str(path)+".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(path)
def choose_screen(rows):
 smooth=[r for r in rows if r["target"]!="R"];j=min(r["cd_joint_per_day"] for r in smooth);near=[r for r in smooth if r["cd_joint_per_day"]<=j+.01*max(abs(j),1e-8)];return sorted(near,key=lambda r:(-r["ball20"],r["v50"],r["candidate"]))[0]
def select_final(rows):
 means=[]
 for c in dict.fromkeys(r["candidate"] for r in rows):
  z=[r for r in rows if r["candidate"]==c];q={"candidate":c,"seed_count":len(z)}
  for k in z[0]:
   if k in ("candidate","seed","input","target") or not isinstance(z[0][k],(int,float)):continue
   a=np.array([r[k] for r in z]);q[k]=float(a.mean());q[k+"_std"]=float(a.std());q[k+"_min"]=float(a.min());q[k+"_max"]=float(a.max())
  q["input"]=z[0]["input"];q["target"]=z[0]["target"];means.append(q)
 j=min(r["cd_joint_per_day"] for r in means);near=[r for r in means if r["cd_joint_per_day"]<=j+.01*max(abs(j),1e-8)];pick=sorted(near,key=lambda r:(-r["ball20"],r["v50"],r["candidate"]))[0];return means,pick
def main(finalize=False):
 lk=lock();started=time.perf_counter()
 try:
  gpu=gpu_info();data=build_data();assert data.metadata["source_sha256"]==f.SOURCE_SHA;xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);volume=np.diff(ze)[:,None,None]*data.areas[None];layers=load_layers();dev=torch.device("cuda");sup=f.Supervision(data,ze,dev);bench=benchmark(data,xz,yz,ze,w,agg,sup,dev);micro=bench["selected_microbatch"];f.atomic_json(f.OUT/"protocol.json",f.protocol(data,micro,gpu));case_ids=[next(i for i,d in enumerate(data.days) if str(d)==x) for x in f.CASES];(f.OUT/"checkpoints").mkdir(exist_ok=True);(f.OUT/"evaluations").mkdir(exist_ok=True);(f.OUT/"cases").mkdir(exist_ok=True)
  initial={s:f.initial_state(data,ze,agg,dev,s) for s in (42,43,44)};screen=[];curves=[];completion=[];done_cells=0;first_seconds=None
  # S：按输入分组复用GPU缓存。
  for inp in f.INPUTS:
   cache=f.InputCache(data,xz,yz,w,dev,inp)
   for target in f.TARGETS:
    cid=f"{inp}__{target}";cp=f.OUT/"checkpoints"/f"screen_{cid}_seed42.pt";ep=f.OUT/"evaluations"/f"screen_{cid}_seed42.json";st=time.perf_counter()
    if cp.exists():m,q=load_done(cp,data,ze,agg,dev);source="reused"
    elif finalize:raise RuntimeError(f"缺少{cp}")
    else:m,q=f.train(data,ze,agg,records,cache,sup,inp,target,42,micro,20,cp,*initial[42]);source="new"
    if ep.exists():row=json.loads(ep.read_text(encoding="utf8"))
    elif finalize:raise RuntimeError(f"缺少{ep}")
    else:row,daily,cases=f.detailed_eval(data,ze,volume,layers,m,cache,sup,micro,cid,42,case_ids);row.update({"input":inp,"target":target});f.atomic_json(ep,row);save_cases(f.OUT/"cases"/f"screen_{cid}.npz",cases)
    screen.append(row);curves += [{"candidate":cid,"input":inp,"target":target,"seed":42,**r} for r in q["history"]];done_cells+=1;elapsed=time.perf_counter()-st;first_seconds=first_seconds or elapsed;eta=(40-done_cells)*np.mean([r.get("evaluation_seconds",0)+q["elapsed_seconds"] for r in screen[-min(3,len(screen)):]]) if screen else 0;completion.append({"candidate":cid,"stage":"S20","seed":42,"source":source,"epochs":q["last_epoch"],"updates":q["updates"],"skips":q["skips"]});f.atomic_json(f.OUT/"progress.json",{"pid":os.getpid(),"stage":"screen","completed":done_cells,"total":40,"input":inp,"target":target,"elapsed_seconds":time.perf_counter()-started,"eta_seconds_estimate":eta,"last_epoch_seconds":q["history"][-1]["epoch_seconds"],"peak_GPU_MiB":torch.cuda.max_memory_allocated()/2**20});print("group_done",done_cells,"/40",cid,"seconds",elapsed,"ETA_seconds",eta,flush=True);del m
   del cache;torch.cuda.empty_cache();gc.collect()
  cand=choose_screen(screen);istar,qstar=cand["input"],cand["target"];final_cfg=list(dict.fromkeys([(istar,qstar),(istar,"R"),("I_80_0",qstar),("I_80_0","R")]))
  final_rows=[];daily_all=[]
  for inp,target in final_cfg:
   cache=f.InputCache(data,xz,yz,w,dev,inp);cid=f"{inp}__{target}"
   for seed in (42,43,44):
    cp=f.OUT/"checkpoints"/f"final_{cid}_seed{seed}.pt";ep=f.OUT/"evaluations"/f"final_{cid}_seed{seed}.json";resume=f.OUT/"checkpoints"/f"screen_{cid}_seed42.pt.last.pt" if seed==42 else None
    if cp.exists():m,q=load_done(cp,data,ze,agg,dev);source="reused"
    elif finalize:raise RuntimeError(f"缺少{cp}")
    else:m,q=f.train(data,ze,agg,records,cache,sup,inp,target,seed,micro,50,cp,*initial[seed],resume_from=resume);source="continued" if seed==42 else "new"
    if ep.exists():row=json.loads(ep.read_text(encoding="utf8"));daily=[]
    else:row,daily,cases=f.detailed_eval(data,ze,volume,layers,m,cache,sup,micro,cid,seed,case_ids);row.update({"input":inp,"target":target});f.atomic_json(ep,row);save_cases(f.OUT/"cases"/f"final_{cid}_seed{seed}.npz",cases)
    final_rows.append(row);daily_all+=daily;completion.append({"candidate":cid,"stage":"F50","seed":seed,"source":source,"epochs":q["last_epoch"],"updates":q["updates"],"skips":q["skips"]});f.atomic_json(f.OUT/"progress.json",{"pid":os.getpid(),"stage":"final","config":cid,"seed":seed,"completed_runs":len(final_rows),"total_runs":len(final_cfg)*3,"elapsed_seconds":time.perf_counter()-started});del m
   del cache;torch.cuda.empty_cache();gc.collect()
  means,pick=select_final(final_rows);base=next(r for r in means if r["candidate"]=="I_80_0__R");alt=min(means,key=lambda r:r["cd_joint_per_day"])
  selection={"status":"completed_and_stopped","screen_smooth_candidate":cand["candidate"],"final_configurations":["__".join(x) for x in final_cfg],"recommendation":pick["candidate"],"alternative_lowest_joint":alt["candidate"],"baseline":"I_80_0__R","near_accuracy_tolerance":"1% of abs minimum","limits":"2022 validation-selected; C+D 36 events; not independent test; Z datum pending"};f.atomic_json(f.OUT/"selection.json",selection)
  # 2x2 effect table.
  interactions=[]
  for metric in ("cd_joint_per_day","ball20","v50","layer_tv"):
   vals={r["candidate"]:r[metric] for r in means};a=f"{istar}__{qstar}";b=f"{istar}__R";c=f"I_80_0__{qstar}";d="I_80_0__R";interactions.append({"metric":metric,"Istar_Qstar":vals[a],"Istar_R":vals[b],"I80_Qstar":vals[c],"I80_R":vals[d],"input_effect_at_Q":vals[a]-vals[c],"input_effect_at_R":vals[b]-vals[d],"target_effect_at_Istar":vals[a]-vals[b],"target_effect_at_I80":vals[c]-vals[d],"interaction":vals[a]-vals[b]-vals[c]+vals[d]})
  f.write_csv(f.OUT/"screen_matrix.csv",screen);f.write_csv(f.OUT/"screen_learning_curves.csv",curves);f.write_csv(f.OUT/"finalists_by_seed.csv",final_rows);f.write_csv(f.OUT/"finalists_mean.csv",means);f.write_csv(f.OUT/"interaction_comparison.csv",interactions);f.write_csv(f.OUT/"daily_metrics.csv",daily_all);f.write_csv(f.OUT/"completion_matrix.csv",completion)
  # 图：40格共同joint/ball20和F取舍。
  font=Path(r"C:\Windows\Fonts\msyh.ttc");
  if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
  (f.OUT/"figures").mkdir(exist_ok=True)
  for key,title in (("cd_joint_per_day","C+D共同原始验证joint/日（低好）"),("ball20","20m球并集概率质量（高好）")):
   a=np.array([[next(r[key] for r in screen if r["input"]==i and r["target"]==t) for t in f.TARGETS] for i in f.INPUTS]);fig,ax=plt.subplots(figsize=(9,7));im=ax.imshow(a,aspect="auto",cmap="viridis_r" if key=="cd_joint_per_day" else "viridis");ax.set_xticks(range(5),f.TARGETS,rotation=30);ax.set_yticks(range(8),f.INPUTS);ax.set_title(title+"｜seed42恰好20轮");fig.colorbar(im);fig.tight_layout();fig.savefig(f.OUT/"figures"/f"screen_{key}.png",dpi=180);fig.savefig(f.OUT/"figures"/f"screen_{key}.pdf");plt.close(fig)
  fig,ax=plt.subplots(figsize=(8,6));
  for r in means:ax.errorbar(r["cd_joint_per_day"],r["ball20"],xerr=r["cd_joint_per_day_std"],yerr=r["ball20_std"],fmt="o");ax.annotate(r["candidate"],(r["cd_joint_per_day"],r["ball20"]),fontsize=7)
  ax.set_xlabel("C+D joint/日（低好）");ax.set_ylabel("20m近点质量（高好）");ax.set_title("F阶段三种子精度—集中度权衡");fig.tight_layout();fig.savefig(f.OUT/"figures/final_tradeoff.png",dpi=180);fig.savefig(f.OUT/"figures/final_tradeoff.pdf");plt.close(fig)
  comp={"status":"completed_and_stopped","screen_cells":40,"screen_epochs":sum(r["epochs"] for r in completion if r["stage"]=="S20"),"final_configs":len(final_cfg),"final_runs":len(final_rows),"actual_initializations":sum(r["source"]=="new" for r in completion),"continuations":sum(r["source"]=="continued" for r in completion),"effective_updates":sum(r["updates"] for r in completion),"amp_skips":sum(r["skips"] for r in completion),"elapsed_seconds":time.perf_counter()-started,"benchmark":bench,"selection":selection};f.atomic_json(f.OUT/"completion.json",comp)
  (f.OUT/"README_中文.md").write_text(f"# 输入×监督带宽交叉实验\n\n40格seed42均完成20轮。平滑监督候选为 **{cand['candidate']}**；F阶段推荐 **{pick['candidate']}**，最低共同C+D损失配置为 **{alt['candidate']}**，基准为 I_80_0__R。选择仅基于2022验证期36个C+D事件，不是独立测试证明；20轮未入围不代表充分训练后永久较差。高斯监督作用于A/B/C/D全部四能级，守恒且无背景；输入正带宽仍含既有1%面积背景。V50仅为集中度代理，参考层不是三维真实地质，Z绝对基准pending。\n",encoding="utf8");print("completed_and_stopped",selection,flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only)