"""Read-only recovery delivery for decoder_mid_bandwidth_comparison_v1."""
from __future__ import annotations
import csv,json,os,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1"
NARROW=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt"
ATTEMPT=BASE/"finalize_attempt.json";SUMMARY=BASE/"finalize_summary.json"
GROUPS=(("G_2p5_1p25",2.5,1.25),("G_5_2p5",5.,2.5),("G_5_5",5.,5.),("G_10_2p5",10.,2.5),("G_10_5",10.,5.))

def atomic(path,obj):
 q=path.with_suffix(path.suffix+".tmp");q.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8");q.replace(path)
def write_csv(path,rows):
 with path.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def child():
 sys.path.insert(0,str(ROOT/"src"))
 import numpy as np,torch
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from fouryear_data import build_data
 from run_fouryear_threeview import z_geometry
 from run_fouryear_xyz_projection import dense_prob
 from label_bandwidth_decoder_fit_once import Cache,copy_state
 from label_bandwidth_mid_comparison import GaussianTargets,common_metrics,model_for
 from mining_features import build as mining_build
 start=time.perf_counter();artifacts=[];four={};states={}
 try:
  # Validate all frozen products before inference. Optimizer payloads are never loaded or used.
  for name,_,_ in GROUPS[1:]:
   rp=BASE/f"result_{name}.json";dp=BASE/f"diagnostic_{name}.pt"
   missing=[str(p) for p in (rp,dp) if not p.is_file()]
   if missing:raise FileNotFoundError("missing frozen product(s): "+", ".join(missing))
   r=json.loads(rp.read_text(encoding="utf8"))
   if r.get("group")!=name:raise RuntimeError(f"group mismatch in {rp}: {r.get('group')}")
   d=torch.load(dp,map_location="cpu",weights_only=False)
   if d.get("group")!=name or d.get("successful_updates")!=1000 or 1000 not in d.get("states",{}):raise RuntimeError(f"invalid 1000-step diagnostic: {dp}")
   four[name]=r;states[name]=d["states"][1000]
  proto=json.loads((BASE/"protocol.json").read_text(encoding="utf8"));nproto=json.loads((NARROW/"protocol.json").read_text(encoding="utf8"));nmetrics=json.loads((NARROW/"metrics.json").read_text(encoding="utf8"));nd=torch.load(NARROW/"diagnostic.pt",map_location="cpu",weights_only=False)
  if nd.get("successful_updates")!=1000 or 1000 not in nd.get("states",{}):raise RuntimeError("invalid narrow 1000-step diagnostic")
  states["G_2p5_1p25"]=nd["states"][1000]
  data=build_data();ze,thick,_,_,agg=z_geometry(data);daystr=np.asarray(data.days,dtype=str);ids=[]
  for date in nproto["dates"]:
   hit=np.flatnonzero(daystr==date)
   if len(hit)!=1:raise RuntimeError(f"date identity mismatch: {date}")
   ids.append(int(hit[0]))
  dev=torch.device("cuda");cache=Cache(data,ids,ze,dev);mf,_,_=mining_build(data.days,data.splits["train"]);mine_np=mf[ids].astype(np.float32);mining=torch.from_numpy(mine_np).to(dev)
  import hashlib
  if data.metadata["source_sha256"]!=nproto["source_sha256"] or cache.input_sha!=nproto["input_sha256"] or hashlib.sha256(mine_np.tobytes()).hexdigest()!=nproto["mining_sha256"]:raise RuntimeError("frozen identity mismatch")
  means=data.counts.sum((2,3),dtype=np.float64)[np.asarray(data.splits["train"],int)].mean(0)
  # The only nine-day evaluation in recovery: narrow common metrics under inference mode.
  narrow_model=model_for(data,ze,thick,agg,means,dev);narrow_model.load_state_dict(states["G_2p5_1p25"],strict=True);narrow_target=GaussianTargets(data,ze,2.5,1.25)
  with torch.inference_mode():ncommon=common_metrics(narrow_model,narrow_target,cache,mining,data,ze,ids)
  nbasic=nmetrics["metrics"][-1];nresult={"group":"G_2p5_1p25","sigma_xy_m":2.5,"sigma_z_m":1.25,"reused":True,"training_metrics_source":str(NARROW/"metrics.json"),"basic":nbasic,"common":ncommon,"finalize_optimizer_steps":0}
  atomic(BASE/"result_G_2p5_1p25.json",nresult);artifacts.append("result_G_2p5_1p25.json")
  # BOM-safe Stage-A evidence, preserving source values exactly.
  with (ROOT/"gaussian_reconstruction_basis/candidate_summary.csv").open(encoding="utf-8-sig",newline="") as f:
   reader=csv.DictReader(f);required={"method","sigma_xy_m","sigma_z_m"}
   if not required.issubset(reader.fieldnames or []):raise RuntimeError(f"candidate_summary fields missing: {sorted(required-set(reader.fieldnames or []))}")
   source_rows=list(reader)
  wanted={(x,y) for _,x,y in GROUPS};evidence=[r for r in source_rows if r["method"]=="G" and (float(r["sigma_xy_m"]),float(r["sigma_z_m"])) in wanted]
  counts={(float(r["sigma_xy_m"]),float(r["sigma_z_m"])):0 for r in evidence}
  for r in evidence:counts[(float(r["sigma_xy_m"]),float(r["sigma_z_m"]))]+=1
  if set(counts)!=wanted or any(v!=1 for v in counts.values()):raise RuntimeError(f"candidate evidence cardinality mismatch: {counts}")
  write_csv(BASE/"label_evidence.csv",evidence);artifacts.append("label_evidence.csv")
  # Four new groups are copied directly from their frozen JSON; only narrow was evaluated above.
  results=[nresult]+[four[name] for name,_,_ in GROUPS[1:]];comparison=[]
  for r in results:
   b=r["basic"];cm=r["common"];c=cm["CD"]
   comparison.append({"group":r["group"],"sigma_xy_m":r["sigma_xy_m"],"sigma_z_m":r["sigma_z_m"],"evidence_scope":"9 training days; Stage-A label evidence separately covers 194 event-days/552 events","count_mae_C":b["count_mae_C"],"count_mae_D":b["count_mae_D"],"count_mae_CD":b["count_mae_CD"],"count_relative_mae_CD":b["count_relative_mae_CD"],"own_label_KL_not_for_cross_bandwidth_selection":b["true_KL_CE_minus_H"],"raw_event_nll_C":cm["C"]["raw_event_nll"],"raw_event_nll_D":cm["D"]["raw_event_nll"],"raw_event_nll_CD":c["raw_event_nll"],"peak_tp":cm["peak_tp"],"peak_fp":cm["peak_fp"],"peak_fn":cm["peak_fn"],"peak_f1":cm["peak_f1"],"matched_distance_median_m":cm["matched_distance_median_m"],"matched_distances_m_json":json.dumps(cm["matched_distances_m"]),"pred_mass_ball10_C":cm["C"]["pred_mass_ball10"],"pred_mass_ball10_D":cm["D"]["pred_mass_ball10"],"pred_mass_ball10_CD":c["pred_mass_ball10"],"pred_mass_ball20_C":cm["C"]["pred_mass_ball20"],"pred_mass_ball20_D":cm["D"]["pred_mass_ball20"],"pred_mass_ball20_CD":c["pred_mass_ball20"],"label_mass_ball10_C":cm["C"]["label_mass_ball10"],"label_mass_ball10_D":cm["D"]["label_mass_ball10"],"label_mass_ball10_CD":c["label_mass_ball10"],"label_mass_ball20_C":cm["C"]["label_mass_ball20"],"label_mass_ball20_D":cm["D"]["label_mass_ball20"],"label_mass_ball20_CD":c["label_mass_ball20"]})
  write_csv(BASE/"comparison.csv",comparison);artifacts.append("comparison.csv")
  # Write conclusions before plotting so a plotting failure cannot discard numeric delivery.
  by={r["group"]:r for r in comparison};best_nll=min(comparison,key=lambda r:r["raw_event_nll_CD"]);best_count=min(comparison,key=lambda r:r["count_relative_mae_CD"]);best_f1=max(comparison,key=lambda r:r["peak_f1"])
  conclusion=("# 中间监督带宽只读恢复结论\n\n"
   "本表比较仅为9个训练日（1个C、8个D）的拟合诊断，不是未来预测或最终带宽选择。四个新增组的数值直接复用已保存结果；窄组仅由既有1000步权重补做一次同口径无梯度共同评价。收尾阶段优化器更新为0。\n\n"
   f"共同原始事件NLL最低为 **{best_nll['group']}**（{best_nll['raw_event_nll_CD']:.6f}）；次数相对MAE最低为 **{best_count['group']}**（{best_count['count_relative_mae_CD']:.6f}）；峰F1最高为 **{best_f1['group']}**（{best_f1['peak_f1']:.6f}）。这些最优项并不由同一组全面占据，且所有组峰F1仍很低，因此不能宣布已找到全面最优带宽。\n\n"
   "新增组中，5/2.5m在次数、共同原始点NLL和10m集中度上更好；5/5m的误峰数较少、峰F1更高；10m横向带宽未显示定位优势。各自标签KL仅说明对各自监督标签的拟合程度，不用于跨带宽直接选优。阶段A标签证据覆盖194事件日/552事件；普通G不严格守层，较大sigmaZ有更明显跨层扩散。后续如开展验证，应优先比较5/2.5m与5/5m，但本轮不启动验证或B1。\n")
  (BASE/"结论_中文.md").write_text(conclusion,encoding="utf8");artifacts.append("结论_中文.md")
  # One inference for the fixed case per group; full-domain projections, common projection-wise scales.
  case=int(np.flatnonzero(daystr=="2020-04-15")[0]);events=[e for e in data.events[case] if e[0] in (2,3)];labels={};fits={}
  for name,sx,sz in GROUPS:
   model=narrow_model if name=="G_2p5_1p25" else model_for(data,ze,thick,agg,means,dev)
   if name!="G_2p5_1p25":model.load_state_dict(states[name],strict=True)
   target=narrow_target if name=="G_2p5_1p25" else GaussianTargets(data,ze,sx,sz)
   with torch.inference_mode():
    mu,lxy,lrz=model(*cache.batch([case],mining));_,p=dense_prob(mu,lxy,lrz)
   q=sum(target.aggregate([case]).values());fit=float(mu[0,2])*p[0,2].cpu().numpy()+float(mu[0,3])*p[0,3].cpu().numpy();labels[name]=q;fits[name]=fit
  xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2
  bounds=(max(data.x_edges[0],min(e[6] for e in events)-30),min(data.x_edges[-1],max(e[6] for e in events)+30),max(data.y_edges[0],min(e[7] for e in events)-30),min(data.y_edges[-1],max(e[7] for e in events)+30),max(ze[0],min(e[8] for e in events)-30),min(ze[-1],max(e[8] for e in events)+30));xmin,xmax,ymin,ymax,zmin,zmax=bounds
  ix=np.flatnonzero((xc>=xmin)&(xc<=xmax));iy=np.flatnonzero((yc>=ymin)&(yc<=ymax));iz=np.flatnonzero((zc>=zmin)&(zc<=zmax))
  def projected(field):return (field.sum(0),field.sum(1),field.sum(2))
  lp={k:projected(v) for k,v in labels.items()};fp={k:projected(v) for k,v in fits.items()};vmax=[max(float(v[r].max()) for d in (lp,fp) for v in d.values()) for r in range(3)]
  def draw(fields,projs,path,title):
   fig,axes=plt.subplots(3,5,figsize=(20,11),constrained_layout=True)
   for col,(name,field) in enumerate(fields.items()):
    outside=1-float(field[np.ix_(iz,iy,ix)].sum())/max(1e-30,float(field.sum()));views=((data.x_edges[ix[0]:ix[-1]+2],data.y_edges[iy[0]:iy[-1]+2],projs[name][0][iy[0]:iy[-1]+1,ix[0]:ix[-1]+1],6,7,"X (m)","Y (m)","XY"),(data.x_edges[ix[0]:ix[-1]+2],ze[iz[0]:iz[-1]+2],projs[name][1][iz[0]:iz[-1]+1,ix[0]:ix[-1]+1],6,8,"X (m)","Z (m)","XZ"),(data.y_edges[iy[0]:iy[-1]+2],ze[iz[0]:iz[-1]+2],projs[name][2][iz[0]:iz[-1]+1,iy[0]:iy[-1]+1],7,8,"Y (m)","Z (m)","YZ"))
    for row,(xe,ye,z,xi,yi,xlab,ylab,label) in enumerate(views):
     im=axes[row,col].pcolormesh(xe,ye,z,shading="flat",vmin=0,vmax=vmax[row],cmap="viridis");axes[row,col].scatter([e[xi] for e in events],[e[yi] for e in events],s=13,facecolors="none",edgecolors="red",linewidths=.8);axes[row,col].set(xlabel=xlab,ylabel=ylab,aspect="equal");axes[row,col].set_title(f"{name} {label}\n3D box outside={outside:.3f}",fontsize=9)
   for row in range(3):fig.colorbar(axes[row,-1].collections[0],ax=axes[row,:].tolist(),label="count / projected cell",shrink=.8)
   fig.suptitle(title+f"\nwindow X[{xmin:.1f},{xmax:.1f}] Y[{ymin:.1f},{ymax:.1f}] Z[{zmin:.1f},{zmax:.1f}] m; red circles=true events",fontsize=12);fig.savefig(path,dpi=160,facecolor="white");plt.close(fig)
  try:
   draw(labels,lp,BASE/"labels_2020-04-15.png","Five labels: full-domain projection, fixed local display");artifacts.append("labels_2020-04-15.png")
   draw(fits,fp,BASE/"fits_2020-04-15.png","Five fitted fields: full-domain projection, fixed local display");artifacts.append("fits_2020-04-15.png")
  except Exception:
   atomic(BASE/"plot_error.json",{"traceback":traceback.format_exc(),"finalize_optimizer_steps":0});raise
  summary={"task_id":"mid_bandwidth_finalize_only","status":"completed_and_stopped","artifacts":artifacts,"original_training_updates":4000,"finalize_optimizer_steps":0,"narrow_common_evaluations":1,"new_group_reevaluations":0,"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False,"original_attempt_preserved":True,"original_failure_preserved":True};atomic(SUMMARY,summary);print(json.dumps(summary,ensure_ascii=False,indent=2));return 0
 except Exception:
  summary={"task_id":"mid_bandwidth_finalize_only","status":"failed_and_stopped","artifacts":artifacts,"original_training_updates":4000,"finalize_optimizer_steps":0,"traceback":traceback.format_exc(),"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False,"original_attempt_preserved":True,"original_failure_preserved":True};atomic(SUMMARY,summary);print(json.dumps(summary,ensure_ascii=False,indent=2));return 1

def launch():
 BASE.mkdir(parents=True,exist_ok=True);record={"task_id":"mid_bandwidth_finalize_only","status":"starting","timeout_seconds":180,"finalize_optimizer_steps":0,"formal_B1_started":False}
 try:
  with ATTEMPT.open("x",encoding="utf8") as f:json.dump(record,f,ensure_ascii=False,indent=2)
 except FileExistsError:print("Finalize attempt exists; not restarting.");print(ATTEMPT.read_text(encoding="utf8"));return 0
 start=time.perf_counter();env=os.environ.copy();env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1");so=BASE/"finalize_stdout.log";se=BASE/"finalize_stderr.log"
 try:
  with so.open("w",encoding="utf8") as a,se.open("w",encoding="utf8") as b:p=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--child"],cwd=ROOT,env=env,shell=False,stdout=a,stderr=b,timeout=180,check=False)
  record.update(returncode=p.returncode,status="completed" if p.returncode==0 else "child_failed",stdout=str(so),stderr=str(se))
 except subprocess.TimeoutExpired as e:record.update(status="timeout",error=str(e))
 except Exception:record.update(status="launcher_failed",traceback=traceback.format_exc())
 if SUMMARY.exists():record["result"]=json.loads(SUMMARY.read_text(encoding="utf8"))
 record["elapsed_seconds"]=time.perf_counter()-start;atomic(ATTEMPT,record);print(json.dumps(record,ensure_ascii=False,indent=2));return 0 if record["status"]=="completed" else 1

if __name__=="__main__":raise SystemExit(child() if "--child" in sys.argv else launch())