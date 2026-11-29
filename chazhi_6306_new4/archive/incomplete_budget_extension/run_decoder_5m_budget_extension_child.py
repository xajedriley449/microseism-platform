"""Resume only G_5_2p5 from its saved 1000-update model and Adam state."""
from __future__ import annotations
import csv, hashlib, json, os, random, time, traceback
from pathlib import Path
import numpy as np, torch
from fouryear_data import build_data
from run_fouryear_threeview import z_geometry
from run_fouryear_xyz_projection import dense_prob
from label_bandwidth_stage_b import state_hash, lock_gpu, peaks, match_points
from label_bandwidth_mid_comparison import GaussianTargets, model_for, ball_mask
from label_bandwidth_decoder_fit_once import Cache, copy_state, truth_counts
from mining_features import build as mining_build

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1"
ATTR=ROOT/"results/label_bandwidth_stage_b/decoder_5m_error_attribution_v1"
OUT=ROOT/"results/label_bandwidth_stage_b/decoder_5m_budget_extension_v1"
CHECKPOINT=OLD/"diagnostic_G_5_2p5.pt"
TASK="decoder_5m_budget_extension_once"
DATES=["2020-03-13","2020-03-17","2020-03-23","2020-03-29","2020-04-06","2020-04-09","2020-04-15","2020-04-17","2020-02-23"]
NODES=(2000,3000,5000)

def atomic(p,x):
 q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 if rows:
  with p.open("w",encoding="utf-8-sig",newline="") as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed():
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def ent(a):
 a=np.asarray(a,np.float64);a=a[a>0];return float(-(a*np.log(a)).sum())

def evaluate_once(model,cache,mining,target,data,ze,ids,step,start):
 """All node metrics from exactly one forward for each of the frozen nine days."""
 model.eval();truth=truth_counts(data,ids);rows=[];tp=fp=fn=0;dist=[]
 total={"xyce":0.,"xyh":0.,"zce":0.,"zh":0.,"nllxy":0.,"nllz":0.,"w":0.}
 balls={r:{"p":0.,"q":0.,"events":0} for r in (10,20)};forwards=0
 with torch.inference_mode():
  for b,i in enumerate(ids):
   if time.perf_counter()-start>=880:raise TimeoutError(f"soft time budget during step {step} evaluation")
   mu,lxy,lrz=model(*cache.batch([i],mining));forwards+=1;mu,p=dense_prob(mu,lxy,lrz);m=mu[0].float().cpu().numpy();pp=p[0].float().cpu().numpy()
   ev=[e for e in data.events[i] if e[0] in (2,3)];pred=peaks(m[2]*pp[2]+m[3]*pp[3],data.x_edges,data.y_edges,ze);matches=match_points(ev,pred,10.);dtp=len(matches);dfp=len(pred)-dtp;dfn=len(ev)-dtp;tp+=dtp;fp+=dfp;fn+=dfn;dist += [x[2] for x in matches]
   row={"step":step,"reference_step":1000,"date":str(data.days[i]),"N_C":float(truth[b,2]),"N_D":float(truth[b,3]),"N_CD":float(truth[b,2:].sum()),"mu_C":float(m[2]),"mu_D":float(m[3]),"mu_CD":float(m[2:].sum()),"abs_error_C":abs(float(m[2])-truth[b,2]),"abs_error_D":abs(float(m[3])-truth[b,3]),"abs_error_CD":abs(float(m[2:].sum())-truth[b,2:].sum()),"zero_CD_day":not ev,"zero_day_predicted_total":float(m[2:].sum()) if not ev else None,"peak_tp":dtp,"peak_fp":dfp,"peak_fn":dfn,"peak_f1":2*dtp/max(1,2*dtp+dfp+dfn),"matched_distance_median_m":float(np.median([x[2] for x in matches])) if matches else None,"KL_XY":None,"KL_Z_given_XY":None,"spatial_KL_sum":None}
   part={"xyce":0.,"xyh":0.,"zce":0.,"zh":0.,"w":0.};qs=target.aggregate([i])
   for g in (2,3):
    ge=[e for e in ev if e[0]==g];w=sum(float(e[4]) for e in ge)
    if not ge:continue
    q=qs[(i,g)]/w;qxy=q.sum(0);xyce=float(-(qxy*lxy[0,g].float().cpu().numpy()).sum());xyh=ent(qxy);zce=float(-(q*lrz[0,g].float().cpu().numpy()).sum());zh=ent(q)-xyh
    vals={"xyce":xyce,"xyh":xyh,"zce":zce,"zh":zh}
    for k,v in vals.items():total[k]+=w*v;part[k]+=w*v
    total["w"]+=w;part["w"]+=w;total["nllxy"]+=sum(-float(e[4])*float(lxy[0,g,e[2],e[3]]) for e in ge);total["nllz"]+=sum(-float(e[4])*float(lrz[0,g,e[1],e[2],e[3]]) for e in ge)
    for r in (10,20):
     mask=ball_mask(data,ze,ge,r);balls[r]["p"]+=len(ge)*float(pp[g][mask].sum());balls[r]["q"]+=len(ge)*float(q[mask].sum());balls[r]["events"]+=len(ge)
   if part["w"]:
    row["KL_XY"]=(part["xyce"]-part["xyh"])/part["w"];row["KL_Z_given_XY"]=(part["zce"]-part["zh"])/part["w"];row["spatial_KL_sum"]=row["KL_XY"]+row["KL_Z_given_XY"]
   rows.append(row)
 w=max(1.,total["w"]);klxy=(total["xyce"]-total["xyh"])/w;klz=(total["zce"]-total["zh"])/w;mae=lambda k:float(np.mean([r[k] for r in rows]));meanN=float(np.mean([r["N_CD"] for r in rows]));ne=max(1,balls[10]["events"])
 metric={"step":step,"reference_step":1000,"forward_calls":forwards,"count_mae_C":mae("abs_error_C"),"count_mae_D":mae("abs_error_D"),"count_mae_CD":mae("abs_error_CD"),"count_relative_mae_CD":mae("abs_error_CD")/max(1.,meanN),"zero_day_predicted_total":sum(r["mu_CD"] for r in rows if r["zero_CD_day"]),"event_weighted_CE":(total["xyce"]+total["zce"])/w,"label_entropy_H":(total["xyh"]+total["zh"])/w,"true_KL_CE_minus_H":klxy+klz,"KL_XY":klxy,"KL_Z_given_XY":klz,"raw_event_NLL_XY":total["nllxy"]/w,"raw_event_NLL_Z_given_XY":total["nllz"]/w,"raw_event_NLL_sum":(total["nllxy"]+total["nllz"])/w,"peak_tp":tp,"peak_fp":fp,"peak_fn":fn,"peak_f1":2*tp/max(1,2*tp+fp+fn),"matched_distance_median_m":float(np.median(dist)) if dist else None,"pred_mass_ball10":balls[10]["p"]/ne,"pred_mass_ball20":balls[20]["p"]/ne,"label_mass_ball10":balls[10]["q"]/ne,"label_mass_ball20":balls[20]["q"]/ne}
 return metric,rows

def run():
 start=time.perf_counter();updated=0;completed=[];metrics=[];daily=[];trace=[]
 try:
  gpu=lock_gpu();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision("highest");seed()
  oldproto=json.loads((OLD/"protocol.json").read_text(encoding="utf8")); ck=torch.load(CHECKPOINT,map_location="cpu",weights_only=False)
  if ck.get("group")!="G_5_2p5" or ck.get("successful_updates")!=1000 or 1000 not in ck.get("states",{}):raise RuntimeError("checkpoint identity/step mismatch")
  if not isinstance(ck.get("optimizer"),dict) or len(ck["optimizer"].get("state",{}))==0:raise RuntimeError("checkpoint Adam state missing")
  if ck.get("task_id")!="decoder_mid_bandwidth_comparison_v1":raise RuntimeError("checkpoint task mismatch")
  optsteps={int(v["step"].item()) for v in ck["optimizer"]["state"].values() if "step" in v}
  if optsteps!={1000}:raise RuntimeError(f"optimizer step mismatch: {optsteps}")
  data=build_data();ze,thick,_,_,agg=z_geometry(data);daystr=np.asarray(data.days,dtype=str);ids=[]
  for d in DATES:
   idx=np.flatnonzero(daystr==d)
   if len(idx)!=1:raise RuntimeError(f"date mismatch: {d}")
   ids.append(int(idx[0]))
  dev=torch.device("cuda");cache=Cache(data,ids,ze,dev)
  if cache.input_sha!=oldproto["input_sha256"] or data.metadata["source_sha256"]!=oldproto["source_sha256"]:raise RuntimeError("frozen source/input hash mismatch")
  mf,_,mmeta=mining_build(data.days,data.splits["train"]);mine_np=mf[ids].astype(np.float32);mh=hashlib.sha256(mine_np.tobytes()).hexdigest()
  if mh!=oldproto["mining_sha256"]:raise RuntimeError("frozen mining hash mismatch")
  mining=torch.from_numpy(mine_np).to(dev);daily_counts=data.counts.sum((2,3),dtype=np.float64);means=daily_counts[np.asarray(data.splits["train"],int)].mean(0)
  model=model_for(data,ze,thick,agg,means,dev);model.load_state_dict(ck["states"][1000],strict=True)
  opt=torch.optim.Adam(model.parameters(),lr=.001);opt.load_state_dict(ck["optimizer"])
  if any(abs(float(g["lr"])-.001)>1e-12 for g in opt.param_groups):raise RuntimeError("restored Adam lr mismatch")
  if len(opt.state)!=len(list(model.parameters())):raise RuntimeError("restored Adam state incomplete")
  target=GaussianTargets(data,ze,5.,2.5)
  protocol={"task_id":TASK,"group":"G_5_2p5","dates":DATES,"start_step":1000,"max_added_updates":4000,"max_total_updates":5000,"nodes":list(NODES),"target":{"sigmaXY_m":5.0,"sigmaZ_m":2.5},"optimizer":"restored Adam lr=.001 clip_grad_norm=5","microbatch":3,"effective_batch":9,"precision":"FP32; AMP/TF32 disabled; input quantised FP16 then promoted","source_sha256":data.metadata["source_sha256"],"input_sha256":cache.input_sha,"mining_sha256":mh,"checkpoint":"mid_bandwidth_comparison_v1/diagnostic_G_5_2p5.pt","checkpoint_state_sha256":state_hash(ck["states"][1000]),"restored_optimizer_steps":sorted(optsteps),"gpu":gpu,"formal_B1_started":False}
  atomic(OUT/"protocol.json",protocol)
  with (OUT/"training_curve.csv").open("w",encoding="utf-8-sig",newline="") as f:
   fields=["step","added_updates","count_loss","space_CE_loss","total_loss","preclip_grad_norm","elapsed_seconds"];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();f.flush()
   for step in range(1001,5001):
    if time.perf_counter()-start>=880:raise TimeoutError(f"soft time budget at total step {step-1}")
    model.train();opt.zero_grad(set_to_none=True);cl=sl=0.
    for j in range(0,9,3):
     ii=ids[j:j+3];mu,lxy,lrz=model(*cache.batch(ii,mining));c,s,_=target.loss(mu,lxy,lrz,ii,"G_5_2p5");lc=c[:,2:].sum()/9;ls=s[:,2:].sum()/9;loss=lc+ls
     if not torch.isfinite(loss):raise FloatingPointError(f"nonfinite loss at total step {step}")
     loss.backward();cl+=float(lc);sl+=float(ls)
    pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
    if not np.isfinite(pre) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError(f"nonfinite gradient at total step {step}")
    opt.step();updated+=1
    if updated%200==0:
     row={"step":step,"added_updates":updated,"count_loss":cl,"space_CE_loss":sl,"total_loss":cl+sl,"preclip_grad_norm":pre,"elapsed_seconds":time.perf_counter()-start};writer.writerow(row);f.flush();os.fsync(f.fileno());trace.append(row)
     atomic(OUT/"progress.json",{"task_id":TASK,"stage":"training","successful_updates_added":updated,"total_step":step,"elapsed_seconds":row["elapsed_seconds"],"formal_B1_started":False})
    if step in NODES:
     # Persist model and optimizer before evaluation so timeout/failure retains the node state.
     torch.save({"diagnostic_only":True,"task_id":TASK,"group":"G_5_2p5","total_step":step,"states":{step:copy_state(model)},"optimizer":opt.state_dict(),"successful_updates":step,"formal_B1_started":False},OUT/f"diagnostic_step{step}.pt")
     metric,days=evaluate_once(model,cache,mining,target,data,ze,ids,step,start)
     ref_kl=float(json.loads((ATTR/"summary.json").read_text(encoding="utf8"))["spatial_KL_sum"]);metric["relative_KL_drop_from_step1000"]=1-metric["true_KL_CE_minus_H"]/ref_kl;metrics.append(metric)
     daily.extend(days);write_csv(OUT/"metrics_by_step.csv",metrics);write_csv(OUT/"daily_metrics.csv",daily);completed.append(step)
     atomic(OUT/"progress.json",{"task_id":TASK,"stage":"evaluated","completed_nodes":completed,"successful_updates_added":updated,"total_step":step,"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False})
     if step==5000:break
  # Reference values are imported from the already completed attribution result; no step-1000 reevaluation.
  ref=json.loads((ATTR/"summary.json").read_text(encoding="utf8"))
  summary={"task_id":TASK,"status":"completed_and_stopped","successful_updates_added":updated,"total_step":1000+updated,"completed_nodes":completed,"elapsed_seconds":time.perf_counter()-start,"returncode":0,"formal_B1_started":False,"step1000_reference_source":str(ATTR/"summary.json"),"step1000_reference":ref,"metrics":metrics}
  atomic(OUT/"summary.json",summary)
  # One progress figure from persisted measurements only.
  try:
   import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
   xs=[1000]+[m["step"] for m in metrics];base=json.loads((OLD/"result_G_5_2p5.json").read_text(encoding="utf8"))["basic"]
   ys=[base["true_KL_CE_minus_H"]]+[m["true_KL_CE_minus_H"] for m in metrics]
   fig,ax=plt.subplots(figsize=(8,4));ax.plot(xs,ys,marker="o");ax.set(xlabel="累计更新步数",ylabel="固定标签 KL",title="G_5_2p5 预算续训（训练九日诊断）");fig.tight_layout();fig.savefig(OUT/"fit_progress.png",dpi=160);plt.close(fig)
  except Exception:atomic(OUT/"plot_error.json",{"traceback":traceback.format_exc()})
  last=metrics[-1];verdict="5000步内仍未充分拟合" if last["step"]==5000 and (last["peak_fp"] or last["peak_fn"]) else "按已完成节点如实停止"
  lines=["# G_5_2p5 续训预算检验","","本轮仅恢复原1000步模型及Adam状态；模型、输入、带宽、损失、学习率、九日样本及峰规则未变。","","|累计步数|空间KL|次数MAE(C+D)|峰TP/FP/FN|10m/20m质量|","|---:|---:|---:|---:|---:|"]+[f'|{m["step"]}|{m["true_KL_CE_minus_H"]:.6f}|{m["count_mae_CD"]:.6f}|{m["peak_tp"]}/{m["peak_fp"]}/{m["peak_fn"]}|{m["pred_mass_ball10"]:.6f}/{m["pred_mass_ball20"]:.6f}|' for m in metrics]+["",f"结论：{verdict}。三个原漏检日及其余六日的变化完整保存在 `daily_metrics.csv`，未按结果改阈值或隐去退化节点。","九日均为训练样本，不能据此声称未来预测能力或最终最优设置。正式B1未启动。"]
  (OUT/"结论_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8")
  atomic(OUT/"progress.json",summary)
  return 0
 except Exception:
  status="timeout_and_stopped" if isinstance(__import__('sys').exc_info()[1],TimeoutError) else "failed_and_stopped";record={"task_id":TASK,"status":status,"successful_updates_added":updated,"total_step":1000+updated,"completed_nodes":completed,"elapsed_seconds":time.perf_counter()-start,"returncode":124 if status.startswith("timeout") else 1,"metrics":metrics,"traceback":traceback.format_exc(),"formal_B1_started":False};atomic(OUT/"failure.json",record);atomic(OUT/"summary.json",record);raise

if __name__=="__main__":
 OUT.mkdir(parents=True,exist_ok=True);raise SystemExit(run())