"""Controlled nine-day comparison for 20/40/80 m XY Gaussian supervision."""
from __future__ import annotations
import csv,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import z_geometry
from run_fouryear_xyz_projection import dense_prob
from label_bandwidth_stage_b import peaks,match_points,state_hash,lock_gpu
from label_bandwidth_decoder_fit_once import Cache,evaluate,copy_state
from label_bandwidth_mid_comparison import GaussianTargets,common_metrics,model_for
from mining_features import build as mining_build

ROOT=Path(__file__).resolve().parents[1];MID=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1";NARROW=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt";OUT=ROOT/"results/label_bandwidth_stage_b/wide_bandwidth_comparison_v1";TASK="decoder_wide_bandwidth_comparison_v1"
OLD=(("G_5_5",5.,5.),("G_10_5",10.,5.));NEW=(("G_20_5",20.,5.),("G_40_5",40.,5.),("G_80_5",80.,5.));ALL=OLD+NEW
def atomic(p,x):q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def write_csv(p,rows):
 with p.open("w",encoding="utf-8-sig",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed():random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def label_audit(data,ze,ids):
 rows=[];vectors={};max_daily=0.
 for name,sx,sz in ALL:
  target=GaussianTargets(data,ze,sx,sz);finite=nonnegative=True;max_axis=0.;max_day=0.
  for i in ids:
   qs=target.aggregate([i])
   for g in (2,3):
    n=sum(float(e[4]) for e in data.events[i] if e[0]==g);q=qs.get((i,g));total=0. if q is None else float(q.sum());max_day=max(max_day,abs(total-n))
   for e in data.events[i]:
    if e[0] in (2,3):
     axes=target.axes(e);finite&=all(np.isfinite(a).all() for a in axes);nonnegative&=all((a>=0).all() for a in axes);max_axis=max(max_axis,max(abs(float(a.sum())-1) for a in axes))
  e=next(e for i in ids for e in data.events[i] if e[0] in (2,3));vectors[name]=np.concatenate(target.axes(e));rows.append({"group":name,"sigma_xy_m":sx,"sigma_z_m":sz,"scope":"same 9 training days","finite":finite,"nonnegative":nonnegative,"max_axis_mass_error":max_axis,"max_daily_level_mass_error":max_day})
 distinct={f"{a}_vs_{b}":not np.array_equal(vectors[a],vectors[b]) for k,a in enumerate(vectors) for b in list(vectors)[:k]};passed=all(r["finite"] and r["nonnegative"] and r["max_axis_mass_error"]<=1e-6 and r["max_daily_level_mass_error"]<=1e-6 for r in rows) and all(distinct.values());return {"pass":passed,"rows":rows,"distinct":distinct}
def label_peak_metrics(target,data,ze,ids):
 tp=fp=fn=0
 for i in ids:
  ev=[e for e in data.events[i] if e[0] in (2,3)];qs=target.aggregate([i]);field=sum(qs.values()) if qs else np.zeros((len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));pa=peaks(field,data.x_edges,data.y_edges,ze);m=match_points(ev,pa,10.);tp+=len(m);fp+=len(pa)-len(m);fn+=len(ev)-len(m)
 return {"tp":tp,"fp":fp,"fn":fn,"f1":2*tp/max(1,2*tp+fp+fn)}
def case_field(model,target,cache,mining,case):
 model.eval()
 with torch.inference_mode():mu,lxy,lrz=model(*cache.batch([case],mining));_,p=dense_prob(mu,lxy,lrz)
 qs=target.aggregate([case]);label=sum(qs.values());fit=float(mu[0,2])*p[0,2].cpu().numpy()+float(mu[0,3])*p[0,3].cpu().numpy();return label,fit
def plot_sets(labels,fits,data,ze,events):
 proj=lambda a:(a.sum(0),a.sum(1),a.sum(2));lp={k:proj(v) for k,v in labels.items()};fp={k:proj(v) for k,v in fits.items()};vmax=[max(float(v[r].max()) for d in (lp,fp) for v in d.values()) for r in range(3)]
 local=(2.0,125.3,58.1,257.5,-587.7,-517.6);xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(ze[:-1]+ze[1:])/2
 def draw(fields,ps,path,title,is_local):
  if is_local:x0,x1,y0,y1,z0,z1=local;ix=np.flatnonzero((xc>=x0)&(xc<=x1));iy=np.flatnonzero((yc>=y0)&(yc<=y1));iz=np.flatnonzero((zc>=z0)&(zc<=z1))
  else:ix=np.arange(len(xc));iy=np.arange(len(yc));iz=np.arange(len(zc));x0,x1,y0,y1,z0,z1=data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1],ze[0],ze[-1]
  fig,axes=plt.subplots(3,5,figsize=(20,11),constrained_layout=True)
  for col,(name,a) in enumerate(fields.items()):
   outside=1-float(a[np.ix_(iz,iy,ix)].sum())/max(1e-30,float(a.sum()));views=((data.x_edges[ix[0]:ix[-1]+2],data.y_edges[iy[0]:iy[-1]+2],ps[name][0][iy[0]:iy[-1]+1,ix[0]:ix[-1]+1],6,7,"X (m)","Y (m)","XY"),(data.x_edges[ix[0]:ix[-1]+2],ze[iz[0]:iz[-1]+2],ps[name][1][iz[0]:iz[-1]+1,ix[0]:ix[-1]+1],6,8,"X (m)","Z (m)","XZ"),(data.y_edges[iy[0]:iy[-1]+2],ze[iz[0]:iz[-1]+2],ps[name][2][iz[0]:iz[-1]+1,iy[0]:iy[-1]+1],7,8,"Y (m)","Z (m)","YZ"))
   for row,(xe,ye,z,xi,yi,xlab,ylab,view) in enumerate(views):im=axes[row,col].pcolormesh(xe,ye,z,shading="flat",vmin=0,vmax=vmax[row],cmap="viridis");axes[row,col].scatter([e[xi] for e in events],[e[yi] for e in events],s=13,facecolors="none",edgecolors="red",linewidths=.8);axes[row,col].set(xlabel=xlab,ylabel=ylab,aspect="equal");axes[row,col].set_title(f"{name} {view}\ntotal={a.sum():.3f}; box outside={outside:.3f}",fontsize=8)
  for row in range(3):fig.colorbar(axes[row,-1].collections[0],ax=axes[row,:].tolist(),label="count / projected cell",shrink=.8)
  fig.suptitle(title+f"; X[{x0:.1f},{x1:.1f}] Y[{y0:.1f},{y1:.1f}] Z[{z0:.1f},{z1:.1f}] m; red=true events");fig.savefig(path,dpi=150,facecolor="white");plt.close(fig)
 draw(labels,lp,OUT/"labels_full.png","Five fixed-Z=5m labels, full domain",False);draw(fits,fp,OUT/"fits_full.png","Five fixed-Z=5m fitted fields, full domain",False);draw(labels,lp,OUT/"labels_local.png","Five labels, fixed local display after full-domain projection",True);draw(fits,fp,OUT/"fits_local.png","Five fitted fields, fixed local display after full-domain projection",True)

def run():
 OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();budget=float(os.environ.get("RUN_BUDGET_SECONDS","880"));successful=0;done=[];stage="setup"
 try:
  gpu=lock_gpu();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision("highest");seed();mp=json.loads((MID/"protocol.json").read_text(encoding="utf8"));np0=json.loads((NARROW/"protocol.json").read_text(encoding="utf8"));old_results={};old_states={}
  for name,_,_ in OLD:
   rp=MID/f"result_{name}.json";dp=MID/f"diagnostic_{name}.pt"
   if not rp.is_file() or not dp.is_file():raise FileNotFoundError(f"missing frozen old group product: {name}")
   r=json.loads(rp.read_text(encoding="utf8"));d=torch.load(dp,map_location="cpu",weights_only=False)
   if r.get("group")!=name or d.get("group")!=name or d.get("successful_updates")!=1000 or 1000 not in d.get("states",{}):raise RuntimeError(f"invalid frozen old group: {name}")
   old_results[name]=r;old_states[name]=d["states"][1000]
  nd=torch.load(NARROW/"diagnostic.pt",map_location="cpu",weights_only=False);initial=nd["states"][0]
  if state_hash(initial)!=mp["initial_full_state_sha256"]:raise RuntimeError("initial full state identity mismatch")
  data=build_data();ze,thick,_,_,agg=z_geometry(data);days=np.asarray(data.days,dtype=str);ids=[int(np.flatnonzero(days==d)[0]) for d in mp["dates"]];dev=torch.device("cuda");cache=Cache(data,ids,ze,dev);mf,_,mmeta=mining_build(data.days,data.splits["train"]);mine_np=mf[ids].astype(np.float32);mining=torch.from_numpy(mine_np).to(dev)
  if data.metadata["source_sha256"]!=mp["source_sha256"] or cache.input_sha!=mp["input_sha256"] or hashlib.sha256(mine_np.tobytes()).hexdigest()!=mp["mining_sha256"]:raise RuntimeError("frozen data/input/mining identity mismatch")
  audit=label_audit(data,ze,ids);atomic(OUT/"label_check.json",audit)
  if not audit["pass"]:raise RuntimeError("wide Gaussian label audit failed")
  means=data.counts.sum((2,3),dtype=np.float64)[np.asarray(data.splits["train"],int)].mean(0);protocol={"task_id":TASK,"old_groups":[x[0] for x in OLD],"new_groups":[x[0] for x in NEW],"sigma_z_m":5.0,"bandwidth_role":"supervision labels only; metres","dates":mp["dates"],"source_sha256":mp["source_sha256"],"input_sha256":mp["input_sha256"],"mining_sha256":mp["mining_sha256"],"initial_full_state_sha256":state_hash(initial),"initial_source":str(NARROW/"diagnostic.pt")+":states[0]","optimizer":"Adam lr=.001 clip5","updates_per_new_group_max":1000,"total_updates_max":3000,"microbatch":3,"effective_batch":9,"precision":"FP32 AMP/TF32 off","gpu":gpu,"formal_B1_started":False};atomic(OUT/"protocol.json",protocol)
  results=[old_results[x[0]] for x in OLD];states=dict(old_states);curves=[];case=int(np.flatnonzero(days=="2020-04-15")[0]);labels={};fits={}
  for name,sx,sz in NEW:
   stage=f"train_{name}";print("group_start",name,flush=True);seed();model=model_for(data,ze,thick,agg,means,dev);model.load_state_dict(initial,strict=True);target=GaussianTargets(data,ze,sx,sz);opt=torch.optim.Adam(model.parameters(),lr=.001);snap={0:copy_state(model)};metrics=[];m0,_,_=evaluate(model,cache,mining,target,data,ze,ids,0);metrics.append(m0)
   for step in range(1,1001):
    if time.perf_counter()-start>budget:raise TimeoutError(f"soft budget exceeded during {name} at {step-1}")
    model.train();opt.zero_grad(set_to_none=True);cl=sl=0.
    for j in range(0,9,3):
     ii=ids[j:j+3];mu,lxy,lrz=model(*cache.batch(ii,mining));c,s,n=target.loss(mu,lxy,lrz,ii);lc=c[:,2:].sum()/9;ls=s[:,2:].sum()/9;loss=lc+ls
     if not torch.isfinite(loss):raise FloatingPointError(f"nonfinite loss {name} step {step}")
     loss.backward();cl+=float(lc);sl+=float(ls)
    pre=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
    if not np.isfinite(pre):raise FloatingPointError(f"nonfinite gradient {name} step {step}")
    opt.step();successful+=1
    if step%200==0:curves.append({"group":name,"step":step,"count_loss":cl,"space_loss":sl,"total_loss":cl+sl,"preclip_grad_norm":pre,"elapsed_seconds":time.perf_counter()-start});write_csv(OUT/"training_curves.csv",curves);atomic(OUT/"progress.json",{"stage":stage,"group":name,"step":step,"successful_updates_total":successful,"completed_groups":done,"formal_B1_started":False});print("train",name,step,flush=True)
    if step in (300,1000):mm,_,_=evaluate(model,cache,mining,target,data,ze,ids,step);metrics.append(mm);snap[step]=copy_state(model)
   base=metrics[0]["true_KL_CE_minus_H"]
   for m in metrics:m["relative_initial_KL_drop"]=None if base<=1e-12 else 1-m["true_KL_CE_minus_H"]/base
   common=common_metrics(model,target,cache,mining,data,ze,ids);label_peak=label_peak_metrics(target,data,ze,ids);lab,fit=case_field(model,target,cache,mining,case);labels[name]=lab;fits[name]=fit;r={"group":name,"sigma_xy_m":sx,"sigma_z_m":sz,"reused":False,"metrics":metrics,"basic":metrics[-1],"common":common,"label_peak":label_peak};atomic(OUT/f"result_{name}.json",r);torch.save({"diagnostic_only":True,"task_id":TASK,"group":name,"states":snap,"optimizer":opt.state_dict(),"successful_updates":1000,"formal_B1_started":False},OUT/f"diagnostic_{name}.pt");results.append(r);states[name]=copy_state(model);done.append(name);print("group_end",name,flush=True)
  stage="numeric_delivery";comparison=[]
  for r in results:
   b=r["basic"];cm=r["common"];c=cm["CD"];comparison.append({"group":r["group"],"sigma_xy_m":r["sigma_xy_m"],"sigma_z_m":r["sigma_z_m"],"reused":r.get("reused",False),"count_mae_C":b["count_mae_C"],"count_mae_D":b["count_mae_D"],"count_mae_CD":b["count_mae_CD"],"count_relative_mae_CD":b["count_relative_mae_CD"],"own_label_CE_diagnostic_only":b["event_weighted_CE"],"own_label_H_diagnostic_only":b["label_entropy_H"],"own_label_KL_diagnostic_only":b["true_KL_CE_minus_H"],"own_label_relative_KL_drop":b.get("relative_initial_KL_drop"),"raw_event_position_nll_CD":c["raw_event_nll"],"peak_tp":cm["peak_tp"],"peak_fp":cm["peak_fp"],"peak_fn":cm["peak_fn"],"peak_f1":cm["peak_f1"],"matched_distance_median_m":cm["matched_distance_median_m"],"pred_mass_ball10_CD":c["pred_mass_ball10"],"pred_mass_ball20_CD":c["pred_mass_ball20"],"label_mass_ball10_CD":c["label_mass_ball10"],"label_mass_ball20_CD":c["label_mass_ball20"],"mean_mu_empty_C":cm["C"]["mean_mu_empty_days"],"mean_mu_empty_D":cm["D"]["mean_mu_empty_days"]})
  write_csv(OUT/"comparison.csv",comparison)
  # Old groups: exactly one no-grad fixed-day inference each; no nine-day reevaluation.
  events=[e for e in data.events[case] if e[0] in (2,3)]
  for name,sx,sz in OLD:
   model=model_for(data,ze,thick,agg,means,dev);model.load_state_dict(states[name],strict=True);lab,fit=case_field(model,GaussianTargets(data,ze,sx,sz),cache,mining,case);labels[name]=lab;fits[name]=fit
  labels={n:labels[n] for n,_,_ in ALL};fits={n:fits[n] for n,_,_ in ALL};stage="plotting"
  try:plot_sets(labels,fits,data,ze,events)
  except Exception:atomic(OUT/"plot_error.json",{"traceback":traceback.format_exc(),"successful_updates_total":successful,"formal_B1_started":False});raise
  best_nll=min(comparison,key=lambda x:x["raw_event_position_nll_CD"]);best_count=min(comparison,key=lambda x:x["count_relative_mae_CD"]);best_f1=max(comparison,key=lambda x:x["peak_f1"]);text=f"# 5–80m固定Z=5m监督带宽九日诊断\n\n三组新增训练各完成1000次更新；5/5与10/5直接复用，未重训或九日重评。本结果仅是9个训练日（1个C、8个D）的固定预算拟合诊断，不代表未来预测。共同原始事件位置NLL最低为{best_nll['group']}，次数相对MAE最低为{best_count['group']}，峰F1最高为{best_f1['group']}。应结合comparison.csv的原始点NLL、次数误差、峰TP/FP/FN、匹配距离及10/20m集中度判断宽化是否以定位损失换取更易拟合；不同标签的CE/H/KL不可直接选优。普通G不保证分层守恒，80/5仅是监督端宽端参照，不是旧80m KDE输入。未启动验证或B1。\n";(OUT/"结论_中文.md").write_text(text,encoding="utf8")
  summary={"task_id":TASK,"status":"completed_and_stopped","completed_new_groups":done,"successful_updates_total":successful,"reused_groups":[x[0] for x in OLD],"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False};atomic(OUT/"summary.json",summary);atomic(OUT/"progress.json",summary);return 0
 except Exception:
  atomic(OUT/"summary.json",{"task_id":TASK,"status":"failed_and_stopped","stage":stage,"completed_new_groups":done,"successful_updates_total":successful,"traceback":traceback.format_exc(),"elapsed_seconds":time.perf_counter()-start,"formal_B1_started":False});raise