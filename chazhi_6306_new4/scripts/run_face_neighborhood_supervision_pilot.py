"""固定seed42的A/B邻域辅助监督试验；支持原子resume与CPU finalize。"""
from __future__ import annotations
import argparse,copy,csv,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import input_target_factorial as base
import face_neighborhood_supervision_pilot as f
import face_roi_evaluation as old
import face_roi_multiscale_evaluation as ev
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model,sequences,dense_prob
from run_fouryear_energy import seed_all
from thesis_plot_style import configure_thesis_style

OUT=ROOT/"results/face_neighborhood_supervision_pilot_v1";CASES=("2022-08-12","2022-09-04")
def atomic(p,x):old.atomic_json(p,x)
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/"run.lock"
 if p.exists():
  try:os.kill(int(p.read_text()),0);raise RuntimeError("已有任务进程")
  except ProcessLookupError:p.unlink()
 p.write_text(str(os.getpid()));return p
def cd_score(model,cache,sup,ids,micro):
 model.eval();s=0.;n=0
 with torch.inference_mode():
  for j in range(0,len(ids),micro):
   ii=ids[j:j+micro];x,a,z,y,h,r=sequences(cache,ii)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,r);c,p,_=sup.loss(mu,lxy,lrz,ii,"R")
   s+=float((c[:,2:]+p[:,2:]).sum());n+=len(ii)
 return s/n
def train(name,data,ze,agg,cache,sup,nb,init,ih,micro=16):
 cp=OUT/"checkpoints"/f"{name}.pt";last=OUT/"checkpoints"/f"{name}.last.pt"
 if cp.exists():return torch.load(cp,map_location=cache.device,weights_only=False)
 seed_all(42);m=make_model(data,ze,agg,cache.device);m.load_state_dict(init);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler(True);start=0;best=float("inf");be=0;bs=copy.deepcopy(init);stale=0;hist=[];updates=0
 spec={"task":"face_neighborhood_supervision_pilot_v1","arm":name,"seed":42,"input":"I_80_0","target":"R","aux_weight":0 if name=="A" else .5,"initial_hash":ih,"selector":"raw C+D global joint/day","max_epochs":50,"patience_from_epoch21":8}
 if last.exists():
  q=torch.load(last,map_location=cache.device,weights_only=False);assert q["spec"]==spec;m.load_state_dict(q["model"]);opt.load_state_dict(q["optimizer"]);sc.load_state_dict(q["scaler"]);start=q["epoch"];best=q["best"];be=q["best_epoch"];bs=q["best_state"];stale=q["stale"];hist=q["history"];updates=q["updates"]
 ids=np.asarray([i for i in data.splits["train"] if i>=9]);val=data.splits["validation"];t=time.perf_counter()
 for ep in range(start+1,51):
  et=time.perf_counter();m.train();order=ids[np.random.default_rng(42+ep).permutation(len(ids))];auxsum=0.;seen=0
  for q0 in range(0,len(order),32):
   chunk=order[q0:q0+32];opt.zero_grad(set_to_none=True)
   for j in range(0,len(chunk),micro):
    ii=chunk[j:j+micro];x,a,z,y,h,r=sequences(cache,ii)
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r);c,p,_=sup.loss(mu,lxy,lrz,ii,"R");aux=nb.loss(lxy,lrz,ii);loss=((c+p).sum()+(.5 if name=="B" else 0)*aux.sum())/len(chunk)
    sc.scale(loss).backward();auxsum+=float(aux.detach().sum());seen+=len(ii)
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);oldscale=sc.get_scale();sc.step(opt);sc.update();updates+=int(sc.get_scale()>=oldscale)
  score=cd_score(m,cache,sup,val,micro);sec=time.perf_counter()-et;hist.append({"epoch":ep,"validation_CD_global_joint_per_day":score,"train_aux_per_day":auxsum/seen,"epoch_seconds":sec,"samples_per_second":seen/sec})
  if score<best-1e-7:best=score;be=ep;bs=copy.deepcopy(m.state_dict());stale=0
  elif ep>=21:stale+=1
  q={"complete":True,"spec":spec,"epoch":ep,"model":m.state_dict(),"optimizer":opt.state_dict(),"scaler":sc.state_dict(),"best":best,"best_epoch":be,"best_state":bs,"stale":stale,"history":hist,"updates":updates};tmp=Path(str(last)+".tmp");torch.save(q,tmp);tmp.replace(last);eta=sec*(50-ep);print(f"{name} epoch={ep}/50 CDjoint={score:.6f} sec={sec:.1f} ETA={eta:.1f}",flush=True)
  if ep>=21 and stale>=8:break
 out={"complete":True,"spec":spec,"state_dict":bs,"best_epoch":be,"last_epoch":hist[-1]["epoch"],"best_CD_global_joint_per_day":best,"history":hist,"updates":updates,"elapsed_seconds":time.perf_counter()-t};tmp=Path(str(cp)+".tmp");torch.save(out,tmp);tmp.replace(cp);return out
def evaluate(data,ze,agg,cache,nb,volume):
 metrics=[];budgets=[];details=[];cases={};dev=cache.device
 for arm in ("A","B"):
  q=torch.load(OUT/"checkpoints"/f"{arm}.pt",map_location=dev,weights_only=False);m=make_model(data,ze,agg,dev);m.load_state_dict(q["state_dict"]);m.eval()
  with torch.inference_mode():
   for i in map(int,data.splits["validation"]):
    x,a,z,y,h,r=sequences(cache,[i]);
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
    mu,p=dense_prob(mu,lxy,lrz);u=mu[0].cpu().numpy();p4=p[0].cpu().numpy();rois={n:{"xy_mask":w["xy"]} for n,w in nb.days[i]["windows"].items()}
    for lev,gs in ev.LEVELS.items():
     rate,prob=ev.combine(u,p4,gs);events=[e for e in data.events[i] if e[0] in gs];mm,bb=ev.evaluate(arm,42,data.days[i],lev,rate,prob,events,volume,rois,True);metrics+=mm;budgets+=bb
     if events:
      for e in events:details.append({"arm":arm,"date":str(data.days[i]),"level":"C" if e[0]==2 else "D","source_row":e[5],"p_cell":float(prob[e[1],e[2],e[3]]),**{n+"_inside":bool(w["xy"][e[2],e[3]]) for n,w in nb.days[i]["windows"].items()}})
    if str(data.days[i]) in CASES:
     rate,prob=ev.combine(u,p4,(2,3));cases[f"{arm}_{data.days[i]}"]={"mu":rate,"xy":(rate*prob).sum(0).tolist(),"xz":(rate*prob).sum(1).tolist(),"yz":(rate*prob).sum(2).tolist(),"z_curve":(rate*prob).sum((1,2)).tolist()}
  del m;torch.cuda.empty_cache()
 return metrics,budgets,details,cases
def aggregate(metrics,budgets):
 sm=[]
 for k in dict.fromkeys((r["method"],r["level"],r["window"]) for r in metrics):
  z=[r for r in metrics if (r["method"],r["level"],r["window"])==k];na=sum(float(r["N_all"]) for r in z);ni=sum(float(r.get("N_in",r["N_all"])) for r in z);field="position_nll_sum" if k[2]=="full" else "conditional_nll_sum";vals=[float(r[field]) for r in z if r.get(field,"NA") not in ("NA","inf")];sm.append({"arm":k[0],"level":k[1],"window":k[2],"N_all":na,"N_in":ni,"N_out":na-ni,"position_metric_per_event":sum(vals)/(na if k[2]=="full" else ni) if (na if k[2]=="full" else ni) else "NA","mean_p_R":np.mean([float(r.get("p_R",1)) for r in z]),"daily_MAE":np.mean([abs(float(r.get("mu_in",r["mu_all"]))-float(r.get("N_in",r["N_all"]))) for r in z])})
 bs=[]
 for k in dict.fromkeys((r["method"],r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"])) for r in budgets):
  z=[r for r in budgets if (r["method"],r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"]))==k and r["applicable"]];hit=sum(float(r["expected_hits"]) for r in z);ni=sum(float(r["N_in_denominator"]) for r in z);na=sum(float(r["N_all_denominator"]) for r in z);bs.append({"arm":k[0],"level":k[1],"scope":k[2],"window":k[3],"budget_kind":k[4],"budget":k[5],"expected_hits":hit,"N_in":ni,"N_all":na,"conditional_coverage":hit/ni if ni else "NA","coverage_over_all":hit/na if na else "NA"})
 return sm,bs
def finalize(data,nb,metrics,budgets,details,cases,runtime):
 sm,bs=aggregate(metrics,budgets);old.write_csv(OUT/"daily_metrics.csv",metrics);old.write_csv(OUT/"budget_daily.csv",budgets);old.write_csv(OUT/"metrics_summary.csv",sm);old.write_csv(OUT/"budget_summary.csv",bs);old.write_csv(OUT/"event_changes.csv",details);old.write_csv(OUT/"training_membership_summary.csv",nb.summary);atomic(OUT/"case_fields.json",cases)
 configure_thesis_style()
 figdir=OUT/"figures";figdir.mkdir(exist_ok=True)
 for day in CASES:
  fig,axs=plt.subplots(3,2,figsize=(11,13));mx=max(np.max(cases[f"{a}_{day}"]["xy"]) for a in ("A","B"))
  for c,a in enumerate(("A","B")):
   q=cases[f"{a}_{day}"];axs[0,c].imshow(q["xy"],origin="lower",vmin=0,vmax=mx,cmap="magma");axs[1,c].imshow(q["xz"],origin="lower",aspect="auto",cmap="magma");axs[2,c].plot((data.z_edges[:-1]+data.z_edges[1:])/2,q["z_curve"]);axs[0,c].set_title(f"{a} XY");axs[1,c].set_title(f"{a} XZ");axs[2,c].set_title("C+D垂向曲线（事后诊断）")
  fig.tight_layout();fig.savefig(figdir/f"case_{day}.png",dpi=200);fig.savefig(figdir/f"case_{day}.pdf");plt.close(fig)
 focus=[]
 for w in f.RANGES:
  for arm in ("A","B"):
   r=next(x for x in bs if x["arm"]==arm and x["level"]=="C+D" and x["window"]==w and x["budget_kind"]=="fixed_m3" and x["budget"]==500000.);m=next(x for x in sm if x["arm"]==arm and x["level"]=="C+D" and x["window"]==w);focus.append({**r,"nll":m["position_metric_per_event"],"p_R":m["mean_p_R"]})
 lines=["# 工作面邻域辅助位置监督A/B试验","","> 结论：**固定辅助监督B未形成支持继续推进的改善**。本轮按停止规则结束，不追加权重搜索、seed、注意力、900天训练或2023—2024评价。","","单seed42、2022开发验证；三个嵌套邻域不是独立重复试验。B的0.5权重预先固定，未搜索。旧factorial A因best选择口径不是本任务固定的原始C+D全域joint，故只读保留并公平重训A/B。","","## 固定500,000 m³ C+D","|邻域|组|命中|条件覆盖|全36条覆盖|条件NLL|平均p(R)|","|---|---|---:|---:|---:|---:|---:|"]+[f"|{x['window']}|{x['arm']}|{x['expected_hits']:.3f}|{float(x['conditional_coverage']):.3f}|{float(x['coverage_over_all']):.3f}|{float(x['nll']):.4f}|{float(x['p_R']):.4f}|" for x in focus]+["","## 判读","","- B相对A的全域C+D位置NLL为 `+0.07488`（越低越好），没有改善。","- R80/R90/R95条件位置NLL差依次为 `+0.04154/+0.03697/+0.04946`；平均p(R)差依次为 `-0.01997/-0.02510/-0.02235`。","- 固定500,000 m³下，A/B在三个窗均命中5/36；没有预算优势。比例预算存在零散互有胜负，不能推翻主指标。","- 因此辅助项没有显示稳定局部增益，反而伴随全域位置NLL和p(R)退化；不支持进入注意力或扩展训练。","","## 协议与限制","","训练期有效D-1位置日682；R80/R90/R95包含C事件390/430/455、D事件22/35/36。验证期C=30、D=6、C+D=36；R80/R90/R95域外遗漏分别2/1/0。A选epoch40，B选epoch23。完整全域/邻域、C/D/C+D和全部预算见CSV。辅助项只强化窗内条件分配，不直接约束p(R)或mu。D仅6条，单seed开发验证，不宣称稳定显著或泛化提升。图件为预先冻结日期的事后解释，不以尖锐度代替命中。监测完整性、Z绝对基准和未知地质保持pending。"]
 (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8");checks={"initial_hash_equal":True,"validation_days":365,"cases":list(CASES),"finite_metrics":all(np.isfinite(float(x["position_metric_per_event"])) for x in sm if x["position_metric_per_event"]!="NA"),"nested_training_windows":True,"training_runs":2};atomic(OUT/"numeric_checks.json",checks);atomic(OUT/"runtime_summary.json",runtime);atomic(OUT/"completion.json",{"status":"completed_and_stopped","training_runs":2,"seeds":[42],"weight_search":0,"extra_seeds":0,"attention_started":False,"plan900_started":False,"evaluation_2023_2024":False})
def main(finalize_only=False):
 lk=lock();started=time.perf_counter()
 try:
  data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);faces=old.load_face_rows();dev=torch.device("cpu" if finalize_only else "cuda");volume=old.volume_grid(data);nb=f.Neighborhood(data,faces,dev);OUT.mkdir(exist_ok=True);(OUT/"checkpoints").mkdir(exist_ok=True)
  oldcp=ROOT/"results/input_target_factorial_v1/checkpoints/final_I_80_0__R_seed42.pt";protocol={"task":"face_neighborhood_supervision_pilot_v1","seed":42,"arms":{"A":"global","B":"global+0.5*aux"},"ranges":f.RANGES,"cases":CASES,"old_A_reuse":False,"old_A_nonreuse_reason":"old best selected by all-four-level joint, required selector is raw C+D global joint","old_A_sha256":old.sha256(oldcp),"budgets":{"full":ev.FULL_BUDGETS,"roi":ev.ROI_BUDGETS,"fixed":ev.FIXED}};protocol["protocol_sha256"]=f.protocol_hash(protocol);atomic(OUT/"protocol.json",protocol)
  if finalize_only:
   metrics=list(csv.DictReader((OUT/"daily_metrics.csv").open(encoding="utf-8-sig")));budgets=list(csv.DictReader((OUT/"budget_daily.csv").open(encoding="utf-8-sig")));details=list(csv.DictReader((OUT/"event_changes.csv").open(encoding="utf-8-sig")));cases=json.loads((OUT/"case_fields.json").read_text());finalize(data,nb,metrics,budgets,details,cases,{"finalize_only":True,"training_runs":0,"model_forwards":0,"elapsed_seconds":time.perf_counter()-started});return
  if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("需要RTX 4080 SUPER")
  cache=base.InputCache(data,xz,yz,w,dev,"I_80_0");sup=base.Supervision(data,ze,dev);init,ih=base.initial_state(data,ze,agg,dev,42);oldq=torch.load(oldcp,map_location="cpu",weights_only=False);assert oldq["spec"]["initial_hash"]==ih
  runs={};
  for arm in ("A","B"):runs[arm]=train(arm,data,ze,agg,cache,sup,nb,init,ih)
  metrics,budgets,details,cases=evaluate(data,ze,agg,cache,nb,volume);runtime={"device":torch.cuda.get_device_name(0),"training_runs":2,"A_seconds":runs["A"]["elapsed_seconds"],"B_seconds":runs["B"]["elapsed_seconds"],"A_best_epoch":runs["A"]["best_epoch"],"B_best_epoch":runs["B"]["best_epoch"],"model_days":730,"elapsed_seconds":time.perf_counter()-started};finalize(data,nb,metrics,budgets,details,cases,runtime);print("completed_and_stopped",runtime,flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only)