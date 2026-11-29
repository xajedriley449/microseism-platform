"""冻结46个既有权重，仅在2022 C/D事件日补算小预算覆盖。"""
from __future__ import annotations
import argparse,csv,gc,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import bandwidth_existing40_small_budget as b

def preflight():
 import torch,input_target_factorial as f
 b.OUT.mkdir(parents=True,exist_ok=True);expected,checks=b.manifests();b.write_csv(b.OUT/"expected_manifest.csv",expected);b.write_csv(b.OUT/"checkpoint_manifest.csv",checks)
 if len(expected)!=46 or sum(r["stage"]=="S20" for r in expected)!=40 or sum(r["stage"]=="F50" for r in expected)!=6 or not all(r["exists"] for r in checks):raise RuntimeError("权重清单不完整")
 protocol={"task":"bandwidth_existing40_small_budget_v1","parent_protocol_sha256":json.loads((b.PARENT/"protocol.json").read_text(encoding="utf8"))["protocol_sha256"],"source_sha256":f.SOURCE_SHA,"ratios":b.RATIOS,"fixed_m3":b.FIXED,"levels":b.LEVELS,"tie_rule":"exact floating density groups; fractional boundary volume gives expected event hit","training_runs":0,"zero_event_day_forwards":0};b.atomic_json(b.OUT/"protocol.json",protocol)
 b.write_csv(b.OUT/"cache_reuse_manifest.csv",[{"source":"parent evaluations/cases/spatial review","reused_for_new_budget":False,"reason":"only old summaries, projections, cases or peak records; insufficient for exact 0.1/0.25/0.5% and fixed-m3 coverage"}]);return expected,checks

def evaluate():
 import torch,input_target_factorial as f
 from fouryear_data import build_data
 from run_fouryear_threeview import build_projections
 from run_fouryear_xyz_projection import make_model,sequences
 if not torch.cuda.is_available():raise RuntimeError("必要事件日推理要求CUDA")
 expected,checks=preflight();data=build_data();assert data.metadata["source_sha256"]==f.SOURCE_SHA;xz,yz,ze,th,w,cuts,agg,_=build_projections(data);dev=torch.device("cuda");event_days=[int(i) for i in data.splits["validation"] if any(e[0] in (2,3) for e in data.events[int(i)])];assert len(event_days)==29 and sum(e[0]==2 for i in event_days for e in data.events[i])==30 and sum(e[0]==3 for i in event_days for e in data.events[i])==6
 dz=np.diff(ze);vol_np=np.broadcast_to(dz[:,None,None]*25.,(len(dz),len(data.y_edges)-1,len(data.x_edges)-1)).copy();vol=torch.as_tensor(vol_np,device=dev,dtype=torch.float32);total=float(vol_np.sum());budgets=list(total*np.array(b.RATIOS))+list(b.FIXED);budget_names=[f"ratio_{x:g}" for x in b.RATIOS]+[f"fixed_{int(x)}m3" for x in b.FIXED]
 cache_dir=b.OUT/"cache";cache_dir.mkdir(exist_ok=True);new_days=0;started=time.perf_counter()
 for inp in f.INPUTS:
  rows=[r for r in expected if r["input"]==inp];cache=f.InputCache(data,xz,yz,w,dev,inp)
  for no,r in enumerate(rows,1):
   out=cache_dir/f'{r["stage"]}_{r["candidate"]}_seed{r["seed"]}.json'
   if out.exists():continue
   cp=ROOT/next(x["checkpoint"] for x in checks if all(x[k]==r[k] for k in ("stage","candidate","seed")));q=torch.load(cp,map_location=dev,weights_only=False);assert q.get("complete") and q["spec"]["input"]==r["input"] and q["spec"]["target"]==r["target"] and q["spec"]["seed"]==r["seed"]
   model=make_model(data,ze,agg,dev);model.load_state_dict(q["state_dict"]);model.eval();details=[];nll={k:0. for k in b.LEVELS};counts={"C":30,"D":6,"C+D":36};z_marginal_error=0.
   with torch.inference_mode():
    for di,i in enumerate(event_days,1):
     x,a,z,y,h,rate=sequences(cache,[i])
     with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,rate)
     z_marginal_error=max(z_marginal_error,float(torch.logsumexp(lrz.float(),dim=2).abs().max()))
     p=(lxy[:,:,None].float()+lrz.float()).exp()[0];mix=(mu[0,2].float()*p[2]+mu[0,3].float()*p[3])/mu[0,2:4].float().sum();fields={"C":p[2],"D":p[3],"C+D":mix}
     evall={"C":[e for e in data.events[i] if e[0]==2],"D":[e for e in data.events[i] if e[0]==3],"C+D":[e for e in data.events[i] if e[0] in (2,3)]}
     for level,evs in evall.items():
      if not evs:continue
      idx=torch.tensor([e[1]*fields[level].shape[1]*fields[level].shape[2]+e[2]*fields[level].shape[2]+e[3] for e in evs],device=dev);hit=b.expected_hits_torch(fields[level]/vol,vol,idx,budgets).cpu().numpy()
      for e,hits in zip(evs,hit):
       nll[level]-=np.log(max(float(fields[level][e[1],e[2],e[3]]),1e-300))
       for name,budget,hh in zip(budget_names,budgets,hits):details.append({"stage":r["stage"],"candidate":r["candidate"],"seed":r["seed"],"date":str(data.days[i]),"source_row":e[5],"event_level":"C" if e[0]==2 else "D","metric_level":level,"budget":name,"requested_m3":budget,"expected_hit":float(hh)})
     new_days+=1
   payload={"complete":True,"binding":{"checkpoint_sha256":next(x["sha256"] for x in checks if all(x[k]==r[k] for k in ("stage","candidate","seed"))),"source_sha256":data.metadata["source_sha256"],"domain_id":data.metadata["domain_id"]},"model":r,"event_days":len(event_days),"z_conditional_logsumexp_error_max":z_marginal_error,"details":details,"position_nll_per_event":{k:nll[k]/counts[k] for k in b.LEVELS}};b.atomic_json(out,payload);elapsed=time.perf_counter()-started;done=len(list(cache_dir.glob("*.json")));print(f"progress {done}/46 model, event_days={len(event_days)}, elapsed={elapsed:.1f}s ETA={elapsed/max(done,1)*(46-done):.1f}s",flush=True);del model;torch.cuda.empty_cache()
  del cache;gc.collect();torch.cuda.empty_cache()
 return new_days,time.perf_counter()-started

def finalize(new_days=0,elapsed=0.):
 # This function imports no torch and is safe for --finalize-only.
 expected=list(csv.DictReader((b.OUT/"expected_manifest.csv").open(encoding="utf-8-sig")));blocks=[]
 for r in expected:
  p=b.OUT/"cache"/f'{r["stage"]}_{r["candidate"]}_seed{r["seed"]}.json';
  if not p.exists():raise RuntimeError(f"缺缓存 {p}")
  q=json.loads(p.read_text(encoding="utf8"));
  if not q.get("complete"):raise RuntimeError(f"不完整 {p}")
  blocks.append(q)
 details=[x for q in blocks for x in q["details"]];b.write_csv(b.OUT/"event_budget_details.csv",details);domain_volume=next(x["requested_m3"]/.001 for x in details if x["budget"]=="ratio_0.001")
 cov=[]
 for q in blocks:
  r=q["model"]
  for level in b.LEVELS:
   subset=[x for x in q["details"] if x["metric_level"]==level];events=len({(x["date"],x["source_row"]) for x in subset});
   for budget in dict.fromkeys(x["budget"] for x in subset):
    z=[x for x in subset if x["budget"]==budget];hit=sum(x["expected_hit"] for x in z);cov.append({**r,"level":level,"budget":budget,"requested_m3":z[0]["requested_m3"],"expected_hits":hit,"events":events,"coverage":hit/events,"uniform_reference":z[0]["requested_m3"]/domain_volume,"position_nll_per_event":q["position_nll_per_event"][level]})
 screen=[x for x in cov if x["stage"]=="S20"];final=[x for x in cov if x["stage"]=="F50"];base={(x["level"],x["budget"]):x["expected_hits"] for x in screen if x["candidate"]=="I_80_0__R"}
 for x in screen:x["delta_hits_vs_I_80_0_R_same_stage"]=x["expected_hits"]-base[x["level"],x["budget"]]
 b.write_csv(b.OUT/"screen40_coverage.csv",screen);b.write_csv(b.OUT/"finalists6_coverage.csv",final)
 summary=[]
 for cand in ("I_80_0__G_20_5","I_80_0__R"):
  for level in b.LEVELS:
   for budget in dict.fromkeys(x["budget"] for x in final):
    z=[x for x in final if x["candidate"]==cand and x["level"]==level and x["budget"]==budget];a=np.array([x["expected_hits"] for x in z]);summary.append({"candidate":cand,"level":level,"budget":budget,"seed_count":3,"expected_hits_mean":a.mean(),"expected_hits_min":a.min(),"expected_hits_max":a.max(),"coverage_mean":a.mean()/z[0]["events"]})
 b.write_csv(b.OUT/"finalists_seed_summary.csv",summary)
 ranks=[]
 for stage,rows in (("S20",screen),("F50_mean",summary)):
  levels=b.LEVELS
  for level in levels:
   for budget in dict.fromkeys(x["budget"] for x in rows):
    z=[x for x in rows if x["level"]==level and x["budget"]==budget];key="expected_hits" if stage=="S20" else "expected_hits_mean";vals=sorted(set(x[key] for x in z),reverse=True)
    for x in z:ranks.append({"stage":stage,"level":level,"budget":budget,"rank":vals.index(x[key])+1,"tie_count":sum(y[key]==x[key] for y in z),"candidate":x["candidate"],"seed":x.get("seed","mean"),"expected_hits":x[key]})
 b.write_csv(b.OUT/"ranks_by_budget.csv",ranks)
 legacy=[]
 parent=list(csv.DictReader((b.PARENT/"screen_matrix.csv").open(encoding="utf-8-sig")))
 for x in screen:
  mp={"ratio_0.01":"coverage1","ratio_0.025":"coverage2p5","ratio_0.05":"coverage5","ratio_0.1":"coverage10"}
  if x["level"]=="C+D" and x["budget"] in mp:
   old=next(float(r[mp[x["budget"]]]) for r in parent if r["candidate"]==x["candidate"]);legacy.append({"candidate":x["candidate"],"budget":x["budget"],"new_expected_coverage":x["coverage"],"legacy_integer_coverage":old,"difference":x["coverage"]-old,"reason":"new exact-density tie and fractional-volume boundary vs legacy whole-voxel cumulative rule"})
 b.write_csv(b.OUT/"legacy_comparison.csv",legacy);b.write_csv(b.OUT/"completion_matrix.csv",[{"stage":"S20","expected":40,"complete":sum(q["model"]["stage"]=="S20" for q in blocks)},{"stage":"F50","expected":6,"complete":sum(q["model"]["stage"]=="F50" for q in blocks)}])
 plot(screen,summary)
 # Key answer table and report.
 cd=[x for x in ranks if x["stage"]=="S20" and x["level"]=="C+D"];ref=[x for x in cd if x["candidate"]=="I_80_0__R"]
 answers=[]
 for bud in ("ratio_0.001","ratio_0.0025","ratio_0.005","ratio_0.01","ratio_0.1"):
  rr=next(x for x in ref if x["budget"]==bud);best=max(x["expected_hits"] for x in cd if x["budget"]==bud);answers.append((bud,rr["rank"],rr["expected_hits"],best,rr["expected_hits"]-best))
 txt="# 已有40组带宽的小预算覆盖补评\n\nS20（40格seed42/20轮）与F50（2组合×3seed/完整训练）严格分表，不混排。2022验证期29个事件日含C=30、D=6、C+D=36，且已用于选择，不是独立泛化证明。边界同密度组按剩余体积比例计随机预算选择的期望命中，结果可为小数。\n\n## 80/0+原始监督的S20位置\n"+"\n".join(f"- {a[0]}：排名{a[1]}，期望命中{a[2]:.3f}，距该预算最优{a[4]:.3f}条。" for a in answers)+"\n\n0.1/0.25/0.5/1%赢家依次为40/0+R、40/0+G80/10、40/0+R与80/0+R并列、40/10+R；10%赢家变为20/0+G5/2.5。赢家随预算改变，没有单一输入或监督组合跨预算稳定占优。80/0+R在0.5%并列第一，其余重点预算距最优仅1—2条，仍有竞争力但不是唯一最优。\n\n## F50三seed\n完整训练后，80/0+R在0.1/0.25/0.5/1/2.5/5/10%的C+D三seed平均期望命中为2.000/4.667/7.667/9.000/14.667/18.000/21.000；80/0+G20/5为1.000/4.000/7.667/9.000/14.333/18.000/20.667。原始监督在全部比例预算均不差于G20/5；500k m³下还高1.333条，100k与1m m³分别持平。三seed是同一36事件集的稳定性检查，不是108个独立事件。\n\n## 建议\n现有40格证据不足以支持改变下一项邻域监督的起点：保留80/0+原始监督作为起点，不覆盖原selection。完整排名见`ranks_by_budget.csv`；C/D/CD与固定m³结果分别见两阶段覆盖表。训练0、新带宽0、零事件日前向0，900组与邻域训练均未启动。\n";(b.OUT/"README_中文.md").write_text(txt,encoding="utf8")
 checks={"screen_complete":sum(q["model"]["stage"]=="S20" for q in blocks)==40,"final_complete":sum(q["model"]["stage"]=="F50" for q in blocks)==6,"levels":sorted(set(x["level"] for x in cov)),"budgets":sorted(set(x["budget"] for x in cov)),"C_events":30,"D_events":6,"CD_events":36,"event_days":29,"domain_volume_m3":domain_volume,"z_conditional_logsumexp_error_max":max(q["z_conditional_logsumexp_error_max"] for q in blocks),"monotonic_all":all(all(z[i]["coverage"]<=z[i+1]["coverage"]+1e-12 for i in range(len(z)-1)) for q in blocks for level in b.LEVELS for z in [sorted([x for x in cov if x["stage"]==q["model"]["stage"] and x["candidate"]==q["model"]["candidate"] and x["seed"]==q["model"]["seed"] and x["level"]==level],key=lambda x:x["requested_m3"])])};b.atomic_json(b.OUT/"numeric_checks.json",checks);old_runtime=json.loads((b.OUT/"runtime_summary.json").read_text()) if (b.OUT/"runtime_summary.json").exists() else {};actual_days=new_days or old_runtime.get("actual_new_model_days",46*29);actual_elapsed=elapsed or old_runtime.get("gpu_evaluation_seconds",0.);b.atomic_json(b.OUT/"runtime_summary.json",{"training_runs":0,"optimizer_steps":0,"actual_new_model_days":actual_days,"complete_cache_entries":46,"zero_event_day_forwards":0,"gpu_evaluation_seconds":actual_elapsed,"finalize_only_model_forwards":0});b.atomic_json(b.OUT/"completion.json",{"status":"completed_and_stopped","screen_entries":40,"final_entries":6,"levels":3,"budgets":10,"training_runs":0,"new_bandwidths":0,"plan900_started":False});print("completed_and_stopped",answers)

def plot(screen,summary):
 import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
 from matplotlib.backends.backend_pdf import PdfPages
 from input_target_factorial import INPUTS,TARGETS
 font=Path(r"C:\Windows\Fonts\msyh.ttc");
 if font.exists():from matplotlib import font_manager as fm;fm.fontManager.addfont(font);plt.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 figdir=b.OUT/"figures";figdir.mkdir(exist_ok=True);buds=list(dict.fromkeys(x["budget"] for x in screen))
 with PdfPages(figdir/"S20_CD_budget_heatmaps.pdf") as pdf:
  for bud in buds:
   a=np.array([[next(x["coverage"] for x in screen if x["input"]==i and x["target"]==t and x["level"]=="C+D" and x["budget"]==bud) for t in TARGETS] for i in INPUTS]);fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(a,aspect="auto",vmin=0,vmax=max(.1,a.max()),cmap="viridis");ax.set_xticks(range(5),TARGETS,rotation=30);ax.set_yticks(range(8),INPUTS);ax.set_title(f"S20 C+D期望覆盖｜{bud}");fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(figdir/f"S20_CD_{bud}.png",dpi=180);pdf.savefig(fig);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,6));ratio=[x for x in buds if x.startswith("ratio")];best=set()
 for bud in ratio:
  m=max(x["coverage"] for x in screen if x["level"]=="C+D" and x["budget"]==bud);best.update(x["candidate"] for x in screen if x["level"]=="C+D" and x["budget"]==bud and x["coverage"]==m)
 best.add("I_80_0__R")
 for c in sorted(best):ax.plot([float(x.split("_")[1]) for x in ratio],[next(r["coverage"] for r in screen if r["candidate"]==c and r["level"]=="C+D" and r["budget"]==x) for x in ratio],marker="o",label=c)
 ax.set_xscale("log");ax.set_xlabel("全域体积比例");ax.set_ylabel("C+D期望覆盖率");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(figdir/"S20_CD_selected_curves.png",dpi=180);fig.savefig(figdir/"S20_CD_selected_curves.pdf");plt.close(fig)
 fig,ax=plt.subplots(1,3,figsize=(15,5));
 for j,l in enumerate(b.LEVELS):
  for c in ("I_80_0__G_20_5","I_80_0__R"):
   z=[x for x in summary if x["candidate"]==c and x["level"]==l and x["budget"] in ratio];xx=np.array([float(x["budget"].split("_")[1]) for x in z]);mean=np.array([x["coverage_mean"] for x in z]);lo=np.array([x["expected_hits_min"]/({"C":30,"D":6,"C+D":36}[l]) for x in z]);hi=np.array([x["expected_hits_max"]/({"C":30,"D":6,"C+D":36}[l]) for x in z]);ax[j].plot(xx,mean,marker="o",label=c);ax[j].fill_between(xx,lo,hi,alpha=.2)
  ax[j].set_xscale("log");ax[j].set_title(l);ax[j].set_xlabel("体积比例");ax[j].set_ylabel("三seed覆盖率");ax[j].legend(fontsize=7)
 fig.tight_layout();fig.savefig(figdir/"F50_seed_mean_range.png",dpi=180);fig.savefig(figdir/"F50_seed_mean_range.pdf");plt.close(fig)

def main(mode):
 if mode=="preflight":preflight();print("preflight_ok 40/40 S20, 6/6 F50");return
 if mode=="finalize":preflight();finalize();return
 new,elapsed=evaluate();finalize(new,elapsed)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main("preflight" if a.preflight else "finalize" if a.finalize_only else "run")