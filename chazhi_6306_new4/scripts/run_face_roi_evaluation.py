"""face_roi_evaluation_v1：冻结模型工作面邻域评价唯一入口。"""
from __future__ import annotations
import argparse,csv,gc,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

import face_roi_evaluation as f
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,dense_prob,make_model,sequences
from input_target_factorial import InputCache
from input_bandwidth_selection import kde_constants,kde_predictions

OUT=ROOT/"results/face_roi_evaluation_v1"
CHECKPOINTS={s:ROOT/f"results/input_target_factorial_v1/checkpoints/final_I_80_0__R_seed{s}.pt" for s in (42,43,44)}
CASES=("2022-08-12","2022-09-04","2022-05-15")

def process_exists(pid):
 if os.name!="nt":
  try:os.kill(pid,0);return True
  except ProcessLookupError:return False
  except PermissionError:return True
 out=subprocess.check_output(["tasklist","/FI",f"PID eq {pid}","/FO","CSV","/NH"],text=True,encoding="mbcs",errors="replace")
 return any(len(row)>1 and row[1].strip()==str(pid) for row in csv.reader(out.splitlines()))

def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/"run.lock"
 if p.exists():
  pid=int(p.read_text())
  if process_exists(pid):raise RuntimeError(f"已有本任务进程 PID={pid}")
  p.unlink()
 p.write_text(str(os.getpid()));return p

def gpu():
 if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("必要NN推理必须使用RTX 4080 SUPER")
 return {"name":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
         "memory_GiB":torch.cuda.get_device_properties(0).total_memory/2**30}

def load_json_rows(path):
 q=json.loads(Path(path).read_text(encoding="utf8"));return q["metric_rows"],q["budget_rows"],q.get("cases",{})

def save_block(path,key,metrics,budgets,cases):
 f.atomic_json(path,{"complete":True,"cache_key":key,"metric_rows":metrics,"budget_rows":budgets,"cases":cases})

def roi_tables(data,faces,volume):
 daily=[];membership=[];by_day={}
 for i in map(int,data.splits["validation"]):
  face=f.dminus1_face(data.days[i],faces);rois={w:f.roi_geometry(data,face,w) for w in f.WINDOWS} if face["valid"] else {}
  by_day[i]=(face,rois)
  if not face["valid"]:
   daily.append({"date":str(data.days[i]),"position_valid":False,"position_source_day":face["position_source_day"],"invalid_reason":face["invalid_reason"],"production_status":str(data.status[i])});continue
  for w,r in rois.items():
   mask3=np.broadcast_to(r["xy_mask"][None],volume.shape);vr=float(volume[mask3].sum())
   row={"date":str(data.days[i]),"window":f"W{w}","position_valid":True,"position_source_day":face["position_source_day"],"face_u_m":face["face_u_m"],"v_min_m":face["v_min_m"],"v_max_m":face["v_max_m"],"position_kind":face["position_kind"],"survey_verified":face["survey_verified"],"available_at":face["available_at"] or "NA","production_status":str(data.status[i]),"V_R_m3":vr,"V_all_m3":float(volume.sum()),"V_R_fraction":vr/volume.sum(),"global_10pct_over_V_R":.1*volume.sum()/vr,**{k:v for k,v in r.items() if k not in ("xy_mask","half_width_m")}}
   for lev,gs in f.LEVELS.items():
    ev=[e for e in data.events[i] if e[0] in gs];row[f"N_{lev}_all"]=sum(e[4] for e in ev);row[f"N_{lev}_in"]=sum(e[4] for e in ev if f.event_inside(e,r));row[f"N_{lev}_out"]=row[f"N_{lev}_all"]-row[f"N_{lev}_in"]
   daily.append(row)
  for e in data.events[i]:
   if e[0] not in (2,3):continue
   for w,r in rois.items():membership.append({"date":str(data.days[i]),"source_row":e[5],"event_id":e[10],"level":"C" if e[0]==2 else "D","x_m":e[6],"y_m":e[7],"z_m":e[8],"window":f"W{w}","inside":f.event_inside(e,r),"position_source_day":face["position_source_day"]})
 return daily,membership,by_day

def eval_one(method,seed,i,mu,p4,data,volume,rois):
 metrics=[];budgets=[]
 for lev,gs in f.LEVELS.items():
  rate,p=f.combine_levels(mu,p4,gs);ev=[e for e in data.events[i] if e[0] in gs]
  a,b=f.evaluate_distribution(method,seed,data.days[i],lev,rate,p,ev,volume,rois);metrics+=a;budgets+=b
 return metrics,budgets

def projections(rate,p):return {"xy":(rate*p).sum(0).tolist(),"xz":(rate*p).sum(1).tolist(),"yz":(rate*p).sum(2).tolist(),"mu":rate}

def run_predictions(data,ze,agg,xz,yz,w,records,volume,by_day,protocol,resume):
 cache_dir=OUT/"cache";cache_dir.mkdir(exist_ok=True);case_set=set(CASES);allm=[];allb=[];case_store={};counts={"nn_model_days":0,"nn_model_days_reused":0,"kde_fields":0,"kde_fields_reused":0,"face_reference_fields":0,"face_reference_fields_reused":0};dev=torch.device("cuda");cache=InputCache(data,xz,yz,w,dev,"I_80_0")
 ids=list(map(int,data.splits["validation"]));blocks=[ids[j:j+50] for j in range(0,len(ids),50)]
 for seed,cp in CHECKPOINTS.items():
  q=torch.load(cp,map_location=dev,weights_only=False);m=make_model(data,ze,agg,dev);m.load_state_dict(q["state_dict"]);m.eval()
  for bi,block in enumerate(blocks):
   path=cache_dir/f"nn_seed{seed}_block{bi:02d}.json";key={"protocol_sha256":protocol["protocol_sha256"],"checkpoint_sha256":f.sha256(cp),"dates":[str(data.days[i]) for i in block]}
   if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:
    a,b,c=load_json_rows(path);allm+=a;allb+=b;case_store.update(c);counts["nn_model_days_reused"]+=len(block);continue
   bm=[];bb=[];bc={};t=time.perf_counter()
   with torch.inference_mode():
    for i in block:
     x,a,z,y,h,r=sequences(cache,[i])
     with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,h,r)
     mu,p=dense_prob(mu,lxy,lrz);u=mu[0].cpu().numpy().astype(np.float64);p4=p[0].cpu().numpy();face,rois=by_day[i]
     x1,x2=eval_one("NN",seed,i,u,p4,data,volume,rois);bm+=x1;bb+=x2
     if str(data.days[i]) in case_set:
      rate,pcd=f.combine_levels(u,p4,(2,3));bc[f"NN_seed{seed}_{data.days[i]}"]=projections(rate,pcd)
     counts["nn_model_days"]+=1
   save_block(path,key,bm,bb,bc);allm+=bm;allb+=bb;case_store.update(bc);print("nn_block",seed,bi,len(block),"seconds",time.perf_counter()-t,flush=True)
  del m;torch.cuda.empty_cache()
 del cache;torch.cuda.empty_cache();gc.collect()
 constants=kde_constants(data,records,volume)
 for bi,block in enumerate(blocks):
  path=cache_dir/f"kde_block{bi:02d}.json";key={"protocol_sha256":protocol["protocol_sha256"],"method":"KDE_XY80_Z10","dates":[str(data.days[i]) for i in block]}
  if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:
   a,b,c=load_json_rows(path);allm+=a;allb+=b;case_store.update(c);counts["kde_fields_reused"]+=len(block);continue
  bm=[];bb=[];bc={};t=time.perf_counter()
  for i,u,p4 in kde_predictions(data,records,volume,80,10,constants,block):
   face,rois=by_day[i];x1,x2=eval_one("KDE", "baseline",i,u,p4,data,volume,rois);bm+=x1;bb+=x2
   if str(data.days[i]) in case_set:
    rate,pcd=f.combine_levels(u,p4,(2,3));bc[f"KDE_{data.days[i]}"]=projections(rate,pcd)
   counts["kde_fields"]+=1
  save_block(path,key,bm,bb,bc);allm+=bm;allb+=bb;case_store.update(bc);print("kde_block",bi,len(block),"seconds",time.perf_counter()-t,flush=True)
 params=json.loads((OUT/"face_reference.json").read_text(encoding="utf8"))["parameters"]
 for bi,block in enumerate(blocks):
  path=cache_dir/f"face_reference_block{bi:02d}.json";key={"protocol_sha256":protocol["protocol_sha256"],"parameters":params,"dates":[str(data.days[i]) for i in block]}
  if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:
   a,b,c=load_json_rows(path);allm+=a;allb+=b;case_store.update(c);counts["face_reference_fields_reused"]+=sum(bool(by_day[i][1]) for i in block);continue
  bm=[];bb=[];bc={}
  for i in block:
   face,rois=by_day[i]
   if not rois:continue
   p=f.face_reference_probability(data,face,params)
   for lev,gs in f.LEVELS.items():
    ev=[e for e in data.events[i] if e[0] in gs];a,b=f.evaluate_distribution("FACE_REF","train_fixed",data.days[i],lev,1.,p,ev,volume,rois);bm+=a;bb+=b
   if str(data.days[i]) in case_set:bc[f"FACE_REF_{data.days[i]}"]=projections(1.,p)
   counts["face_reference_fields"]+=1
  save_block(path,key,bm,bb,bc);allm+=bm;allb+=bb;case_store.update(bc)
 return allm,allb,case_store,counts

def finite_values(rows,key):
 out=[]
 for r in rows:
  v=r.get(key,"NA")
  try:v=float(v)
  except (ValueError,TypeError):continue
  if np.isfinite(v):out.append(v)
 return out

def summarize(metrics,budgets):
 rows=[]
 keys=[]
 for r in metrics:keys.append((r["method"],str(r["seed"]),r["level"],r["window"]))
 for method,seed,lev,win in dict.fromkeys(keys):
  z=[r for r in metrics if (r["method"],str(r["seed"]),r["level"],r["window"])==(method,seed,lev,win)];n=sum(float(r["N_in"]) for r in z);nall=sum(float(r["N_all"]) for r in z)
  q={"method":method,"seed":seed,"level":lev,"window":win,"days":len(z),"N_all_sum":nall,"N_in_sum":n,"N_out_sum":sum(float(r["N_out"]) for r in z),"mu_all_sum":sum(float(r["mu_all"]) for r in z),"mu_in_sum":sum(float(r["mu_in"]) for r in z),"mean_p_R":float(np.mean([float(r["p_R"]) for r in z]))}
  if method in ("NN","KDE"):q.update({"daily_MAE_in":float(np.mean([abs(float(r["mu_in"])-float(r["N_in"])) for r in z])),"roi_count_poisson_nll_per_day":sum(finite_values(z,"roi_count_poisson_nll"))/len(z) if win!="full" else "NA"})
  q["position_nll_per_event"]=sum(finite_values(z,"full_position_nll_sum"))/nall if nall else "NA"
  q["conditional_nll_per_in_event"]=sum(finite_values(z,"conditional_position_nll_sum"))/n if n else "NA"
  q["information_gain_per_in_event"]=sum(finite_values(z,"information_gain_sum"))/n if n else "NA";rows.append(q)
 bsum=[]
 bkeys=[(r["method"],str(r["seed"]),r["level"],r["scope"],r["window"],r["budget_kind"],r["budget"]) for r in budgets]
 for key in dict.fromkeys(bkeys):
  z=[r for r in budgets if (r["method"],str(r["seed"]),r["level"],r["scope"],r["window"],r["budget_kind"],r["budget"])==key];den=sum(float(r["N_denominator"]) for r in z);hits=sum(finite_values(z,"expected_hits"));denall=sum(float(r.get("N_all_denominator",r["N_denominator"])) for r in z)
  bsum.append({"method":key[0],"seed":key[1],"level":key[2],"scope":key[3],"window":key[4],"budget_kind":key[5],"budget":key[6],"valid_event_days":len(z),"events_denominator":den,"all_events_denominator":denall,"expected_hits":hits,"coverage":hits/den if den else "NA","coverage_over_all":hits/denall if denall else "NA","mean_budget_m3":float(np.mean([float(r["budget_m3"]) for r in z]))})
 return rows,bsum

def seed_summary(rows):
 out=[]
 group=[(r["method"],r["level"],r["window"]) for r in rows]
 for k in dict.fromkeys(group):
  z=[r for r in rows if (r["method"],r["level"],r["window"])==k]
  for metric in ("position_nll_per_event","conditional_nll_per_in_event","information_gain_per_in_event","daily_MAE_in","mean_p_R"):
   vals=finite_values(z,metric)
   if vals:out.append({"method":k[0],"level":k[1],"window":k[2],"metric":metric,"seed_count":len(vals),"mean":float(np.mean(vals)),"std":float(np.std(vals)),"min":min(vals),"max":max(vals)})
 return out

def plots(roi_daily,summary,bsum,cases,data):
 font=Path(r"C:\Windows\Fonts\msyh.ttc")
 if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 d=OUT/"figures";d.mkdir(exist_ok=True);manifest=[]
 valid=[r for r in roi_daily if r.get("window")=="W200"];x=np.arange(len(valid));fig,ax=plt.subplots(figsize=(12,5));ax.plot(x,[float(r["V_R_fraction"]) for r in valid],label="W200/全域");ax.plot(x,[.1/float(r["V_R_fraction"]) for r in valid],label="全域10%/W200");ax.set_xlabel("有效位置日序号");ax.legend();ax.set_title("D-1工作面代理下W200体积尺度");fig.tight_layout();stem=d/"01_roi_volume";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);manifest.append({"figure":"01_roi_volume","source":"roi_daily.csv"})
 for num,(scope,win,title) in enumerate((("full","full","完整域小体积预算覆盖"),("roi","W200","W200内部预算覆盖")),2):
  fig,ax=plt.subplots(figsize=(8,5))
  for method in ("NN","KDE","FACE_REF"):
   z=[r for r in bsum if r["scope"]==scope and r["window"]==win and r["level"]=="C+D" and r["budget_kind"]=="fraction" and r["method"]==method]
   if not z:continue
   xs=sorted(set(float(r["budget"]) for r in z));ys=[];lo=[];hi=[]
   for q in xs:
    a=[float(r["coverage"]) for r in z if float(r["budget"])==q];ys.append(np.mean(a));lo.append(min(a));hi.append(max(a))
   ax.plot(np.array(xs)*100,ys,marker="o",label=method);ax.fill_between(np.array(xs)*100,lo,hi,alpha=.15)
  ax.set_xlabel("体积预算（%）");ax.set_ylabel("事件加权期望覆盖");ax.set_title(title);ax.legend();fig.tight_layout();stem=d/f"0{num}_{scope}_coverage";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);manifest.append({"figure":stem.name,"source":"fixed_volume_summary.csv"})
 z=[r for r in summary if r["level"]=="C+D" and r["window"]=="W200"];fig,axs=plt.subplots(1,2,figsize=(11,4));labels=[f"{r['method']}-{r['seed']}" for r in z];axs[0].bar(np.arange(len(z)),[float(r["conditional_nll_per_in_event"]) for r in z]);axs[1].bar(np.arange(len(z)),[float(r.get("mean_p_R",0)) for r in z]);
 for ax in axs:ax.set_xticks(np.arange(len(z)),labels,rotation=55,ha="right")
 axs[0].set_title("W200条件位置NLL/事件");axs[1].set_title("预测质量进入W200比例");fig.tight_layout();stem=d/"04_conditional_nll_mass";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);manifest.append({"figure":stem.name,"source":"seed_summary.csv"})
 for j,day in enumerate(CASES,5):
  keys=[k for k in cases if k.endswith(day) and (k.startswith("NN_seed42") or k.startswith("KDE_") or k.startswith("FACE_REF_"))]
  fig,axs=plt.subplots(len(keys),3,figsize=(13,3.5*len(keys)),squeeze=False)
  for row,k in enumerate(keys):
   for col,a in enumerate(("xy","xz","yz")):
    im=axs[row,col].imshow(np.asarray(cases[k][a]),origin="lower",aspect="auto",cmap="magma");axs[row,col].set_title(f"{k} {a.upper()}");fig.colorbar(im,ax=axs[row,col],fraction=.03)
  fig.suptitle(f"冻结方法投影对照｜{day}（工程ROI由D-1位置定义）");fig.tight_layout();stem=d/f"{j:02d}_case_{day}";fig.savefig(stem.with_suffix(".png"),dpi=180);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);manifest.append({"figure":stem.name,"source":"fixed_case_projections.json"})
 f.write_csv(OUT/"figure_manifest.csv",manifest)

def finalize(data,roi_daily,membership,metrics,budgets,cases,runtime):
 f.write_csv(OUT/"roi_daily.csv",roi_daily);f.write_csv(OUT/"event_roi_membership.csv",membership);f.write_csv(OUT/"daily_metrics.csv",metrics);f.write_csv(OUT/"budget_daily.csv",budgets)
 summary,bsum=summarize(metrics,budgets);seeds=seed_summary(summary);f.write_csv(OUT/"metrics_by_seed.csv",summary);f.write_csv(OUT/"fixed_volume_summary.csv",bsum);f.write_csv(OUT/"seed_summary.csv",seeds)
 paired=[]
 for r in seeds:
  if r["method"]!="NN":continue
  for base in ("KDE","FACE_REF"):
   q=next((x for x in seeds if x["method"]==base and x["level"]==r["level"] and x["window"]==r["window"] and x["metric"]==r["metric"]),None)
   if q:paired.append({"level":r["level"],"window":r["window"],"metric":r["metric"],"comparison":f"NN_minus_{base}","difference":r["mean"]-q["mean"]})
 f.write_csv(OUT/"paired_differences.csv",paired);f.atomic_json(OUT/"fixed_case_projections.json",cases);plots(roi_daily,summary,bsum,cases,data)
 valid=[r for r in roi_daily if r.get("window")=="W200"];wstats={w:[r for r in roi_daily if r.get("window")==f"W{w}"] for w in f.WINDOWS}
 key={}
 for w,z in wstats.items():key[f"W{w}"]={"valid_days":len(z),"mean_volume_fraction":float(np.mean([float(r["V_R_fraction"]) for r in z])),"CD_all":sum(int(r["N_C+D_all"]) for r in z),"CD_in":sum(int(r["N_C+D_in"]) for r in z),"CD_out":sum(int(r["N_C+D_out"]) for r in z),"global_10pct_equivalent_ROIs":float(np.mean([float(r["global_10pct_over_V_R"]) for r in z]))}
 checks={"N_conservation":all(int(r["N_C+D_all"])==int(r["N_C+D_in"])+int(r["N_C+D_out"]) for r in valid),"roi_nested":all(wstats[100][j]["V_R_m3"]<=wstats[200][j]["V_R_m3"]<=wstats[300][j]["V_R_m3"] for j in range(len(wstats[100]))),"validation_days":365,"valid_position_days":len(valid),"invalid_position_days":365-len(valid),"key_roi":key}
 f.atomic_json(OUT/"numeric_checks.json",checks);f.atomic_json(OUT/"runtime_summary.json",runtime)
 cd=[r for r in summary if r["level"]=="C+D" and r["window"] in ("full","W200")]
 lines=["# 工作面邻域冻结模型评价","","本评价使用2022开发验证期，不是独立测试；工作面位置是D-1回顾性代理，`survey_verified=false`、历史可用时间未核实。Z绝对基准与监测完整性仍pending。","", "## 工作面与事件归属",f"- 有效D-1 reported位置日 {checks['valid_position_days']}，无效 {checks['invalid_position_days']}。"]
 for w,q in key.items():lines.append(f"- {w}：平均占全域 {100*q['mean_volume_fraction']:.3f}%，C+D域内/全部/域外={q['CD_in']}/{q['CD_all']}/{q['CD_out']}；全域10%预算平均相当于 {q['global_10pct_equivalent_ROIs']:.3f} 个该窗口。")
 lines += ["","## 位置与次数核心指标","|方法|seed|范围|位置NLL/事件|条件NLL/域内事件|信息增益/域内事件|p(R)|域内日MAE|","|---|---:|---|---:|---:|---:|---:|---:|"]
 for r in cd:lines.append(f"|{r['method']}|{r['seed']}|{r['window']}|{r['position_nll_per_event']}|{r['conditional_nll_per_in_event']}|{r['information_gain_per_in_event']}|{float(r['mean_p_R']):.4f}|{r.get('daily_MAE_in','NA')}|")
 lines += ["","## 解释边界","- 固定m³预算及百分比预算采用等密度边界组按体积比例分配，因此命中数是期望命中，可为小数；区域不要求连通。","- 工作面参照只比较空间形状，不使用目标日次数，不将其伪装为总量模型。","- ROI仅为评价索引；NN和KDE均在完整域预测，未在ROI外置零。","- 下一步最多建议一项：先补齐并前瞻核验工作面位置/生产信息的历史可用性，再决定是否改变模型或监督；本任务不执行。"]
 (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8")
 completion={"status":"completed_and_stopped","task_id":"face_roi_evaluation_v1","training_runs":0,"optimizer_updates":0,"evaluation_2023_2024":False,"triplane_training_started":False,**runtime["counts"],"valid_position_days":checks["valid_position_days"],"invalid_position_days":checks["invalid_position_days"],"artifacts":["protocol.json","model_manifest.json","face_reference.json","roi_daily.csv","event_roi_membership.csv","metrics_by_seed.csv","seed_summary.csv","paired_differences.csv","fixed_volume_summary.csv","figures/","README_中文.md","numeric_checks.json","runtime_summary.json"]};f.atomic_json(OUT/"completion.json",completion);return checks,summary,completion

def main(finalize_only=False,resume=False):
 lk=lock();started=time.perf_counter()
 try:
  data=build_data();faces=f.load_face_rows();volume=f.volume_grid(data);roi_daily,membership,by_day=roi_tables(data,faces,volume);params,samples=f.fit_face_reference(data,faces)
  if not params.get("constructible"):raise RuntimeError("训练期工作面参照有效事件不足2")
  f.atomic_json(OUT/"face_reference.json",{"parameters":params,"fit_samples":samples,"rule":"train C+D only; event-day D-1 reported_valid; independent Gaussian CDF; physical-thickness-uniform Z"})
  cps={str(s):{"path":str(p.relative_to(ROOT)),"sha256":f.sha256(p),"best_epoch":torch.load(p,map_location="cpu",weights_only=False)["best_epoch"]} for s,p in CHECKPOINTS.items()}
  protocol={"task_id":"face_roi_evaluation_v1","source_sha256":data.metadata["source_sha256"],"domain_sha256":f.sha256(ROOT/"config/domain.json"),"face_positions_sha256":f.sha256(ROOT/"data/reference/mining_positions_calibrated.csv"),"production_sha256":f.sha256(ROOT/"data/reference/production_daily.csv"),"bandwidth_selection_sha256":f.sha256(ROOT/"results/input_bandwidth_selection_v1/bandwidth_selection.json"),"validation":"2022 only","position":"target day D uses D-1 reported_valid only","windows":{"W100":100,"W200":200,"W300":300,"y_buffer_m":50,"z":"full"},"budget_rule":"exact density ties share a common fractional inclusion; no density rounding","global_budgets":f.GLOBAL_BUDGETS,"roi_budgets":f.ROI_BUDGETS,"fixed_m3":f.FIXED_BUDGETS,"checkpoints":cps};protocol["protocol_sha256"]=f.protocol_hash(protocol);f.atomic_json(OUT/"protocol.json",protocol);f.atomic_json(OUT/"model_manifest.json",{"NN":cps,"KDE":{"xy_sigma_m":80,"z_sigma_m":10,"background":.01},"FACE_REF":params,"training_runs":0})
  if finalize_only:
   paths=sorted((OUT/"cache").glob("*_block*.json"));expected=3*8+8+8
   if len(paths)!=expected:raise RuntimeError(f"finalize-only缓存不完整: {len(paths)}/{expected}")
   metrics=[];budgets=[];cases={};counts={"nn_model_days":0,"nn_model_days_reused":1095,"kde_fields":0,"kde_fields_reused":365,"face_reference_fields":0,"face_reference_fields_reused":sum(bool(by_day[i][1]) for i in data.splits["validation"])}
   for p in paths:a,b,c=load_json_rows(p);metrics+=a;budgets+=b;cases.update(c)
   device="CPU finalize-only"
  else:
   info=gpu();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);metrics,budgets,cases,counts=run_predictions(data,ze,agg,xz,yz,w,records,volume,by_day,protocol,resume);device=info
  runtime={"elapsed_seconds":time.perf_counter()-started,"device":device,"counts":counts,"cache_blocks":40,"training_runs":0,"optimizer_updates":0};checks,summary,completion=finalize(data,roi_daily,membership,metrics,budgets,cases,runtime);print("completed_and_stopped",json.dumps({"key_roi":checks["key_roi"],"counts":counts},ensure_ascii=False),flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only,a.resume)