"""face_roi_multiscale_evaluation_v2 独立冻结评价入口。"""
from __future__ import annotations
import argparse,csv,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import face_roi_multiscale_evaluation as f
import face_roi_evaluation as old
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,dense_prob,make_model,sequences
from input_target_factorial import InputCache
from input_bandwidth_selection import kde_constants,kde_predictions

OUT=ROOT/"results/face_roi_multiscale_evaluation_v2";OLD=ROOT/"results/face_roi_evaluation_v1";CAND=ROOT/"results/training_face_relative_distribution_v1/candidate_windows.csv"
CPS={s:ROOT/f"results/input_target_factorial_v1/checkpoints/final_I_80_0__R_seed{s}.pt" for s in (42,43,44)};CASES=("2022-08-12","2022-09-04","2022-05-15")

def rows(p):
 with Path(p).open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/"run.lock"
 if p.exists():
  try:pid=int(p.read_text());os.kill(pid,0);raise RuntimeError(f"已有进程{pid}")
  except ProcessLookupError:p.unlink()
 p.write_text(str(os.getpid()));return p
def save(path,key,m,b,c):old.atomic_json(path,{"complete":True,"cache_key":key,"metric_rows":m,"budget_rows":b,"cases":c})
def loadblock(p):
 q=json.loads(p.read_text(encoding="utf8"));return q["metric_rows"],q["budget_rows"],q.get("cases",{})

def setup_geometry(data,volume):
 cr={"R"+r["target"].replace("pct",""):(float(r["back_m"]),float(r["front_m"]),float(r["low_y_m"]),float(r["high_y_m"])) for r in rows(CAND) if r["kind"]=="training_candidate"};faces=old.load_face_rows();daily=[];membership=[];by={}
 for i in map(int,data.splits["validation"]):
  face=old.dminus1_face(data.days[i],faces);rois={k:f.roi_geometry(data,face,v) for k,v in cr.items()} if face["valid"] else {};by[i]=(face,rois)
  if not face["valid"]:daily.append({"date":str(data.days[i]),"position_valid":False,"invalid_reason":face["invalid_reason"],"position_source_day":face["position_source_day"],"production_status":str(data.status[i])});continue
  for name,r in rois.items():
   mask=np.broadcast_to(r["xy_mask"][None],volume.shape);q={"date":str(data.days[i]),"window":name,"position_valid":True,"position_source_day":face["position_source_day"],"production_status":str(data.status[i]),"face_u_m":face["face_u_m"],"v_min_m":face["v_min_m"],"v_max_m":face["v_max_m"],"V_R_m3":float(volume[mask].sum()),"V_all_m3":float(volume.sum()),**{k:v for k,v in r.items() if k!="xy_mask"}}
   for lev,gs in f.LEVELS.items():
    ev=[e for e in data.events[i] if e[0] in gs];q[f"N_{lev}_all"]=sum(e[4] for e in ev);q[f"N_{lev}_in"]=sum(e[4] for e in ev if r["xy_mask"][e[2],e[3]]);q[f"N_{lev}_out"]=q[f"N_{lev}_all"]-q[f"N_{lev}_in"]
   daily.append(q)
  for e in data.events[i]:
   if e[0] not in (2,3):continue
   for name,r in rois.items():membership.append({"date":str(data.days[i]),"source_row":e[5],"event_id":e[10],"level":"C" if e[0]==2 else "D","window":name,"inside":bool(r["xy_mask"][e[2],e[3]]),"x_m":e[6],"y_m":e[7],"z_m":e[8]})
 return cr,daily,membership,by

def old_full():
 m=[];b=[]
 for p in sorted((OLD/"cache").glob("nn_seed*_block*.json"))+sorted((OLD/"cache").glob("kde_block*.json")):
  a,x,_=loadblock(p);m += [{"method":r["method"],"seed":r["seed"],"date":r["date"],"level":r["level"],"window":"full","N_all":r["N_all"],"N_in":r["N_all"],"N_out":0,"mu_all":r["mu_all"],"mu_in":r["mu_all"],"mu_out":0,"p_R":1,"position_nll_sum":r["full_position_nll_sum"],"count_nll":r["full_count_poisson_nll"],"reused_v1":True} for r in a if r["window"]=="full"]
  b += [{"method":r["method"],"seed":r["seed"],"date":r["date"],"level":r["level"],"scope":"full","window":"full","budget_kind":"fraction","budget":r["budget"],"budget_m3":r["budget_m3"],"N_in_denominator":r["N_denominator"],"N_all_denominator":r["N_denominator"],"expected_hits":r["expected_hits"],"applicable":True,"reused_v1":True} for r in x if r["scope"]=="full" and r["budget_kind"]=="fraction"]
 return m,b

def evalday(method,seed,i,mu,p4,data,volume,rois,full_fraction):
 mm=[];bb=[]
 for lev,gs in f.LEVELS.items():
  rate,p=f.combine(mu,p4,gs);ev=[e for e in data.events[i] if e[0] in gs];a,b=f.evaluate(method,seed,data.days[i],lev,rate,p,ev,volume,rois,full_fraction);mm += [r for r in a if r["window"]!="full"];bb += b
 return mm,bb
def case(rate,p):return {"xy":(rate*p).sum(0).tolist(),"mu":rate}

def compute(data,volume,by,protocol,resume):
 ids=list(map(int,data.splits["validation"]));blocks=[ids[j:j+50] for j in range(0,365,50)];cache_dir=OUT/"cache";cache_dir.mkdir(exist_ok=True);xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=build_sparse_xyz(data,ze);counts={"new_nn_model_days":0,"new_kde_fields":0,"face_reference_fields":0,"uniform_fields":0,"reused_nn_full_model_days":1095,"reused_kde_full_days":200};allm=[];allb=[];cases={};dev=torch.device("cuda")
 if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("需要RTX 4080 SUPER")
 ic=InputCache(data,xz,yz,w,dev,"I_80_0")
 for seed,cp in CPS.items():
  q=torch.load(cp,map_location=dev,weights_only=False);model=make_model(data,ze,agg,dev);model.load_state_dict(q["state_dict"]);model.eval()
  for bi,block in enumerate(blocks):
   path=cache_dir/f"nn_seed{seed}_block{bi:02d}.json";key={"protocol":protocol["protocol_sha256"],"checkpoint":old.sha256(cp),"dates":[str(data.days[i]) for i in block]}
   if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:a,b,c=loadblock(path);allm+=a;allb+=b;cases.update(c);continue
   mm=[];bb=[];cc={};t=time.perf_counter()
   with torch.inference_mode():
    for i in block:
     x,a,z,y,h,r=sequences(ic,[i])
     with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(x,a,z,h,r)
     mu,p=dense_prob(mu,lxy,lrz);u=mu[0].cpu().numpy().astype(np.float64);p4=p[0].cpu().numpy();face,rois=by[i];x1,x2=evalday("NN",seed,i,u,p4,data,volume,rois,False);mm+=x1;bb+=x2
     if str(data.days[i]) in CASES:
      rate,pc=f.combine(u,p4,(2,3));cc[f"NN_seed{seed}_{data.days[i]}"]=case(rate,pc)
     counts["new_nn_model_days"]+=1
   save(path,key,mm,bb,cc);allm+=mm;allb+=bb;cases.update(cc);print("NN",seed,bi,len(block),round(time.perf_counter()-t,2),flush=True)
  del model;torch.cuda.empty_cache()
 del ic;torch.cuda.empty_cache();gc.collect();constants=kde_constants(data,records,volume)
 for bi,block in enumerate(blocks):
  path=cache_dir/f"kde_block{bi:02d}.json";key={"protocol":protocol["protocol_sha256"],"method":"XY80_Z10","dates":[str(data.days[i]) for i in block]}
  if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:a,b,c=loadblock(path);allm+=a;allb+=b;cases.update(c);continue
  mm=[];bb=[];cc={};t=time.perf_counter()
  for i,u,p4 in kde_predictions(data,records,volume,80,10,constants,block):
   face,rois=by[i];x1,x2=evalday("KDE","baseline",i,u,p4,data,volume,rois,str(data.days[i])>"2022-07-19");mm+=x1;bb+=x2
   if str(data.days[i]) in CASES:
    rate,pc=f.combine(u,p4,(2,3));cc[f"KDE_{data.days[i]}"]=case(rate,pc)
   counts["new_kde_fields"]+=1
  save(path,key,mm,bb,cc);allm+=mm;allb+=bb;cases.update(cc);print("KDE",bi,len(block),round(time.perf_counter()-t,2),flush=True)
 params=json.loads((OLD/"face_reference.json").read_text(encoding="utf8"))["parameters"]
 for bi,block in enumerate(blocks):
  path=cache_dir/f"reference_block{bi:02d}.json";key={"protocol":protocol["protocol_sha256"],"params":params,"dates":[str(data.days[i]) for i in block]}
  if path.exists() and json.loads(path.read_text(encoding="utf8")).get("cache_key")==key:a,b,c=loadblock(path);allm+=a;allb+=b;cases.update(c);continue
  mm=[];bb=[];cc={}
  for i in block:
   face,rois=by[i]
   if not rois:continue
   pr=old.face_reference_probability(data,face,params);un=volume/volume.sum()
   for method,p in (("FACE_REF",pr),("UNIFORM",un)):
    for lev,gs in f.LEVELS.items():
     ev=[e for e in data.events[i] if e[0] in gs];a,b=f.evaluate(method,"shape",data.days[i],lev,1,p,ev,volume,rois,True);mm+=a;bb+=b
    if str(data.days[i]) in CASES:cc[f"{method}_{data.days[i]}"]=case(1,p)
   counts["face_reference_fields"]+=1;counts["uniform_fields"]+=1
  save(path,key,mm,bb,cc);allm+=mm;allb+=bb;cases.update(cc)
 return allm,allb,cases,counts

def finite(r,k):
 try:v=float(r.get(k,"NA"));return v if np.isfinite(v) else None
 except:return None
def aggregate(metrics,budgets):
 sm=[]
 for key in dict.fromkeys((r["method"],str(r["seed"]),r["level"],r["window"]) for r in metrics):
  z=[r for r in metrics if (r["method"],str(r["seed"]),r["level"],r["window"])==key];na=sum(float(r["N_all"]) for r in z);ni=sum(float(r.get("N_in",r["N_all"])) for r in z);shape=key[0] in ("FACE_REF","UNIFORM");q={"method":key[0],"seed":key[1],"level":key[2],"window":key[3],"days":len(z),"N_all":na,"N_in":ni,"N_out":sum(float(r.get("N_out",0)) for r in z),"mu_all":"NA" if shape else sum(float(r["mu_all"]) for r in z),"mu_in":"NA" if shape else sum(float(r.get("mu_in",r["mu_all"])) for r in z),"mean_p_R":float(np.mean([float(r.get("p_R",1)) for r in z]))}
  pn=[finite(r,"position_nll_sum") for r in z];cn=[finite(r,"conditional_nll_sum") for r in z];ig=[finite(r,"information_gain_sum") for r in z];q["position_nll_per_event"]=sum(x for x in pn if x is not None)/na if na else "NA";q["conditional_nll_per_in_event"]=sum(x for x in cn if x is not None)/ni if ni else "NA";q["information_gain_per_in_event"]=sum(x for x in ig if x is not None)/ni if ni else "NA"
  if key[0] in ("NN","KDE"):q["daily_mae_in"]=float(np.mean([abs(float(r.get("mu_in",r["mu_all"]))-float(r.get("N_in",r["N_all"]))) for r in z]));q["daily_mae_all"]=float(np.mean([abs(float(r["mu_all"])-float(r["N_all"])) for r in z]))
  sm.append(q)
 bs=[]
 for key in dict.fromkeys((r["method"],str(r["seed"]),r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"])) for r in budgets):
  z=[r for r in budgets if (r["method"],str(r["seed"]),r["level"],r["scope"],r["window"],r["budget_kind"],float(r["budget"]))==key and r.get("applicable",True)];ni=sum(float(r["N_in_denominator"]) for r in z);na=sum(float(r["N_all_denominator"]) for r in z);hit=sum(float(r["expected_hits"]) for r in z);bs.append({"method":key[0],"seed":key[1],"level":key[2],"scope":key[3],"window":key[4],"budget_kind":key[5],"budget":key[6],"applicable_days":len(z),"N_in_denominator":ni,"N_all_denominator":na,"expected_hits":hit,"coverage_in":hit/ni if ni else "NA","coverage_over_all":hit/na if na else "NA","mean_budget_m3":float(np.mean([float(r["budget_m3"]) for r in z]))})
 return sm,bs

def repair_summary_inputs(data,metrics,budgets):
 """仅由已缓存短表恢复KDE全域行，并给均匀参照解析预算。"""
 # R95包含全部2022 C+D事件；条件分解可恢复KDE后165日全域事件NLL。
 metrics=[r for r in metrics if not (r["method"]=="KDE" and r["window"]=="full")]
 for r in [x for x in metrics if x["method"]=="KDE" and x["window"]=="R95"]:
  n=float(r["N_all"]);cn=finite(r,"conditional_nll_sum");pr=float(r["p_R"])
  pn=(cn-n*float(np.log(pr))) if n and cn is not None else "NA"
  metrics.append({"method":"KDE","seed":"baseline","date":r["date"],"level":r["level"],"window":"full","N_all":n,"N_in":n,"N_out":0,"mu_all":r["mu_all"],"mu_in":r["mu_all"],"mu_out":0,"p_R":1,"position_nll_sum":pn,"count_nll":old.poisson_nll(float(r["mu_all"]),n),"restored_from_R95_decomposition":True})
 # 均匀场覆盖解析为预算体积比例；避免浮点p/V微差破坏理论平局。
 budgets=[r for r in budgets if r["method"]!="UNIFORM"]
 total=float(old.volume_grid(data).sum())
 for r in [x for x in metrics if x["method"]=="UNIFORM"]:
  nall=float(r["N_all"]);nin=float(r.get("N_in",nall));scope="full" if r["window"]=="full" else "roi";vr=total if scope=="full" else float(r["roi_volume_m3"])
  if not nall:continue
  specs=([("fraction",q,q*vr) for q in f.FULL_BUDGETS] if scope=="full" else [("fraction",q,q*vr) for q in f.ROI_BUDGETS])+[("fixed_m3",b,b) for b in f.FIXED]
  for kind,val,bm in specs:
   applicable=bm<=vr+1e-8;q=bm/vr if applicable else None
   budgets.append({"method":"UNIFORM","seed":"shape","date":r["date"],"level":r["level"],"scope":scope,"window":r["window"],"budget_kind":kind,"budget":val,"budget_m3":bm,"N_in_denominator":nin,"N_all_denominator":nall,"expected_hits":q*nin if applicable else None,"applicable":applicable,"analytic_uniform":True})
 return metrics,budgets

def plot(sm,bs,cases):
 font=Path(r"C:\Windows\Fonts\msyh.ttc");
 if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 d=OUT/"figures";d.mkdir(exist_ok=True);man=[]
 def line(name,flt,xkey,ykey,title,xlab):
  fig,ax=plt.subplots(figsize=(9,5))
  for method in ("NN","KDE","FACE_REF","UNIFORM"):
   z=[r for r in bs if flt(r) and r["method"]==method];xs=sorted(set(float(r[xkey]) for r in z));ys=[];lo=[];hi=[]
   for x in xs:a=[float(r[ykey]) for r in z if float(r[xkey])==x and r[ykey]!="NA"];ys.append(np.mean(a));lo.append(min(a));hi.append(max(a))
   if xs:ax.plot(xs,ys,marker="o",label=method);ax.fill_between(xs,lo,hi,alpha=.12)
  ax.set_title(title);ax.set_xlabel(xlab);ax.set_ylabel("C+D期望覆盖");ax.legend();fig.tight_layout();fig.savefig(d/f"{name}.png",dpi=220);fig.savefig(d/f"{name}.pdf");plt.close(fig);man.append({"figure":name,"source":"fixed_volume_comparison.csv"})
 line("01_full_fraction",lambda r:r["level"]=="C+D" and r["scope"]=="full" and r["budget_kind"]=="fraction","budget","coverage_over_all","全域多预算覆盖","全域体积比例")
 for n in ("R80","R90","R95"):line(f"02_{n}_fraction",lambda r,n=n:r["level"]=="C+D" and r["window"]==n and r["budget_kind"]=="fraction","budget","coverage_over_all",f"{n}内部预算覆盖（全域事件分母）","ROI体积比例")
 line("03_fixed_m3",lambda r:r["level"]=="C+D" and r["budget_kind"]=="fixed_m3","budget","coverage_over_all","相同绝对体积覆盖","m³")
 z=[r for r in sm if r["level"]=="C+D" and r["window"]!="full"];fig,axs=plt.subplots(1,2,figsize=(13,5));lab=[f"{r['method']}-{r['seed']}-{r['window']}" for r in z];axs[0].bar(range(len(z)),[float(r["conditional_nll_per_in_event"]) for r in z]);axs[1].bar(range(len(z)),[float(r["mean_p_R"]) for r in z]);
 for ax in axs:ax.set_xticks(range(len(z)),lab,rotation=75,ha="right",fontsize=6)
 axs[0].set_title("条件位置NLL");axs[1].set_title("预测质量p(R)");fig.tight_layout();fig.savefig(d/"04_nll_mass.png",dpi=220);fig.savefig(d/"04_nll_mass.pdf");plt.close(fig);man.append({"figure":"04_nll_mass","source":"roi_metrics.csv"})
 for j,day in enumerate(CASES,5):
  keys=[k for k in cases if k.endswith(day) and (k.startswith("NN_seed42") or k.startswith("KDE_") or k.startswith("FACE_REF"))];fig,axs=plt.subplots(1,len(keys),figsize=(5*len(keys),4),squeeze=False)
  for c,k in enumerate(keys):im=axs[0,c].imshow(np.asarray(cases[k]["xy"]),origin="lower",cmap="magma",aspect="equal");axs[0,c].set_title(k);fig.colorbar(im,ax=axs[0,c])
  fig.tight_layout();fig.savefig(d/f"{j:02d}_case_{day}.png",dpi=180);fig.savefig(d/f"{j:02d}_case_{day}.pdf");plt.close(fig);man.append({"figure":f"{j:02d}_case_{day}","source":"case_projections.json"})
 old.write_csv(OUT/"figure_manifest.csv",man)

def finalize(data,daily,membership,newm,newb,cases,counts,started):
 om,ob=old_full();metrics,budgets=repair_summary_inputs(data,om+newm,ob+newb);old.write_csv(OUT/"roi_daily.csv",daily);old.write_csv(OUT/"event_roi_membership.csv",membership);old.write_csv(OUT/"daily_metrics.csv",metrics);old.write_csv(OUT/"budget_daily.csv",budgets);sm,bs=aggregate(metrics,budgets);old.write_csv(OUT/"full_metrics.csv",[r for r in sm if r["window"]=="full"]);old.write_csv(OUT/"roi_metrics.csv",[r for r in sm if r["window"]!="full"]);old.write_csv(OUT/"fixed_volume_comparison.csv",bs)
 seed=[]
 for k in dict.fromkeys((r["method"],r["level"],r["window"]) for r in sm):
  z=[r for r in sm if (r["method"],r["level"],r["window"])==k]
  for metric in ("position_nll_per_event","conditional_nll_per_in_event","information_gain_per_in_event","daily_mae_in","mean_p_R"):
   a=[finite(r,metric) for r in z];a=[x for x in a if x is not None]
   if a:seed.append({"method":k[0],"level":k[1],"window":k[2],"metric":metric,"n_seeds":len(a),"mean":float(np.mean(a)),"min":min(a),"max":max(a)})
 old.write_csv(OUT/"seed_summary.csv",seed);paired=[]
 for r in sm:
  if r["method"]!="NN" or r["level"]!="C+D":continue
  for base in ("KDE","FACE_REF"):
   q=next((x for x in sm if x["method"]==base and x["level"]==r["level"] and x["window"]==r["window"]),None)
   if q:
    for metric in ("position_nll_per_event","conditional_nll_per_in_event","information_gain_per_in_event","daily_mae_in","mean_p_R"):
     a,c=finite(r,metric),finite(q,metric)
     if a is not None and c is not None:paired.append({"seed":r["seed"],"window":r["window"],"metric":metric,"baseline":base,"NN_minus_baseline":a-c})
 old.write_csv(OUT/"paired_differences.csv",paired);old.atomic_json(OUT/"case_projections.json",cases);plot(sm,bs,cases)
 valid=[r for r in daily if r.get("window")];geo={n:{"valid_days":len([r for r in valid if r["window"]==n]),"CD_in":sum(float(r["N_C+D_in"]) for r in valid if r["window"]==n),"CD_all":sum(float(r["N_C+D_all"]) for r in valid if r["window"]==n),"mean_volume_m3":float(np.mean([float(r["V_R_m3"]) for r in valid if r["window"]==n]))} for n in ("R80","R90","R95")};checks={"validation_days":365,"valid_position_days":len(set(r["date"] for r in valid)),"invalid_position_days":365-len(set(r["date"] for r in valid)),"CD_validation":36,"geometry":geo,"N_conservation":all(float(r["N_C+D_all"])==float(r["N_C+D_in"])+float(r["N_C+D_out"]) for r in valid),"max_decomposition_error":max([finite(r,"decomposition_error") or 0 for r in newm]),"old_cache_blocks_preserved":28};old.atomic_json(OUT/"numeric_checks.json",checks)
 key=[]
 for n in ("full","R80","R90","R95"):
  for method in ("NN","KDE","FACE_REF","UNIFORM"):
   r=[x for x in sm if x["window"]==n and x["level"]=="C+D" and x["method"]==method]
   if r:key.append((n,method,np.mean([float(x["position_nll_per_event"] if n=="full" else x["conditional_nll_per_in_event"]) for x in r]),np.mean([float(x["mean_p_R"]) for x in r])))
 lines=["# 冻结模型多尺度工作面邻域评价","","2022为反复使用的开发验证期，不是独立泛化或实时部署验证。三个ROI由训练期预先确定，不依据本评价修改。","","## 邻域真实事件与体积"]+[f"- {n}: 有效位置日{q['valid_days']}，C+D内/全部/外={q['CD_in']:.0f}/{q['CD_all']:.0f}/{q['CD_all']-q['CD_in']:.0f}，平均体积{q['mean_volume_m3']:.0f}m³。" for n,q in geo.items()]+["","## 位置质量与预测质量","|范围|方法|位置指标NLL/事件|平均p(R)|","|---|---|---:|---:|"]+[f"|{n}|{m}|{v:.6f}|{p:.6f}|" for n,m,v,p in key]+["","## 结论边界","固定m³与比例预算详细数值见fixed_volume_comparison.csv；coverage_over_all明确保留ROI外事件分母。shape-only工作面参照和均匀参照不报告伪造次数分数。三个窗并列，不指定主邻域，不追加搜索。"]
 (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8");runtime={"elapsed_seconds":time.perf_counter()-started,"device":"NVIDIA GeForce RTX 4080 SUPER + CPU KDE","counts":counts,"training_runs":0,"optimizer_updates":0};old.atomic_json(OUT/"runtime_summary.json",runtime);completion={"status":"completed_and_stopped","training_runs":0,"optimizer_updates":0,"new_nn_model_days":counts["new_nn_model_days"],"reused_nn_full_model_days":1095,"new_kde_fields":counts["new_kde_fields"],"reused_kde_full_days":200,"validation_days":365,"main_roi_selected":False,"triplane_started":False};old.atomic_json(OUT/"completion.json",completion);return checks,completion

def main(finalize_only=False,resume=False):
 lk=lock();started=time.perf_counter()
 try:
  data=build_data();volume=old.volume_grid(data);cr,daily,membership,by=setup_geometry(data,volume);cp={str(s):{"path":str(p.relative_to(ROOT)),"sha256":old.sha256(p)} for s,p in CPS.items()};protocol={"task_id":"face_roi_multiscale_evaluation_v2","source_sha256":data.metadata["source_sha256"],"domain_sha256":old.sha256(ROOT/"config/domain.json"),"candidate_windows_sha256":old.sha256(CAND),"ranges":cr,"validation":"2022","budgets":{"full":f.FULL_BUDGETS,"roi":f.ROI_BUDGETS,"fixed_m3":f.FIXED},"checkpoints":cp,"old_task":"read_only"};protocol["protocol_sha256"]=old.protocol_hash(protocol);old.atomic_json(OUT/"protocol.json",protocol);old.atomic_json(OUT/"model_manifest.json",{"NN":cp,"KDE":{"xy_m":80,"z_m":10},"FACE_REF":"old fixed 510 samples","UNIFORM":"physical volume","training_runs":0});old.atomic_json(OUT/"cache_reuse_manifest.json",{"reused":{"NN_full":"1095 model-days from 24 old blocks","KDE_full":"first 200 days from 4 old blocks"},"not_reusable":{"old_W_windows":"geometry mismatch","case_2D":"cannot reconstruct 3D ranking"},"old_blocks_preserved":28})
  if finalize_only:
   paths=sorted((OUT/"cache").glob("*_block*.json"));expected=3*8+8+8
   if len(paths)!=expected:raise RuntimeError(f"缓存不完整 {len(paths)}/{expected}")
   m=[];b=[];cases={}
   for p in paths:a,x,c=loadblock(p);m+=a;b+=x;cases.update(c)
   counts={"new_nn_model_days":1095,"new_kde_fields":365,"face_reference_fields":361,"uniform_fields":361,"reused_nn_full_model_days":1095,"reused_kde_full_days":200,"finalize_only_model_forwards":0,"finalize_only_kde_fields":0,"finalize_blocks":len(paths)}
  else:m,b,cases,counts=compute(data,volume,by,protocol,resume)
  checks,completion=finalize(data,daily,membership,m,b,cases,counts,started);print("completed_and_stopped",json.dumps({"geometry":checks["geometry"],"counts":counts},ensure_ascii=False),flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only,a.resume)