"""training_face_relative_distribution_v1 CPU-only入口。"""
import argparse,csv,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import training_face_relative_distribution as f

OUT=ROOT/"results/training_face_relative_distribution_v1"
SOURCE=ROOT/"data/source/events_local.csv";FACE=ROOT/"data/reference/mining_positions_calibrated.csv";PROD=ROOT/"data/reference/production_daily.csv"

def readrows(p):
 with Path(p).open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))
def status_map():
 out={};stops={"停止生产","未生产","停产检修","矿井检修","放假停产","停采"}
 for r in readrows(PROD):
  valid=str(r.get("opinion_valid","")).lower() in ("1","true","yes");x=r.get("production_opinion","")
  out[r["source_day"]]="正常生产" if valid and x=="正常生产" else "停产/未生产" if valid and x in stops else "未知"
 return out

def load():
 cfg=json.loads((ROOT/"config/domain.json").read_text(encoding="utf8"));xe=np.arange(cfg["x_min_m"],cfg["x_max_m"]+2.5,5.);ye=np.arange(cfg["y_min_m"],cfg["y_max_m"]+2.5,5.);ze=np.r_[np.arange(cfg["z_min_m"],cfg["z_max_m"],5.),cfg["z_max_m"]]
 faces={r["source_day"]:r for r in readrows(FACE)};prod=status_map();raw=readrows(SOURCE);events=[];outside=0
 for r in raw:
  day=r["timestamp"][:10]
  if not (f.TRAIN_START<=day<=f.TRAIN_END):continue
  x,y,z,e=map(float,(r["local_x_m"],r["local_y_m"],r["z_m"],r["energy_j"]));inside=xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]
  if not inside:outside+=1;continue
  face,why,src=f.dminus1(day,faces);g=f.energy_level(e);q={"date":day,"year":day[:4],"level":f.LEVELS[g],"g":g,"x":x,"y":y,"z":z,"energy_j":e,"source_row":r["source_row"],"event_id":r["event_id"],"ix":f.cell_index(x,xe),"iy":f.cell_index(y,ye),"position_valid":face is not None,"invalid_reason":why or "NA","position_source_day":src,"production_status":prod.get(day,"未知")}
  if face:
   dx=x-face["u"];rb,rf,rl,rh=f.distances(dx,y,face["vmin"],face["vmax"]);q.update({"face_u":face["u"],"v_min":face["vmin"],"v_max":face["vmax"],"width":face["vmax"]-face["vmin"],"dx":dx,"eta":(y-face["vmin"])/(face["vmax"]-face["vmin"]),"r_back":rb,"r_front":rf,"r_low":rl,"r_high":rh,"y_rel_low":y-face["vmin"],"y_rel_high":y-face["vmax"]})
  events.append(q)
 days=[]
 from datetime import date,timedelta
 d=date.fromisoformat(f.TRAIN_START);end=date.fromisoformat(f.TRAIN_END)
 while d<=end:
  day=d.isoformat();face,why,src=f.dminus1(day,faces)
  if face:days.append({"date":day,"year":day[:4],"production_status":prod.get(day,"未知"),**face})
  d+=timedelta(days=1)
 return cfg,xe,ye,ze,events,days,outside

def window_stats(name,b,fr,l,r,events,days,xe,ye,zlen):
 valid=[e for e in events if e["position_valid"]];cd=[e for e in valid if e["g"]>=2];wins={d["date"]:f.grid_window(xe,ye,d,b,fr,l,r) for d in days};ins=[f.event_in_grid(e,wins[e["date"]]) for e in cd];cont=[f.event_in_cont(e,b,fr,l,r) for e in cd];vol=np.array([w["volume"]*zlen for w in wins.values()]);allv=(xe[-1]-xe[0])*(ye[-1]-ye[0])*zlen
 row={"name":name,"back_m":b,"front_m":fr,"low_y_m":l,"high_y_m":r,"eligible_CD":len(cd),"grid_in_CD":sum(ins),"grid_coverage_CD":f.weighted_coverage(cd,ins),"continuous_in_CD":sum(cont),"continuous_coverage_CD":f.weighted_coverage(cd,cont),"day_equal_grid_coverage_CD":f.weighted_coverage(cd,ins,True),"valid_position_days":len(days),"volume_mean_m3":float(vol.mean()),"volume_median_m3":float(np.median(vol)),"volume_p10_m3":float(np.quantile(vol,.1)),"volume_p90_m3":float(np.quantile(vol,.9)),"volume_fraction_mean":float(vol.mean()/allv),"global10_over_volume_mean":float(.1*allv/vol.mean())}
 for g in range(4):
  z=[e for e in valid if e["g"]==g];ii=[f.event_in_grid(e,wins[e["date"]]) for e in z];row[f"N_{f.LEVELS[g]}"]=len(z);row[f"coverage_{f.LEVELS[g]}"]=f.weighted_coverage(z,ii) if z else "NA"
 for key,test in (("clip_x_low",lambda d:d["u"]-b<xe[0]),("clip_x_high",lambda d:d["u"]+fr>xe[-1]),("clip_y_low",lambda d:d["vmin"]-l<ye[0]),("clip_y_high",lambda d:d["vmax"]+r>ye[-1])):row[key+"_fraction"]=sum(test(d) for d in days)/len(days)
 return row,wins,ins

def candidates(base_events,apply_events,days,xe,ye,zlen,prefix="all"):
 curve=[]
 for q in np.linspace(.5,1,101):
  b,fr,l,r=f.candidate_ranges(base_events,q);row,wins,ins=window_stats(f"{prefix}_q{q:.3f}",b,fr,l,r,apply_events,days,xe,ye,zlen);row.update({"q":float(q),"family":prefix});curve.append(row)
 return curve

def group_rows(events,selected,days,xe,ye,zlen):
 out=[]
 for target,row in selected.items():
  for field,vals in (("year",("2020","2021")),("production_status",("正常生产","停产/未生产","未知"))):
   for val in vals:
    z=[e for e in events if e["position_valid"] and e["g"]>=2 and e[field]==val];gd=[d for d in days if d[field]==val];wins={d["date"]:f.grid_window(xe,ye,d,row["back_m"],row["front_m"],row["low_y_m"],row["high_y_m"]) for d in gd};inside=[f.event_in_grid(e,wins[e["date"]]) for e in z];cont=[-row["back_m"]<=e["dx"]<=row["front_m"] and e["r_low"]<=row["low_y_m"] and e["r_high"]<=row["high_y_m"] for e in z];vol=np.array([w["volume"]*zlen for w in wins.values()])
    out.append({"candidate_target":target,"group_type":field,"group":val,"events":len(z),"event_days":len(set(e["date"] for e in z)),"all_valid_days":len(gd),"grid_coverage":f.weighted_coverage(z,inside) if z else "NA","day_equal_grid_coverage":f.weighted_coverage(z,inside,True) if z else "NA","continuous_coverage":f.weighted_coverage(z,cont) if z else "NA","volume_mean_m3":float(vol.mean()) if len(vol) else "NA","volume_median_m3":float(np.median(vol)) if len(vol) else "NA"})
 return out

def plots(rel,curve,windows,groups,transfer):
 font=Path(r"C:\Windows\Fonts\msyh.ttc");
 if font.exists():fm.fontManager.addfont(font);matplotlib.rcParams["font.family"]=fm.FontProperties(fname=font).get_name()
 d=OUT/"figures";d.mkdir(exist_ok=True);man=[];cd=[r for r in rel if r["level"] in ("C","D")]
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for y in ("2020","2021"):
  a=np.array([r["dx"] for r in cd if r["year"]==y]);ax[0].hist(a,bins=35,alpha=.45,label=f"{y} n={len(a)}",density=True);s=np.sort(a);ax[1].step(s,np.arange(1,len(s)+1)/len(s),where="post",label=y)
 ax[0].axvline(0,color="k");ax[0].set_xlabel("dx=x-face_u (m)");ax[1].set_xlabel("dx (m)");ax[1].set_ylabel("经验CDF");ax[0].legend();ax[1].legend();fig.tight_layout();stem=d/"01_dx_distribution";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);man.append({"figure":stem.name,"source":"training_event_relative.csv"})
 fig,axs=plt.subplots(1,3,figsize=(12,4));axs[0].hist([r["eta"] for r in cd],bins=35);axs[0].axvline(0,color="k");axs[0].axvline(1,color="k");axs[1].hist([r["r_low"] for r in cd],bins=25,label="低Y");axs[1].hist([r["r_high"] for r in cd],bins=25,alpha=.6,label="高Y");axs[1].legend();axs[2].hist([r["face_u"]+50 for r in cd],bins=25,label="X低侧余量代理");axs[0].set_title("eta");axs[1].set_title("侧向越界距离(m)");axs[2].set_title("工作面位置分布(m)");fig.tight_layout();stem=d/"02_eta_side_domain";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);man.append({"figure":stem.name,"source":"training_event_relative.csv"})
 fig,ax=plt.subplots(figsize=(8,5));ax.plot([r["volume_mean_m3"]/1e6 for r in curve],[r["grid_coverage_CD"] for r in curve],label="候选族");
 for r in windows:ax.scatter(r["volume_mean_m3"]/1e6,r["grid_coverage_CD"],label=r["name"])
 ax.set_xlabel("平均体积(百万m³)");ax.set_ylabel("C+D联合包含率");ax.legend(fontsize=7);fig.tight_layout();stem=d/"03_candidate_volume_coverage";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);man.append({"figure":stem.name,"source":"candidate_curve.csv,candidate_windows.csv"})
 fig,ax=plt.subplots(figsize=(10,5));z=[r for r in groups if r["group_type"]=="year"];labels=[f"{r['candidate_target']}-{r['group']}\nn={r['events']}" for r in z];ax.bar(range(len(z)),[float(r["continuous_coverage"]) for r in z]);ax.set_xticks(range(len(z)),labels,rotation=45,ha="right");ax.set_ylabel("连续窗包含率");ax.set_title("年份稳定性及样本量");fig.tight_layout();stem=d/"04_year_stability";fig.savefig(stem.with_suffix(".png"),dpi=220);fig.savefig(stem.with_suffix(".pdf"));plt.close(fig);man.append({"figure":stem.name,"source":"group_summary.csv,year_transfer_check.csv"});f.write_csv(OUT/"figure_manifest.csv",man)

def main(finalize=False):
 os.environ["CUDA_VISIBLE_DEVICES"]="-1";OUT.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
 if finalize:
  raise RuntimeError("本任务finalize-only仅在完整统计表存在后使用；当前入口不自动回退统计")
 cfg,xe,ye,ze,events,days,outside=load();assert len(events)==3425;cdall=[e for e in events if e["g"]>=2];validcd=[e for e in cdall if e["position_valid"]];invalid=[e for e in cdall if not e["position_valid"]];assert (len(cdall),len(validcd),len(invalid))==(516,510,6)
 old=json.loads((ROOT/"results/face_roi_evaluation_v1/face_reference.json").read_text(encoding="utf8"));lookup={r["source_row"]:r for r in old["fit_samples"]};maxdiff=max(max(abs(e["dx"]-lookup[e["source_row"]]["dx_m"]),abs(e["eta"]-lookup[e["source_row"]]["eta"])) for e in validcd);assert maxdiff<1e-8
 rel=[e for e in events if e["position_valid"]];f.write_csv(OUT/"training_event_relative.csv",rel);f.write_csv(OUT/"invalid_position_events.csv",invalid)
 dist=[];cdf=[]
 for lev,gs in (("A",(0,)),("B",(1,)),("C",(2,)),("D",(3,)),("C+D",(2,3))):
  z=[e for e in rel if e["g"] in gs]
  for var in ("dx","eta","r_back","r_front","r_low","r_high","z"):
   s=f.summarize([e[var] for e in z]);dist.append({"level":lev,"variable":var,"event_days":len(set(e["date"] for e in z)),**s})
   order=sorted(z,key=lambda e:e[var]);counts={}
   for e in order:counts[e["date"]]=counts.get(e["date"],0)+1
   day_cum=0.
   for j,e in enumerate(order,1):
    day_cum += 1/counts[e["date"]]/len(counts)
    cdf.append({"level":lev,"variable":var,"value":e[var],"cdf_event_weighted":j/len(order),"cdf_day_equal":day_cum if lev=="C+D" else "NA"})
 f.write_csv(OUT/"distribution_summary.csv",dist);f.write_csv(OUT/"cdf_data.csv",cdf)
 zlen=ze[-1]-ze[0];curve=candidates(validcd,events,days,xe,ye,zlen);f.write_csv(OUT/"candidate_curve.csv",curve);selected={}
 for t in (.8,.9,.95):selected[f"{int(t*100)}pct"]=next(r for r in curve if r["grid_coverage_CD"]>=t)
 windows=[{**r,"target":k,"kind":"training_candidate"} for k,r in selected.items()]
 for b in (100,200,300):
  r,_,_=window_stats(f"old_W{b}_side50",b,b,50,50,events,days,xe,ye,zlen);windows.append({**r,"target":"old_exploratory","kind":"old_reference"})
 f.write_csv(OUT/"candidate_windows.csv",windows);groups=group_rows(events,selected,days,xe,ye,zlen);f.write_csv(OUT/"group_summary.csv",groups)
 e20=[e for e in validcd if e["year"]=="2020"];e21=[e for e in validcd if e["year"]=="2021"];d21=[d for d in days if d["year"]=="2021"];c20=candidates(e20,e21,d21,xe,ye,zlen,"fit2020_apply2021");transfer=[]
 for t in (.8,.9,.95):
  fit_curve=candidates(e20,e20,[d for d in days if d["year"]=="2020"],xe,ye,zlen,"fit2020");pick=next(r for r in fit_curve if r["grid_coverage_CD"]>=t);applied=next(r for r in c20 if (r["back_m"],r["front_m"],r["low_y_m"],r["high_y_m"])==(pick["back_m"],pick["front_m"],pick["low_y_m"],pick["high_y_m"]));transfer.append({"target":t,"fit2020_events":len(e20),"apply2021_events":len(e21),"q":pick["q"],"back_m":pick["back_m"],"front_m":pick["front_m"],"low_y_m":pick["low_y_m"],"high_y_m":pick["high_y_m"],"fit2020_coverage":pick["grid_coverage_CD"],"apply2021_coverage":applied["grid_coverage_CD"],"apply2021_volume_mean_m3":applied["volume_mean_m3"]})
 f.write_csv(OUT/"year_transfer_check.csv",transfer);plots(rel,curve,windows,groups,transfer)
 protocol={"task_id":"training_face_relative_distribution_v1","source_sha256":f.sha(SOURCE),"face_sha256":f.sha(FACE),"domain_sha256":f.sha(ROOT/"config/domain.json"),"training_dates":[f.TRAIN_START,f.TRAIN_END],"candidate_q":"0.500:0.005:1.000","quantile":"ceil(q*n) order statistic; no interpolation","rounding":"four distances ceil to 5m","cuda":False,"old_tasks":"paused"};f.atomic(OUT/"protocol.json",protocol)
 checks={"training_domain_events":len(events),"training_outside_events":outside,"CD_total":len(cdall),"CD_valid":len(validcd),"CD_invalid":len(invalid),"source_rows_unique":len(set(e["source_row"] for e in events))==len(events),"old_fit_sample_max_abs_diff":maxdiff,"candidate_count":len(curve),"nested_coverage":all(curve[i]["grid_coverage_CD"]<=curve[i+1]["grid_coverage_CD"] for i in range(100)),"valid_position_days":len(days),"old_cache_blocks_untouched":28};f.atomic(OUT/"numeric_checks.json",checks)
 lines=["# 训练期工作面相对分布与候选范围","","仅使用2020-02-14至2021-12-31训练期事件，基于D-1回顾性标定位置代理；不是物理影响边界、预测命中率或独立测试。W200主窗地位已撤销。","",f"- 训练期域内事件3425，C+D共516；可关联510，位置无效6。有效位置日{len(days)}。",f"- dx均值{np.mean([e['dx'] for e in validcd]):.3f}m；后向/前向95%经验分位数分别{f.empirical_quantile([e['r_back'] for e in validcd],.95):.1f}/{f.empirical_quantile([e['r_front'] for e in validcd],.95):.1f}m，不能由均值接近0推断对称。","","## 候选族首次达到预设联合包含目标"]
 for k,r in selected.items():lines.append(f"- {k}: q={r['q']:.3f}，后/前/低Y/高Y={r['back_m']:.0f}/{r['front_m']:.0f}/{r['low_y_m']:.0f}/{r['high_y_m']:.0f}m；网格联合包含{r['grid_in_CD']}/{r['eligible_CD']}={r['grid_coverage_CD']:.3%}，遗漏{r['eligible_CD']-r['grid_in_CD']}条可定位事件，平均体积{r['volume_mean_m3']:.0f}m³（全域{r['volume_fraction_mean']:.3%}）。")
 lines += ["","## 旧探索窗训练期参照"]
 for r in windows[3:]:lines.append(f"- {r['name']}: C+D {r['grid_in_CD']}/{r['eligible_CD']}={r['grid_coverage_CD']:.3%}，平均体积{r['volume_mean_m3']:.0f}m³。")
 lines += ["","## 2020→2021固定迁移"]
 for r in transfer:lines.append(f"- 目标{r['target']:.0%}: 2020内{r['fit2020_coverage']:.3%}，原样用于2021为{r['apply2021_coverage']:.3%}（n={r['fit2020_events']}→{r['apply2021_events']}）。")
 lines += ["","## 结论边界","候选范围呈非对称且跨年包含率存在差异；当前只保留80/90/95多尺度候选，不自动指定主邻域。域边截断、位置代理未核实和6条不可关联事件限制解释。后续如选择新ROI，旧28块仅可作旧定义现场，任意新ROI三维排序指标可能需要另行授权补前向；本任务不执行。"]
 (OUT/"README_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8")
 completion={"status":"completed_and_stopped","training_runs":0,"model_forward":0,"kde_field_generations":0,"cuda_initialized":False,"training_dates":[f.TRAIN_START,f.TRAIN_END],"training_events":len(events),"CD_total":len(cdall),"CD_valid":len(validcd),"invalid_associations":len(invalid),"candidate_curve_rows":len(curve),"selected_candidate_targets":[.8,.9,.95],"elapsed_seconds":time.perf_counter()-started,"face_roi_evaluation_v1":"paused","triplane_local_interaction_v1":"paused","main_roi_selected":False};f.atomic(OUT/"completion.json",completion);print(json.dumps({"selected":selected,"transfer":transfer,"completion":completion},ensure_ascii=False),flush=True)

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--finalize-only",action="store_true");a=p.parse_args();main(a.finalize_only)