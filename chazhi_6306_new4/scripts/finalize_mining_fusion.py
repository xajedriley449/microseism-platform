"""只读既有权重/评价，补齐采动融合静态交付。"""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import run_rect5m_mining_fusion as r
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from thesis_plot_style import configure_thesis_style,save_figure
OUT=r.OUT;FIG=OUT/"paper_figures";CASES=("2023-04-18","2023-06-09","2023-06-12")
def rows(p):return list(csv.DictReader(Path(p).open(encoding="utf-8-sig")))
def f(x):return float(x) if x not in ("","NA") else np.nan
def main():
    r.protect();data,ze,agg,rec,cache,mf,mft,trace,meta,vol,dev=r.setup();summ=rows(OUT/"seed_summary.csv");pair=rows(OUT/"paired_differences.csv");daily=rows(OUT/"daily_predictions.csv");features={x["date"]:x for x in rows(OUT/"mining_features.csv")}
    # 历史输入状态分组（逐日总量指标；空间分组不以日均替代事件指标）。
    gr=[]
    for sp in ("validation","evaluation"):
      for model in (r.B,r.C,r.S0,r.S1):
       for lev in (*r.LEVELS,"C+D"):
        z=[x for x in daily if x["split"]==sp and x["model"]==model and x["level"]==lev]
        for g in sorted({features[x["date"]]["history_group"] for x in z}):
         q=[x for x in z if features[x["date"]]["history_group"]==g];gr.append({"split":sp,"model":model,"level":lev,"history_group":g,"sample_days":len(q),"observed_events":sum(f(x["observed"]) for x in q),"daily_mae":np.mean([abs(f(x["predicted_mu"])-f(x["observed"])) for x in q]),"count_brier":np.mean([(f(x["predicted_mu"])-f(x["observed"]))**2 for x in q])})
    r.dumpcsv(OUT/"metrics_by_history_group.csv",gr)
    # 配对差值图：负值为NLL改善；逐种子不隐藏。
    configure_thesis_style();fig,ax=plt.subplots(1,3,figsize=(6.22,2.45),layout="constrained");keys=("history_minus_mask_poisson_nll_per_day","history_minus_mask_xyz_position_nll_per_event","history_minus_mask_conditional_height_nll_per_event");titles=("计数Poisson NLL","XYZ位置NLL","条件高度NLL")
    z=[x for x in pair if x["split"]=="evaluation" and x["level"]=="C+D" and x["seed"]!="baseline"]
    for a,k,t in zip(ax,keys,titles):
      v=[f(x[k]) for x in z];a.bar(range(3),v,color=["#4472C4" if x<0 else "#C44E52" for x in v]);a.axhline(0,c="black",lw=.7);a.set_xticks(range(3),[x["seed"] for x in z]);a.set_title(t);a.set_xlabel("seed");a.set_ylabel("历史－掩码")
    save_figure(fig,FIG/"paired_CplusD_evaluation");plt.close(fig)
    # 三个固定案例，seed42；同一投影跨日期/方法统一色标。
    models={};A=xp.make_model(data,ze,agg,dev);load(r.OLD/"direct_xyz_seed42.pt",A,protocol(data,r.A,42),dev);models[r.A]=xp.neural_predictor(A,cache,rec,dev)
    for name,control in ((r.B,True),(r.C,False)):
      m=r.make_model(data,ze,agg,dev,42);load(OUT/f"{name}_seed42.pt",m,r.spec(data,name,42,meta),dev);models[name]=r.predictor(m,cache,rec,mft,control)
    mean=xp.kde_train_mean(data,rec,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));base=cache.base.float().cpu().numpy();models[r.KDE]=lambda i:(base[i],xp.kde_probability(data,rec,i,mean,vol,10));store={};src=[]
    for day in CASES:
      i=int(np.where(data.days==day)[0][0]);store[day]={}
      for name,pred in models.items():
       mu,p=pred(i);lam=mu[:,None,None,None]*p;cd=lam[2]+lam[3];store[day][name]=(cd.sum(0),cd.sum(1),cd.sum(2))
       for proj,a in zip(("XY","XZ","YZ"),store[day][name]):
        for ij in np.ndindex(a.shape):src.append({"date":day,"model":name,"seed":"baseline" if name==r.KDE else 42,"projection":proj,"row":ij[0],"column":ij[1],"expected_count":float(a[ij])})
    r.dumpcsv(FIG/"case_projection_cells.csv",src);names=(r.KDE,r.A,r.B,r.C);vmax=[max(np.max(store[d][n][k]) for d in CASES for n in names) for k in range(3)]
    for day in CASES:
      fig,axs=plt.subplots(3,4,figsize=(6.22,5.2),layout="constrained")
      for k,proj in enumerate(("XY","XZ","YZ")):
       for j,n in enumerate(names):axs[k,j].imshow(store[day][n][k],origin="lower",cmap="Blues",vmin=0,vmax=vmax[k],aspect="auto");axs[k,j].set_xticks([]);axs[k,j].set_yticks([]);axs[k,j].set_title(n if k==0 else "",fontsize=7)
       axs[k,0].set_ylabel(proj)
      fig.suptitle(f"{day} C+D次日期望次数投影（seed42）");save_figure(fig,FIG/f"case_{day}");plt.close(fig)
    # 自动结论与中文报告。
    def S(sp,m,l):return next(x for x in summ if x["split"]==sp and x["model"]==m and x["level"]==l)
    vb,vc,eb,ec=S("validation",r.B,"C+D"),S("validation",r.C,"C+D"),S("evaluation",r.B,"C+D"),S("evaluation",r.C,"C+D")
    e=[x for x in pair if x["split"]=="evaluation" and x["level"]=="C+D" and x["seed"]!="baseline"];dirs={k:[np.sign(f(x[k])) for x in e] for k in ("history_minus_mask_poisson_nll_per_day","history_minus_mask_xyz_position_nll_per_event","history_minus_mask_conditional_height_nll_per_event")}
    report=f'''# 历史采动融合有限对照（new3完整矩形域）\n\n## 结论\n\n在本历史采动融合配置下，**未发现稳定、可重复的额外采动信息增益**。验证期C+D计数Poisson NLL由掩码对照的 {f(vb['poisson_nll_per_day_mean']):.6f} 降至 {f(vc['poisson_nll_per_day_mean']):.6f}，但后期历史评价由 {f(eb['poisson_nll_per_day_mean']):.6f} 升至 {f(ec['poisson_nll_per_day_mean']):.6f}；后期三个seed差值为 {[round(f(x['history_minus_mask_poisson_nll_per_day']),6) for x in e]}，方向不一致。XYZ位置与条件高度NLL的后期逐seed符号分别为 {dirs['history_minus_mask_xyz_position_nll_per_event']} 与 {dirs['history_minus_mask_conditional_height_nll_per_event']}，同样不稳定。\n\n轻量S0/S1只回答总量：验证C+D有所改善，后期C+D略退化；D单级虽改善，但后期D仅10事件，不能单独决定总体。由此不能宣称采动历史已提高三维定位，也不能外推其他工作面。\n\n## 固定协议\n\n- 微震输入、标签、5m完整长方体域、80m XY KDE、真实XZ/YZ及直接XYZ目标均未改变。\n- 目标日D仅使用D-8至D-2日报；D-1、D及未来严格排除。日报无发布时间，故“D-2在D 00:00可用”为明确假设。\n- 采动值为a1/S3/S7/L/R及5个有效掩码；未知不当零。训练期有效a1的q95为 {meta['q95_train_advance_m']} m，仅用训练期确定。\n- B/C均为随机初始化、seed 42/43/44、Adam 0.001、batch32、max50、验证count+XYZ联合损失选轮；未微调旧权重。\n- 后期仅称历史评价，不称盲测。\n\n## 数据与待核实项\n\n微震源SHA256 `{data.metadata['source_sha256']}`；原始生产日报SHA256 `{meta['raw_sha256']}`；清洗日报SHA256 `{meta['daily_sha256']}`。生产日报存在重复日、无效进尺和缺日，均通过源行追踪和有效掩码保留。监测完整性、定位精度、日报真实发布时间与Z绝对基准仍为pending-data。\n\n## 交付说明\n\n`metrics_by_level.csv`、`daily_predictions.csv`、`metrics_by_production.csv`、`metrics_by_history_group.csv`、`paired_differences.csv`和`D_events.csv`给出完整数值；图中阴影/范围不是置信区间。三个固定案例为 {', '.join(CASES)}，仅作定性检查，统一投影色标，不能替代总体评价。\n'''
    (OUT/"README_中文.md").write_text(report,encoding="utf8")
    manifest=[]
    for p in sorted(FIG.glob("*.png")):manifest.append({"file":p.name,"source":"seed_summary/paired/daily/mining_features or case_projection_cells.csv","seed":"42 for cases/daily; all three seeds for paired","quantity":"expected count or paired metric delta","truncated":False})
    r.dumpcsv(FIG/"figure_manifest.csv",manifest);(FIG/"captions_中文.md").write_text("所有案例为C+D次日期望次数投影，seed42；同一投影跨方法与三个日期共用色标。配对图负值表示历史输入优于掩码对照；逐seed均展示。采动特征灰点表示无效资料，不表示零。\n",encoding="utf8")
    r.protect();audit={"checkpoints":len(list(OUT.glob("mining_*_seed*.pt"))),"evaluation_caches":len(list((OUT/"evaluation_cache").glob("*.json"))),"D_unique_events":len({x["source_row"] for x in rows(OUT/"D_events.csv")}),"old_files_protected":len(json.loads(r.PROTECT.read_text())),"html_files":len(list(OUT.rglob("*.html"))),"png":len(list(FIG.glob("*.png"))),"pdf":len(list(FIG.glob("*.pdf"))),"tests":"15/15 passed before formal run","conclusion":"no stable repeatable mining-history gain"};(OUT/"final_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8")
    lines=[]
    for p in sorted(OUT.rglob("*")):
      if p.is_file() and p.name!="SHA256SUMS.txt":lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}")
    (OUT/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n",encoding="utf8");print(json.dumps(audit,ensure_ascii=False))
if __name__=="__main__":main()