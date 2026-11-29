"""new3完整域正式结果汇总、论文静态图和中文报告。"""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thesis_plot_style import (CM,FULL_WIDTH_CM,MODEL_COLORS,HIT_CMAP,
    configure_thesis_style,panel_label,projection_triplet_figure,save_figure)

DIRECT="direct_xyz";ENC="encoder3d_xyz";KDE="gaussian_kde_3d"
METHODS=(KDE,DIRECT,ENC);NEURAL=(DIRECT,ENC)
CN={KDE:"三维KDE",DIRECT:"二维多投影编码",ENC:"三维体素编码"}
COL={KDE:"#555555",DIRECT:"#2b6cb0",ENC:"#dd6b20"}
LEVELS=("A","B","C","D","C+D");SPLITS=("validation","evaluation")

def write_csv(path,rows):
    rows=list(rows)
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(metrics):
    skip={"split","model","seed","level","observed_events"};fs=[k for k in metrics[0] if k not in skip];out=[]
    for sp in SPLITS:
      for m in METHODS:
       for lev in LEVELS:
        z=[r for r in metrics if r["split"]==sp and r["model"]==m and r["level"]==lev]
        q={"split":sp,"model":m,"level":lev,"seeds":len(z),"observed_events":z[0]["observed_events"]}
        for f in fs:
            v=np.asarray([float(r[f]) for r in z]);q[f+"_mean"]=v.mean();q[f+"_min"]=v.min();q[f+"_max"]=v.max()
        out.append(q)
    return out

def paired(metrics):
    skip={"split","model","seed","level","observed_events"};fs=[k for k in metrics[0] if k not in skip];out=[]
    for sp in SPLITS:
      for seed in (42,43,44):
       for lev in LEVELS:
        a=next(r for r in metrics if r["split"]==sp and r["model"]==DIRECT and int(r["seed"])==seed and r["level"]==lev)
        b=next(r for r in metrics if r["split"]==sp and r["model"]==ENC and int(r["seed"])==seed and r["level"]==lev)
        out.append({"split":sp,"seed":seed,"level":lev,"difference_definition":"encoder3d_xyz - direct_xyz",**{f"encoder3d_minus_direct_{f}":float(b[f])-float(a[f]) for f in fs}})
    return out

def result_plots(out,summary,daily,drows,performance):
    out=Path(out)/"paper_figures";out.mkdir(exist_ok=True);configure_thesis_style();lookup={(r["split"],r["model"],r["level"]):r for r in summary}
    # C/C+D面积与体积预算，神经模型范围不是置信区间。
    budgets=(1,2.5,5,10,20)
    for lev in ("C","C+D"):
      fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6.2*CM),layout="constrained")
      for ax,prefix,title in ((axs[0],"xy_coverage_","XY面积预算"),(axs[1],"volume_coverage_","XYZ体积预算")):
       for m in METHODS:
        r=lookup[("evaluation",m,lev)];v=[r[f"{prefix}{b:g}pct_mean"] for b in budgets]
        ax.plot(budgets,v,marker="o",color=COL[m],label=CN[m])
        if m in NEURAL:ax.fill_between(budgets,[r[f"{prefix}{b:g}pct_min"] for b in budgets],[r[f"{prefix}{b:g}pct_max"] for b in budgets],color=COL[m],alpha=.14)
       ax.set_xlabel("名义预算（%）");ax.set_ylabel("事件覆盖率");ax.set_title(title);ax.grid(color="#dddddd",lw=.6);panel_label(ax,"(a)" if ax is axs[0] else "(b)")
      axs[0].legend(frameon=False);fig.suptitle(f"后期历史评价：{lev}多预算覆盖（神经方法阴影为三种子范围）");save_figure(fig,out/f"coverage_{lev.replace('+','plus')}");plt.close(fig)
    # 分能级逐日总量：三方法；神经三种子均值/范围。
    for lev in LEVELS:
      z=[r for r in daily if r["split"]=="evaluation" and r["level"]==lev];dates=sorted({r["date"] for r in z});x=np.asarray(dates,dtype="datetime64[D]");fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6.1*CM),layout="constrained")
      actual=[next(r for r in z if r["date"]==d)["observed"] for d in dates];ax.plot(x,actual,color="#222222",lw=.7,label="实际")
      for m in METHODS:
       vals=[]
       for d in dates:
        q=[float(r["predicted_mu"]) for r in z if r["date"]==d and r["model"]==m];vals.append((np.mean(q),min(q),max(q)))
       mean=np.array([q[0] for q in vals]);ax.plot(x,mean,color=COL[m],lw=1,label=CN[m])
       if m in NEURAL:ax.fill_between(x,[q[1] for q in vals],[q[2] for q in vals],color=COL[m],alpha=.13)
      ax.set_ylabel("次日总量（次/日）");ax.set_title(f"后期历史评价：{lev}级逐日实际与预测总量");ax.grid(color="#e1e1e1",lw=.5);ax.legend(frameon=False,ncol=2);save_figure(fig,out/f"daily_total_{lev.replace('+','plus')}");plt.close(fig)
    # D逐事件动态列数。
    srcs=sorted({str(r["source_row"]) for r in drows});rows=[]
    for m in METHODS:
        seed="baseline" if m==KDE else 42
        rows.append([str(next(r for r in drows if r["model"]==m and str(r["seed"])==str(seed) and str(r["source_row"])==s)["volume_hit_10pct"]).lower()=="true" for s in srcs])
    fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,4.8*CM),layout="constrained");ax.imshow(rows,aspect="auto",cmap=HIT_CMAP,vmin=0,vmax=1);ax.set_yticks(range(3),[CN[m] for m in METHODS]);ax.set_xticks(range(len(srcs)),srcs,rotation=45,ha="right");ax.set_title(f"后期D事件10%有效体积命中（共{len(srcs)}条；神经模型seed42）");save_figure(fig,out/"D_event_hits");plt.close(fig)
    # 精度/成本/显存。
    perf={(r["model"],int(r["batch"])):r for r in performance};fig,axs=plt.subplots(1,3,figsize=(FULL_WIDTH_CM*CM,5.6*CM),layout="constrained");names=NEURAL;x=np.arange(2)
    nll=[lookup[("evaluation",m,"C+D")]["xyz_position_nll_per_event_mean"] for m in names];axs[0].bar(x,nll,color=[COL[m] for m in names]);axs[0].set_title("C+D XYZ位置NLL")
    axs[1].bar(x,[perf[(m,4)]["forward_gpu_ms"] for m in names],color=[COL[m] for m in names]);axs[1].set_title("共同batch=4 GPU前向（ms）")
    axs[2].bar(x,[perf[(m,4)]["peak_allocated_MiB"] for m in names],color=[COL[m] for m in names]);axs[2].set_title("峰值已分配显存（MiB）")
    for j,ax in enumerate(axs):ax.set_xticks(x,[CN[m] for m in names],rotation=12);ax.grid(axis="y",color="#dddddd",lw=.5);panel_label(ax,f"({chr(97+j)})")
    save_figure(fig,out/"accuracy_cost_memory");plt.close(fig)

def case_plots(out,data,ze,case_store,features):
    out=Path(out)/"paper_figures";methods=METHODS;names=CN
    # 同一投影跨所有正式案例方法/日期共享色标；当前正式案例固定一个日期。
    for projection in ("XY","XZ","YZ"):
        vmax=max(float(q[m][projection].max()) for q in case_store.values() for m in methods)
        for date,q in case_store.items():
            projection_triplet_figure(data,ze,projection,{m:q[m][projection] for m in methods},methods,names,{m:q[m]["mu"] for m in methods},q["actual"],data.events[q["index"]],out/f"case_{date}_{projection}",date,vmax,features if projection=="XY" else ())
            plt.close("all")

def report(out,summary,paired_rows,selected,performance,d_count):
    out=Path(out);lk={(r["split"],r["model"],r["level"]):r for r in summary};lines=["# new3完整矩形域正式主线结果","","> **pending-data**：监测目录完整性、定位精度和Z绝对基准未知；后期仅称历史评价。5m网格不等于5m定位精度。","",f"固定XY带宽80m；仅用2022验证期A/B/C/D共同XYZ位置NLL从10/20/40/80m中选择Z带宽，结果为 **{selected}m**。","","## C/C+D主结果（三种子均值；KDE为单一固定方法）","","|时期|能级|方法|日MAE|Poisson NLL/日|XYZ NLL/事件|XY NLL/事件|条件高度NLL/事件|5%体积覆盖|10%体积覆盖|","|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sp in SPLITS:
      for lev in ("C","C+D"):
       for m in METHODS:
        r=lk[(sp,m,lev)];lines.append(f"|{'验证' if sp=='validation' else '后期历史'}|{lev}|{CN[m]}|{r['daily_mae_mean']:.4f}|{r['poisson_nll_per_day_mean']:.4f}|{r['xyz_position_nll_per_event_mean']:.4f}|{r['xy_position_nll_per_event_mean']:.4f}|{r['conditional_height_nll_per_event_mean']:.4f}|{r['volume_coverage_5pct_mean']:.4f}|{r['volume_coverage_10pct_mean']:.4f}|")
    def best(sp,lev,key):return min(METHODS,key=lambda m:lk[(sp,m,lev)][key+"_mean"])
    focus=[r for r in paired_rows if r["level"] in ("C","C+D")];delta=np.mean([r["encoder3d_minus_direct_xyz_position_nll_per_event"] for r in focus])
    lines += ["","## 直接回答","",f"1. **完整域结果**：后期C+D总量日MAE最低为{CN[best('evaluation','C+D','daily_mae')]}，XYZ位置NLL最低为{CN[best('evaluation','C+D','xyz_position_nll_per_event')]}。XY位置与条件高度必须分项读取，完整表见`metrics_by_level.csv`。",f"2. **二维多投影 vs 三维编码**：预设C/C+D、验证/后期、三种子配对的`encoder3d-direct`平均XYZ NLL差为{delta:+.5f}（负值偏向三维编码）。计算差异见`performance_benchmark.csv`；二者不是等参数、输入张量表示也不逐元素相同。","3. **神经模型 vs KDE**：上表直接给出同一new3域内比较；哪些能级或指标未超过KDE必须按表如实解读，不能由单一案例替代。",f"4. **可写入论文的范围**：完整域数据契约、受控方法、三种子结果、KDE验证选择、预算覆盖与实测成本可作为实证；后期D仅{d_count}条，不决定总体；不能声称证明所有3D网络、六视图或地质融合无效。","","## 口径","","- 两神经模型输出同一分能级XYZ场；XY/XZ/YZ均由lambda求和派生。C+D先合并lambda再归一。","- 配对表字段均为`encoder3d_xyz - direct_xyz`；NLL/成本差为负通常偏向3D，覆盖差为正通常偏向3D。","- 无事件日空间覆盖为NA；预算按概率密度稳定排序，达到预算后整格纳入；实际分数见指标表。","- 工程轮廓仅为图示参考，不参与事件筛选、概率归一、预算或输入。模型输出未额外平滑、锐化、插值或校准。","- 新旧域事件与预算分母不同，不能把指标变化直接称为同一测试集上的算法提升。","","## 交付","","六个强协议checkpoint；KDE候选表；分级、逐日、工况、种子汇总、配对、D逐事件与性能表；`paper_figures/`内600dpi PNG及嵌字PDF；完整配置和SHA256清单。","","本轮到此停止，不追加模型、调参、六视图或地质/采动融合实验。"]
    (out/"README_中文.md").write_text("\n".join(lines),encoding="utf8")

def recursive_manifest(root):
    root=Path(root);rows=[]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name!="SHA256SUMS.txt":rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}")
    (root/"SHA256SUMS.txt").write_text("\n".join(rows)+"\n",encoding="utf8")