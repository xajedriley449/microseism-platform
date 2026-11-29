"""固定9日历史高斯核空间基线；仅验证选带宽，不训练神经网络。"""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from fouryear_data import build_data,prior_recent_rate,LEVELS
from run_fouryear_energy import configure_plot_font
from spatial_review import mask_for,groups,write,BUDGETS

ROOT=Path(__file__).resolve().parent
PARENT=ROOT/"fouryear_counthead_v2_results"
OLD=PARENT/"spatial_review"
OUT=PARENT/"kde_spatial_baseline"
BANDS=(10,20,40,80)
MODELS=("prior_recent_rate","original_convlstm","counthead_v2","gaussian_kde")
CN={"prior_recent_rate":"近期率+训练空间先验","original_convlstm":"原版 ConvLSTM","counthead_v2":"counthead_v2","gaussian_kde":"9日高斯核基线"}

def kde_probabilities(data,i,sigma_cells,train_mean_grid=None):
    """只读 i-9:i；非周期离散高斯，边缘按有效面积比例分配，显式混入1%面积背景。"""
    train=data.splits["train"]
    mean=(data.counts[train].mean(axis=0,dtype=np.float64) if train_mean_grid is None else train_mean_grid)
    history=data.counts[max(0,i-9):i].sum(axis=0,dtype=np.float64)
    area=np.asarray(data.areas,np.float64); area_p=area/area.sum(); fraction=area/25.0
    out=np.empty_like(mean,dtype=np.float64)
    for g in range(4):
        v=history[g]+mean[g]
        if v.sum()==0:q=area_p
        else:
            smooth=gaussian_filter(v,sigma=sigma_cells,mode="constant",cval=0.0,truncate=4.0)
            mass=smooth*fraction;mass[area<=0]=0
            q=mass/mass.sum() if mass.sum()>0 else area_p
        out[g]=.99*q+.01*area_p
        out[g]/=out[g].sum(dtype=np.float64)
    return out

def score_band(data,h,mean_grid):
    loss=np.zeros(4);events=np.zeros(4)
    for i in data.splits["validation"]:
        p=kde_probabilities(data,int(i),h/5,mean_grid);y=data.counts[i]
        for g in range(4):
            z=y[g]>0;loss[g]-=(y[g][z]*np.log(p[g][z])).sum()
        events+=y.sum((1,2))
    return loss,events,float(loss.sum()/events.sum())

def evaluate(data,preds,split,name="gaussian_kde",seed="baseline"):
    rows=[];summary={};prod={}
    for i in data.splits[split]:
        mu,p=preds[int(i)];y=data.counts[i].astype(float)
        assert np.all(p>=0) and np.allclose(p.sum((1,2)),1,rtol=0,atol=1e-12)
        for gi,(rate,space,target) in enumerate(groups(mu,p,y)):
            assert np.isclose((rate*space).sum(),rate,rtol=1e-12,atol=1e-12)
            level=LEVELS[gi] if gi<4 else "C+D";n=int(target.sum());pos=float(-(target[target>0]*np.log(space[target>0])).sum()) if n else 0.;hits={}
            for b in BUDGETS:hits[b]=int(target[mask_for(space,data.areas,b)[0]].sum())
            rows.append({"date":data.days[i],"split":split,"model":name,"seed":seed,"level":level,"production_status":data.status[i],"actual_events":n,"predicted_mu":rate,"hit_events_10pct":hits[.1],"daily_coverage_10pct":hits[.1]/n if n else "NA","position_nll":pos if n else "NA"})
            key=(split,name,str(seed),level);a=summary.setdefault(key,{"actual":0,"event_days":0,"pos":0,**{f"h{b}":0 for b in BUDGETS}});a["actual"]+=n;a["event_days"]+=n>0;a["pos"]+=pos
            for b in BUDGETS:a[f"h{b}"]+=hits[b]
            key2=(split,name,str(seed),level,str(data.status[i]));q=prod.setdefault(key2,{"days":0,"event_days":0,"actual":0,"hit":0,"pos":0});q["days"]+=1;q["event_days"]+=n>0;q["actual"]+=n;q["hit"]+=hits[.1];q["pos"]+=pos
    return rows,summary,prod

def summary_rows(acc):
    out=[]
    for (split,name,seed,level),a in acc.items():
        r={"split":split,"model":name,"seed":seed,"level":level,"actual_events":a["actual"],"event_days":a["event_days"],"position_nll_per_event":a["pos"]/a["actual"] if a["actual"] else "NA"}
        for b in BUDGETS:r[f"hit_events_{100*b:g}pct"]=a[f"h{b}"];r[f"coverage_{100*b:g}pct"]=a[f"h{b}"]/a["actual"] if a["actual"] else "NA"
        out.append(r)
    return out

def production_rows(acc):
    return [{"split":k[0],"model":k[1],"seed":k[2],"level":k[3],"production_status":k[4],"days":a["days"],"event_days":a["event_days"],"actual_events":a["actual"],"hit_events_10pct":a["hit"],"coverage_10pct":a["hit"]/a["actual"] if a["actual"] else "NA","position_nll_per_event":a["pos"]/a["actual"] if a["actual"] else "NA"} for k,a in acc.items()]

def plots(daily,summary):
    configure_plot_font();lookup={(r["split"],r["model"],r["seed"],r["level"]):r for r in summary}
    fig,axs=plt.subplots(1,5,figsize=(20,4),sharey=True,layout="constrained")
    for ax,l in zip(axs,(*LEVELS,"C+D")):
        for m in MODELS:
            seeds=("baseline",) if m in ("prior_recent_rate","gaussian_kde") else ("42","43","44");ys=[];lo=[];hi=[]
            for b in BUDGETS:
                v=[float(lookup[("evaluation",m,s,l)][f"coverage_{100*b:g}pct"]) for s in seeds];ys.append(np.mean(v));lo.append(min(v));hi.append(max(v))
            ax.plot(BUDGETS,ys,marker="o",label=CN[m]);ax.fill_between(BUDGETS,lo,hi,alpha=.12)
        ax.plot(BUDGETS,BUDGETS,"k--",lw=.7);ax.set_title(l);ax.set_xlabel("有效面积预算");ax.grid(alpha=.2)
    axs[0].set_ylabel("事件覆盖率");axs[-1].legend(fontsize=7);fig.savefig(OUT/"多预算覆盖率对比.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,5),layout="constrained")
    for m in MODELS:
        seed="baseline" if m in ("prior_recent_rate","gaussian_kde") else "42";z=[r for r in daily if r["split"]=="evaluation" and r["model"]==m and str(r["seed"])==seed and r["level"]=="C+D"];n=np.array([int(r["actual_events"]) for r in z]);hit=np.array([int(r["hit_events_10pct"]) for r in z]);v=np.full(len(z),np.nan)
        for j in range(len(z)):den=n[max(0,j-6):j+1].sum();v[j]=hit[max(0,j-6):j+1].sum()/den if den else np.nan
        ax.plot(np.asarray([r["date"] for r in z],dtype="datetime64[D]"),v,lw=1,label=CN[m])
    ax.set_ylim(-.03,1.03);ax.grid(alpha=.2);ax.set_ylabel("7日窗口命中事件数 / 实际事件数");ax.set_title("C+D：10%有效面积预算7日滚动覆盖率（无事件窗口留白）");ax.legend();fig.savefig(OUT/"CplusD_7日滚动覆盖率.png",dpi=160);plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True);data=build_data();train=data.splits["train"];mean_grid=data.counts[train].mean(axis=0,dtype=np.float64);mu,means=prior_recent_rate(data.counts,train)
    bands=[];best=None
    for h in BANDS:
        loss,events,score=score_band(data,h,mean_grid);r={"bandwidth_m":h,"sigma_cells":h/5,"validation_events":int(events.sum()),"validation_position_nll_total":float(loss.sum()),"validation_position_nll_per_event":score,**{f"{LEVELS[g]}_position_nll_per_event":loss[g]/events[g] for g in range(4)}};bands.append(r)
        if best is None or score<best[0]:best=(score,h)
    selected=best[1];ids=np.r_[data.splits["validation"],data.splits["evaluation"]];pred={int(i):(mu[i].astype(np.float64),kde_probabilities(data,int(i),selected/5,mean_grid)) for i in ids}
    # 总量逐日逐能级与已有prior_recent_rate完全一致。
    olddaily=list(csv.DictReader((OLD/"spatial_daily_metrics.csv").open(encoding="utf-8-sig")));oldmu={(r["date"],r["level"]):float(r["predicted_mu"]) for r in olddaily if r["model"]=="prior_recent_rate" and r["level"] in LEVELS}
    for i in ids:
        for g,l in enumerate(LEVELS):assert float(pred[int(i)][0][g])==oldmu[(data.days[i],l)]
    daily=[];summ={};prod={}
    for split in ("validation","evaluation"):
        r,s,p=evaluate(data,pred,split);daily+=r;summ.update(s);prod.update(p)
    kde_summary=summary_rows(summ);kde_prod=production_rows(prod)
    existing_summary=list(csv.DictReader((OLD/"spatial_summary.csv").open(encoding="utf-8-sig")));existing_prod=list(csv.DictReader((OLD/"spatial_by_production.csv").open(encoding="utf-8-sig")))
    existing_daily=[r for r in olddaily if r["model"] in MODELS[:-1]]
    all_summary=existing_summary+kde_summary;all_prod=existing_prod+kde_prod;all_daily=existing_daily+daily
    write(OUT/"bandwidth_validation.csv",bands);write(OUT/"spatial_summary.csv",all_summary);write(OUT/"spatial_by_production.csv",all_prod);write(OUT/"spatial_daily_metrics.csv",all_daily)
    # D事件逐条，坐标映射至格点。
    de=list(csv.DictReader((OLD/"D_events.csv").open(encoding="utf-8-sig")));krows=[]
    for r in de:
        i=int(np.where(data.days==r["date"])[0][0]);x=float(r["X"]);y=float(r["Y"]);ix=np.searchsorted(data.x_edges,x,side="right")-1;iy=np.searchsorted(data.y_edges,y,side="right")-1;m=mask_for(pred[i][1][3],data.areas,.1)[0];q=dict(r);q["gaussian_kde_mu_D"]=pred[i][0][3];q["gaussian_kde_hit_10pct"]=bool(m[iy,ix]);krows.append(q)
    write(OUT/"D_events.csv",krows);plots(all_daily,all_summary)
    lookup={(r["split"],r["model"],str(r["seed"]),r["level"]):r for r in all_summary}
    lines=[]
    for l in (*LEVELS,"C+D"):
        k=lookup[("evaluation","gaussian_kde","baseline",l)];o=[lookup[("evaluation","original_convlstm",str(s),l)] for s in (42,43,44)];v=[lookup[("evaluation","counthead_v2",str(s),l)] for s in (42,43,44)]
        lines.append(f"| {l} | {float(k['position_nll_per_event']):.4f} | {np.mean([float(x['position_nll_per_event']) for x in o]):.4f} | {np.mean([float(x['position_nll_per_event']) for x in v]):.4f} | {float(k['coverage_10pct']):.4f} | {np.mean([float(x['coverage_10pct']) for x in o]):.4f} | {np.mean([float(x['coverage_10pct']) for x in v]):.4f} |")
    boundary="；最优值位于候选边界，按约定不扩展搜索" if selected in (min(BANDS),max(BANDS)) else ""
    (OUT/"README_中文.md").write_text(f'''# 历史事件高斯核空间基线\n\n> **pending-data**：预测对象是监测目录事件；监测完整性未知的无记录日不能表述为真实无事件。本轮未重训或修改任何XY模型。\n\n## 固定方法\n\n目标日前9日至1日的分能级网格计数加一张训练样本日均图，采用非周期二维离散高斯卷积；平滑质量乘以有效面积/25处理边缘格，只在研究区归一。最终 `p=0.99q+0.01×area/sum(area)`，1%是模型的显式背景概率，不是评价epsilon。带宽是统计平滑标准差，不解释为破裂半径或定位误差。研究区边界只限定输出，不解释为地质屏障。\n\nConvLSTM现有输入经核对由7张三日累计图组成，覆盖目标日前第9日至第1日，与本基线历史日期范围一致。总量逐日逐能级严格复用 `prior_recent_rate`。\n\n## 带宽选择\n\n只用2022验证期、A/B/C/D共计1405个事件的位置NLL选择，C+D不重复计入。候选10/20/40/80m全部见 `bandwidth_validation.csv`；选中 **{selected} m**{boundary}。\n\n## 后期主要结果\n\n| 能级 | 高斯位置NLL | 原版均值 | v2均值 | 高斯10%覆盖 | 原版均值 | v2均值 |\n|---|---:|---:|---:|---:|---:|---:|\n{chr(10).join(lines)}\n\n神经网络相对旧直方图先验的优势必须重新以本表和 `spatial_summary.csv` 的1/2.5/5/10/20%预算逐项判断；不能只看D的10条事件。生产状态差异及事件样本量见 `spatial_by_production.csv`。若神经模型在多能级、多预算和多个生产状态稳定优于高斯核，才支持其超越平滑历史活动外推；若只在个别预算或稀少D级占优，则证据不足。三视图后续应验证新增垂向/侧向结构是否在相同日期、能级和预算下提供超出XY平滑历史的增益，**不预设三视图一定改善**。\n\n## 文件与复现\n\n- `bandwidth_validation.csv`：四个预设带宽验证结果。\n- `spatial_summary.csv`、`spatial_by_production.csv`、`spatial_daily_metrics.csv`：与已有方法并列表。\n- `D_events.csv`：后期全部10条D事件逐条命中。\n- `多预算覆盖率对比.png`、`CplusD_7日滚动覆盖率.png`。\n- 命令：`python yuce/model_comparison/run_kde_spatial_baseline.py`。\n\n核对包括：因果9日窗口、训练均值只来自训练样本、选参只用验证期、概率非负归一、lambda守恒、总量与prior_recent_rate逐日一致、零历史回退、非周期边界及部分有效面积有限性。实验到此停止。\n''',encoding="utf8")
    (OUT/"run_config.json").write_text(json.dumps({"source_sha256":data.metadata["source_sha256"],"bandwidth_candidates_m":BANDS,"selected_bandwidth_m":selected,"history_days":9,"background_area_probability":.01,"gaussian_mode":"constant_nonperiodic","train_mean_dates":"existing train sample indices","validation_only_selection":True},ensure_ascii=False,indent=2),encoding="utf8")
    print("selected",selected,"output",OUT)

if __name__=="__main__":main()