"""高斯XY输入＋实际XZ/YZ，预测次日XY；固定三种子受控实验。"""
import argparse,csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from fouryear_data import build_data,LEVELS,count_history_features,prior_recent_rate
from run_fouryear_energy import configure_plot_font,seed_all
from run_fouryear_threeview import (build_projections,rolling_views,evaluate,aggregate_status,
 infer,mask_for,groups,raw_context,write,BUDGETS)
from run_fouryear_kde_input import (Cache as ArtificialCache,xy_features,make_model,train)
from run_kde_spatial_baseline import kde_probabilities
from energy_location_examples import polygons,decorate,event_points,lambdas

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fouryear_kde_threeview_results"
OLD=ROOT/"fouryear_kde_input_results"
KDE=ROOT/"fouryear_counthead_v2_results"/"kde_spatial_baseline"
NEW="xykde_true_xzyz_to_xy";OLD_NAME="xy_count_kde"
METHODS=("gaussian_kde",OLD_NAME,NEW)
CN={"gaussian_kde":"固定80m KDE",OLD_NAME:"旧高斯XY＋人工XZ/YZ",NEW:"高斯XY＋实际XZ/YZ"}
FIELDS=("predicted_total","daily_mae","poisson_nll_per_day","position_nll_per_event","coverage_1pct","coverage_2.5pct","coverage_5pct","coverage_10pct","coverage_20pct")
CASE_DATES=("2023-06-09","2023-04-18","2023-06-12","2023-08-19","2023-01-01")

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

class TrueProjectionCache(ArtificialCache):
    """仅替换辅助投影来源；批次、标签、hist、base和旧缓存契约不变。"""
    def __init__(self,data,xz,yz,w,device):
        t=time.perf_counter();xy=xy_features(data,True);_,a,b=rolling_views(data,xz,yz,w,False)
        dt=torch.float16 if device.type=="cuda" else torch.float32
        self.xy=torch.from_numpy(xy).to(device=device,dtype=dt)
        self.xz=torch.from_numpy(a).to(device=device,dtype=dt)
        self.yz=torch.from_numpy(b).to(device=device,dtype=dt)
        self.target=torch.from_numpy(data.counts).to(device)
        h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits["train"])
        self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(device)
        self.base=torch.from_numpy(base.astype(np.float32)).to(device)
        self.device=device;self.seconds=time.perf_counter()-t

def summary(metrics):
    out=[]
    for sp in ("validation","evaluation"):
        for name in (OLD_NAME,NEW):
            for lev in (*LEVELS,"C+D"):
                z=[r for r in metrics if r["split"]==sp and r["model"]==name and r["level"]==lev]
                q={"split":sp,"model":name,"level":lev,"observed_events":z[0]["observed_events"]}
                for f in FIELDS:
                    v=[float(r[f]) for r in z];q[f+"_mean"]=float(np.mean(v));q[f+"_min"]=min(v);q[f+"_max"]=max(v)
                out.append(q)
    return out

def paired(metrics):
    out=[]
    for sp in ("validation","evaluation"):
        for seed in (42,43,44):
            for lev in (*LEVELS,"C+D"):
                a=next(r for r in metrics if r["split"]==sp and r["model"]==OLD_NAME and r["seed"]==seed and r["level"]==lev)
                b=next(r for r in metrics if r["split"]==sp and r["model"]==NEW and r["seed"]==seed and r["level"]==lev)
                out.append({"split":sp,"seed":seed,"level":lev,**{f"new_minus_old_{f}":float(b[f])-float(a[f]) for f in FIELDS}})
    return out

def check_old_metrics(rows,rtol=1e-6,atol=1e-8):
    expected=list(csv.DictReader((OLD/"metrics_by_level.csv").open(encoding="utf-8-sig")))
    expected={(r["split"],int(r["seed"]),r["level"]):r for r in expected if r["model"]==OLD_NAME}
    diffs=[]
    for r in rows:
        if r["model"]!=OLD_NAME:continue
        q=expected[(r["split"],int(r["seed"]),r["level"])]
        for f in ("observed_events",*FIELDS):
            a,b=float(r[f]),float(q[f]);diffs.append(abs(a-b))
            if not np.isclose(a,b,rtol=rtol,atol=atol):raise AssertionError(f"旧指标重推不一致: {r['split']}/{r['seed']}/{r['level']}/{f}: {a} != {b}")
    return max(diffs,default=0.)

def fixed_predictions(data,ids,base):
    return {int(i):(base[int(i)].astype(np.float64),kde_probabilities(data,int(i),16)) for i in ids}

def fixed_reference_rows():
    rows=list(csv.DictReader((KDE/"spatial_summary.csv").open(encoding="utf-8-sig")))
    return [r for r in rows if r["model"]=="gaussian_kde"]

def plots(metrics,daily,fixed_daily,drows):
    configure_plot_font();s=summary(metrics);lk={(r["model"],r["level"]):r for r in s if r["split"]=="evaluation"};fr={(r["level"]):r for r in fixed_reference_rows() if r["split"]=="evaluation"}
    fig,axs=plt.subplots(1,5,figsize=(21,4),sharey=True,layout="constrained")
    for ax,lev in zip(axs,(*LEVELS,"C+D")):
        for name in METHODS:
            if name=="gaussian_kde":r=fr[lev];v=[float(r[f"coverage_{100*b:g}pct"]) for b in BUDGETS];lo=hi=v
            else:r=lk[(name,lev)];v=[r[f"coverage_{100*b:g}pct_mean"] for b in BUDGETS];lo=[r[f"coverage_{100*b:g}pct_min"] for b in BUDGETS];hi=[r[f"coverage_{100*b:g}pct_max"] for b in BUDGETS]
            ax.plot(BUDGETS,v,marker="o",label=CN[name]);ax.fill_between(BUDGETS,lo,hi,alpha=.12)
        ax.set_title(lev);ax.set_xlabel("有效面积预算");ax.grid(alpha=.2)
    axs[0].set_ylabel("事件覆盖率");axs[-1].legend(fontsize=7);fig.savefig(OUT/"五能级多预算覆盖率.png",dpi=170);plt.close(fig)
    z=[r for r in daily if r["split"]=="evaluation" and r["level"]=="C+D" and r["seed"]==42]+[r for r in fixed_daily if r["split"]=="evaluation" and r["level"]=="C+D"]
    dates=sorted({r["date"] for r in z});by={(r["model"],r["date"]):r for r in z};fig,ax=plt.subplots(figsize=(15,5),layout="constrained")
    ax.plot(np.asarray(dates,dtype="datetime64[D]"),[by[(OLD_NAME,d)]["observed"] for d in dates],c="black",lw=.7,label="目录实际")
    for name in METHODS:ax.plot(np.asarray(dates,dtype="datetime64[D]"),[by[(name,d)]["predicted_mu"] for d in dates],lw=1,label=CN[name])
    ax.grid(alpha=.2);ax.legend();ax.set_title("C+D逐日总量（神经网络seed42；固定KDE无seed）");fig.savefig(OUT/"CplusD逐日总量.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,5),layout="constrained")
    for name in METHODS:
        q=[by[(name,d)] for d in dates];n=np.array([r["observed"] for r in q]);h=np.array([r["hit_events_10pct"] for r in q]);v=np.full(len(q),np.nan)
        for j in range(len(q)):
            den=n[max(0,j-6):j+1].sum();v[j]=h[max(0,j-6):j+1].sum()/den if den else np.nan
        ax.plot(np.asarray(dates,dtype="datetime64[D]"),v,label=CN[name])
    ax.set_ylim(-.03,1.03);ax.grid(alpha=.2);ax.legend();ax.set_title("C+D 7日滚动10%有效面积覆盖率");fig.savefig(OUT/"CplusD_7日滚动覆盖率.png",dpi=170);plt.close(fig)
    methods=["gaussian_kde_hit_10pct",OLD_NAME+"_hit_10pct",NEW+"_hit_10pct"]
    mat=np.array([[bool(r[m]) for m in methods] for r in drows]).T;fig,ax=plt.subplots(figsize=(11,3.8),layout="constrained");ax.imshow(mat,aspect="auto",cmap="RdYlGn",vmin=0,vmax=1);ax.set_yticks(range(3),[CN[m] for m in METHODS]);ax.set_xticks(range(len(drows)),[r["date"] for r in drows],rotation=45,ha="right");ax.set_title("后期全部10条D事件：10%有效面积命中矩阵（神经网络seed42）");fig.savefig(OUT/"D事件命中矩阵.png",dpi=170);plt.close(fig)

def probability_formatter(v,_):
    return f"{100*v:.3g}%" if v>=1e-4 else f"{v:.2e}"

def case_figures(data,preds,events,polys):
    case_ids=[int(np.where(data.days==d)[0][0]) for d in CASE_DATES];pp=lambdas(data,{i:{m:preds[(m,42 if m!= 'gaussian_kde' else 'baseline')][i] for m in METHODS} for i in case_ids})
    vals={0:[],1:[]}
    for i in case_ids:
        for m in METHODS:
            vals[0].append(pp[i][m][3][data.areas>0]);vals[1].append(pp[i][m][2][3][data.areas>0])
    norms={r:LogNorm(vmin=max(min(v[v>0].min() for v in vals[r]),1e-12),vmax=max(v.max() for v in vals[r])) for r in (0,1)}
    stats=[]
    for i in case_ids:
        fig,axs=plt.subplots(2,3,figsize=(16,8.8),sharex=True,sharey=True,layout="constrained");ims={}
        for r in (0,1):
            for c,m in enumerate(METHODS):
                mu,lam,q,qcd=pp[i][m];v=qcd if r==0 else q[3];ims[r]=axs[r,c].pcolormesh(data.x_edges,data.y_edges,np.ma.masked_where(data.areas<=0,v),cmap="magma",norm=norms[r],shading="flat");decorate(axs[r,c],data,polys);event_points(axs[r,c],events[data.days[i]],r);actual=int(data.counts[i,2:].sum() if r==0 else data.counts[i,3].sum());rate=float(mu[2:].sum() if r==0 else mu[3]);axs[r,c].set_title(f"{CN[m]}\n实际 N={actual}；预测期望 μ={rate:.3f}",fontsize=10)
                selected=[e for e in events[data.days[i]] if (e["level"] in ("C","D") if r==0 else e["level"]=="D")];ranks=[]
                for e in selected:
                    ix=np.searchsorted(data.x_edges,e["x"],side="right")-1;iy=np.searchsorted(data.y_edges,e["y"],side="right")-1;valid=v[data.areas>0];ranks.append(float((valid<=v[iy,ix]).mean()))
                stats.append({"date":data.days[i],"row":"C+D" if r==0 else "D","method":m,"actual_events":actual,"predicted_mu":rate,"event_probability_percentile_mean":float(np.mean(ranks)) if ranks else "NA","event_probability_percentile_min":float(np.min(ranks)) if ranks else "NA"})
        for r,label in ((0,"C+D至少一次发生概率"),(1,"D至少一次发生概率")):
            cb=fig.colorbar(ims[r],ax=axs[r,:],shrink=.82,pad=.015);cb.ax.yaxis.set_major_formatter(FuncFormatter(probability_formatter));cb.set_label(label+"（对数色标；零值留白）")
        fig.suptitle(f"{data.days[i]}｜生产状态：{data.status[i]}｜后期历史评价\n列为固定KDE/旧高斯输入/新配置；两行分别使用C+D与D场",fontsize=13);fig.savefig(OUT/f"case_{data.days[i]}_三方法概率.png",dpi=180);plt.close(fig)
    write(OUT/"固定案例自动统计.csv",stats)

def d_event_rows(data,events,preds):
    out=[]
    for i in data.splits["evaluation"]:
        for e in events[data.days[i]]:
            if e["level"]!="D":continue
            ix=np.searchsorted(data.x_edges,e["x"],side="right")-1;iy=np.searchsorted(data.y_edges,e["y"],side="right")-1;r={"date":data.days[i],"energy_J":e["energy"],"X":e["x"],"Y":e["y"],"Z":e["z"],"source_row":e["source_row"]}
            for m in METHODS:
                seed="baseline" if m=="gaussian_kde" else 42;mu,p=preds[(m,seed)][int(i)];r[m+"_mu_D"]=float(mu[3]);r[m+"_p_cell_D"]=float(p[3,iy,ix]);r[m+"_lambda_cell_D"]=float(mu[3]*p[3,iy,ix])
                for b in BUDGETS:r[f"{m}_hit_{100*b:g}pct"]=bool(mask_for(p[3],data.areas,b)[0][iy,ix])
            out.append(r)
    assert len(out)==10
    return out

def conclusions(s,pair,kref):
    lk={(r["split"],r["model"],r["level"]):r for r in s};focus=[r for r in pair if r["level"] in ("C","C+D")]
    spatial_good=all(r["new_minus_old_position_nll_per_event"]<0 and r["new_minus_old_coverage_5pct"]>0 and r["new_minus_old_coverage_10pct"]>0 for r in focus)
    val_good=all(r["new_minus_old_position_nll_per_event"]<0 for r in focus if r["split"]=="validation");eval_good=all(r["new_minus_old_position_nll_per_event"]<0 for r in focus if r["split"]=="evaluation")
    count_delta=np.mean([r["new_minus_old_poisson_nll_per_day"] for r in focus]);space_delta=np.mean([r["new_minus_old_position_nll_per_event"] for r in focus])
    sentence="在本三视图输入—XY输出配置下，发现跨验证/后期、三种子的稳定额外高度信息增益。" if spatial_good else "在本三视图输入—XY输出配置下，未发现稳定的额外高度信息增益"
    return sentence,val_good,eval_good,count_delta,space_delta,lk

def report(data,s,pair,runs,old_max_diff):
    sentence,vg,eg,cd,sd,lk=conclusions(s,pair,fixed_reference_rows());kr={(r["split"],r["level"]):r for r in fixed_reference_rows()};lines=["# 三视图输入—XY输出受控实验","","> **pending-data**：预测对象是监测目录事件；无记录日不能解释为真实无事件。后期数据已被既有研究查看，故只称“后期历史评价”，不称盲测。","","## 固定问题与实现","","- 唯一新配置 `xykde_true_xzyz_to_xy`：XY为4通道三日累计原始计数加4通道逐帧80m守恒高斯；XZ/YZ来自同一批历史事件的实际Z坐标。输出仍仅为次日XY分能级 `mu, p, lambda=mu*p`。","- XZ/YZ四个Z聚合范围只称**特征区间**，不解释为岩层。未增加未来XZ/YZ标签、XYZ场或投影监督。","- 网络直接复用 `KdeInputModel/make_model`，参数量5052；Adam 0.001、batch32、max50、patience8、AMP、梯度裁剪与联合验证损失选轮均沿用旧实验，第0轮参与。","- 主受控比较是新配置与旧 `xy_count_kde`：二者XY、标签、hist、base、结构、初始化与shuffle逻辑一致，只有辅助XZ/YZ是否读取实际Z不同。旧检查点只重推理，未重训。","","## 验证与后期摘要（三种子均值）","","|时期|能级|方法|日MAE|Poisson NLL/日|位置NLL/事件|5%覆盖|10%覆盖|","|---|---|---|---:|---:|---:|---:|---:|"]
    for sp in ("validation","evaluation"):
        for lev in ("C","C+D","D"):
            for m in (OLD_NAME,NEW):
                r=lk[(sp,m,lev)];lines.append(f"|{'验证' if sp=='validation' else '后期历史'}|{lev}|{CN[m]}|{r['daily_mae_mean']:.4f}|{r['poisson_nll_per_day_mean']:.4f}|{r['position_nll_per_event_mean']:.4f}|{r['coverage_5pct_mean']:.4f}|{r['coverage_10pct_mean']:.4f}|")
    nkc=lk[("evaluation",NEW,"C")];nkcd=lk[("evaluation",NEW,"C+D")];kc=kr[("evaluation","C")];kcd=kr[("evaluation","C+D")]
    kde_answer=(f"固定80m KDE仍明显更强：后期C的位置NLL为 {float(kc['position_nll_per_event']):.4f}，新配置为 {nkc['position_nll_per_event_mean']:.4f}，5%/10%覆盖为 {float(kc['coverage_5pct']):.4f}/{float(kc['coverage_10pct']):.4f} 对 {nkc['coverage_5pct_mean']:.4f}/{nkc['coverage_10pct_mean']:.4f}；"
     f"C+D对应为位置NLL {float(kcd['position_nll_per_event']):.4f} 对 {nkcd['position_nll_per_event_mean']:.4f}，5%/10%覆盖 {float(kcd['coverage_5pct']):.4f}/{float(kcd['coverage_10pct']):.4f} 对 {nkcd['coverage_5pct_mean']:.4f}/{nkcd['coverage_10pct_mean']:.4f}。")
    lines += ["","## 对五个问题的回答","",f"1. **固定高斯XY后，实际高度有无额外增益？** {sentence}",f"2. **验证/后期/三种子方向一致否？** C与C+D位置NLL逐种子方向：验证期{'一致改善' if vg else '不一致或未改善'}，后期{'一致改善' if eg else '不一致或未改善'}；完整逐种子差值见 `paired_differences.csv`。",f"3. **改变来自总量还是空间？** C与C+D重点项的新减旧平均 Poisson NLL 差为 {cd:+.6f}，位置NLL差为 {sd:+.6f}；应分别读取，不能把空间变化归因成总量变化。", "4. **C/C+D与D差别？** C及C+D是预设重点；D后期仅10条，逐条概率、lambda及各面积预算命中见 `D_events.csv`，不由D单独决定总体。", f"5. **与固定KDE差距？** {kde_answer}固定KDE总量来自同一既有近期率基线，不与神经模型训练混同。", "","## 口径与限制","","- C+D先合并lambda再归一；覆盖区域按 `p/有效面积` 降序并整格纳入，无事件日空间覆盖为NA。","- 上一轮案例报告的83.1%–99.6%来自**C+D图**事件格分位，不能判断D单独表现。本轮D行使用D场；案例分位、发生概率、面积命中是三种不同量。","- 案例统计由检查点自动计算，不硬编码有利结论；五日跨方法、跨日期每一行使用统一对数色标，小概率以有效数字或科学记数显示。","- 结论仅限本输入组合和XY输出；不能外推为三维输出、多投影监督、三维定位或地质层位无效，也不称六视图。","","## 核对与追溯","",f"- 旧高斯模型重推指标与旧表最大绝对差 `{old_max_diff:.3g}`；判定容差 rtol=1e-6、atol=1e-8。","- 源文件hash、来源行hash、环境、每轮分能级损失、训练耗时和显存见 `run_config_and_history.json`；全部交付hash见 `SHA256SUMS.txt`。","- 三个新检查点均完成重载预测一致性检查；必要数据/因果/概率检查见 `test_fouryear_kde_threeview.py`。","","## 文件","","- 3个新checkpoint；`metrics_by_level.csv`、`daily_predictions.csv`、`metrics_by_production.csv`、`seed_summary.csv`、`paired_differences.csv`；","- `D_events.csv`、`fixed_kde_reference.csv`、`固定案例自动统计.csv`；","- 四张主图和五张固定案例2×3图；不提供HTML或服务。","","实验到此停止，不延长、不挑种子、不追加输入组合实验。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")

def run(seeds=(42,43,44),epochs=50,patience=8,batch=32,lr=.001):
    if tuple(seeds)!=(42,43,44):raise ValueError("正式配置仅允许seed 42/43/44")
    OUT.mkdir(exist_ok=False);data=build_data();xz,yz,ze,th,w,cuts,agg,source_rows=build_projections(data);dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");ids=np.r_[data.splits["validation"],data.splits["evaluation"]]
    old_cache=ArtificialCache(data,xz,yz,w,True,dev);new_cache=TrueProjectionCache(data,xz,yz,w,dev)
    for attr in ("xy","target","hist","base"):assert torch.equal(getattr(old_cache,attr),getattr(new_cache,attr)),attr
    _,tx,tz=rolling_views(data,xz,yz,w,False);assert torch.equal(new_cache.xz,torch.from_numpy(tx).to(device=dev,dtype=new_cache.xz.dtype));assert torch.equal(new_cache.yz,torch.from_numpy(tz).to(device=dev,dtype=new_cache.yz.dtype));assert not torch.equal(old_cache.xz,new_cache.xz)
    metrics=[];daily=[];runs={};preds={};checkpoint_hashes={}
    for seed in seeds:
        om=make_model(data,ze,agg,dev);op=OLD/f"{OLD_NAME}_seed{seed}.pt";om.load_state_dict(torch.load(op,map_location=dev)["state_dict"]);pred=infer(om,old_cache,ids,batch);preds[(OLD_NAME,seed)]=pred
        for sp in ("validation","evaluation"):a,b=evaluate(data,pred,sp,OLD_NAME,seed);metrics+=a;daily+=b
        checkpoint_hashes[op.name]=sha256(op);del om
        m,hist,ep,sec,peak=train(data,new_cache,ze,agg,seed,epochs,patience,batch,lr);assert sum(x.numel() for x in m.parameters())==5052
        cp=OUT/f"{NEW}_seed{seed}.pt";torch.save({"state_dict":m.state_dict(),"model":NEW,"seed":seed,"selected_epoch":ep,"input":"XY KDE + true XZ/YZ","output":"next-day XY mu,p,lambda"},cp);pred=infer(m,new_cache,ids,batch);preds[(NEW,seed)]=pred
        for sp in ("validation","evaluation"):a,b=evaluate(data,pred,sp,NEW,seed);metrics+=a;daily+=b
        runs[f"{NEW}_seed{seed}"]={"selected_epoch":ep,"epoch0_selected":ep==0,"elapsed_seconds":sec,"peak_gpu_MiB":peak,"preprocess_seconds":new_cache.seconds,"history":hist}
        r=make_model(data,ze,agg,dev);r.load_state_dict(torch.load(cp,map_location=dev)["state_dict"]);i=int(data.splits["validation"][0]);q=infer(r,new_cache,[i],1);np.testing.assert_allclose(q[i][0],pred[i][0],rtol=1e-6,atol=1e-8);np.testing.assert_allclose(q[i][1],pred[i][1],rtol=0,atol=1e-5);checkpoint_hashes[cp.name]=sha256(cp);del m,r
    for seed in seeds:
        seed_all(seed);a=make_model(data,ze,agg,dev);seed_all(seed);b=make_model(data,ze,agg,dev);assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
    old_diff=check_old_metrics(metrics);summ=summary(metrics);pair=paired(metrics);write(OUT/"metrics_by_level.csv",metrics);write(OUT/"daily_predictions.csv",daily);write(OUT/"metrics_by_production.csv",aggregate_status(daily));write(OUT/"seed_summary.csv",summ);write(OUT/"paired_differences.csv",pair);write(OUT/"fixed_kde_reference.csv",fixed_reference_rows())
    base=new_cache.base.float().cpu().numpy();fp=fixed_predictions(data,ids,base);preds[("gaussian_kde","baseline")]=fp;fixed_daily=[]
    for sp in ("validation","evaluation"):_,b=evaluate(data,fp,sp,"gaussian_kde","baseline");fixed_daily+=b
    raw,selected,events=raw_context(data);drows=d_event_rows(data,events,preds);write(OUT/"D_events.csv",drows);plots(metrics,daily,fixed_daily,drows);case_figures(data,preds,events,polygons(raw))
    src_hash=hashlib.sha256("\n".join(source_rows).encode()).hexdigest();cfg={"pending_data":"监测目录事件；后期历史评价，不称盲测","configuration":NEW,"description_cn":"高斯XY输入＋实际XZ/YZ，预测XY","source_sha256":data.metadata["source_sha256"],"selected_source_rows_count":len(source_rows),"selected_source_rows_sha256":src_hash,"command":"python yuce/model_comparison/run_fouryear_kde_threeview.py","device":str(dev),"device_name":torch.cuda.get_device_name(0) if dev.type=="cuda" else "CPU","python":platform.python_version(),"torch":torch.__version__,"cuda_runtime":torch.version.cuda,"seeds":list(seeds),"epochs":epochs,"patience":patience,"batch":batch,"lr":lr,"amp":dev.type=="cuda","gradient_clip_norm":5,"parameter_count":5052,"xy_channels":8,"xz_channels":4,"yz_channels":4,"branch_hidden":4,"history_frames":7,"history_day_coverage":"目标日前9日至1日；每帧三日累计","projection_control":False,"z_feature_interval_edges":cuts.tolist(),"z_overlap_weights_Z_by_feature_interval":agg.tolist(),"old_metric_check":{"rtol":1e-6,"atol":1e-8,"max_absolute_difference":old_diff},"checkpoint_sha256":checkpoint_hashes,"runs":runs,"data":data.metadata};(OUT/"run_config_and_history.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf8");report(data,summ,pair,runs,old_diff)
    files=sorted(p for p in OUT.iterdir() if p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("\n".join(f"{sha256(p)}  {p.name}" for p in files)+"\n",encoding="utf8");print("completed",OUT)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",default="42,43,44");p.add_argument("--epochs",type=int,default=50);p.add_argument("--patience",type=int,default=8);p.add_argument("--batch",type=int,default=32);a=p.parse_args();run(tuple(map(int,a.seeds.split(","))),a.epochs,a.patience,a.batch)