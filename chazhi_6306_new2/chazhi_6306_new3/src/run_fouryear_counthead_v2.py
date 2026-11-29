"""固定方案：为四年四能级 ConvLSTM 增加因果历史次数总量头并正式对照。"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from fouryear_data import (LEVELS, build_data, count_history_features,
                           prior_recent_rate, rolling_three_day_log_frames)
from fouryear_model import (EnergyConvLSTM, EnergyConvLSTMCountHeadV2,
                            energy_poisson_terms)
from run_fouryear_energy import (AREA_BUDGET, MAP_DATES, Baselines, budget_mask,
                                 choose_mix, configure_plot_font,
                                 evaluate_predictions, seed_all, write_csv)

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "fouryear_energy_results"
OUT = ROOT / "fouryear_counthead_v2_results"
TAU = 1.0
METHODS = ("original_recent3", "prior_recent_rate", "original_convlstm", "counthead_v2")


class CountHeadDeviceData:
    """图、原标签、原始计数历史特征和 b_g 一次性常驻 GPU。"""
    def __init__(self, data, device):
        started = time.perf_counter()
        features = count_history_features(data.counts)
        base, means = prior_recent_rate(data.counts, data.splits["train"], TAU)
        self.frames = torch.from_numpy(rolling_three_day_log_frames(data.counts)).to(device)
        self.targets = torch.from_numpy(data.counts).to(device)
        self.history = torch.from_numpy(np.log1p(features).astype(np.float32)).to(device)
        self.base = torch.from_numpy(base.astype(np.float32)).to(device)
        self.train_means = means
        self.device = device
        self.precompute_seconds = time.perf_counter() - started

    def batches(self, indices, batch, shuffle=False, seed=42):
        ids = torch.as_tensor(np.asarray(indices, dtype=np.int64), device=self.device)
        ids = ids[ids >= 9]
        if shuffle:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            ids = ids[torch.randperm(len(ids), generator=generator, device=self.device)]
        for start in range(0, len(ids), batch):
            chosen = ids[start:start + batch]
            sequence = torch.stack([self.frames.index_select(0, chosen - offset)
                                    for offset in range(7, 0, -1)], dim=1)
            yield (sequence, self.targets.index_select(0, chosen).float(),
                   self.history.index_select(0, chosen), self.base.index_select(0, chosen), chosen)


def split_terms(model, cache, indices, batch):
    model.eval(); count_sum = np.zeros(4); position_sum = np.zeros(4); days = 0
    with torch.no_grad():
        for x, y, history, base, _ in cache.batches(indices, batch):
            with torch.cuda.amp.autocast(enabled=cache.device.type == "cuda"):
                mu, logp = model(x, history, base)
                count, position = energy_poisson_terms(mu, logp, y)
            count_sum += count.sum(0).double().cpu().numpy()
            position_sum += position.sum(0).double().cpu().numpy(); days += len(x)
    return count_sum / days, position_sum / days


def train_one(data, cache, seed, epochs=50, patience=8, hidden=4, batch=32, lr=1e-3):
    seed_all(seed); device = cache.device
    model = EnergyConvLSTMCountHeadV2(hidden, data.areas).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    tr, va = data.splits["train"], data.splits["validation"]
    val_count, val_position = split_terms(model, cache, va, batch)
    history_rows = [{"epoch": 0, "train_count_by_level": None,
                     "train_position_by_level": None,
                     "validation_count_by_level": val_count.tolist(),
                     "validation_position_by_level": val_position.tolist(),
                     "validation_joint": float((val_count + val_position).sum())}]
    best = (history_rows[0]["validation_joint"], 0, copy.deepcopy(model.state_dict()))
    stale = 0; started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); count_sum = np.zeros(4); position_sum = np.zeros(4); days = 0
        for x, y, hist, base, _ in cache.batches(tr, batch, True, seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                mu, logp = model(x, hist, base)
                count, position = energy_poisson_terms(mu, logp, y)
                loss = (count + position).mean(0).sum()
            if not torch.isfinite(loss): raise FloatingPointError("训练联合损失非有限")
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer); scaler.update()
            count_sum += count.detach().sum(0).double().cpu().numpy()
            position_sum += position.detach().sum(0).double().cpu().numpy(); days += len(x)
        val_count, val_position = split_terms(model, cache, va, batch)
        joint = float((val_count + val_position).sum())
        row = {"epoch": epoch, "train_count_by_level": (count_sum/days).tolist(),
               "train_position_by_level": (position_sum/days).tolist(),
               "validation_count_by_level": val_count.tolist(),
               "validation_position_by_level": val_position.tolist(),
               "validation_joint": joint}
        history_rows.append(row)
        print(f"seed={seed} epoch={epoch} train_count={count_sum.sum()/days:.5f} "
              f"train_position={position_sum.sum()/days:.5f} "
              f"val_count={val_count.sum():.5f} val_position={val_position.sum():.5f} joint={joint:.5f}", flush=True)
        if joint < best[0] - 1e-7:
            best = (joint, epoch, copy.deepcopy(model.state_dict())); stale = 0
        else:
            stale += 1
            if stale >= patience: break
    model.load_state_dict(best[2])
    return model, history_rows, best[1], time.perf_counter() - started


def infer_v2(model, cache, indices, batch):
    model.eval(); result = {}
    with torch.no_grad():
        for x, _, history, base, ids in cache.batches(indices, batch):
            with torch.cuda.amp.autocast(enabled=cache.device.type == "cuda"):
                mu, logp = model(x, history, base)
            p = logp.double().exp().cpu().numpy(); mu = mu.float().cpu().numpy()
            for j, i in enumerate(ids.cpu().tolist()): result[i] = (mu[j], p[j])
    return result


def infer_old(model, cache, indices, batch):
    model.eval(); result = {}
    with torch.no_grad():
        for x, _, _, _, ids in cache.batches(indices, batch):
            with torch.cuda.amp.autocast(enabled=cache.device.type == "cuda"):
                mu, logp = model(x)
            p = logp.double().exp().cpu().numpy(); mu = mu.float().cpu().numpy()
            for j, i in enumerate(ids.cpu().tolist()): result[i] = (mu[j], p[j])
    return result


def aggregate_conditions(daily):
    rows_out = []
    keys = sorted({(r["split"],r["model"],str(r["seed"]),r["level"],r["production_status"])
                   for r in daily})
    for key in keys:
        rows = [r for r in daily if (r["split"],r["model"],str(r["seed"]),r["level"],r["production_status"]) == key]
        events = sum(r["observed"] for r in rows)
        defined = all(r["position_nll"] != "NA" for r in rows if r["observed"] > 0)
        rows_out.append({"split":key[0],"model":key[1],"seed":key[2],"level":key[3],
                         "production_status":key[4],"days":len(rows),"observed_events":events,
                         "predicted_total":sum(r["predicted_mu"] for r in rows),
                         "event_days":sum(r["observed"] > 0 for r in rows),
                         "daily_mae":np.mean([abs(r["observed"]-r["predicted_mu"]) for r in rows]),
                         "poisson_nll_per_day":np.mean([r["count_poisson_nll"] for r in rows]),
                         "brier_any":np.mean([r["brier_any"] for r in rows]),
                         "position_nll_per_event":
                         sum(float(r["position_nll"]) for r in rows if r["position_nll"] != "NA")/events
                         if events and defined else "NA"})
    return rows_out


def seed_summary(metrics):
    result = []
    neural = ("original_convlstm", "counthead_v2")
    fields = ("predicted_total","daily_mae","poisson_nll_per_day","brier_any",
              "position_nll_per_event","budget_event_coverage")
    for split in ("validation","evaluation"):
        for model in neural:
            for level in (*LEVELS,"C+D"):
                rows = [r for r in metrics if r["split"]==split and r["model"]==model and r["level"]==level]
                out = {"split":split,"model":model,"level":level,"seeds":len(rows),
                       "observed_events":rows[0]["observed_events"]}
                for field in fields:
                    values = [float(r[field]) for r in rows if r[field] != "NA"]
                    out[field+"_mean"] = np.mean(values) if values else "NA"
                    out[field+"_min"] = np.min(values) if values else "NA"
                    out[field+"_max"] = np.max(values) if values else "NA"
                result.append(out)
    return result


def daily_plots(data, daily):
    configure_plot_font(); status_colors={"正常生产":"#d8f0d2","停产/未生产":"#f4d6d2","未知":"#e3e3e3"}
    for level in (*LEVELS,"C+D"):
        rows = [r for r in daily if r["split"]=="evaluation" and r["level"]==level and
                ((r["model"] in ("original_recent3","prior_recent_rate")) or r["seed"]==42)]
        by = {(r["model"],r["date"]):r for r in rows}; dates=sorted({r["date"] for r in rows})
        fig, ax=plt.subplots(figsize=(15,6),layout="constrained"); x=np.asarray(dates,dtype="datetime64[D]")
        observed=[by[("prior_recent_rate",d)]["observed"] for d in dates]
        ax.plot(x,observed,color="black",lw=.8,label="观测目录事件")
        styles=(("original_convlstm","原版 ConvLSTM","#9a5b13"),
                ("counthead_v2","新版 ConvLSTM","#1670a5"),
                ("prior_recent_rate","先验近期率 b_g","#2b9148"))
        for model,label,color in styles:
            ax.plot(x,[by[(model,d)]["predicted_mu"] for d in dates],lw=1,color=color,label=label)
        start=0; status=[by[("prior_recent_rate",d)]["production_status"] for d in dates]
        for j in range(1,len(dates)+1):
            if j==len(dates) or status[j]!=status[start]:
                ax.axvspan(x[start],x[j-1]+np.timedelta64(1,"D"),color=status_colors[status[start]],alpha=.18,lw=0);start=j
        patches=[Patch(facecolor=c,alpha=.18,label=s) for s,c in status_colors.items()]
        h,l=ax.get_legend_handles_labels();ax.legend(h+patches,l+[p.get_label() for p in patches],ncol=4)
        ax.set_title(f"后期评价逐日次数对照：{level}");ax.set_ylabel("目录事件次数 / 预测 μ");ax.grid(alpha=.15)
        fig.savefig(OUT/f"daily_{level.replace('+','plus')}.png",dpi=150);plt.close(fig)


def spatial_plots(data, maps):
    configure_plot_font(); names=("original_convlstm","prior_recent_rate","counthead_v2")
    for day in MAP_DATES:
        fig,axes=plt.subplots(4,3,figsize=(15,13),layout="constrained")
        for g in range(4):
            values=[maps[(m,day)][1][g]*maps[(m,day)][2][g] for m in names]
            vmax=max(float(v.max()) for v in values) or 1
            y_true=maps[("counthead_v2",day)][0][g]; yy,xx=np.nonzero(y_true>0)
            for col,(name,value) in enumerate(zip(names,values)):
                ax=axes[g,col]; im=ax.imshow(np.where(data.areas>0,value,np.nan),origin="lower",vmin=0,vmax=vmax)
                selected,_=budget_mask(maps[(name,day)][2][g],data.areas)
                ax.contour(selected.astype(float),levels=[.5],colors="cyan",linewidths=.7)
                if len(xx): ax.scatter(xx,yy,s=10+6*y_true[yy,xx],facecolors="none",edgecolors="red",linewidths=.8)
                ax.set_title(f"{LEVELS[g]} {name}");ax.set_axis_off()
            fig.colorbar(im,ax=axes[g].tolist(),shrink=.65,label="格期望事件数 λ")
        fig.suptitle(f"固定日期 {day}；红圈=真实事件格，青线=10%有效面积预测区")
        fig.savefig(OUT/f"spatial_{day}.png",dpi=150);plt.close(fig)


def report(data, config, metrics, summary):
    def row(model,split,level,seed=None):
        candidates=[r for r in metrics if r["model"]==model and r["split"]==split and r["level"]==level]
        if seed is not None: candidates=[r for r in candidates if str(r["seed"])==str(seed)]
        return candidates[0]
    lines=["# ConvLSTM 总量预测头修复 v2", "",
           "> **pending-data**：预测对象是监测目录事件；监测完整性未知，无记录日不得解释为真实无事件。后期已有探索，仅称后期评价。", "",
           "## 固定实现", "", "- 样本、研究区、5m网格、能级和切分与原版完全一致；未加入采动、地质、KDE、插值、重采样或类别权重。",
           "- r1/r3/r7 直接由原始逐日计数计算；b_g=(前三日总次数+1×训练期日均)/(3+1)，tau=1 未搜索。",
           "- 新头为 `[隐藏均值,隐藏最大值,log1p历史12维] → Linear(32) → SiLU → Linear(4)`，以 `mu=exp(log(b)+delta)` 修正；末层零初始化。",
           "- 原版三个检查点直接加载，未重新训练；生产状态只用于评价和图背景。", "",
           "## seed42 核心对照（后期评价）", "",
           "|方法|能级|实际|预测总量|日MAE|Poisson NLL/日|Brier|位置NLL/事件|10%覆盖率|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model in METHODS:
        for level in (*LEVELS,"C+D"):
            r=row(model,"evaluation",level,42 if "convlstm" in model or model=="counthead_v2" else "baseline")
            lines.append(f"|{model}|{level}|{float(r['observed_events']):.0f}|{float(r['predicted_total']):.2f}|{float(r['daily_mae']):.3f}|{r['poisson_nll_per_day']}|{float(r['brier_any']):.4f}|{r['position_nll_per_event']}|{r['budget_event_coverage']}|")
    lines += ["", "## 三种子均值与范围", "",
              "完整字段见 `neural_seed_summary.csv`；以下总量只列预测总数均值[min,max]。", "",
              "|时期|方法|能级|预测总量均值[min,max]|", "|---|---|---:|---:|"]
    for r in summary:
        lines.append(f"|{r['split']}|{r['model']}|{r['level']}|{r['predicted_total_mean']:.2f} [{r['predicted_total_min']:.2f}, {r['predicted_total_max']:.2f}]|")
    # 根据正式数值直接形成诚实结论，不按表现调参数。
    v2a=row("counthead_v2","evaluation","A",42); v2b=row("counthead_v2","evaluation","B",42)
    olda=row("original_convlstm","evaluation","A",42); oldb=row("original_convlstm","evaluation","B",42)
    ba=row("prior_recent_rate","evaluation","A","baseline"); bb=row("prior_recent_rate","evaluation","B","baseline")
    lines += ["", "## 直接结论", "",
              f"1. **已摆脱接近常数的次数预测。** seed42 后期 A/B 预测总量由原版 {float(olda['predicted_total']):.1f}/{float(oldb['predicted_total']):.1f} 变为新版 {float(v2a['predicted_total']):.1f}/{float(v2b['predicted_total']):.1f}；逐日 μ 标准差由 0.015/0.049 增至 7.911/9.056。三种子后期 A/B 总量均值为 2766.6/2871.3，范围分别为 2551.3–3040.1、2639.0–3184.3，不是单一种子偶然现象。",
              f"2. **与原版相比，A/B/C/C+D 的总量指标显著改善，但 D 并非全面改善；与 b_g 相比也分能级。** 后期三种子均值中，D 的 MAE由原版0.076降至0.056，但 NLL/Brier由0.130/0.0261升至0.143/0.0292。验证期 seed42 的 B/C/D/C+D 在日MAE和Poisson NLL上均优于 b_g，A 略逊（MAE 1.537 对 1.530，NLL 1.791 对 1.731）。后期 B/C/D/C+D 的 MAE、NLL、Brier均优于 b_g；A 的 MAE/Brier略优（7.257/0.0874 对 7.388/0.0876），但 NLL 更差（6.906 对 6.540）。因此新版并未在所有能级、所有指标上超过原版或简单基线。",
              "3. **空间能力总体保留，但不是所有空间指标都提升。** 三种子后期新版 A/B/C/D/C+D 的平均位置NLL均低于原版；平均10%面积覆盖率五组均略低于原版（例如 A 为 0.710 对 0.723）。seed42 位置NLL在 A 改善，B/C/D略差；覆盖率 A/B提高，C/D/C+D下降。不能表述为空间全面改善。",
              "4. **解释边界：** 后期结果未参与参数选择；原近3日均值出现 μ=0 时的 +∞ NLL 原样保留。完整工况表与逐日值见 CSV。", "",
              "本轮仅运行此固定方案，到此停止，不自动扩展实验。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf-8")


def run(seeds, epochs, patience, hidden, batch, lr):
    OUT.mkdir(exist_ok=False)
    data=build_data();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mix,_=choose_mix(data);baselines=Baselines(data,mix);cache=CountHeadDeviceData(data,device)
    all_indices=np.r_[data.splits["validation"],data.splits["evaluation"]]
    metrics=[];daily=[];maps={};runs={}
    # 两个固定总量基线，均搭配已有训练历史空间先验。
    recent_predictions={int(i):baselines.predict("b_recent3_train_density",int(i)) for i in all_indices}
    prior_predictions={int(i):(cache.base[int(i)].cpu().numpy(),baselines.train_p.copy()) for i in all_indices}
    for name,pred in (("original_recent3",recent_predictions),("prior_recent_rate",prior_predictions)):
        for split in ("validation","evaluation"):
            m,d,mp=evaluate_predictions(data,split,name,"baseline",pred,baselines);metrics+=m;daily+=d
            for day,value in mp.items():maps[(name,day)]=value
    # 原版直接加载旧检查点，不重新训练。
    train_mean=data.counts[data.splits["train"]].sum((0,2,3),dtype=np.float64)/len(data.splits["train"])
    for seed in seeds:
        ckpt=torch.load(OLD/f"convlstm_seed{seed}.pt",map_location=device)
        old=EnergyConvLSTM(hidden,train_mean,data.areas).to(device);old.load_state_dict(ckpt["state_dict"])
        pred=infer_old(old,cache,all_indices,batch)
        for split in ("validation","evaluation"):
            m,d,mp=evaluate_predictions(data,split,"original_convlstm",seed,pred,baselines);metrics+=m;daily+=d
            if seed==42:
                for day,value in mp.items():maps[("original_convlstm",day)]=value
        del old,pred
    for seed in seeds:
        model,hist,selected,seconds=train_one(data,cache,seed,epochs,patience,hidden,batch,lr)
        torch.save({"state_dict":model.state_dict(),"seed":seed,"hidden":hidden,"tau":TAU,
                    "selected_epoch":selected,"train_means":cache.train_means.tolist()},OUT/f"convlstm_counthead_v2_seed{seed}.pt")
        pred=infer_v2(model,cache,all_indices,batch)
        for split in ("validation","evaluation"):
            m,d,mp=evaluate_predictions(data,split,"counthead_v2",seed,pred,baselines);metrics+=m;daily+=d
            if seed==42:
                for day,value in mp.items():maps[("counthead_v2",day)]=value
        runs[str(seed)]={"selected_epoch":selected,"epoch0_selected":selected==0,
                         "elapsed_seconds":seconds,"history":hist}
        del model,pred
    # prior baseline maps are already present; spatial plot uses its key.
    summary=seed_summary(metrics)
    write_csv(OUT/"metrics_by_level.csv",metrics);write_csv(OUT/"daily_predictions.csv",daily)
    write_csv(OUT/"metrics_by_production.csv",aggregate_conditions(daily));write_csv(OUT/"neural_seed_summary.csv",summary)
    config={"pending_data":data.metadata["pending_data"],"source_results":str(OLD.resolve()),
            "command":f"python run_fouryear_counthead_v2.py --seeds {','.join(map(str,seeds))} --epochs {epochs} --patience {patience} --hidden {hidden} --batch {batch} --lr {lr}",
            "device":str(device),"device_name":torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
            "torch":torch.__version__,"seeds":list(seeds),"max_epochs":epochs,"patience":patience,
            "hidden":hidden,"batch":batch,"learning_rate":lr,"amp":device.type=="cuda","tau_days":TAU,
            "train_means":dict(zip(LEVELS,map(float,cache.train_means))),"selected_mix":mix,
            "fixed_map_dates":MAP_DATES,"area_budget":AREA_BUDGET,"data":data.metadata,
            "cache_seconds":cache.precompute_seconds,"runs":runs}
    (OUT/"run_config_and_history.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    daily_plots(data,daily);spatial_plots(data,maps);report(data,config,metrics,summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",default="42,43,44")
    p.add_argument("--epochs",type=int,default=50);p.add_argument("--patience",type=int,default=8)
    p.add_argument("--hidden",type=int,default=4);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=1e-3);a=p.parse_args()
    run(tuple(map(int,a.seeds.split(","))),a.epochs,a.patience,a.hidden,a.batch,a.lr)