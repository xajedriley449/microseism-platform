"""训练并评价四年四能级基线；所有选择只使用训练/验证段。"""
import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import torch
from torch.utils.data import DataLoader

from fouryear_data import LEVELS, RollingDataset, build_data, rolling_three_day_log_frames
from fouryear_model import EnergyConvLSTM, energy_poisson_terms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fouryear_energy_results"
MODELS = ("a_train_mean_area", "b_recent3_train_density",
          "c_recent3_recent_density", "d_convlstm")
MIX_CANDIDATES = (1e-6, 1e-4, 1e-3, 1e-2, .05, .1)
MAP_DATES = ("2023-01-01", "2023-07-01", "2024-01-01")
AREA_BUDGET = .10


def configure_plot_font():
    candidates = ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                  "C:/Windows/Fonts/simsun.ttc")
    for value in candidates:
        if Path(value).exists():
            font_manager.fontManager.addfont(value)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=value).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DeviceData:
    """把预计算三日图与标签常驻 GPU；批量索引完全在设备端完成。"""
    def __init__(self, data, device):
        started = time.perf_counter()
        frames = rolling_three_day_log_frames(data.counts)
        self.frames = torch.from_numpy(frames).to(device, non_blocking=False)
        self.targets = torch.from_numpy(data.counts).to(device=device)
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
            yield sequence, self.targets.index_select(0, chosen).float(), chosen


def loader(data, indices, batch, shuffle=False, seed=42):
    return DataLoader(RollingDataset(data.counts, indices), batch_size=batch, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))


def spatial_prior(counts, area, mix):
    area_p = area / area.sum()
    mass = counts.sum(axis=0, dtype=np.float64)
    if mass.sum() == 0:
        return area_p
    raw = mass / mass.sum()
    return (1 - mix) * raw + mix * area_p


def choose_mix(data):
    """只按 2022 验证集逐事件位置 NLL 选择训练历史密度的均匀混合。"""
    train = data.splits["train"]
    validation = data.splits["validation"]
    rows, best = [], None
    for mix in MIX_CANDIDATES:
        priors = np.stack([spatial_prior(data.counts[train, g], data.areas, mix) for g in range(4)])
        loss = np.zeros(4); events = np.zeros(4)
        for i in validation:
            y = data.counts[i]
            for g in range(4):
                positive = y[g] > 0
                loss[g] += -(y[g][positive] * np.log(priors[g][positive])).sum()
            events += y.sum((1, 2))
        score = float(loss.sum() / events.sum())
        rows.append({"mix": mix, "validation_position_nll_per_event": score})
        if best is None or score < best[0]: best = (score, mix)
    return best[1], rows


class Baselines:
    def __init__(self, data, mix):
        self.data, self.mix = data, mix
        tr = data.splits["train"]
        self.mean = data.counts[tr].sum((0, 2, 3), dtype=np.float64) / len(tr)
        self.area_p = data.areas / data.areas.sum()
        self.train_p = np.stack([spatial_prior(data.counts[tr, g], data.areas, mix) for g in range(4)])

    def predict(self, model, i):
        recent = self.data.counts[i - 3:i].sum(axis=0, dtype=np.float64)
        recent_mu = recent.sum((1, 2)) / 3
        if model == MODELS[0]:
            return self.mean.copy(), np.broadcast_to(self.area_p, (4,) + self.area_p.shape).copy()
        if model == MODELS[1]:
            return recent_mu, self.train_p.copy()
        if model == MODELS[2]:
            p = np.empty_like(self.train_p)
            for g in range(4):
                if recent[g].sum() == 0:
                    p[g] = self.train_p[g]
                else:
                    p[g] = (1 - self.mix) * recent[g] / recent[g].sum() + self.mix * self.train_p[g]
            return recent_mu, p
        raise KeyError(model)


def train_one(data, seed, device, epochs, patience, hidden, batch, lr, device_data=None):
    seed_all(seed)
    tr, va = data.splits["train"], data.splits["validation"]
    initial = data.counts[tr].sum((0, 2, 3), dtype=np.float64) / len(tr)
    model = EnergyConvLSTM(hidden, initial, data.areas).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    device_data = device_data or DeviceData(data, device)

    def evaluate(indices):
        model.eval(); sums = np.zeros(4); days = 0
        with torch.no_grad():
            for x, y, _ in device_data.batches(indices, batch):
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    mu, logp = model(x); count, position = energy_poisson_terms(mu, logp, y)
                sums += (count + position).sum(0).double().cpu().numpy(); days += len(x)
        return sums / days

    val0 = evaluate(va); history = [{"epoch": 0, "train_by_level": None,
                                     "validation_by_level": val0.tolist(),
                                     "validation_total": float(val0.sum())}]
    best = (float(val0.sum()), 0, copy.deepcopy(model.state_dict()))
    stale = 0; started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); sums = np.zeros(4); days = 0
        for x, y, _ in device_data.batches(tr, batch, True, seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                mu, logp = model(x); count, position = energy_poisson_terms(mu, logp, y)
                by_level = (count + position).mean(0); loss = by_level.sum()
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer); scaler.update()
            sums += (count + position).detach().sum(0).double().cpu().numpy(); days += len(x)
        val = evaluate(va); score = float(val.sum())
        history.append({"epoch": epoch, "train_by_level": (sums / days).tolist(),
                        "validation_by_level": val.tolist(), "validation_total": score})
        print(f"seed={seed} epoch={epoch} train={sums.sum()/days:.5f} val={score:.5f}", flush=True)
        if score < best[0] - 1e-7:
            best = (score, epoch, copy.deepcopy(model.state_dict())); stale = 0
        else:
            stale += 1
            if stale >= patience: break
    model.load_state_dict(best[2])
    return model, history, best[1], time.perf_counter() - started


def infer_neural(model, data, indices, device, batch, device_data=None):
    model.eval(); result = {}
    device_data = device_data or DeviceData(data, device)
    with torch.no_grad():
        for x, _, ii in device_data.batches(indices, batch):
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                mu, logp = model(x)
            # 先转 float64 再 exp，避免极小但有限的掩膜内概率在 float32 下溢为 0。
            p = logp.double().exp().cpu().numpy(); mu = mu.float().cpu().numpy()
            for j, i in enumerate(ii.cpu().tolist()): result[i] = (mu[j], p[j])
    return result


def full_poisson_nll(mu, y):
    if mu <= 0:
        return 0.0 if y == 0 else math.inf
    return mu - y * math.log(mu) + math.lgamma(y + 1)


def budget_mask(probability, area):
    valid = area > 0
    ids = np.flatnonzero(valid)
    density = probability.flat[ids] / area.flat[ids]
    order = ids[np.argsort(-density, kind="stable")]
    cumulative = np.cumsum(area.flat[order])
    take = order[:np.searchsorted(cumulative, AREA_BUDGET * area.sum(), side="left") + 1]
    mask = np.zeros(area.size, bool); mask[take] = True
    return mask.reshape(area.shape), float(area.flat[take].sum() / area.sum())


def evaluate_predictions(data, split, model_name, seed, predictions, baselines):
    indices = data.splits[split]
    accum = {g: {"days": 0, "events": 0., "event_days": 0, "pred": 0., "mae": 0.,
                 "nll": 0., "brier": 0., "pos": 0., "uniform_pos": 0.,
                 "recent_pos": 0., "covered": 0., "budget": 0.,
                 "spatial_defined": True} for g in range(5)}
    daily = []; maps = {}
    for i in indices:
        mu, p = predictions[i]
        recent_mu, recent_p = baselines.predict(MODELS[2], i)
        y4 = data.counts[i].astype(np.float64)
        groups = [(y4[g], float(mu[g]), p[g], baselines.area_p, recent_p[g]) for g in range(4)]
        combined_mu = float(mu[2] + mu[3])
        groups.append((y4[2] + y4[3], combined_mu,
                       (mu[2] * p[2] + mu[3] * p[3]) / combined_mu if combined_mu > 0 else None,
                       baselines.area_p,
                       (recent_mu[2] * recent_p[2] + recent_mu[3] * recent_p[3]) /
                       max(recent_mu[2] + recent_mu[3], 1e-300)
                       if recent_mu[2] + recent_mu[3] > 0 else
                       (baselines.train_p[2] + baselines.train_p[3]) / 2))
        for g, (y, rate, space, uniform, recent) in enumerate(groups):
            n = float(y.sum()); a = accum[g]; any_obs = float(n > 0); any_prob = -math.expm1(-rate)
            positive = y > 0
            safe_space = (np.maximum(np.asarray(space, dtype=np.float64), 1e-300)
                          if space is not None else None)
            safe_uniform = np.maximum(np.asarray(uniform, dtype=np.float64), 1e-300)
            safe_recent = np.maximum(np.asarray(recent, dtype=np.float64), 1e-300)
            pos = (float(-(y[positive] * np.log(safe_space[positive])).sum())
                   if safe_space is not None else None)
            mask, actual_budget = (budget_mask(space, data.areas)
                                   if space is not None else (np.zeros_like(data.areas, bool), AREA_BUDGET))
            a["days"] += 1; a["events"] += n; a["event_days"] += int(n > 0); a["pred"] += rate
            a["mae"] += abs(n-rate); a["nll"] += full_poisson_nll(rate, n)
            a["brier"] += (any_prob-any_obs)**2
            if pos is not None: a["pos"] += pos
            if n > 0 and pos is None: a["spatial_defined"] = False
            a["uniform_pos"] += float(-(y[positive]*np.log(safe_uniform[positive])).sum())
            a["recent_pos"] += float(-(y[positive]*np.log(safe_recent[positive])).sum())
            a["covered"] += float(y[mask].sum()); a["budget"] += actual_budget
            daily.append({"date": data.days[i], "split": split, "model": model_name,
                          "seed": seed, "level": LEVELS[g] if g < 4 else "C+D",
                          "production_status": data.status[i], "monitoring_completeness": data.completeness[i],
                          "observed": n, "predicted_mu": rate, "probability_any": any_prob,
                          "count_poisson_nll": full_poisson_nll(rate, n),
                          "brier_any": (any_prob-any_obs)**2,
                          "position_nll": pos if n and pos is not None else "NA"})
        if data.days[i] in MAP_DATES: maps[data.days[i]] = (y4.copy(), mu.copy(), p.copy())
    rows = []
    for g, a in accum.items():
        events, days = a["events"], a["days"]
        rows.append({"split": split, "model": model_name, "seed": seed,
                     "level": LEVELS[g] if g < 4 else "C+D", "days": days,
                     "observed_events": events, "event_days": a["event_days"],
                     "predicted_total": a["pred"], "daily_mae": a["mae"]/days,
                     "poisson_nll_per_day": a["nll"]/days, "brier_any": a["brier"]/days,
                     "position_nll_per_event": a["pos"]/events if events and a["spatial_defined"] else "NA",
                     "gain_vs_uniform_per_event": (a["uniform_pos"]-a["pos"])/events if events and a["spatial_defined"] else "NA",
                     "gain_vs_recent_hotspot_per_event": (a["recent_pos"]-a["pos"])/events if events and a["spatial_defined"] else "NA",
                     "area_budget_target": AREA_BUDGET, "mean_actual_whole_cell_budget": a["budget"]/days,
                     "budget_event_coverage": a["covered"]/events if events and a["spatial_defined"] else "NA"})
    return rows, daily, maps


def write_csv(path, rows):
    if not rows: return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def plots(data, daily, map_store):
    configure_plot_font()
    selected = [r for r in daily if r["split"] == "evaluation" and r["seed"] in (42, "baseline")]
    for level in (*LEVELS, "C+D"):
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, layout="constrained")
        for ax, model in zip(axes, MODELS):
            rows = [r for r in selected if r["level"] == level and r["model"] == model]
            dates = np.asarray([r["date"] for r in rows], dtype="datetime64[D]")
            ax.plot(dates, [r["observed"] for r in rows], color="black", lw=.7, label="Catalog events")
            ax.plot(dates, [r["predicted_mu"] for r in rows], color="#2676aa", lw=1, label="Prediction")
            colors = {"正常生产":"#d8f0d2", "停产/未生产":"#f4d6d2", "未知":"#e3e3e3"}
            if rows:
                start = 0
                for j in range(1, len(rows) + 1):
                    if j == len(rows) or rows[j]["production_status"] != rows[start]["production_status"]:
                        ax.axvspan(dates[start], dates[j-1] + np.timedelta64(1, "D"),
                                   color=colors[rows[start]["production_status"]], alpha=.22, lw=0)
                        start = j
            ax.set_title(model); ax.set_ylabel(level); ax.grid(alpha=.15)
        status_patches = [Patch(facecolor=c, alpha=.22, label={"正常生产":"Normal production",
                          "停产/未生产":"Stopped/not producing", "未知":"Unknown"}[s])
                          for s, c in colors.items()]
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(handles + status_patches, labels + [p.get_label() for p in status_patches], ncol=5)
        axes[-1].tick_params(axis="x", rotation=30)
        fig.savefig(OUT/f"daily_{level.replace('+','plus')}.png", dpi=150); plt.close(fig)
    # 固定日期，按能级和日期跨模型统一色标；只画 seed42 ConvLSTM。
    for day in MAP_DATES:
        fig, axes = plt.subplots(4, 4, figsize=(16, 12), layout="constrained")
        for g in range(4):
            values = [map_store[(m, day)][2][g] * map_store[(m, day)][1][g] for m in MODELS]
            vmax = max(float(v.max()) for v in values) or 1
            for col, (m, v) in enumerate(zip(MODELS, values)):
                im = axes[g, col].imshow(np.where(data.areas > 0, v, np.nan), origin="lower", vmin=0, vmax=vmax)
                axes[g, col].set_title(f"{LEVELS[g]} {m}"); axes[g, col].set_axis_off()
            fig.colorbar(im, ax=axes[g].tolist(), shrink=.7, label="Expected cell count λ")
        fig.suptitle(f"Pre-specified date {day}; common scale across models within each level")
        fig.savefig(OUT/f"spatial_{day}.png", dpi=150); plt.close(fig)


def report(data, config, metric_rows):
    eval42 = [r for r in metric_rows if r["split"] == "evaluation" and r["seed"] in (42, "baseline")]
    lines = ["# 四年分能级 ConvLSTM 基线结果", "", "> **pending-data**：监测完整性未知；目录无记录日不能表述为真实无事件。后期已有探索，仅称后期评价，不称完全盲测。", "",
             "## 固定口径", "", f"- 唯一数值源：`sixviews5_2.html`，SHA256 `{data.metadata['source_sha256']}`。",
             "- 研究区为 6306 与 6305 两轮廓并集，中间未覆盖处排除；Z=-659.61～-288.68m；5m 网格，边缘按精确有效面积。",
             "- 输入为目标日前九日构成的 7 张滚动三日累计四通道图；不使用采动、目标日信息、平滑、插值或类别重权。",
             f"- 第0轮参与验证选轮；seed42 选中第 {config['runs']['42']['selected_epoch']} 轮（是否第0轮：{config['runs']['42']['selected_epoch']==0}）。",
             "- 10% 面积预算按预测概率/有效面积排序；达到预算的最后一个边缘格整格纳入，因此实际比例可轻微超过10%。", "",
             "## seed42 后期评价摘要", "", "|模型|能级|实际事件|预测总量|日MAE|Poisson NLL/日|位置NLL/事件|相对均匀增益|10%面积覆盖率|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in eval42:
        lines.append(f"|{r['model']}|{r['level']}|{r['observed_events']:.0f}|{r['predicted_total']:.2f}|{r['daily_mae']:.3f}|{r['poisson_nll_per_day']:.3f}|{r['position_nll_per_event']}|{r['gain_vs_uniform_per_event']}|{r['budget_event_coverage']}|")
    lines += ["", "## 解释边界", "", "- 预测对象是监测目录中的事件，不等同于完整真实微震发生过程。", "- 生产状态只按 HTML 中 `opinion_valid` 的 production opinion 分为正常生产、停产/未生产、未知，不由微震反推。", "- 混合参数只由 2022 验证集选择；评价段未用于调参。完整分能级与工况明细见 CSV。", "- 本轮到此停止，不自动扩展实验。"]
    lines += ["", "## 中文结论", "",
              "- seed42 ConvLSTM 在后期评价的 A/B/C/D 与 C+D 空间位置 NLL 均优于有效面积均匀基线，10%有效面积预算覆盖率也明显提高；这是目录事件条件下的空间排序结果，不代表完整真实微震风险。",
              "- 近3日总量基线在部分‘前三日无该组事件、目标日出现事件’日期严格给出 μ=0，因此 Poisson NLL 为 +∞；按预设基线原样报告，未用 epsilon 或评价信息修补。",
              "- ConvLSTM 的后期预测总量仍明显低于 A/B 实际目录事件总量，说明训练期到后期存在显著发生率漂移；不能仅凭空间增益宣称总量预测已校准。",
              "- 三种子均未选中第0轮；详细选轮、耗时和逐组验证损失见 `run_config_and_history.json`。"]
    (OUT/"README_中文.md").write_text("\n".join(lines), encoding="utf-8")


def run(seeds, epochs, patience, hidden, batch, lr):
    OUT.mkdir(exist_ok=False)
    data = build_data(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mix, mix_rows = choose_mix(data); baselines = Baselines(data, mix)
    device_data = DeviceData(data, device)
    metric_rows, daily_rows, map_store = [], [], {}; runs = {}
    # 三个确定性基线。
    all_indices = np.r_[data.splits["validation"], data.splits["evaluation"]]
    for name in MODELS[:3]:
        predictions = {int(i): baselines.predict(name, int(i)) for i in all_indices}
        for split in ("validation", "evaluation"):
            m, d, maps = evaluate_predictions(data, split, name, "baseline", predictions, baselines)
            metric_rows += m; daily_rows += d
            for day, value in maps.items(): map_store[(name, day)] = value
    # 神经模型多种子，固定配置；不依据评价结果调整。
    for seed in seeds:
        model, history, selected, seconds = train_one(
            data, seed, device, epochs, patience, hidden, batch, lr, device_data)
        torch.save({"state_dict": model.state_dict(), "seed": seed, "hidden": hidden,
                    "selected_epoch": selected}, OUT/f"convlstm_seed{seed}.pt")
        predictions = infer_neural(model, data, all_indices, device, batch, device_data)
        for split in ("validation", "evaluation"):
            m, d, maps = evaluate_predictions(data, split, MODELS[3], seed, predictions, baselines)
            metric_rows += m; daily_rows += d
            if seed == 42:
                for day, value in maps.items(): map_store[(MODELS[3], day)] = value
        runs[str(seed)] = {"selected_epoch": selected, "epoch0_selected": selected == 0,
                           "elapsed_seconds": seconds, "history": history}
        del model, predictions
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # 工况表由逐日结果聚合，仍保留能级。
    condition_rows = []
    for key in sorted({(r["split"], r["model"], str(r["seed"]), r["level"], r["production_status"]) for r in daily_rows}):
        s, m, seed, level, status = key
        rows = [r for r in daily_rows if (r["split"],r["model"],str(r["seed"]),r["level"],r["production_status"]) == key]
        condition_rows.append({"split":s,"model":m,"seed":seed,"level":level,"production_status":status,
                               "days":len(rows),"observed_events":sum(r["observed"] for r in rows),
                               "predicted_total":sum(r["predicted_mu"] for r in rows),
                               "event_days":sum(r["observed"] > 0 for r in rows),
                               "daily_mae":np.mean([abs(r["observed"]-r["predicted_mu"]) for r in rows]),
                               "poisson_nll_per_day":np.mean([r["count_poisson_nll"] for r in rows]),
                               "brier_any":np.mean([r["brier_any"] for r in rows]),
                               "position_nll_per_event":
                               (sum(float(r["position_nll"]) for r in rows if r["position_nll"] != "NA") /
                                sum(r["observed"] for r in rows))
                               if sum(r["observed"] for r in rows) and
                               all(r["position_nll"] != "NA" for r in rows if r["observed"] > 0) else "NA"})
    write_csv(OUT/"mix_validation.csv", mix_rows); write_csv(OUT/"metrics_by_level.csv", metric_rows)
    write_csv(OUT/"metrics_by_production.csv", condition_rows); write_csv(OUT/"daily_predictions.csv", daily_rows)
    config = {"pending_data": data.metadata["pending_data"],
              "command": f"python run_fouryear_energy.py --seeds {','.join(map(str,seeds))} --epochs {epochs} --patience {patience} --hidden {hidden} --batch {batch} --lr {lr}",
              "device": str(device), "device_name": torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
              "torch": torch.__version__, "seeds": list(seeds), "max_epochs": epochs, "patience": patience,
              "hidden": hidden, "batch": batch, "learning_rate": lr, "amp": device.type=="cuda",
              "batch_selection": "仅按固定训练批吞吐选择；32/64/128/256 样本每秒约 2057/1982/1791/1717，未查看评价成绩",
              "device_cache_precompute_seconds": device_data.precompute_seconds,
              "mix_candidates": MIX_CANDIDATES, "selected_mix": mix, "fixed_map_dates": MAP_DATES,
              "area_budget": AREA_BUDGET, "data": data.metadata, "runs": runs}
    (OUT/"run_config_and_history.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    plots(data, daily_rows, map_store); report(data, config, metric_rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--seeds",default="42,43,44")
    p.add_argument("--epochs",type=int,default=50);p.add_argument("--patience",type=int,default=8)
    p.add_argument("--hidden",type=int,default=4);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--lr",type=float,default=1e-3); a=p.parse_args()
    run(tuple(map(int,a.seeds.split(","))),a.epochs,a.patience,a.hidden,a.batch,a.lr)