"""Audit and summarize held-out day totals and native-grid energy allocations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "direct_energy_experiment"
SITES = ("6306", "1208", "7303", "7304")
BUDGETS = (0.01, 0.025, 0.05, 0.10)
LABELS = {"history9_energy": "前九日能量基线", "frozen_count_share": "冻结次数场份额"}


def block_samples(values, dates):
    day = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").astype(int)
    _, block = np.unique((day - day.min()) // 14, return_inverse=True)
    n_blocks = int(block.max()) + 1
    grouped = np.zeros((n_blocks, values.shape[1]), dtype=float)
    np.add.at(grouped, block, values)
    if n_blocks < 3:
        return np.empty((0, values.shape[1])), n_blocks
    index = np.random.default_rng(934).integers(n_blocks, size=(2400, n_blocks))
    return grouped[index].sum(axis=1), n_blocks


def limits(samples):
    return np.quantile(samples, [0.025, 0.975]) if len(samples) else (np.nan, np.nan)


def daily_metrics(daily, meta):
    assert not daily.duplicated(["date"]).any()
    assert not daily.empty and set(daily.split) == {"validation", "evaluation"}
    used = ["actual_j", "history9_j", "predicted_j"]
    values = daily[used].to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    validation = daily[daily.split.eq("validation")]
    fitted = validation.predicted_j.to_numpy()
    normalization = fitted @ fitted
    scale = float(fitted @ validation.actual_j.to_numpy() / normalization) if normalization else 1.
    for split, rows in daily.groupby("split", sort=False):
        notional = rows.actual_j.to_numpy()
        reference = rows.history9_j.to_numpy() - notional
        direct = rows.predicted_j.to_numpy() - notional
        n = len(rows)
        sample, blocks = block_samples(np.column_stack([
            np.abs(reference) - np.abs(direct), reference ** 2, direct ** 2, np.ones(n)
        ]), rows.date)
        mae_ci = limits(sample[:, 0] / sample[:, 3])
        rmse_ci = limits(np.sqrt(sample[:, 1] / sample[:, 3]) - np.sqrt(sample[:, 2] / sample[:, 3]))
        peak = int(np.argmax(notional))
        rest = np.arange(n) != peak
        calibrated = scale * rows.predicted_j.to_numpy() - notional
        mae_ref, mae_direct = np.abs(reference).mean(), np.abs(direct).mean()
        rmse_ref, rmse_direct = np.sqrt(np.mean(reference ** 2)), np.sqrt(np.mean(direct ** 2))
        yield {**meta, "split": split, "days": n, "positive_days": int((notional > 0).sum()), "blocks": blocks,
               "first_date": rows.date.min(), "last_date": rows.date.max(), "observed_j": notional.sum(),
               "mean_observed_j": notional.mean(), "mean_history9_j": rows.history9_j.mean(),
               "mean_direct_j": rows.predicted_j.mean(), "history9_mae_j": mae_ref, "direct_mae_j": mae_direct,
               "mae_gain_j": mae_ref - mae_direct, "mae_ci_low_j": mae_ci[0], "mae_ci_high_j": mae_ci[1],
               "history9_rmse_j": rmse_ref, "direct_rmse_j": rmse_direct, "rmse_gain_j": rmse_ref - rmse_direct,
               "rmse_ci_low_j": rmse_ci[0], "rmse_ci_high_j": rmse_ci[1], "history9_bias_j": reference.mean(),
               "direct_bias_j": direct.mean(), "peak_observed_j": notional[peak], "peak_date": rows.date.iloc[peak],
               "total_scale_fitted_on_validation": scale,
               "scaled_direct_mae_j": np.abs(calibrated).mean(),
               "scaled_direct_rmse_j": np.sqrt(np.mean(calibrated ** 2)),
               "history9_rmse_without_peak_j": np.sqrt(np.mean(reference[rest] ** 2)),
               "direct_rmse_without_peak_j": np.sqrt(np.mean(direct[rest] ** 2))}


def paired_ratio(reference, direct, weights, dates, loss):
    base = np.asarray(reference, dtype=float)
    forecast = np.asarray(direct, dtype=float)
    weights = np.asarray(weights, dtype=float)
    base_score = np.average(base, weights=weights)
    direct_score = np.average(forecast, weights=weights)
    sign = 1 if loss else -1
    numerator = sign * (base - forecast) * weights
    sample, blocks = block_samples(np.column_stack([numerator, weights]), dates)
    positive = sample[:, 1] > 0
    ci = limits(sample[positive, 0] / sample[positive, 1])
    return {"reference": base_score, "direct": direct_score, "gain": sign * (base_score - direct_score),
            "ci_low": ci[0], "ci_high": ci[1], "blocks": blocks}


def named(values, metric):
    return {f"{key}_{metric}": value for key, value in values.items() if key != "blocks"}


def spatial_metrics(events, tested, meta):
    events = events.set_index(["date", "event_id"]).sort_index()
    direct = events[events.model.eq("direct_energy")]
    assert direct.index.is_unique and not direct.empty
    assert np.isfinite(direct.nll_mass).all()
    assert np.isfinite(direct.observed_j).all() and direct.observed_j.ge(meta["threshold_j"]).all()
    actual = tested.set_index("date").actual_j
    total = direct.observed_j.groupby(level="date").sum()
    assert total.index.equals(actual[actual.gt(0)].sort_index().index)
    np.testing.assert_allclose(total, actual.loc[total.index], atol=1e-5, rtol=1e-9)
    calendar = actual.index
    mass = direct.observed_j.reindex(direct.index)
    event_summary = {**meta, "positive_days": int(actual.gt(0).sum()), "events": len(direct), "observed_j": total.sum()}

    def date_sum(series):
        return series.groupby(level="date").sum().reindex(calendar, fill_value=0.)

    daily_energy = actual.to_numpy()
    positive_mask = daily_energy > 0
    location, captures = [], []
    for baseline in LABELS:
        reference = events[events.model.eq(baseline)]
        if reference.empty:
            continue
        assert reference.index.equals(direct.index) and np.isfinite(reference.nll_mass).all()
        np.testing.assert_array_equal(reference.observed_j, mass)
        keys = {**event_summary, "baseline": baseline}
        base_nll = np.divide(date_sum(reference.nll_mass * mass), daily_energy, out=np.zeros(len(calendar)), where=positive_mask)
        direct_nll = np.divide(date_sum(direct.nll_mass * mass), daily_energy, out=np.zeros(len(calendar)), where=positive_mask)
        pooled = paired_ratio(base_nll, direct_nll, daily_energy, calendar, loss=True)
        equal_day = paired_ratio(base_nll, direct_nll, positive_mask, calendar, loss=True)
        location.append({**keys, "blocks": pooled["blocks"], **named(pooled, "energy_nll"), **named(equal_day, "equal_day_nll")})
        for budget in BUDGETS:
            col = f"hit_{budget:g}"
            if col not in events or reference[col].isna().all() or direct[col].isna().all():
                continue
            assert reference[col].isin([0, 1]).all() and direct[col].isin([0, 1]).all()
            ref_hit = np.divide(date_sum(reference[col] * mass), daily_energy, out=np.zeros(len(calendar)), where=positive_mask)
            direct_hit = np.divide(date_sum(direct[col] * mass), daily_energy, out=np.zeros(len(calendar)), where=positive_mask)
            pooled = paired_ratio(ref_hit, direct_hit, daily_energy, calendar, loss=False)
            equal_day = paired_ratio(ref_hit, direct_hit, positive_mask, calendar, loss=False)
            captures.append({**keys, "volume_share": budget, "blocks": pooled["blocks"],
                             "reference_hits": int(reference[col].sum()), "direct_hits": int(direct[col].sum()),
                             **named(pooled, "energy_capture"), **named(equal_day, "equal_day_capture")})
    return location, captures


def read_site(site):
    folder = ROOT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8-sig"))
    assert str(protocol["site"]) == site
    meta = {"site": site, "threshold_j": float(protocol["threshold_j"]),
            "selected_epoch": protocol.get("selected_epoch"), "seed": protocol.get("seed")}
    daily = pd.read_csv(folder / "daily.csv", dtype={"site": str}).sort_values("date")
    assert daily.site.eq(site).all()
    daily["split"] = daily.split.replace({"val": "validation", "eval": "evaluation"})
    tested = daily[daily.split.eq("evaluation")]
    scores = pd.read_csv(folder / "spatial_events.csv", dtype={"site": str, "event_id": str})
    assert scores.site.eq(site).all() and scores.date.isin(tested.date).all()
    for split, summary in protocol.get("split_summary", {}).items():
        if split in ("validation", "evaluation"):
            group = daily[daily.split.eq(split)]
            assert len(group) == summary["days"] and int(group.actual_j.gt(0).sum()) == summary["positive_days"]
            if "event_count" in group:
                assert group.event_count.sum() == summary["events"]
    totals = list(daily_metrics(daily, meta))
    allocations, hits = spatial_metrics(scores, tested, meta)
    return totals, allocations, hits


def show_interval(lower, upper, scale=1):
    return f"[{lower * scale:+.3f}, {upper * scale:+.3f}]" if np.isfinite(lower) and np.isfinite(upper) else "—"


def write_report(totals, allocations, hits):
    text = ["# 直接能量预测留后结果", "",
            "6306、1208 使用原三视图网格。7303、7304 使用各自试验网格。次日总能量误差覆盖完整留后日期。空间评分对各方案的预测空间场归一化，在有达标事件的留后日期比较实测能量份额。冻结次数场用于比较能量份额的分配。区间来自 14 日时间区块的配对重抽样。", "",
            "## 日总能量", "",
            "| 工作面 | 阈值（J） | 天数 | 验证选定轮次 | MAE 基线→模型（kJ） | RMSE 基线→模型（kJ） | MAE 增益及 95% 区间（kJ） | RMSE 增益及 95% 区间（kJ） |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in totals[totals.split.eq("evaluation")].itertuples():
        epoch = f"{row.selected_epoch:g}" if pd.notna(row.selected_epoch) else "—"
        text.append(f"| {row.site} | {row.threshold_j:,.0f} | {row.days} | {epoch} | {row.history9_mae_j/1000:.2f}→{row.direct_mae_j/1000:.2f} | "
                    f"{row.history9_rmse_j/1000:.2f}→{row.direct_rmse_j/1000:.2f} | {row.mae_gain_j/1000:+.3f} {show_interval(row.mae_ci_low_j,row.mae_ci_high_j,.001)} | "
                    f"{row.rmse_gain_j/1000:+.3f} {show_interval(row.rmse_ci_low_j,row.rmse_ci_high_j,.001)} |")
    text += ["", "### 日总量误差敏感性", "", "日总量校准只在验证期估计一个乘数，使平方误差最小。峰值敏感性在留后期剔除实测能量最高的一天。", "",
             "| 工作面 | 验证期乘数 | 校准后 RMSE（kJ） | 剔除峰日 RMSE，基线→模型（kJ） |",
             "|---|---:|---:|---:|"]
    for row in totals[totals.split.eq("evaluation")].itertuples():
        text.append(f"| {row.site} | {row.total_scale_fitted_on_validation:.3f} | {row.scaled_direct_rmse_j/1000:.2f} | "
                    f"{row.history9_rmse_without_peak_j/1000:.2f}→{row.direct_rmse_without_peak_j/1000:.2f} |")
    text += ["", "## 固定总量下的空间能量分配", "", "空间 NLL 按实测能量加权。增益为正表示模型评分改善。另列出对各正样本日等权的 NLL 增益。", "",
             "| 工作面 | 基线 | 目标事件 | 基线→模型 NLL | 汇总增益及 95% 区间 | 日等权增益及 95% 区间 |",
             "|---|---|---:|---:|---:|---:|"]
    for row in allocations.itertuples():
        text.append(f"| {row.site} | {LABELS[row.baseline]} | {row.events} | {row.reference_energy_nll:.3f}→{row.direct_energy_nll:.3f} | "
                    f"{row.gain_energy_nll:+.3f} {show_interval(row.ci_low_energy_nll,row.ci_high_energy_nll)} | "
                    f"{row.gain_equal_day_nll:+.3f} {show_interval(row.ci_low_equal_day_nll,row.ci_high_equal_day_nll)} |")
    text += ["", "## 等体积捕获", "", "各列为同一体积预算下，基线与直接模型捕获的实测能量比例。", "",
             "| 工作面 | 基线 | 1% | 2.5% | 5% | 10% |", "|---|---|---:|---:|---:|---:|"]
    if not hits.empty:
        for (site, baseline), part in hits.groupby(["site", "baseline"], sort=False):
            values = part.set_index("volume_share")
            cells = [f"{values.loc[budget,'reference_energy_capture']:.1%}→{values.loc[budget,'direct_energy_capture']:.1%}"
                     if budget in values.index else "—" for budget in BUDGETS]
            text.append("| " + " | ".join([site, LABELS[baseline], *cells]) + " |")
    text += ["", "[日总能量配对评分](日总能量配对评分.csv) · [能量空间分配配对评分](能量空间分配配对评分.csv) · [同体积能量捕获](同体积能量捕获.csv)", ""]
    text += ["## 能量场示例", "", "体素文件含米制 XYZ 网格边界、归一化能量份额和以焦耳计的预计能量，三维数组按 ZYX 排列。", ""]
    for site in SITES:
        folder = ROOT / site
        with np.load(folder / "example_projections.npz", allow_pickle=False) as example:
            date = str(example["date"].item())
        text.append(f"- {site}，{date}。[三投影 PNG](figures/{site}_直接能量预测.png) · [三维体素 NPZ]({site}/forecast_{date}_zyx.npz)")
    text.append("")
    (ROOT / "四面直接能量预测汇总.md").write_text("\n".join(text), encoding="utf-8")


def plot_examples(sites):
    from plot_energy_spatial_comparison import (
        BORDER, INK, MASS_CMAP, MUTED, VIEWS, Line2D, PowerNorm, add_colorbar, draw_panel, font_manager, plt,
    )

    available = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*preferred, "DejaVu Sans"], "text.color": INK})
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    models = ("direct_energy", "history9_energy", "observed")
    titles = ("直接能量模型", "前九日能量基线", "目录实测")
    for site in sites:
        folder = ROOT / site
        threshold = json.loads((folder / "protocol.json").read_text(encoding="utf-8-sig"))["threshold_j"]
        with np.load(folder / "example_projections.npz", allow_pickle=False) as data:
            date = str(data["date"].item())
            edges = {axis: data[f"{axis}_edges"] for axis in "xyz"}
            panels = {(view, model): data[f"{model}_{view}_j"] for view, _, _ in VIEWS for model in models}
        daily = pd.read_csv(folder / "daily.csv").set_index("date").loc[date]
        totals = daily[["predicted_j", "history9_j", "actual_j"]].to_numpy(dtype=float)
        for view, x, y in VIEWS:
            for model, total in zip(models, totals, strict=True):
                panel = panels[view, model]
                assert panel.shape == (len(edges[y])-1, len(edges[x])-1) and np.isfinite(panel).all() and (panel >= 0).all()
                np.testing.assert_allclose(panel.sum(), total, rtol=1e-6, atol=1e-6)
        forecast_max = max(panels[view, model].max() for view, _, _ in VIEWS for model in models[:2])
        observed_max = max(panels[view, "observed"].max() for view, _, _ in VIEWS)
        observed_norm = PowerNorm(0.45, vmin=0, vmax=observed_max or 1)
        history_norm = PowerNorm(0.45, vmin=0, vmax=forecast_max or 1)
        observed_map = plt.get_cmap("YlOrBr")
        figure = plt.figure(figsize=(14.2, 9.8), facecolor="white")
        grid = figure.add_gridspec(4, 3, left=0.12, right=0.957, bottom=0.137, top=0.784,
                                   height_ratios=[0.065, 1.03, 0.77, 0.77], wspace=0.15, hspace=0.62)
        for idx, (view, x, y) in enumerate(VIEWS, start=1):
            iy, ix = np.nonzero(panels[view, "observed"])
            points = np.zeros((len(ix), 3))
            points[:, "xyz".index(x)] = (edges[x][ix] + edges[x][ix+1]) / 2
            points[:, "xyz".index(y)] = (edges[y][iy] + edges[y][iy+1]) / 2
            for col, (model, title, total) in enumerate(zip(models, titles, totals, strict=True)):
                observed = model == "observed"
                axis = figure.add_subplot(grid[idx, col])
                mesh = draw_panel(axis, view, x, y, panels[view, model], edges, points,
                                  observed_norm if observed else history_norm, observed_map if observed else MASS_CMAP, col == 0)
                if idx == 1:
                    axis.set_title(f"{title}   {total/1000:,.2f} kJ", fontsize=12, fontweight="bold", pad=7)
                    if col == 0:
                        forecast_mesh = mesh
                    if observed:
                        observed_mesh = mesh
        add_colorbar(figure, grid[0, :2], forecast_mesh, "预计能量（J／投影格）")
        add_colorbar(figure, grid[0, 2], observed_mesh, "实测能量（J／投影格）")
        figure.text(0.044, 0.942, f"{site} 工作面次日能量预测", fontsize=25, fontweight="bold")
        figure.text(0.045, 0.894, f"目标日 {date}（北京时间）   |   达标事件能量 ≥{threshold:,.0f} J", fontsize=12, color=MUTED)
        figure.add_artist(Line2D([0.045, 0.956], [0.092, 0.092], transform=figure.transFigure, color=BORDER))
        figure.text(0.045, 0.053, "× 为实测能量所在投影格的中心。预测方案共用左侧色标，目录实测使用右侧色标。", fontsize=10, color=MUTED)
        path = output / f"{site}_直接能量预测.png"
        figure.savefig(path, dpi=220)
        plt.close(figure)
        print(path)


def main():
    all_sites = [read_site(site) for site in SITES]
    frames = [pd.DataFrame(row for site in all_sites for row in site[i]) for i in range(3)]
    for name, table in zip(("日总能量配对评分", "能量空间分配配对评分", "同体积能量捕获"), frames, strict=True):
        table.to_csv(ROOT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, len(table))
    write_report(*frames)
    plot_examples(SITES)


if __name__ == "__main__":
    main()
