"""Build a compact experiment report from the saved per-date and per-event scores."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.special import gammaln

from joint import distinguish_history_scope


LABELS = {
    "constant_rate": "训练期常数率",
    "recent_rate": "近期率",
    "engineering_only": "仅工程",
    "history_only": "仅历史",
    "history_all": "仅历史（各能级）",
    "history_above_only": "仅历史（达阈）",
    "combined_all": "工程＋各能级历史",
    "combined_above_only": "工程＋达阈历史",
    "combined_all_no_400m": "工程＋历史（去掉400 m项）",
    "uniform": "均匀体积",
    "engineering": "仅工程",
    "engineering_generic": "仅工程（通用）",
    "engineering_dongtan": "仅工程（东滩历史分区）",
    "engineering_historical": "仅工程（东滩历史案例）",
    "combined": "工程＋历史",
    "combined_xyz": "工程＋历史（逐震XYZ）",
    "history_plus_generic": "通用工程＋历史",
    "history_plus_historical": "东滩工程＋历史",
    "single_view": "加入验证期最强单视图",
    "three_view": "加入三视图",
    "T_D2_refit": "归档 T（重训）",
    "T_Dminus2_all": "归档 T（替换采动输入）",
    "face_mix": "归档面相对核密度",
    "best_single_view": "工程＋历史＋最强单视图",
    "three_views": "工程＋历史＋三视图",
    "combined_triview": "工程＋历史＋三视图",
}


def label(model: str) -> str:
    if "__" in model:
        base, suffix = model.split("__", 1)
        condition = {
            "above_only": "只看达阈历史",
            "above_fixed": "遮蔽低能且权重冻结",
        }[suffix]
        return f"{label(base)}（{condition}）"
    return LABELS.get(model, model)


def evaluation_rows(path: Path, evaluation_start: str) -> pd.DataFrame:
    rows = pd.read_csv(path, parse_dates=["day"])
    return rows[rows["day"] >= pd.Timestamp(evaluation_start)].copy()


def count_summary(rows: pd.DataFrame) -> pd.DataFrame:
    n = rows["n_obs"].to_numpy()
    mu = rows["mu"].to_numpy()
    p = rows["p_any"].to_numpy()
    rows["brier"] = (p - (n > 0)) ** 2
    rows["count_nll"] = mu - n * np.log(mu) + gammaln(n + 1)
    rows["mae"] = np.abs(mu - n)
    rows["positive"] = n > 0
    return (
        rows.groupby(["threshold_j", "model"], sort=False)
        .agg(days=("day", "size"), positives=("positive", "sum"), events=("n_obs", "sum"),
             expected=("mu", "sum"), brier=("brier", "mean"), nll=("count_nll", "mean"),
             mae=("mae", "mean"))
        .reset_index()
    )


def space_summary(rows: pd.DataFrame) -> pd.DataFrame:
    hit_fields = {
        "hits_1pct": "hit_top_1pct_volume",
        "hits_5pct": "hit_top_5pct_volume",
    }
    hit_aggregations = {name: (column, "sum") for name, column in hit_fields.items()
                        if column in rows.columns}
    return (
        distinguish_history_scope(rows).groupby(["threshold_j", "model"], sort=False)
        .agg(events=("event_id", "size"), days_with_events=("day", "nunique"),
             nll=("nll_location", "mean"), **hit_aggregations)
        .reset_index()
    )


def overview_figure(count: pd.DataFrame, space: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
    for row_index, threshold in enumerate((10000, 100000)):
        for column_index, (table, metric, caption) in enumerate((
            (count, "brier", "次日有震概率 Brier"),
            (space, "nll", "条件位置负对数分数"),
        )):
            subset = table[table["threshold_j"] == threshold]
            if metric == "nll":
                subset = subset[~subset["model"].str.contains("__")]
            ax = axes[row_index, column_index]
            values = subset[metric].to_numpy()
            if not len(values):
                ax.set_axis_off()
                continue
            min_value, max_value = values.min(), values.max()
            span = max(max_value - min_value, max_value * 0.04)
            positions = np.arange(len(subset))[::-1]
            names = [label(model) for model in subset["model"]]
            colors = ["#006A71" if "combined" in name or "three" in name else "#56788B"
                      for name in subset["model"]]
            ax.hlines(positions, min_value - 0.09 * span, values, color="#CDDCE1", linewidth=1)
            ax.scatter(values, positions, c=colors, s=34, zorder=3)
            for x, y in zip(values, positions):
                ax.text(x + 0.025 * span, y, f"{x:.4f}" if metric == "brier" else f"{x:.3f}",
                        color="#23313C", va="center", fontsize=9)
            ax.set_yticks(positions, names)
            ax.set_xlim(min_value - 0.09 * span, max_value + 0.24 * span)
            n = int(subset["days"].iloc[0]) if metric == "brier" else int(subset["events"].iloc[0])
            unit = "日" if metric == "brier" else "起"
            ax.set_title(f"{threshold // 1000} kJ  |  {caption}  |  {n} {unit}", loc="left", pad=12)
            ax.grid(axis="x", color="#E7EEF1")
            ax.set_xlabel("分数越低越好")
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("东滩 6306 工程信息与监测历史的留后对照", fontsize=19, weight="bold")
    fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def case_figure(case: Path, output: Path, count: pd.DataFrame, temporal: dict) -> bool:
    if not case.exists():
        return False
    with np.load(case, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    day = str(arrays["day"][0])
    events = arrays["events_xyz"]
    front = float(arrays["front_asof_x"][0])
    rows = ["engineering_historical", "history_only", "history_plus_historical"]
    panels = [
        ("XY", "x", "y", 0, 1, "走向 X（m）", "横向 Y（m）"),
        ("XZ", "x", "z", 0, 2, "走向 X（m）", "目录 Z（m）"),
        ("YZ", "y", "z", 1, 2, "横向 Y（m）", "目录 Z（m）"),
    ]
    count_model = temporal["validation_nll_winners_across_arms"]["10000"]["model"]
    count_row = count[count["model"].eq(count_model) & count["threshold_j"].eq(10000)
                      & count["day"].eq(pd.Timestamp(day))]
    mean = float(count_row["mu"].iloc[0]) if len(count_row) else None
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), layout="constrained")
    for column, (view, x_name, y_name, xi, yi, x_label, y_label) in enumerate(panels):
        x_edges, y_edges = arrays[f"{x_name}_edges"], arrays[f"{y_name}_edges"]
        area = np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
        maps = [arrays[f"{model}_{view}"].astype(float) for model in rows]
        for probability in maps:
            if probability.shape != area.shape or not np.isclose(probability.sum(), 1, atol=5e-6):
                raise ValueError(f"{view} case marginal has invalid shape or mass.")
        densities = [probability / area * 100 for probability in maps]
        maximum = max(float(density.max()) for density in densities)
        norm = LogNorm(vmin=maximum / 3000, vmax=maximum, clip=True)
        for index, (model, density) in enumerate(zip(rows, densities)):
            ax = axes[index, column]
            plot = ax.pcolormesh(x_edges, y_edges, density, cmap="cividis", norm=norm)
            if x_name == "x" and np.isfinite(front):
                ax.axvline(front, color="#DCEBF2", linewidth=1.0, linestyle="--")
            ax.scatter(events[:, xi], events[:, yi], facecolors="none", edgecolors="#EF6E4B",
                       s=46, linewidths=1.25)
            ax.set_title(f"{label(model)}  ·  {view}", loc="left", fontsize=10)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.spines[["top", "right"]].set_visible(False)
        fig.colorbar(plot, ax=axes[:, column], label="条件位置密度（%／m²）", shrink=0.85)
    title = f"东滩 6306  {day}  10 kJ 目标震源的条件位置图"
    subtitle = f"橙圈为实测落点，虚线为起报前缘。所有空间模型共享同一日次数预测。"
    if mean is not None:
        subtitle += f"  次日预计 {mean:.2f} 起，实测 {len(events)} 起。"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=15, weight="bold")
    fig.savefig(output, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def _table(table: pd.DataFrame, kind: str) -> list[str]:
    if kind == "count":
        lines = [
            "| 阈值（kJ） | 模型 | 日数 | 有事件日 | 观察／预计起数 | Brier | 次数 NLL／日 | 次数 MAE／日 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(
            f"| {row.threshold_j // 1000} | {label(row.model)} | {row.days} | {row.positives} | "
            f"{row.events}／{row.expected:.1f} | {row.brier:.5f} | {row.nll:.5f} | {row.mae:.4f} |"
            for row in table.itertuples()
        )
        return lines
    lines = [
        "| 阈值（kJ） | 模型 | 事件 | 位置 NLL／起 | 1% 体积命中 | 5% 体积命中 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in table.itertuples():
        small = str(int(row.hits_1pct)) if hasattr(row, "hits_1pct") else "—"
        large = str(int(row.hits_5pct)) if hasattr(row, "hits_5pct") else "—"
        lines.append(f"| {row.threshold_j // 1000} | {label(row.model)} | "
                     f"{row.events} | {row.nll:.5f} | {small} | {large} |")
    return lines


def matched_low_history(output: Path) -> list[str]:
    cases = pd.read_csv(output / "spatial_matched_low_history.csv", parse_dates=["day"])
    cases = cases[cases["split"].eq("evaluation")]
    focus = ("history_only", "history_plus_historical", "three_view")
    lines = [
        "## 100 kJ 同参数遮蔽低能空间历史",
        "",
        "在同一批强震上冻结带宽、融合权重和视图配置。遮蔽低能信息后，对应份额使用训练期固定空间背景。"
        "表中差值为遮蔽后减全能级，正值表示对实际落点的评分变差。",
        "",
        "| 模型 | 事件 | 全能级 NLL／起 | 遮蔽 NLL／起 | 差值 | 配对时间块区间 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for model in focus:
        rows = cases[cases["model"].eq(model)]
        if rows.empty:
            continue
        block = ((rows["day"] - rows["day"].min()).dt.days // 14).rename("block")
        grouped = rows.groupby(block)["delta_nll_location"].agg(["sum", "size"]).to_numpy()
        draws = np.random.default_rng(6306).integers(0, len(grouped), size=(4000, len(grouped)))
        totals = grouped[draws].sum(axis=1)
        lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
        lines.append(
            f"| {label(model)} | {len(rows)} | {rows['nll_location_full'].mean():.5f} | "
            f"{rows['nll_location_masked'].mean():.5f} | {rows['delta_nll_location'].mean():+.5f} | "
            f"[{lo:+.5f}, {hi:+.5f}] |"
        )
    return lines


def geology_section(output: Path) -> list[str]:
    table = pd.read_csv(output / "geology_summary.csv")
    table = table[table["support_radius_m"].eq(350) & table["split"].eq("evaluation")
                  & table["subset"].eq("all")]
    lines = [
        "## 本地煤顶信息的垂向增量",
        "",
        "以七孔估计煤顶，在钻孔凸包内且距最近孔不超过 350 m 的网格调整条件高度。"
        "保持平面概率和同日历史项，比较均匀高度、随 XY 变化的煤顶参照及固定高度参照。"
        "最后两种共享相同支持区、带宽和验证期权重，比较的是煤顶横向变化的额外贡献。",
        "",
        "| 范围 | 模型 | 支持区起数／总起数 | 均匀高度 NLL | 煤顶参照 NLL | 固定高度 NLL | 煤顶参照减固定高度 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in table.itertuples():
        threshold = int(row.scope.split("_", 1)[0]) // 1000
        lines.append(
            f"| {threshold} kJ | {label(row.model)} | {row.supported_events}／{row.events} | "
            f"{row.base_nll_per_event:.5f} | {row.with_roof_nll_per_event:.5f} | "
            f"{row.matched_fixed_height_nll_per_event:.5f} | "
            f"{row.delta_roof_vs_fixed_height_nll_per_event:+.5f} |"
        )
    return lines


def sector_section(sector: dict) -> list[str]:
    lines = [
        "## 历史震源与采场边界",
        "",
        "按已恢复 XY 将 6304 和 6305 的历史案例划入面内、边界 ±25 m 和面外三类。"
        "先在两个工作面内分别计算已记录事件比例，再等权平均。"
        "将这些比例作为 6306 位置模型的软调整，沿用原工程场在区域内的形状，2022 年选权时允许零权重。",
        "",
        "| 原位置模型 | 评价事件 | 选中比例 | 原 NLL／起 | 调整后 NLL／起 | 差值及 95% 区间 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sector["comparison"]:
        if row["split"] == "evaluation":
            lo, hi = row["delta_nll_95_paired_14day_block_interval"]
            lines.append(
                f"| {label(row['baseline'])} | {row['events']} | {row['selected_blend']:.2f} | "
                f"{row['baseline_nll']:.5f} | {row['adjusted_nll']:.5f} | "
                f"{row['delta_nll']:+.5f} [{lo:+.5f}, {hi:+.5f}] |"
            )
    return lines


def write_report(data, output: Path, temporal: dict, spatial: dict, joint: dict,
                 archived: dict, paper_mix: dict, phase: dict, sector: dict, *, quick: bool) -> None:
    cutoff = data.domain["splits"]["evaluation_start"]
    temporal_rows = evaluation_rows(output / "temporal_forecasts.csv", cutoff)
    count = count_summary(temporal_rows)
    space = space_summary(evaluation_rows(output / "spatial_event_scores.csv", cutoff))
    count.to_csv(output / "temporal_evaluation_table.csv", index=False)
    space.to_csv(output / "spatial_evaluation_table.csv", index=False)
    overview_figure(count, space, output / "6306_留后对照.png")
    case_available = case_figure(output / "spatial_case_2023-06-09.npz",
                                 output / "6306_典型日条件位置图.png", temporal_rows, temporal)

    lines = ["# 东滩 6306 工程先验与监测历史回放", ""]
    if quick:
        lines += ["本次使用组件快速验收配置。", ""]
    lines += [
        "6306 训练期截至 2021 年 12 月 31 日，2022 年用于选型，2023 年 1 月至 2024 年 1 月 18 日用于留后评分。"
        "本次沿用已经用于论文的历史评价段，属于回顾性回放。历史边界和煤顶试验为同一评价段的补充检验。",
        "",
        "工程输入和目录历史截至 D−2。日报的可用时刻采用滞后代理。同一物理域的 5 m 网格用于位置评分，"
        "顶部末格采用实际宽度。历史工作面图表资料用于工程位置证据，时序标签取自 6306 目录。",
        "",
        "## 次日有震概率与次数", "",
    ]
    lines += _table(count, "count")
    winner_lines = "，".join(
        f"{int(threshold) // 1000} kJ 使用{label(entry['model'])}"
        for threshold, entry in temporal["validation_nll_winners_across_arms"].items()
    )
    lines += [
        "", "全目录日历是主比较，监测填报与本域目录活动代理的敏感性见时间分支摘要。",
        f"联合评分中固定的次数头由 2022 年选出，{winner_lines}。",
        "", "## 给定发生事件的条件位置", "",
    ]
    lines += _table(space, "space")
    lines += [
        "", "主位置消融的工程融合和视图校正强度在预设正权重候选中由 2022 年确定。"
        "纯历史及单视图得分单列。",
    ]
    lines += ["", *matched_low_history(output)]
    lines += ["", *sector_section(sector)]
    lines += ["", *geology_section(output)]
    lines += [
        "", "空间分数按事件实际落入的体素概率质量计算。固定体积命中按完整相同空间域计算。",
        "", "## 原论文模型的事件键配对", "",
        f"以相同的 {archived['same_event_keys']} 条 10 kJ 评价事件核对归档 T 和本次方法。"
        "归档 T 的采动采用 D−2，目录信息含 D−1。本次采动与目录都截至 D−2。"
        "该表用于描述原模型的表现，工程和多视图增量以本轮同起报信息消融为依据。",
        "",
        "| 来源 | 方法 | 事件 | 位置 NLL／起 | 1% 命中 | 5% 命中 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['source']} | {label(row['model'])} | {row['events']} | {row['nll_location']:.5f} | "
        f"{int(row['hits_1pct'])} | {int(row['hits_5pct'])} |"
        for row in archived["metrics"]
    )
    lines += [
        "", "### 给原论文 T 加入工程概率场", "",
        "原 T 保持冻结。使用两个归一化概率场的线性混合，并允许工程权重为零。"
        "仅在 2022 年按逐震分数选权重，随后用同一权重预测评价段。"
        "此次只比较实测位置的概率质量。",
        "",
        "| 工程项 | 验证期选中权重 | 原 T NLL／起 | 融合 NLL／起 | 差值 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {label(row['prior'])} | {row['engineering_weight']:.3f} | "
        f"{row['original_nll_location']:.5f} | {row['mixed_nll_location']:.5f} | "
        f"{row['delta_nll_location']:+.5f} |"
        for row in paper_mix["models"]
    )
    early = phase["main_400m"]["early"]["advancing_days"]
    later = phase["main_400m"]["later"]["advancing_days"]
    lo, hi = phase["advancing_day_rate_difference_per_100_days_95_block_interval"]
    lines += [
        "", "## 初采前 400 m 的专项历史复核", "",
        f"正式留后段中，D−2 累计推进 ≤400 m 的日期为 {temporal['evaluation_days_le_400m_by_d2_proxy']}。"
        "因此另从 2020 年 4 月起按有效日报做回顾性分期。",
        "",
        f"有推进日内，早段记录 {early['events']} 起／{early['days']} 日，后段记录 "
        f"{later['events']} 起／{later['days']} 日。时间分块得到每百推进日率差的 "
        f"95% 区间 [{lo:.2f}, {hi:.2f}]。日报监测状态是代理，推进速度和生产状态随阶段变化。",
        "速度分层与其他推进阈值汇总见专项摘要。",
        "", "## 联合评分", "",
        "逐日联合分数将次数的泊松负对数分数与当天全部事件的位置负对数分数相加。"
        "比较时分别固定次数头和空间头。完整配对区间见联合摘要。",
        "",
        "| 阈值（kJ） | 次数模型 | 位置模型 | 天数／事件 | 联合 NLL／日 |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['threshold_j'] // 1000} | {label(row['count_model'])} | "
        f"{label(row['spatial_model'])} | {row['days']}／{row['events']} | {row['joint_nll_per_day']:.5f} |"
        for row in joint["models"]
    )
    lines += [
        "", "## 结果文件", "",
        "- [时间对照](temporal_forecasts.csv)记录逐日起报的次数及发生概率。",
        "- [位置对照](spatial_event_scores.csv)记录逐震体素概率评分。",
        "- [联合对照](joint_summary.json)记录匹配样本、配对差和区间。",
        "- [原模型工程融合](paper_prior_summary.json)记录验证选重和留后比较。",
        "- [煤顶高度对照](geology_summary.csv)记录统一高度与插值煤顶的逐分组评分。",
        "- [历史边界调整](sector_prior_summary.json)记录供体分区比例和 6306 验证选重。",
        "- [初采阶段核验](early_advance_summary.json)记录按进尺和推进速度计算的对照。",
        "- [输入核验](input_audit.json)记录来源及监测代理。",
        "- [历史案例核验](historical_evidence_summary.json)记录 6303–6305 图表筛选差异及轮廓距离。",
        "- [实验指纹](run_receipt.json)记录所用代码和结果的 SHA256。",
    ]
    if case_available:
        lines.append("- [典型日条件位置图](6306_典型日条件位置图.png)对比同日工程、历史和融合结果。")
    (output / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
