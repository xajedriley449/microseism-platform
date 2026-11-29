"""Draw a single overview of the archived environment-factor comparisons."""

from dataclasses import dataclass
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from run_mixed_strengths import THRESHOLDS
from site_data import HERE, ROOT


MIXED = HERE / "results_mixed"
STATISTICS = HERE / "results_z_qt"
THESIS = ROOT / "chazhi_st_etas_challenge"
DESTINATION = MIXED / "各因素预测贡献总览.png"

INK = "#162838"
SECONDARY = "#46596A"
MUTED = "#657586"
GRID = "#DBE5EC"
POSITIVE = "#106B91"
NEGATIVE = "#AB502D"
LABELS = {
    "mining": "采动信息",
    "geology": "地层岩性",
    "route3": "路线 3 式逐震统计",
    "trajectory": "时空拟合轨迹",
    "surface": "面状聚集结构",
    "Z": "统计 Z 值",
    "Qt": "时间间隔熵",
    "projection": "简化三视图投影（25%）",
    "learned_6306": "论文多视图残差校正（整套）",
    "learned_1208": "论文 ConvGRU 三视图项（单项）",
    "forecast_front": "目标日前缘外推",
    "overburden": "相对覆岩重量替换",
}
SPACE_GROUPS = (
    ("已有环境信息 · 最后加入", ("mining", "geology", "route3", "trajectory", "surface")),
    ("新增统计 · 控制局部样本支持", ("Z", "Qt")),
    ("补充策略与替换试验 · 各自配对", ("projection", "learned_6306", "learned_1208", "forecast_front", "overburden")),
)
COUNT_GROUPS = (
    ("已有环境信息 · 最后加入", ("mining", "route3", "trajectory", "surface")),
    ("新增统计 · 控制特征可用性", ("Z", "Qt")),
)


@dataclass(frozen=True)
class Effect:
    gain: float
    low: float
    high: float


def read(path):
    return pd.read_csv(path, dtype={"site": str})


def unique(frame):
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one archived comparison, found {len(frame)}")
    return frame.iloc[0]


def values(frame, factor, columns, *, valid=None):
    result = {}
    for row in frame.itertuples(index=False):
        assert row.threshold_j == THRESHOLDS[row.site]
        key = (row.site, getattr(row, factor))
        assert key not in result
        if valid is None or valid(row):
            result[key] = Effect(*(getattr(row, column) for column in columns))
    return result


def load_effects():
    original_space = read(MIXED / "空间消融复核.csv")
    space = values(original_space[original_space.comparison.eq("last_in")], "group",
                   ("nll_gain", "gain_ci_low", "gain_ci_high"))
    original_count = read(MIXED / "次数单组与边际消融.csv")
    count = values(original_count[original_count.comparison.eq("last_in")], "group",
                   ("nll_gain", "gain_ci_low", "gain_ci_high"), valid=lambda row: row.status == "estimated")
    stat_space = read(STATISTICS / "定位配对汇总.csv")
    take = stat_space.fold.eq("final") & stat_space.reference.eq("support_only") & stat_space.arm.isin(["Z", "Qt"])
    space.update(values(stat_space[take], "arm", ("gain", "gain_ci_low", "gain_ci_high")))
    stat_count = read(STATISTICS / "次数配对汇总.csv")
    take = stat_count.stage.eq("frozen") & stat_count.reference.eq("availability") & stat_count.arm.isin(["Z", "Qt"])
    count.update(values(stat_count[take], "arm", ("nll_gain", "nll_lo", "nll_hi")))

    projection = read(MIXED / "三视图投影融合.csv")
    take = projection.context.eq("calibrated_environment") & projection.strength.eq(.25)
    space.update(values(projection[take].assign(factor="projection"), "factor", ("gain_vs_unfused", "ci_low", "ci_high")))
    pairs = read(THESIS / "trained_optimization/6306/extended/evaluation_pairs.csv")
    pair = unique(pairs[pairs.cohort.eq("common") & pairs.reference.eq("route3") & pairs.metric.eq("mass_nll")])
    assert pair.events == 137
    space["6306", "learned_6306"] = Effect(-pair.difference, -pair.upper_14d, -pair.lower_14d)
    pair = json.loads((THESIS / "1208_optimization/protected_ablation/paired_with_views.json").read_text(encoding="utf-8"))
    assert pair["events"] == 105
    space["1208", "learned_1208"] = Effect(-pair["delta"], -pair["interval_14d_high"], -pair["interval_14d_low"])
    for site in ("7303", "7304"):
        forecast = read(HERE / "results_5000/forecast_mining" / site / "paired_comparison.csv")
        pair = unique(forecast[forecast.metric.eq("all_groups")])
        space[site, "forecast_front"] = Effect(pair.paired_gain, pair.paired_ci_low, pair.paired_ci_high)
    weight = read(STATISTICS / "overburden/paired_contrasts.csv")
    pair = unique(weight[weight.arm.eq("relative_weight") & weight.control.eq("existing_rock_z")])
    assert pair.events == 137
    space["6306", "overburden"] = Effect(pair.nll_gain, pair.gain_ci_low, pair.gain_ci_high)

    assert len(space) == 37 and len(count) == 23, (len(space), len(count))
    for score in [*space.values(), *count.values()]:
        assert np.isfinite([score.gain, score.low, score.high]).all()
        assert score.low <= score.gain <= score.high
    denominators = {
        site: (int(unique(original_space[original_space.site.eq(site) & original_space.group.eq("mining")
                                         & original_space.comparison.eq("last_in")]).events),
               int(unique(original_count[original_count.site.eq(site) & original_count.group.eq("mining")
                                         & original_count.comparison.eq("last_in")]).evaluation_days))
        for site in THRESHOLDS
    }
    return space, count, denominators


def positions(groups):
    result, headers = [], []
    y = 0.25
    for index, (title, rows) in enumerate(groups):
        if index:
            y += 0.25
        headers.append((title, y))
        y += .85
        for factor in rows:
            result.append((factor, y))
            y += 1
    return result, headers, y - .42


def axis_background(axis, rows, headers, bottom, xlim, ticks):
    for index, (_, y) in enumerate(rows):
        if index % 2 == 0:
            axis.axhspan(y - .49, y + .49, color="#F2F6F9", zorder=-3)
    for _, y in headers:
        axis.axhspan(y - .43, y + .36, color="#E5EEF4", zorder=-3)
    axis.set_ylim(bottom, -.27)
    axis.set_xlim(*xlim)
    axis.set_yticks([])
    axis.set_xticks(ticks)
    axis.grid(axis="x", color=GRID, lw=.8, zorder=-2)
    axis.axvline(0., color="#667E90", lw=1.15, ls=(0, (3, 2)), zorder=-1)
    axis.tick_params(axis="x", length=0, labelsize=9.5, colors=MUTED, pad=6)
    for spine in axis.spines.values():
        spine.set_visible(False)


def format_gain(gain):
    text = "≈0" if abs(gain) < .00005 else f"{gain:+.4f}"
    return text.replace("-", "−")


def forest_row(axis, score, y, label_x):
    if score is None:
        axis.text(label_x, y, "—", ha="right", va="center", fontsize=11, color="#7D8C98")
        return
    positive = score.gain > 0.
    negative = score.gain < 0.
    color = POSITIVE if positive else NEGATIVE if negative else MUTED
    clear = score.low > 0 or score.high < 0
    axis.hlines(y, score.low, score.high, color=color, alpha=.86 if clear else .53, lw=1.65)
    axis.vlines([score.low, score.high], y - .135, y + .135, color=color, alpha=.80 if clear else .50, lw=1.15)
    axis.scatter(score.gain, y, s=38, edgecolor=color, facecolor=color if clear else "white", linewidth=1.25, zorder=4)
    axis.text(label_x, y, format_gain(score.gain), ha="right", va="center", fontsize=10.0,
              color=color if clear else SECONDARY, fontweight="bold" if clear else "normal")


def panel(fig, spec, groups, scores, denominators, title, unit, limits, ticks):
    grid = spec.subgridspec(1, 5, width_ratios=[1.44, 1, 1, 1, 1], wspace=.08)
    rows, headers, bottom = positions(groups)
    labels = fig.add_subplot(grid[0, 0])
    labels.set_axis_off()
    labels.set_ylim(bottom, -.27)
    labels.set_xlim(0, 1)
    labels.text(.01, 1.087, title, transform=labels.transAxes, ha="left", va="bottom", fontsize=16.4, fontweight="bold")
    labels.text(.01, 1.012, f"NLL 改善 · nats／{unit}", transform=labels.transAxes, ha="left", va="bottom", fontsize=10, color=MUTED)
    for header, y in headers:
        labels.axhspan(y - .43, y + .36, color="#E5EEF4")
        labels.text(.03, y, header, va="center", fontsize=10.0, fontweight="bold", color=SECONDARY)
    for index, (factor, y) in enumerate(rows):
        if index % 2 == 0:
            labels.axhspan(y - .49, y + .49, color="#F2F6F9", zorder=-3)
        labels.text(.03, y, factor_label(factor, unit), va="center", fontsize=11)

    for index, (site, threshold) in enumerate(THRESHOLDS.items(), start=1):
        ax = fig.add_subplot(grid[0, index])
        axis_background(ax, rows, headers, bottom, limits, ticks)
        ax.text(.39, 1.082, f"{site} 工作面", transform=ax.transAxes, ha="center", fontsize=13.3, fontweight="bold")
        size = f"{denominators[site][0]} 件" if unit == "事件" else f"{denominators[site][1]} 日"
        ax.text(.39, 1.013, f"≥{threshold:,} J · {size}", transform=ax.transAxes, ha="center", fontsize=9.6, color=MUTED)
        label_x = limits[1] - (limits[1] - limits[0]) * .027
        for factor, y in rows:
            forest_row(ax, scores.get((site, factor)), y, label_x)


def factor_label(factor, unit):
    if unit == "事件" and factor in ("Z", "Qt"):
        return f"局部{LABELS[factor]}"
    return LABELS[factor]


def main():
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    if not fonts:
        raise RuntimeError("A Chinese font is required for this figure")
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK, "axes.unicode_minus": False})
    space, count, denominators = load_effects()
    fig = plt.figure(figsize=(17.6, 12.4), facecolor="white")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.55, .92], left=.052, right=.967, top=.824, bottom=.155, hspace=.34)
    fig.text(.052, .946, "各项环境信息对矿震预测的贡献", fontsize=26, fontweight="bold")
    fig.text(.053, .909, "四工作面次日预测留后试验  |  正值表示预测评分改善，负值表示评分下降", fontsize=12, color=SECONDARY)
    legend = [Line2D([0], [0], color=POSITIVE, marker="o", lw=1.5, label="改善"),
              Line2D([0], [0], color=NEGATIVE, marker="o", lw=1.5, label="变差"),
              Line2D([0], [0], color=MUTED, marker="o", markerfacecolor="white", lw=1.1, label="区间含零")]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.968, .935), frameon=False, ncol=3, fontsize=11)
    panel(fig, grid[0, 0], SPACE_GROUPS, space, denominators, "震源定位", "事件", (-.233, .389), [-.2, -.1, 0, .1, .2])
    panel(fig, grid[1, 0], COUNT_GROUPS, count, denominators, "次日事件次数", "日", (-.255, .300), [-.2, -.1, 0, .1, .2])
    fig.add_artist(Line2D([.052, .967], [.113, .113], transform=fig.transFigure, color=GRID, lw=1))
    notes = (
        "点为配对增益，横线为 14 日区块的 95% 区间。— 表示没有该项的可比较结果。7303 的次数采动缺少随日期变化的可用输入。",
        "简化投影比较同一位置场的 25% 融合。论文两行分别比较 6306 整套残差校正与参考场、1208 仅加 ConvGRU 项与去视图对照。",
        "前缘外推比较外推目标日前缘与沿用原前缘。覆岩比较单孔相对岩重与原岩性及高程。各行对应各自的配对试验。",
    )
    for i, note in enumerate(notes):
        fig.text(.053, .091 - .023 * i, note, fontsize=10.3, color=SECONDARY)
    fig.savefig(DESTINATION, dpi=215, facecolor="white")
    plt.close(fig)
    print(DESTINATION)


if __name__ == "__main__":
    main()
