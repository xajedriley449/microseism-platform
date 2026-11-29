"""Summarize paired temporal scores and absolute-volume coverage in one figure."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from run_mixed_strengths import THRESHOLDS
from site_data import HERE


OUTPUT = HERE / "results_activity_planes"
SITES = tuple(THRESHOLDS)
INK, MUTED = "#172D42", "#4D6578"
EARLY, FINAL = "#466AA2", "#15775C"


def read(name):
    return pd.read_csv(OUTPUT / name, dtype={"site": str})


def keys(rows, column):
    assert not rows.duplicated(["site", column]).any()
    return {(row.site, getattr(row, column)): row for row in rows.itertuples(index=False)}


def axis_style(axis, label, categories=tuple(f"{site} 工作面" for site in SITES)):
    axis.axvline(0, color="#7D95A9", linestyle=(0, (3, 3)), lw=1.15, zorder=0)
    for i in range(0, len(categories), 2):
        axis.axhspan(i - .5, i + .5, color="#F2F6F9", zorder=-2)
    axis.set_ylim(len(categories) - .45, -.55)
    axis.set_yticks(range(len(categories)), categories)
    axis.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=MUTED)
    axis.grid(axis="x", color="#DEE7EF", linewidth=.85, zorder=-1)
    axis.xaxis.set_major_locator(MaxNLocator(6))
    axis.set_xlabel(label, fontsize=10.5, color=MUTED, labelpad=12)
    for side in axis.spines.values():
        side.set_visible(False)


def value_on_axis(axis, mean, low, high, y, color, unit):
    errors = [[max(0., mean - low)], [max(0., high - mean)]] if np.isfinite([low, high]).all() else None
    axis.errorbar(mean, y, xerr=errors, fmt="o", color=color, markersize=5.6, capsize=3, lw=1.6, zorder=3,
                  markerfacecolor=color if errors is not None and (low > 0 or high < 0) else "white")
    label = f"{mean:+.4f}" if unit == "nats" else f"{mean:+.2f}"
    axis.text(1.015, y, label if abs(mean) > 5e-7 else "0", transform=axis.get_yaxis_transform(), va="center",
              fontsize=9.5, color=color, clip_on=False)


def plot_fixed_geometry():
    resolutions = (("coarse", "50 × 50 × 20 m"), ("original", "25 × 25 × 10 m"), ("fine", "12.5 × 12.5 × 5 m"))
    comparisons = (("horizontal", "相对水平薄层", EARLY), ("sphere", "相对球形簇", FINAL))
    figure = plt.figure(figsize=(14.4, 5.9), facecolor="white")
    grid = figure.add_gridspec(1, 2, left=.169, right=.91, bottom=.208, top=.655, wspace=.53)
    for column, site in enumerate(("1208", "7304")):
        axis = figure.add_subplot(grid[0, column])
        for i, (resolution, _) in enumerate(resolutions):
            filename = "same_strength.csv" if resolution == "original" else "same_strength_from_original.csv"
            rows = read(f"orientation/fixed_kde/{resolution}/{site}/{filename}")
            rows = rows[rows.arm.eq("oriented")].set_index("reference")
            for (reference, _, color), offset in zip(comparisons, (-.16, .16), strict=True):
                row = rows.loc[reference]
                value_on_axis(axis, row.nll_gain, row.low_14d, row.high_14d, i + offset, color, "nats")
        axis_style(axis, "位置 NLL 改善（nats／事件）", tuple(label for _, label in resolutions))
        axis.set_title(f"{site} 工作面", loc="left", fontsize=15, fontweight="bold", pad=14)
    figure.text(.067, .922, "固定面片半径和权重后，定向形状的收益", fontsize=22, fontweight="bold")
    figure.text(.068, .843, "在同一网格上比较定向面片与两种替代形状。每个工作面都沿用原网格验证期选出的半径和权重。",
                fontsize=11.2, color=MUTED)
    legend = [Line2D([0], [0], color=color, marker="o", lw=1.5, label=label) for _, label, color in comparisons]
    figure.legend(handles=legend, loc="upper right", bbox_to_anchor=(.947, .817), ncol=2, frameon=False, fontsize=10.5)
    figure.text(.068, .078, "横线为 14 日配对区块的 95% 区间。两图横轴刻度范围不同，标注为同一网格内的配对差。",
                fontsize=9.8, color=MUTED)
    figure.text(.068, .043, "各形状共享历史震源、面片中心、峰值和连续核体积。网格步长为名义值。",
                fontsize=9.8, color=MUTED)
    figure.savefig(OUTPUT / "72小时定向面片与网格分辨率.png", dpi=215, facecolor="white")
    plt.close(figure)


def main():
    known = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in known]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK, "axes.unicode_minus": False})
    history = read("rolling/summary.csv")
    history = history[history.arm.eq("selected") & history.period.isin(["pooled_early", "frozen_archive"])]
    volume = read("spatial_utility/utility_by_volume.csv")
    volume = volume[volume.arm.eq("context_surface") & volume.scope.eq("all") & volume.block_days.eq(14)
                    & volume.budget.eq("absolute_3Mm3")]
    times = keys(history, "period")
    utility = keys(volume, "cohort")
    assert len(times) == len(utility) == 8

    figure = plt.figure(figsize=(14.4, 5.9), facecolor="white")
    grid = figure.add_gridspec(1, 2, left=.138, right=.911, bottom=.203, top=.661, wspace=.43)
    ax = figure.add_subplot(grid[0, 0])
    bx = figure.add_subplot(grid[0, 1])
    for i, site in enumerate(SITES):
        for phase, offset, color in (("pooled_early", -.16, EARLY), ("frozen_archive", .16, FINAL)):
            row = times[site, phase]
            value_on_axis(ax, row.nll_gain, row.low_14d, row.high_14d, i + offset, color, "nats")
        for phase, offset, color in (("earlier", -.16, EARLY), ("frozen", .16, FINAL)):
            row = utility[site, phase]
            value_on_axis(bx, 100 * row.hit_rate_gain, 100 * row.hit_rate_ci_low,
                          100 * row.hit_rate_ci_high, i + offset, color, "percentage")
    axis_style(ax, "位置 NLL 改善（nats／事件）")
    axis_style(bx, "命中率变化（百分点）")
    ax.set_title("滚动复验与原留后位置评分", loc="left", fontsize=15, fontweight="bold", pad=14)
    bx.set_title("同一 300 万 m³ 关注体积", loc="left", fontsize=15, fontweight="bold", pad=14)
    figure.text(.067, .922, "面状特征对未来 72 小时目录活动带的帮助", fontsize=22, fontweight="bold")
    figure.text(.068, .843, "左图看真实震源位置的概率评分，右图看固定搜索范围内命中了多少。", fontsize=11.2, color=MUTED)
    legend = [Line2D([0], [0], color=color, marker="o", lw=1.5, label=label)
              for label, color in (("较早时期", EARLY), ("原留后期", FINAL))]
    figure.legend(handles=legend, loc="upper right", bbox_to_anchor=(.947, .817), ncol=2, frameon=False, fontsize=10.5)
    figure.text(.068, .078, "横线为 14 日配对区块的 95% 区间。右图每个起报窗采用同一体积，较早时期只有两个区块时留空。",
                fontsize=9.8, color=MUTED)
    figure.text(.068, .043, "左图各方案由其验证期选择，右图固定比较带宽背景场加面状特征前后。两侧较早时段的划分不同。",
                fontsize=9.8, color=MUTED)
    figure.savefig(OUTPUT / "72小时面状活动带增益.png", dpi=215, facecolor="white")
    plt.close(figure)
    plot_fixed_geometry()


if __name__ == "__main__":
    main()
