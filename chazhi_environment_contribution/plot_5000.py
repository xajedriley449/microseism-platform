"""Plot the held-out spatial group Shapley estimates at 5,000 J."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


RESULTS = Path(__file__).resolve().parent / "results_5000"
SITES = ("6306", "1208", "7303", "7304")
GROUP_LABELS = {
    "mining": "采动信息",
    "geology": "地层岩性",
    "route3": "路线 3 式逐震统计",
    "trajectory": "时空拟合轨迹",
    "surface": "面状聚集结构",
}
POSITIVE = "#096c98"
NEGATIVE = "#ad4c16"
UNCERTAIN = "#657280"
INK = "#162535"
MUTED = "#475868"


def read_site(site):
    with (RESULTS / site / "spatial_shapley.csv").open(encoding="utf-8", newline="") as file:
        records = {row["group"]: row for row in csv.DictReader(file)}
    estimates = [
        tuple(float(records[group][field]) for field in ("shapley_nll_gain", "gain_ci_low", "gain_ci_high"))
        for group in GROUP_LABELS
    ]
    return estimates, int(records["mining"]["events"])


def plot_site(axis, site, estimates, events, limit):
    axis.set_title(f"{site} 工作面", loc="left", fontsize=15, fontweight="bold", pad=10)
    axis.set_title(f"{events:,} 次测试事件", loc="right", fontsize=10, color=MUTED, pad=10)
    axis.set_yticks(range(len(GROUP_LABELS)), labels=list(GROUP_LABELS.values()))
    axis.set_ylim(len(GROUP_LABELS) - 0.5, -0.5)
    axis.set_xlim(-limit, limit)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#e3e9ed", linewidth=0.85)
    axis.axvline(0, color="#82909a", linewidth=1, linestyle=(0, (3, 3)), zorder=2)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.tick_params(axis="y", length=0, pad=9, labelsize=11, colors=MUTED)
    axis.tick_params(axis="x", length=0, pad=6, labelsize=10, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)

    for row, (estimate, low, high) in enumerate(estimates):
        if math.isfinite(low) and math.isfinite(high):
            color = POSITIVE if low > 0 else NEGATIVE if high < 0 else UNCERTAIN
            axis.hlines(row, low, high, color=color, linewidth=2.2, zorder=3)
            axis.vlines([low, high], row - 0.12, row + 0.12, color=color, linewidth=1.2, zorder=3)
        else:
            color = UNCERTAIN
        axis.scatter(estimate, row, s=38, color=color, edgecolor="white", linewidth=0.65, zorder=4)


def main():
    results = {site: read_site(site) for site in SITES}
    limit = 1.08 * max(
        abs(value) for estimates, _ in results.values() for interval in estimates
        for value in interval if math.isfinite(value)
    ) or 0.01
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in available_fonts]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK})
    figure, axes = plt.subplots(2, 2, sharex=True, figsize=(12.4, 7.6), facecolor="white")
    figure.subplots_adjust(left=0.162, right=0.964, bottom=0.174, top=0.795, wspace=0.43, hspace=0.46)
    for axis, site in zip(axes.flat, SITES, strict=True):
        plot_site(axis, site, *results[site], limit)

    figure.text(0.049, 0.934, "五类环境信息的空间预测增益", fontsize=25, fontweight="bold")
    figure.text(0.05, 0.891, "能量 ≥5,000 J   |   次日震源定位留后测试", fontsize=12, color=MUTED)
    legend = [
        Line2D([0], [0], marker="o", color=color, linewidth=1.7, markersize=5, label=label)
        for color, label in ((POSITIVE, "区间全为正"), (UNCERTAIN, "区间含零"), (NEGATIVE, "区间全为负"))
    ]
    figure.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.965, 0.907),
                  ncol=3, frameon=False, fontsize=10, labelcolor=MUTED)
    figure.text(0.563, 0.103, "空间 NLL 增益（nats／事件，正值表示评分改善）",
                ha="center", fontsize=12)
    figure.add_artist(Line2D([0.05, 0.965], [0.073, 0.073], transform=figure.transFigure, color="#e3e9ed"))
    figure.text(0.05, 0.041, "点为组级 Shapley 估计值。横线为按 14 日区块重采样的 95% 百分位区间。",
                fontsize=10, color=MUTED)
    output = RESULTS / "环境因子空间增益.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
