"""Show matched distance and extraction-scale sensitivities on both location tasks."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from plane_projection_audit import initialize_fonts
from run_mixed_strengths import THRESHOLDS
from site_data import HERE


ROOT = HERE / "results_metric_line_plane"
COLORS = (("kernel_60", "原距离 · 60 m", "#7490A0"), ("metric_60", "真实最短距离 · 60 m", "#177262"),
          ("kernel_fine", "原距离 · 较细", "#527BC1"), ("metric_fine", "真实最短距离 · 较细", "#B25041"))
TASK_LABELS = (("high_energy", "次日高能定位"), ("activity", "72 小时全目录定位"))
KINDS = (("line", "只加线"), ("plane", "只加面"))
INK, MUTED = "#193048", "#4D6578"


def draw(axis, table, kind, title, first):
    for i, site in enumerate(THRESHOLDS):
        if i % 2 == 0:
            axis.axhspan(i - .48, i + .48, color="#F2F6F9", zorder=-1)
        for (method, _, color), offset in zip(COLORS, (-.30, -.10, .10, .30), strict=True):
            row = table.loc[site, f"{method}_{kind}"]
            y, mean = i + offset, row.nll_gain
            bounded = np.isfinite([row.low_14d, row.high_14d]).all()
            error = [[max(0., mean - row.low_14d)], [max(0., row.high_14d - mean)]] if bounded else None
            consistent = bounded and (row.low_14d > 0 or row.high_14d < 0)
            axis.errorbar(mean, y, xerr=error, marker="o", markersize=4.6, markerfacecolor=color if consistent else "white",
                          linestyle="none", color=color, capsize=2.3, linewidth=1.28, zorder=4)
    axis.axvline(0., color="#8599AA", linewidth=1., linestyle=(0, (3, 3)), zorder=1)
    axis.grid(axis="x", color="#DEE7EF", linewidth=.8, zorder=0)
    axis.set_ylim(len(THRESHOLDS) - .45, -.55)
    axis.set_yticks(range(len(THRESHOLDS)), [site if first else "" for site in THRESHOLDS])
    axis.set_title(title, loc="left", fontsize=13.2, fontweight="bold", pad=10)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.tick_params(length=0, labelsize=9.2, labelcolor=MUTED, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)


def main():
    initialize_fonts()
    figure, axes = plt.subplots(2, 2, figsize=(13.4, 8.65), facecolor="white")
    figure.subplots_adjust(left=.095, right=.96, top=.75, bottom=.139, hspace=.49, wspace=.16)
    for r, (task, name) in enumerate(TASK_LABELS):
        table = pd.read_csv(ROOT / task / "summary.csv", dtype={"site": str})
        table = table[table.reference.eq("kde")].set_index(["site", "arm"])
        for c, (kind, label) in enumerate(KINDS):
            draw(axes[r, c], table, kind, f"{name} · {label}", c == 0)
            if r == 1:
                axes[r, c].set_xlabel("位置 NLL 改善（nats／事件）", fontsize=10, color=MUTED, labelpad=8)
    figure.text(.067, .94, "点到线面的真实距离和更细拟合，有没有帮助？", fontsize=23, fontweight="bold", color=INK)
    figure.text(.067, .892, "各组使用同一逐震核密度场、相同的起报窗和实际震源落点。", fontsize=11.2, color=MUTED)
    handles = [Line2D([], [], color=color, marker="o", label=label, markersize=4.8) for _, label, color in COLORS]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(.064, .866), ncol=4, frameon=False, fontsize=10.)
    figure.text(.067, .058, "正值优于共同的核密度底场。横线为 14 日配对区块的 95% 区间。各面板横轴刻度不同。", fontsize=9.4, color=MUTED)
    figure.text(.067, .035, "较细拟合仅在验证期从 30、45 m 选取。权重可选为零，相应点与底场重合。", fontsize=9.4, color=MUTED)
    figure.savefig(ROOT / "距离定义与拟合尺度对预测的影响.png", dpi=215, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
