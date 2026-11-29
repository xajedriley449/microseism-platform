"""Plot held-out gains of corrected geometry over the common catalogue baselines."""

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


ROOT = HERE / "results_refined_line_plane"
INK, MUTED = "#193048", "#4D6578"
CONTRASTS = (("line", "只加线", "#3F73AD", -.22), ("plane", "只加面", "#117961", 0.),
             ("both", "线面同时加入", "#8656A0", .22))


def read_source(filename, reference, prefix):
    frame = pd.read_csv(ROOT / filename, dtype={"site": str})
    frame = frame[frame.reference.eq(reference)]
    if "period" in frame:
        frame = frame[frame.period.eq("frozen") & frame.scope.eq("all")]
    arms = [prefix + name for name, _, _, _ in CONTRASTS]
    frame = frame[frame.arm.isin(arms)].copy()
    assert len(frame) == len(THRESHOLDS) * len(arms) and not frame.duplicated(["site", "arm"]).any()
    return frame.set_index(["site", "arm"])


def draw_panel(axis, data, prefix, title, unit, *, first):
    axis.axvline(0, linestyle=(0, (3, 3)), color="#889AA8", linewidth=1.05, zorder=1)
    for i, site in enumerate(THRESHOLDS):
        if i % 2 == 0:
            axis.axhspan(i - .49, i + .49, color="#F1F6F9", zorder=-1)
        for name, _, color, offset in CONTRASTS:
            row = data.loc[(site, prefix + name)]
            estimate, low, high = row[["nll_gain", "low_14d", "high_14d"]]
            bounds = [[max(estimate - low, 0)], [max(high - estimate, 0)]] if np.isfinite([low, high]).all() else None
            face = color if bounds is not None and (low > 0 or high < 0) else "white"
            axis.errorbar(estimate, i + offset, xerr=bounds, marker="o", markersize=5.2, markerfacecolor=face,
                          linestyle="none", color=color, capsize=2.6, linewidth=1.35, zorder=4)
    axis.set_ylim(len(THRESHOLDS) - .45, -.55)
    axis.set_yticks(range(len(THRESHOLDS)), [f"{site} 工作面" if first else "" for site in THRESHOLDS])
    axis.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=9.3)
    axis.grid(axis="x", color="#DDE7EE", linewidth=.75, zorder=0)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.set_title(title, loc="left", color=INK, fontsize=14, fontweight="bold", pad=12)
    axis.set_xlabel(f"NLL 改善（nats／{unit}）", color=MUTED, fontsize=10.5, labelpad=10)
    for spine in axis.spines.values():
        spine.set_visible(False)


def main():
    initialize_fonts()
    panels = (("activity/summary.csv", "kde", "refined_", "72 小时全目录定位", "事件"),
              ("high_energy/location_summary.csv", "baseline", "new_", "次日高能事件定位", "事件"),
              ("high_energy/count_summary.csv", "baseline", "new_", "次日高能事件次数", "天"))
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 6.05), facecolor="white")
    figure.subplots_adjust(left=.101, right=.962, top=.675, bottom=.207, wspace=.20)
    for i, (axis, (file, reference, prefix, title, unit)) in enumerate(zip(axes, panels, strict=True)):
        draw_panel(axis, read_source(file, reference, prefix), prefix, title, unit, first=i == 0)
    figure.text(.055, .929, "修正后，线和面各自对预测有多少帮助？", fontsize=24, fontweight="bold", color=INK)
    figure.text(.055, .853, "仅比较线、面两种信息。位置以逐震核密度场为底场，次数以近期目录计数为底场。", fontsize=11.5, color=MUTED)
    handles = [Line2D([], [], linestyle="-", marker="o", color=color, markersize=5, label=label)
               for _, label, color, _ in CONTRASTS]
    figure.legend(handles=handles, loc="upper right", bbox_to_anchor=(.966, .848), ncol=3, frameon=False, fontsize=10)
    figure.text(.055, .079, "正值表示对实际结果的概率评分更好。横线为 14 日配对区块的 95% 区间，各面板横轴刻度不同。", fontsize=9.8, color=MUTED)
    figure.text(.055, .045, "次日阈值为 6306、1208 ≥10,000 J，7303、7304 ≥5,000 J。图上均为原留后期历史回放。", fontsize=9.8, color=MUTED)
    figure.savefig(ROOT / "修正线面特征预测贡献.png", dpi=215, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
