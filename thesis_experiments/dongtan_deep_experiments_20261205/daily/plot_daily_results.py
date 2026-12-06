"""Plot paired spatial and daily-occurrence result differences from the saved audit."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STYLES = ["#26557a", "#9e5824", "#42745d"]
SPATIAL_LABELS = {
    "front_plus_advance_amount": "D−2 及近期进尺量",
    "front_plus_stop_restart": "停复采指标",
    "front_plus_production_status": "生产日报状态",
}
DAILY_LABELS = {
    "add_stress_values": "应力",
    "add_drill_cutting_values": "钻屑",
    "history_pressure_values": "应力及钻屑",
}


def intervals(ax, frame, labels, model_col, value, lower, upper, coordinates, offset_index, align):
    for index, (name, label) in enumerate(labels.items()):
        selected = frame[frame[model_col].eq(name)].set_index(offset_index).loc[align]
        points = selected[value].to_numpy()
        coords = coordinates + (index - 1) * 0.22
        ax.hlines(coords, selected[lower], selected[upper], color=STYLES[index], linewidth=1.15)
        ax.plot(points, coords, "o", color=STYLES[index], markersize=4.5, label=label)


def run():
    if not any(font.name == "Microsoft YaHei" for font in font_manager.fontManager.ttflist):
        raise RuntimeError("Chinese chart font is unavailable")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
                         "axes.unicode_minus": False, "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 3.9), constrained_layout=True)
    spatial = pd.read_csv(HERE / "production" / "paired_month_blocks.csv")
    spatial = spatial.query("baseline == 'no_production' and energy_group == 'C+D' and split != 'extension'")
    intervals(left, spatial, SPATIAL_LABELS, "model", "delta_nll", "q025", "q975", np.arange(2, 0, -1),
              "split", ["validation", "evaluation"])
    left.set(yticks=[2, 1], yticklabels=["2022 验证（36 震）", "主留后（139 震）"], ylim=(0.50, 2.45),
             xlabel="相对只保留前缘的三维密度 NLL 差", title="生产字段的空间增量")
    daily = pd.read_csv(HERE / "pressure" / "paired_intervals.csv")
    daily = daily.query("baseline == 'history_pressure_availability' and block_days == 14 and metric == 'brier'")
    intervals(right, daily, DAILY_LABELS, "candidate", "delta", "ci_low", "ci_high", np.arange(3, 0, -1),
              "period", ["validation", "overlap_exploration", "report_93"])
    right.set(yticks=[3, 2, 1], yticklabels=["2022 验证（363 日）", "较早留后（383 日）", "末段（93 日）"],
              ylim=(0.55, 3.45), xlabel="相对共同可用性基线的 Brier 差", title="矿压实测值的日发生预测增量")
    for axis in (left, right):
        axis.axvline(0.0, ls="--", color="#747b82", lw=0.8, zorder=0)
        axis.grid(axis="x", color="#e4e7eb", lw=0.6, zorder=0)
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=6)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=False, fontsize=8.3,
                    handletextpad=0.45, columnspacing=0.95)
    figure.savefig(HERE / "6306日报与矿压分项对照.png", dpi=300, bbox_inches="tight")
    figure.savefig(HERE / "6306日报与矿压分项对照.pdf", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    run()
