"""Render an exportable comparison of the matched 6306 encoder runs."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parent / "results"
LABEL = {"convgru": "ConvGRU", "ema": "固定指数", "tcn": "短时序卷积",
         "lag_attention": "时序注意力", "KDE": "KDE 参考"}
COLORS = {"convgru": "#194c63", "ema": "#7898a0", "tcn": "#a8a09a",
          "lag_attention": "#b64930", "KDE": "#637078"}


def main():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False})
    with (ROOT / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {(row["split"], row["model"]): row for row in csv.DictReader(stream)
                if row["energy_group"] == "C+D"}
    with (ROOT / "paired_month_blocks.csv").open(encoding="utf-8-sig", newline="") as stream:
        paired = {row["baseline"]: row for row in csv.DictReader(stream)
                  if row["split"] == "evaluation" and row["energy_group"] == "C+D"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained",
                             width_ratios=(1, 1.3))
    fig.suptitle("6306 次日三维矿震定位的时序编码对照", fontsize=16, fontweight="bold")
    ax = axes[0]
    comparisons = ("convgru", "ema", "tcn", "KDE")
    y = np.arange(len(comparisons))
    delta = np.asarray([float(paired[name]["delta_density_nll"]) for name in comparisons])
    lo = np.asarray([float(paired[name]["q025"]) for name in comparisons])
    hi = np.asarray([float(paired[name]["q975"]) for name in comparisons])
    ax.axvline(0, color="#637078", linewidth=1, linestyle="--")
    ax.errorbar(delta, y, xerr=(delta-lo, hi-delta), color=COLORS["lag_attention"],
                linestyle="none", linewidth=2, capsize=4, marker="o", markersize=6)
    ax.set_yticks(y, [LABEL[name] for name in comparisons])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#dbe3e5", linewidth=.7)
    ax.set_title("主留后期条件落点密度评分")
    ax.set_xlabel("时序注意力减对照的配对 NLL\n（负值有利，自然月分块 95% 区间）")

    ax = axes[1]
    names = tuple(LABEL)
    x = np.arange(len(names))
    for offset, key, opacity in ((-.16, "hit_1pct", 1), (.16, "hit_5pct", .42)):
        values = [int(rows["evaluation", name][key]) for name in names]
        rects = ax.bar(x + offset, values, width=.29, color=[COLORS[name] for name in names], alpha=opacity)
        ax.bar_label(rects, fontsize=9, padding=3)
    ax.set_xticks(x, [LABEL[name] for name in names], rotation=11)
    ax.set_ylim(0, 146)
    ax.set_ylabel("命中数（起）")
    ax.set_title("前 1% 与前 5% 体积覆盖，139 起 C+D")
    ax.legend(handles=[Patch(facecolor="#194c63", label="前 1%"),
                       Patch(facecolor="#194c63", alpha=.42, label="前 5%")],
              frameon=False, loc="upper right", ncols=2, fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe3e5", linewidth=.7)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8e9d9f")
    fig.savefig(ROOT / "时序编码对照.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
