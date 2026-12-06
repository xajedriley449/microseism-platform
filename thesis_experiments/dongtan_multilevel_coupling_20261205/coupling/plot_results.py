"""Plot held-out spatial effects of the multilevel Dongtan prior."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARMS = ("direct_d", "direct_cd", "multilevel_cd")
LABELS = ("D 级供体", "C+D 级供体", "多能级供体")
MODELS = (("results_convgru", "ConvGRU", "#245f83"),
          ("results_selected", "固定指数加权", "#a65b32"))


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10.3})
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.4, 3.36),
                             gridspec_kw={"width_ratios": [1.72, 1, 1]})
    positions = np.arange(len(ARMS))[::-1]
    for k, (folder, label, color) in enumerate(MODELS):
        all_rows = pd.read_csv(ROOT / folder / "paired_month_blocks.csv")
        chosen = (all_rows.query('split == "evaluation" and group == "C+D" and control == "baseline"')
                  .set_index("model").loc[list(ARMS)])
        assert chosen["events"].eq(139).all()
        y = positions + (-0.14 if k else 0.14)
        delta = chosen["delta_xyz_density_nll"].to_numpy()
        lengths = np.stack([delta - chosen["q025"], chosen["q975"] - delta])
        marker = "o" if k == 0 else "s"
        axes[0].errorbar(delta, y, xerr=lengths, ls="none", capsize=3.0,
                         fmt=marker, ms=5.4, lw=1.3, color=color, zorder=5)
        for ax, metric in zip(axes[1:], ("delta_hits_1pct", "delta_hits_5pct"), strict=True):
            changes = chosen[metric].to_numpy()
            ax.scatter(changes, y, marker=marker, s=30, color=color, zorder=5)
            for value, height in zip(changes, y, strict=True):
                number = f"{value:+d}" if value else "0"
                ax.annotate(number, (value, height), xytext=(5, 0), textcoords="offset points",
                            ha="left", va="center", color=color, fontsize=8.5)
    for ax in axes:
        ax.axvline(0, c="#68747b", ls="--", lw=.9, zorder=2)
        ax.set_ylim(-.5, 2.5)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(positions, LABELS)
    axes[0].set_xlabel("三维密度 NLL 差（每震）")
    axes[1].set_xlabel("前 1% 体积命中差（起）")
    axes[2].set_xlabel("前 5% 体积命中差（起）")
    for ax in axes[1:]:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + .19 * (hi - lo))
    fig.legend(handles=[Line2D([0], [0], marker=("o" if k == 0 else "s"), linestyle="none",
                                color=color, label=label, ms=6)
                        for k, (_, label, color) in enumerate(MODELS)],
               ncol=2, loc="upper center", frameon=False, bbox_to_anchor=(.54, .87))
    fig.suptitle("6306 先采面先验耦合的配对评价（139 起 C+D 事件）", y=.974, fontsize=13)
    fig.text(.5, .037, "以相同三视图编码器的纯本面预测为参照，误差线为自然月区块 95% 区间。",
             ha="center", fontsize=9, color="#48545d")
    fig.subplots_adjust(left=.16, bottom=.24, top=.73, right=.98, wspace=.22)
    fig.savefig(ROOT / "6306跨面先验与三维耦合.png", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
