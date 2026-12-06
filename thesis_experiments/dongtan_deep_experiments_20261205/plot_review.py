"""Plot paired scores for coherent XYZ forecast updates on the two fixed periods."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus":False,
                         "axes.spines.top":False, "axes.spines.right":False})
    pairs = pd.read_csv(HERE / "cross_view/results/paired_month_blocks.csv")
    interval = pairs.query("group == 'C+D' and metric == 'xyz_nll' and reference == 'baseline'")
    arms = {"xy_only":"仅校正 XY", "xz_yz_given_xy":"联合校正 XZ、YZ\n保持 XY", "joint_kde":"三维核密度混合",
            "all_views":"三视图固定权重", "all_views_rate_gated":"三视图近期率加权",
            "all_views_multienergy":"三视图多能级历史"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained")
    for ax, split, title in zip(axes, ("evaluation", "extension"), ("主留后 139 震", "顺延 10 震"), strict=True):
        rows = interval.loc[interval["split"].eq(split)].set_index("comparison").loc[list(arms)]
        for index, (key, row) in enumerate(rows.iterrows()):
            axis_y = len(arms) - index - 1
            lower = max(0, row["delta"] - row["ci_low"])
            upper = max(0, row["ci_high"] - row["delta"])
            color = "#015d72" if key == "all_views_rate_gated" else "#55738c"
            ax.errorbar(row["delta"], axis_y, xerr=np.array([[lower], [upper]]), fmt="o", capsize=3.5, color=color,
                        alpha=0.95 if key == "all_views_rate_gated" else 0.8, markersize=5.5, linewidth=1.7)
        ax.axvline(0, color="#303841", linestyle="--", linewidth=1)
        ax.grid(axis="x", color="#e8edf1", linewidth=0.8)
        ax.set_title(title, fontsize=13, loc="left", pad=11)
        ax.set_yticks(range(len(arms)), list(arms.values())[::-1])
        ax.set_ylim(-0.5, len(arms) - 0.5)
    fig.supxlabel("三维密度 NLL 差值（相对冻结 ConvGRU，越低越好）", fontsize=11)
    fig.suptitle("6306 工作面 C+D 级震源定位的多视图校正", fontsize=16, x=0.1, ha="left")
    fig.savefig(HERE / "6306三视图增量对照.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
