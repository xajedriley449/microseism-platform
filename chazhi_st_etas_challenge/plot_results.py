"""Plot paired effect sizes with calendar-month block intervals."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


OUT = Path(__file__).resolve().parent / "results"
LABELS = {
    "route3": "路线 3",
    "etas_selected": "ETAS（验证期所选）",
    "etas_min10000": "ETAS（仅高能，敏感性）",
    "etas_xyz_direct": "时空 ETAS（直接后代）",
    "etas_xyz_cascade": "时空 ETAS（日内级联）",
}
COLORS = {"route3": "#136663", "etas_selected": "#9E5B30", "etas_xyz_direct": "#9E5B30",
          "etas_min10000": "#9DA5AD", "etas_xyz_cascade": "#9DA5AD"}


def draw_panel(axis, paired, site, reference, metric, methods, unit):
    cohort = paired[(paired.site == site) & (paired.cohort == "common") & (paired.metric == metric)]
    for i, method in enumerate(methods):
        rows = cohort[(cohort.candidate == method) & (cohort.reference == reference)]
        if len(rows) != 1:
            raise ValueError(f"Expected one plotted pair for {site}, {method}, {reference}")
        row = rows.iloc[0]
        axis.hlines(i, row.lower_month, row.upper_month, color=COLORS[method], linewidth=2)
        axis.plot(row.delta, i, "o", color=COLORS[method], markersize=6.5)
    axis.axvline(0, color="#4D5963", linewidth=0.9, linestyle="--")
    axis.set_yticks(range(len(methods)), [LABELS[method] for method in methods])
    axis.set_ylim(len(methods) - 0.45, -0.6)
    axis.set_xlabel(f"候选与参照的 NLL 差（每{unit}）")
    axis.tick_params(axis="y", length=0, pad=8)
    axis.grid(axis="x", linewidth=0.6, alpha=0.3)
    axis.spines[["right", "top", "left"]].set_visible(False)


def main():
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9.5})
    counts = pd.read_csv(OUT / "count_pairs.csv", dtype={"site": str})
    spaces = pd.read_csv(OUT / "space_pairs.csv", dtype={"site": str})
    count_methods = ("route3", "etas_selected", "etas_min10000")
    space_methods = ("route3", "etas_xyz_direct", "etas_xyz_cascade")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.3), layout="constrained")
    panels = (
        (axes[0, 0], counts, "6306", "HM_D2", "nll", count_methods, "日", "6306 次数 · 参照滞后采动 HM"),
        (axes[0, 1], counts, "1208", "H0_thesis", "nll", count_methods, "日", "1208 次数 · 参照论文 H0"),
        (axes[1, 0], spaces, "6306", "T_D2", "mass_nll", space_methods, "震", "6306 定位 · 参照滞后采动三视图"),
        (axes[1, 1], spaces, "1208", "XYZ_thesis", "mass_nll", space_methods, "震", "1208 定位 · 参照论文三视图"),
    )
    for axis, paired, site, reference, metric, methods, unit, title in panels:
        draw_panel(axis, paired, site, reference, metric, methods, unit)
        axis.set_title(title, loc="left", fontsize=12, pad=12)
    fig.suptitle("次日高能矿震两组对照的配对差值与 95% 月区块区间", ha="left", x=0.016, fontsize=15)
    fig.savefig(OUT / "paired_comparison.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
