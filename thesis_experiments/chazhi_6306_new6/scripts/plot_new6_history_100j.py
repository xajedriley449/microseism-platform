"""Plot the paired effect of the common 100 J history threshold."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_new6_strict_d2_threshold_100j import OUT, spatial


MODELS = {"KDE": "KDE", "xy_yz": "双视图", "three_view": "三视图"}
ROWS = (("validation", "2022 验证"), ("evaluation", "原留后"))


def main():
    rows = spatial.read_csv(OUT / "paired_cutoff_summary.csv")
    grouped = {(r["split"], r["model"]): r for r in rows
               if r["energy_group"] == "C+D" and r["model"] in MODELS}
    assert len(grouped) == len(MODELS) * len(ROWS)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    figure, (score_ax, hit_ax) = plt.subplots(figsize=(10.5, 4.1), ncols=2, layout="constrained")
    figure.suptitle("6306 历史输入设 100 J 下限前后的配对检验", fontsize=14)
    score_ax.axvline(0, color="#888888", linewidth=1)
    labels = []
    for part, (split, split_label) in enumerate(ROWS):
        for position, (name, model_label) in enumerate(MODELS.items()):
            r = grouped[split, name]
            center, low, high = (float(r[key]) for key in ("delta_xyz_nll", "q025", "q975"))
            rank = part * len(MODELS) + position
            ink = ("#367b76", "#245784")[part]
            score_ax.hlines(rank, low, high, color=ink)
            score_ax.vlines([low, high], rank - 0.06, rank + 0.06, color=ink)
            score_ax.scatter(center, rank, color=ink, zorder=3)
            labels.append(f"{split_label} · {model_label}")
    score_ax.set(yticks=range(len(labels)), yticklabels=labels,
                 xlabel="筛选后减原口径的三维密度 NLL", title="平均差与月块 95% 区间")
    score_ax.invert_yaxis()
    score_ax.grid(axis="x", alpha=0.25)

    ticks = np.arange(len(MODELS), dtype=float)
    for i, (budget, phase) in enumerate((("1pct", "old"), ("1pct", "cut"), ("5pct", "old"), ("5pct", "cut"))):
        hits = [int(grouped["evaluation", name][f"{phase}_hit_{budget}"]) for name in MODELS]
        bars = hit_ax.bar(ticks + (i - 1.5) * 0.18, hits, width=0.16,
                          color=("#b2b9c3", "#27598b", "#ddc6a1", "#9a5d22")[i],
                          label=(("1%" if budget == "1pct" else "5%") + (" 原口径" if phase == "old" else " 100 J")))
        hit_ax.bar_label(bars, padding=2, fontsize=8)
    hit_ax.set(xticks=ticks, xticklabels=list(MODELS.values()), ylabel="命中起数", ylim=(0, 150),
               title="留后期 C+D 级事件（139 起）")
    hit_ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2)
    hit_ax.grid(axis="y", alpha=0.22)
    figure.savefig(OUT / "100J历史下限配对对照.png", dpi=210)


if __name__ == "__main__":
    main()
