"""Draw matched frozen-holdout confidence intervals for the two added features."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from run_mixed_strengths import THRESHOLDS
from summarize_z_qt import OUTPUT

STYLES = {"Z": ("统计 Z 值", "#12678D"), "Qt": ("时间间隔熵", "#AE572F")}


def panel(ax, scores, title, units):
    keys = dict((key, row) for key, row in zip(zip(scores.site, scores.arm, strict=True),
                                              scores.itertuples(index=False), strict=True))
    maximum = scores[["low", "high"]].abs().to_numpy().max()
    ax.axvline(0, color="#8796A6", linestyle=(0, (3, 3)), lw=1.1, zorder=0)
    for i, site in enumerate(THRESHOLDS):
        if i % 2 == 0:
            ax.axhspan(i - .5, i + .5, color="#F4F7FA", zorder=-1)
        for (name, (_, color)), offset in zip(STYLES.items(), (-.16, .16), strict=True):
            row = keys[site, name]
            ax.errorbar(row.gain, i + offset, xerr=[[row.gain - row.low], [row.high - row.gain]],
                        fmt="o", color=color, markersize=5, capsize=3, lw=1.8, zorder=3)
    ax.set_xlim(-maximum * 1.10, maximum * 1.10)
    ax.set_ylim(3.65, -.65)
    ax.set_yticks(range(4), [f"{name}  ≥{energy:,} J" for name, energy in THRESHOLDS.items()])
    ax.tick_params(axis="both", length=0, colors="#455668", labelsize=10, pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(6, symmetric=True))
    ax.grid(axis="x", color="#DCE4EB", linewidth=.8, zorder=-.5)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=15, pad=15)
    ax.set_xlabel(f"NLL 改善（nats／{units}）", fontsize=10, labelpad=10, color="#455668")
    for side in ax.spines.values():
        side.set_visible(False)


def main():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in installed]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": "#142638", "axes.unicode_minus": False})
    counts = pd.read_csv(OUTPUT / "次数配对汇总.csv", dtype={"site": str})
    counts = counts[counts.stage.eq("frozen") & counts.reference.eq("availability") & counts.arm.isin(STYLES)]
    counts = counts.rename(columns={"nll_gain": "gain", "nll_lo": "low", "nll_hi": "high"})
    space = pd.read_csv(OUTPUT / "定位配对汇总.csv", dtype={"site": str})
    space = space[space.fold.eq("final") & space.reference.eq("support_only") & space.arm.isin(STYLES)]
    space = space.rename(columns={"gain_ci_low": "low", "gain_ci_high": "high"})
    assert len(counts) == len(space) == 8
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), facecolor="white")
    fig.subplots_adjust(left=.16, right=.97, bottom=.22, top=.68, wspace=.43)
    fig.text(.070, .91, "统计 Z 值与时间间隔熵的留后增益", fontsize=22, fontweight="bold")
    fig.text(.071, .83, "阈值按工作面固定 · 控制数据支持量后逐项加入", fontsize=11, color="#455668")
    panel(axes[0], counts, "次日事件次数", "日")
    panel(axes[1], space, "条件震源位置", "事件")
    legend = [Line2D([0], [0], color=color, marker="o", lw=1.6, label=label) for label, color in STYLES.values()]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.98, .88), frameon=False, ncol=2, fontsize=10)
    fig.text(.071, .065, "横线为 95% 配对区块区间（14 日）。正值表示预测评分改善。", fontsize=10, color="#455668")
    fig.savefig(OUTPUT / "统计Z与间隔熵留后增益.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
