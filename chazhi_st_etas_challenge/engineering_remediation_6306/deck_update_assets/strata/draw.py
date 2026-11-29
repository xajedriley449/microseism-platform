"""Draw slide-ready results from the frozen seven-hole 6306 analysis."""

from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = HERE.parents[1] / "strata/coal_evaluation_summary.json"
sys.path.insert(0, str(ROOT / "chazhi_st_geology_graph"))
from strata_audit import roof_proxy

REGULAR = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
BOLD = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
NAVY = "#183A54"
BLUE = "#076A9C"
TEAL = "#087A68"
TEXT = "#304956"
MUTED = "#527082"
GRID = "#DEE7EB"
STRATA = {"above": "#CAECE4", "middle": "#CFE9F8", "near": "#F4E9CE"}


def label(ax, x, y, words, size, color=TEXT, weight=False, **kwargs):
    return ax.text(x, y, words, fontproperties=BOLD if weight else REGULAR,
                   fontsize=size, color=color, **kwargs)


def roof(ax):
    x = np.linspace(-50., 1470., 800)
    y = np.full(len(x), 220.)
    horizon, ok, _ = roof_proxy(np.column_stack((x, y)))
    valid = np.flatnonzero(ok)
    left, right = x[valid[0]], x[valid[-1]]
    ax.set_xlim(left - 30, right + 25)
    ax.set_ylim(-675, -455)
    for low, high, style in ((15, 50, "middle"), (50, 150, "above"), (-15, 15, "near")):
        ax.fill_between(x, horizon + low, horizon + high, where=ok, color=STRATA[style], linewidth=0)
    for z in (-15, 15, 50, 150):
        ax.plot(x, horizon + z, color="#74A5B2", lw=.85, alpha=.75, solid_capstyle="round")
    ax.plot(x, horizon, color=NAVY, lw=2.35, zorder=7, solid_capstyle="round")
    tag_x = 870
    pos = np.abs(x - tag_x).argmin()
    for height, line, color, f in (
        (96, "煤顶以上 50–150 m", "#115D52", 14.2),
        (28., "以上 15–50 m", "#175C80", 10.5),
        (7.2, "3上煤顶界", NAVY, 9.5),
    ):
        label(ax, tag_x, horizon[pos] + height, line, f, color, True, ha="center", va="center", zorder=10)
    ax.xaxis.set_major_locator(MultipleLocator(300))
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.tick_params(axis="both", labelsize=9.7, colors=MUTED, length=0, pad=3)
    ax.grid(axis="y", color=GRID, lw=.7, alpha=.55, zorder=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("工作面轴向位置 u（m）", fontproperties=REGULAR, fontsize=10, color=MUTED, labelpad=2)
    ax.set_ylabel("标高（m）", fontproperties=REGULAR, fontsize=10, color=MUTED, labelpad=2)


def number_header(ax, scores):
    ax.set_axis_off()
    label(ax, .0, .68, "同一高度带上的概率评分", 16, NAVY, True)
    label(ax, .0, .05, "逐震 NLL 越低越好", 10.5, MUTED)
    label(ax, .59, .78, "Route3", 9.6, MUTED, ha="center")
    label(ax, .59, -.03, f"{scores['reference']['band_nll']:.3f}", 22.5, NAVY, True, ha="center")
    label(ax, .73, .03, "→", 21, TEAL, True, ha="center")
    label(ax, .88, .78, "三视图校正 e20", 9.6, TEAL, ha="center")
    label(ax, .88, -.03, f"{scores['corrected']['band_nll']:.3f}", 22.5, TEAL, True, ha="center")


def sensitivity(ax, shifts):
    ax.set_xlim(-.095, .008)
    ax.set_ylim(-.58, 2.62)
    ax.axvspan(-.095, 0, color="#F1FAF7")
    ax.axvline(0, lw=1.0, color="#6F8998", alpha=.75)
    guide = (-.08, -.04, 0)
    ax.set_xticks(guide, ["−0.08", "−0.04", "0"])
    ax.set_yticks((2, 1, 0), ["下移 20 m", "原参照", "上移 20 m"])
    ax.set_xlabel("逐震 NLL 差值（e20 减 Route3）", fontproperties=REGULAR, fontsize=9.9, color=MUTED, labelpad=4)
    for tick in ax.get_yticklabels():
        tick.set_fontproperties(REGULAR)
        tick.set_fontsize(10)
        tick.set_color(TEXT)
    ax.tick_params(axis="x", length=0, labelsize=9.6, colors=MUTED, pad=4)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines[:].set_visible(False)
    for row, z in zip((2, 1, 0), ("-20.0", "0.0", "20.0"), strict=True):
        result = shifts[z]["paired"]["corrected_minus_reference"]["band_nll"]
        lo, hi = result["calendar_month_ci95"]
        mid = result["mean"]
        color = TEAL if z == "0.0" else "#6AADA0"
        assert lo <= mid <= hi < 0.
        ax.hlines(row, lo, hi, color=color, lw=2.65, zorder=10)
        ax.scatter(mid, row, s=47 if z == "0.0" else 33, color=color, edgecolors="white",
                   linewidths=.7, zorder=11)


def write(figure, filename):
    figure.savefig(HERE / filename, dpi=255, facecolor="white")
    plt.close(figure)


def combined(source):
    fig = plt.figure(figsize=(7.25, 5.75), facecolor="white")
    title = fig.add_axes((.08, .86, .88, .11))
    title.set_axis_off()
    label(title, 0., .52, "以七孔 3上煤顶界为高度起点", 20.5, NAVY, True)
    label(title, 0., .08, "工作面剖段  v = 220 m  ·  资料范围外单列未知", 10.6, MUTED)
    roof(fig.add_axes((.110, .491, .840, .355)))
    number_header(fig.add_axes((.08, .332, .89, .096)), source["shifts"]["0.0"]["scores"])
    sensitivity(fig.add_axes((.235, .116, .713, .175)), source["shifts"])
    fig.text(.08, .032, "6306 严格留后 254 日 / 137 次    ·    误差线为按月配对 95% 区间",
             fontproperties=REGULAR, fontsize=9.2, color=MUTED)
    write(fig, "6306_煤顶高度带与增益.png")


def sections(source):
    fig, ax = plt.subplots(figsize=(6.7, 3.8), facecolor="white")
    fig.subplots_adjust(left=.12, right=.97, bottom=.135, top=.775)
    roof(ax)
    fig.text(.12, .895, "以七孔 3上煤顶界为高度起点", fontproperties=BOLD,
             fontsize=18, color=NAVY)
    fig.text(.12, .822, "工作面剖段  v = 220 m  ·  只绘制有邻近钻孔约束的范围",
             fontproperties=REGULAR, fontsize=10, color=MUTED)
    write(fig, "6306_七孔煤顶高度带.png")

    fig = plt.figure(figsize=(6.7, 3.15), facecolor="white")
    number_header(fig.add_axes((.065, .73, .91, .18)), source["shifts"]["0.0"]["scores"])
    sensitivity(fig.add_axes((.245, .229, .710, .43)), source["shifts"])
    fig.text(.065, .055, "6306 严格留后 254 日 / 137 次    ·    误差线为按月配对 95% 区间",
             fontproperties=REGULAR, fontsize=9.5, color=MUTED)
    write(fig, "6306_高度带逐震评分比较.png")


if __name__ == "__main__":
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert sum(data["shifts"]["0.0"]["counts"].values()) == 137
    combined(data)
    sections(data)
