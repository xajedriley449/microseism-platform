"""Make the thesis figure from the paired leave-one-mine-out scores."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
from matplotlib import pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent


def row(table, target, candidate, reference):
    take = table[(table.target == target) & (table.candidate == candidate) &
                 (table.reference == reference) & (table.metric == "xyz_nll")]
    if len(take) != 1:
        raise ValueError((target, candidate, reference))
    return take.iloc[0]


def main():
    primary = pd.read_csv(HERE / "paired_14d.csv", dtype={"target": str})
    transferred = pd.read_csv(HERE / "transported" / "paired_14d.csv", dtype={"target": str})
    zh = Path("C:/Windows/Fonts/msyh.ttc")
    if zh.exists():
        font_manager.fontManager.addfont(zh)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": [font for font in preferred if font in installed],
        "font.size": 10,
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
    })
    fig, ax = plt.subplots(figsize=(8.3, 3.35))
    specs = [
        ("全三视图与单尺度参考", primary, "triview", {"7303": "reference_3d", "7304": "reference_3d"}),
        ("全三视图与原核库最优单视图", primary, "triview", {"7303": "xz_only", "7304": "xy_only"}),
        ("推进平移受限三视图与同条件 XZ", transferred, "tri_advance_anchored",
         {"7303": "xz_only", "7304": "xz_only"}),
    ]
    ax.axvline(0, color="#586471", linestyle="--", linewidth=1.1, zorder=1)
    ax.xaxis.grid(color="#DCE3E9", linewidth=.8)
    for target, offset, color, marker in (("7303", .13, "#135C80", "o"), ("7304", -.13, "#A34426", "D")):
        for i, (_, data, candidate, references) in enumerate(specs):
            result = row(data, target, candidate, references[target])
            ax.errorbar(result.delta, -i + offset,
                        xerr=[[result.delta - result.q025], [result.q975 - result.delta]],
                        color=color, marker=marker, markersize=5.8, linewidth=1.5,
                        capsize=3, label=target if not i else None, zorder=3)
    ax.set_yticks([0, -1, -2], [name for name, *_ in specs], color="#263442")
    ax.set_ylim(-2.60, .48)
    ax.set_xlabel("XYZ 每震位置 NLL 差（融合模型减对照）", color="#263442", labelpad=7)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", color="#75818D", labelcolor="#263442")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9AA6B1")
    ax.legend(loc="lower left", ncol=2, frameon=False, borderaxespad=.32, labelspacing=.5)
    fig.subplots_adjust(left=.355, right=.97, bottom=.20, top=.95)
    fig.savefig(HERE / "整矿留出联合评分.png", dpi=300, facecolor="white")
    fig.savefig(HERE / "整矿留出联合评分.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
