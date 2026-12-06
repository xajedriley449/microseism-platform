"""Make a Chinese thesis figure from the frozen location and day-level results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BLUE = "#1C536C"
GRAY = "#5A6670"
DARK = "#172730"
GRID = "#E0E6E9"
FONT_PATH = Path("C:/Windows/Fonts")
MEDIUM = font_manager.FontProperties(fname=FONT_PATH / "msyh.ttc")
BOLD = font_manager.FontProperties(fname=FONT_PATH / "msyhbd.ttc")
font_manager.fontManager.addfont(MEDIUM.get_file())
font_manager.fontManager.addfont(BOLD.get_file())
plt.rcParams.update({
    "font.family": MEDIUM.get_name(),
    "font.size": 9,
    "text.color": DARK,
    "axes.labelcolor": DARK,
    "axes.edgecolor": "#AEBCC4",
    "axes.linewidth": 0.75,
    "xtick.color": GRAY,
    "axes.unicode_minus": False,
})


def location_results():
    baseline = pd.read_csv(OUT / "summary.csv").query("split == 'evaluation'").set_index("model")
    core = pd.read_csv(ROOT / "dongtan_mainline_review_20261205/core/results/summary.csv")
    final = core.query("split == 'evaluation' and group == 'C+D' and base == 'front_only' and scheme == 'rate_legacy'").iloc[0]
    assert baseline["n"].eq(final.events).all() and final.events == 139
    assert np.isclose(final.xyz_nll, 15.862355076504048) and (final.hit1, final.hit5) == (99, 129)
    data = [
        ("精简三视图\n＋近期校正", final.xyz_nll, final.hit1, final.hit5, True),
        ("近期历史 KDE", *baseline.loc["recent_only", ["nll", "hit1", "hit5"]], False),
        ("验证期择定 KDE", *baseline.loc["selected", ["nll", "hit1", "hit5"]], False),
        ("前缘平移 KDE", *baseline.loc["aligned_only", ["nll", "hit1", "hit5"]], False),
    ]
    return data


def regional_results():
    data = pd.read_csv(OUT.parent / "regional/simplified_region_summary.csv")
    assert set(zip(data["split"], data["budget"], data["days"])) == {
        ("evaluation", 1, 383), ("evaluation", 5, 383), ("extension", 1, 93), ("extension", 5, 93),
    }
    assert (data["logloss_lo"] <= data["logloss_delta"]).all()
    assert (data["logloss_delta"] <= data["logloss_hi"]).all()
    np.testing.assert_allclose(data["logloss_delta"], data["logloss_gamma"] - data["logloss_raw"])
    return data.set_index(["split", "budget"])


def style_axis(axis):
    axis.tick_params(axis="x", length=3, width=0.65, pad=4, labelsize=8)
    axis.tick_params(axis="y", length=0, pad=6)
    for side in ("left", "top", "right"):
        axis.spines[side].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=0.7)


def main():
    figure = plt.figure(figsize=(7.5, 3.4), facecolor="white")
    location = figure.add_axes([.174, .245, .251, .47])
    regional = figure.add_axes([.664, .245, .293, .47])
    for axis in (location, regional):
        style_axis(axis)
        axis.set_ylim(-.6, 3.58)

    figure.text(.032, .925, "同期定位强基线对照", fontproperties=BOLD, fontsize=12)
    figure.text(.032, .844, "主检验 · 139 起 C+D 级事件", fontsize=9, color=GRAY)
    figure.text(.565, .925, "区域发生概率校准", fontproperties=BOLD, fontsize=12)
    figure.text(.565, .844, "前1%和5%体积 · 主检验383日 · 顺延93日", fontsize=8.7, color=GRAY)
    figure.add_artist(Line2D([.547, .547], [.115, .962], transform=figure.transFigure, color=GRID, lw=.9))

    location.set_xlim(15.65, 17.82)
    location.xaxis.set_major_locator(FixedLocator([16, 16.5, 17, 17.5]))
    location.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    location.set_xlabel("三维落点密度负对数似然", labelpad=8, fontsize=9)
    location.set_yticks([])
    for y, (label, nll, hit1, hit5, final) in zip((3, 2, 1, 0), location_results(), strict=True):
        color = BLUE if final else GRAY
        emphasis = BOLD if final else MEDIUM
        location.text(-.045, y, label, transform=location.get_yaxis_transform(),
                      ha="right", va="center", fontproperties=emphasis, fontsize=8.6, color=color)
        location.plot(nll, y, "o", color=color, markerfacecolor=color if final else "white",
                      markeredgewidth=1.25, markersize=6 if final else 5.4, clip_on=False, zorder=3)
        location.annotate(f"{nll:.3f}", (nll, y), xytext=(6, 0), textcoords="offset points",
                          ha="left", va="center", color=color, fontsize=8.3, fontproperties=emphasis)
        ypos = figure.transFigure.inverted().transform(location.transData.transform((0, y)))[1]
        for x, hits in ((.460, hit1), (.512, hit5)):
            figure.text(x, ypos, str(int(hits)), ha="center", va="center",
                        color=color, fontsize=8.6, fontproperties=emphasis)
    figure.text(.486, .774, "体积命中数", ha="center", fontsize=7.9, color=GRAY)
    figure.text(.460, .731, "前1%", ha="center", fontsize=8, color=GRAY)
    figure.text(.512, .731, "前5%", ha="center", fontsize=8, color=GRAY)
    figure.text(.174, .075, "数值越低，落点分配越准确。", color=GRAY, fontsize=8.2)

    regional.set_xlim(-.070, .020)
    regional.xaxis.set_major_locator(FixedLocator([-.06, -.04, -.02, 0, .02]))
    regional.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if v else "0"))
    regional.axvline(0, linewidth=1.1, linestyle=(0, (3, 3)), color="#76838C", zorder=1)
    regional.set_yticks([])
    regional.set_xlabel("日发生概率对数损失差", labelpad=8, fontsize=9)
    data = regional_results()
    for split, budget, y in (("evaluation", 1, 3), ("evaluation", 5, 2),
                             ("extension", 1, .8), ("extension", 5, -.2)):
        row = data.loc[(split, budget)]
        marked = split == "evaluation"
        color = BLUE if marked else GRAY
        label = ("主检验" if marked else "顺延") + f"  {budget}%"
        regional.text(-.045, y, label, transform=regional.get_yaxis_transform(),
                      ha="right", va="center", fontproperties=BOLD if marked else MEDIUM,
                      fontsize=8.8, color=color)
        regional.errorbar(row.logloss_delta, y, xerr=[[row.logloss_delta - row.logloss_lo],
                                                     [row.logloss_hi - row.logloss_delta]],
                          color=color, fmt="o", mfc=color if marked else "white", mec=color, mew=1.15,
                          markersize=5.6, capsize=3, elinewidth=1.45, zorder=3)
    figure.text(.565, .075, "差值为在线 Gamma 更新减泊松直算。", color=GRAY, fontsize=8.1)
    figure.text(.565, .020, "负值为改善，横线为95%月块配对自助区间。", color=GRAY, fontsize=8.1)

    output = OUT / "同源对照与区域概率.png"
    figure.savefig(output, dpi=400, facecolor="white", metadata={"Title": "同期定位强基线与区域发生概率校准"})
    plt.close(figure)


if __name__ == "__main__":
    main()
