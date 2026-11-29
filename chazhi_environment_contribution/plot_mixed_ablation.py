"""Plot the paired workface-specific NLL gains for each environment group."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from plot_5000 import GROUP_LABELS, INK, MUTED, SITES


RESULTS = Path(__file__).resolve().parent / "results_mixed"
COMPARISONS = {"standalone": "单独加入", "last_in": "最后加入"}
ENDPOINTS = (
    ("空间消融复核.csv", "震源定位", "nats／事件"),
    ("次数单组与边际消融.csv", "日次数", "nats／日"),
)


def plot_panel(axis, records, comparison, title, cmap, norm, show_groups):
    comparison_data = records.loc[comparison]
    ordered = comparison_data.reindex(pd.MultiIndex.from_product([GROUP_LABELS, SITES]))
    values = ordered.nll_gain.to_numpy().reshape(len(GROUP_LABELS), len(SITES))
    heatmap = axis.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                             edgecolors="white", linewidth=1.2, shading="flat")
    axis.set_facecolor("#e5eaee")
    axis.invert_yaxis()
    axis.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=44)
    thresholds = [int(comparison_data.xs(site, level="site").threshold_j.iloc[0]) for site in SITES]
    site_labels = [f"{site} 工作面\n≥{energy:,} J" for site, energy in zip(SITES, thresholds, strict=True)]
    axis.set_xticks(np.arange(len(SITES)) + 0.5, labels=site_labels)
    axis.set_yticks(np.arange(len(GROUP_LABELS)) + 0.5, labels=list(GROUP_LABELS.values()))
    axis.tick_params(axis="x", labeltop=True, labelbottom=False, length=0, pad=7, labelsize=10, colors=MUTED)
    axis.tick_params(axis="y", labelleft=show_groups, length=0, pad=9, labelsize=11, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)

    for index, record in enumerate(ordered.itertuples()):
        row, column = divmod(index, len(SITES))
        score = record.nll_gain
        if pd.isna(score):
            text, color = "—", MUTED
        else:
            rounded = round(score, 4)
            score_text = f"{rounded:+.4f}".replace("-", "−") if rounded else "0.0000"
            clear_sign = record.gain_ci_low > 0 or record.gain_ci_high < 0
            marker = " *" if clear_sign else ""
            if getattr(record, "status", None) == "no_variable_predictors":
                marker = " †"
            text = score_text + marker
            color = "white" if abs(score) > 0.84 * norm.vmax else INK
        axis.text(column + 0.5, row + 0.5, text, ha="center", va="center", color=color, fontsize=11)
    return heatmap


def main():
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in available_fonts]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK})
    cmap = LinearSegmentedColormap.from_list("score_gain", ["#9e422b", "#e7b89f", "#f3f5f6", "#a5cedc", "#145878"])
    cmap.set_bad("#e5eaee")
    figure = plt.figure(figsize=(13.2, 8.7), facecolor="white")
    grid = figure.add_gridspec(2, 3, width_ratios=[1, 1, 0.041], left=0.174, right=0.924,
                              bottom=0.146, top=0.769, wspace=0.18, hspace=0.58)

    for row, (filename, endpoint, unit) in enumerate(ENDPOINTS):
        records = pd.read_csv(RESULTS / filename, dtype={"site": str})
        records = records.set_index(["comparison", "group", "site"], verify_integrity=True)
        limit = records.nll_gain.abs().max()
        norm = Normalize(-limit, limit)
        for column, (comparison, label) in enumerate(COMPARISONS.items()):
            axis = figure.add_subplot(grid[row, column])
            heatmap = plot_panel(axis, records, comparison, f"{endpoint}  ·  {label}", cmap, norm, column == 0)
        color_axis = figure.add_subplot(grid[row, 2])
        bar = figure.colorbar(heatmap, cax=color_axis, ticks=MaxNLocator(nbins=5, symmetric=True),
                              format=FormatStrFormatter("%.2f"))
        bar.outline.set_visible(False)
        color_axis.set_title(unit, fontsize=9, color=MUTED, pad=9)
        color_axis.tick_params(length=0, labelsize=9, colors=MUTED)

    figure.text(0.049, 0.937, "五类环境信息的逐项预测增益", fontsize=25, fontweight="bold")
    figure.text(0.05, 0.890, "次日预测留后测试   |   NLL 增益为正表示评分改善", fontsize=12, color=MUTED)
    figure.add_artist(Line2D([0.05, 0.938], [0.116, 0.116], transform=figure.transFigure, color="#e3e9ed"))
    figure.text(0.05, 0.082, "单独加入比较基线与仅加该组的模型。最后加入比较其余各组与全量模型。",
                fontsize=10, color=MUTED)
    figure.text(0.05, 0.045, "*  95% 时间区块区间不含零     —  次数模型中该组不适用     †  训练期可用的变动预测量为 0 列",
                fontsize=10, color=MUTED)
    output = RESULTS / "环境信息逐项帮助.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
