"""Render a paired target-workface case on the target's original XY grid."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ARMS = {
    "uniform": "均匀空间背景",
    "relative_m": "推进线 + 横向距离（米）",
    "relative_width": "推进线 + 横向面宽比例",
    "relative_width_engineering": "面宽比例 + 工程计数",
}


def configure_font():
    chinese_font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(chinese_font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=chinese_font).get_name(),
                         "axes.unicode_minus": False, "savefig.facecolor": "white"})


def draw(results):
    with np.load(results / "example_maps.npz", allow_pickle=False) as case:
        x, y = case["x_edges"], case["y_edges"]
        observed = case["observed_xy"]
        face = float(case["face_x"] if "face_x" in case else case["face_x_d2"])
        face_ends = case["face_y_bounds"] if "face_y_bounds" in case else (y[0], y[-1])
        date = str(case["date"])
        target = str(case["target"]) if "target" in case else "1208"
        fields = {name: case[f"{name}_xy"] for name in ARMS if f"{name}_xy" in case}
    if not fields:
        raise ValueError("No configured forecast masses in the target case archive")
    if "relative_width_engineering" in fields and "relative_width" in fields:
        if np.array_equal(fields["relative_width_engineering"], fields["relative_width"]):
            fields.pop("relative_width_engineering")
    for field in fields.values():
        if field.shape != (len(x) - 1, len(y) - 1) or not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError("Expected normalized masses on the target X,Y grid")
        np.testing.assert_allclose(field.sum(dtype=float), 1, atol=2e-6, rtol=0)
    upper = max(field.max() for field in fields.values())
    norm = LogNorm(vmin=upper / 140, vmax=upper)

    columns = min(3, len(fields)) if len(fields) <= 3 else 2
    rows = (len(fields) + columns - 1) // columns
    figure = plt.figure(figsize=(4.0 * columns + 1.0, 2.2 * rows + 1.6), layout="constrained")
    grid = figure.add_gridspec(rows + 1, columns + 1, width_ratios=([1] * columns) + [0.043],
                              height_ratios=([1] * rows) + [0.15])
    figure.suptitle(f"{target} 工作面  |  {date}  |  跨面 C+D 定位盲测", x=0.04, ha="left", fontsize=16)
    for index, (name, field) in enumerate(fields.items()):
        row, column = divmod(index, columns)
        axis = figure.add_subplot(grid[row, column])
        collection = axis.pcolormesh(x, y, field.T, shading="flat", norm=norm, cmap="magma", rasterized=True)
        if np.isfinite(face):
            axis.plot([face, face], face_ends, linestyle="--", linewidth=1.35, color="#c9d9ee")
        axis.scatter(observed[:, 0], observed[:, 1], s=32, facecolors="none",
                     edgecolors="#6df3ed", linewidth=1.4)
        axis.set_title(ARMS[name], loc="left", fontsize=11)
        axis.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal")
        axis.tick_params(labelsize=8, length=3)
        if row == rows - 1:
            axis.set_xlabel("目标面局部 X（m）", fontsize=9)
        if column == 0:
            axis.set_ylabel("目标面局部 Y（m）", fontsize=9)

    scale = figure.colorbar(collection, cax=figure.add_subplot(grid[:rows, columns]), extend="min",
                            format=LogFormatterMathtext())
    scale.set_label("给定发生 C+D 时落入各格的概率", fontsize=9)
    scale.ax.tick_params(labelsize=8)
    legend_axis = figure.add_subplot(grid[rows, :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=[
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#218b87",
               linestyle="none", label="目标面当天实测 C+D，仅用于评分"),
        Line2D([0], [0], color="#7085a2", linestyle="--", label="用于起报的推进线"),
    ], loc="center", ncol=2, frameon=False, fontsize=10)
    figure.savefig(results / "xy_transfer_comparison.png", dpi=180)
    plt.close(figure)


def draw_scores(results):
    summary = pd.read_csv(results / "summary.csv").set_index("model", verify_integrity=True)
    summary = summary.loc[[name for name in ARMS if name in summary.index]]
    by_model = np.arange(len(summary))
    if summary.events.nunique() != 1 or summary.test_days.nunique() != 1:
        raise ValueError("Comparison arms require identical date and event support")
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.5), layout="constrained", sharey=True)
    events, days, target = summary.events.iloc[0], summary.test_days.iloc[0], summary.site.iloc[0]
    figure.suptitle(f"{target} 跨面盲测评分  |  {days} 天 · {events} 条 C+D", x=0.04, ha="left", fontsize=16)
    axes[0].set_yticks(by_model, [ARMS[name] for name in summary.index], fontsize=9)
    metrics = (("mass_nll", "每震位置 NLL", "#185964", ".3f"),
               ("hit_5", "最高概率密度 5% 面积命中数", "#8d609c", ".0f"),
               ("count_nll", "逐日次数 NLL", "#9e5429", ".3f"))
    for axis, (key, description, color, digits) in zip(axes, metrics, strict=True):
        values = summary[key].to_numpy()
        spread = max(1.0 if key == "hit_5" else 0.08, values.max() - values.min())
        axis.set(xlim=(values.min() - 0.19 * spread, values.max() + 0.38 * spread), xlabel=description)
        axis.scatter(values, by_model, color=color, s=36, zorder=3)
        for value, offset in zip(values, by_model, strict=True):
            axis.annotate(format(value, digits), (value, offset), xytext=(6, 0), textcoords="offset points",
                          va="center", fontsize=9)
        axis.grid(axis="y", color="#e2e6e9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    figure.savefig(results / "transfer_scores.png", dpi=180)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    configure_font()
    draw(args.results)
    draw_scores(args.results)


if __name__ == "__main__":
    main()
