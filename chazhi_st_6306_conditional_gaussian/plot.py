"""Render full-grid case projections and strict holdout scores."""

from argparse import ArgumentParser
import json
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
MODELS = {
    "fixed_gaussian": "固定高斯",
    "refit_gaussian": "训练期统一调整高斯",
    "adaptive_gaussian": "条件高斯",
    "fixed_residual": "固定高斯 + 空间修正",
    "refit_residual": "统一调整高斯 + 空间修正",
    "adaptive_residual": "条件高斯 + 空间修正",
    "gru_mean": "等容量时序均值对照",
    "gru": "有序 GRU + 空间修正",
    "tcn": "有序因果卷积 + 空间修正",
}
MAPS = ("fixed_gaussian", "adaptive_gaussian", "fixed_residual", "adaptive_residual", "gru_mean", "gru")


def configure_font():
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "axes.unicode_minus": False, "savefig.facecolor": "white"})


def draw_maps(results, plane):
    transverse_axis = 1 if plane == "xy" else 2
    transverse_label = "局部 Y（m）" if plane == "xy" else "目录高程 Z（m）"
    transverse_key = "y_edges" if plane == "xy" else "z_edges"
    with np.load(results / "example_maps.npz", allow_pickle=False) as case:
        x, y = case["x_edges"], case[transverse_key]
        observed = case["observed_xyz"]
        face, date = float(case["face_x_d2"]), str(case["date"])
        fields = {name: case[f"{name}_{plane}"] for name in MAPS}
    for field in fields.values():
        if field.shape != (len(y) - 1, len(x) - 1):
            raise ValueError(f"Unexpected {plane.upper()} case projection shape in archive")
        np.testing.assert_allclose(field.sum(dtype=float), 1, atol=1e-6, rtol=0)
    upper = max(field.max() for field in fields.values())
    scale = LogNorm(vmin=upper / 300, vmax=upper)

    figure = plt.figure(figsize=(13.8, 6.0), layout="constrained")
    grid = figure.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.045], height_ratios=[1, 1, 0.15])
    figure.suptitle(f"6306  |  {date}  |  仅用工程资料的 C+D 空间预测", x=0.04, y=0.985, ha="left", fontsize=17)
    for index, (name, field) in enumerate(fields.items()):
        row, column = divmod(index, 3)
        axis = figure.add_subplot(grid[row, column])
        collection = axis.pcolormesh(x, y, field, shading="flat", norm=scale, cmap="magma", rasterized=True)
        if np.isfinite(face):
            axis.axvline(face, linestyle="--", linewidth=1.2, color="#a4c6e4")
        axis.scatter(observed[:, 0], observed[:, transverse_axis], s=35, facecolors="none",
                     edgecolors="#6df3ed", linewidth=1.4)
        axis.set_title(MODELS[name], loc="left", fontsize=11)
        axis.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal")
        axis.tick_params(labelsize=8, length=3)
        if row == 1:
            axis.set_xlabel("工作面局部 X（m）", fontsize=9)
        if column == 0:
            axis.set_ylabel(transverse_label, fontsize=9)
    colorbar = figure.colorbar(collection, cax=figure.add_subplot(grid[:2, 3]), extend="min",
                               format=LogFormatterMathtext())
    colorbar.set_label(f"给定发生 C+D 时的 {plane.upper()} 格概率", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    legend_axis = figure.add_subplot(grid[2, :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=[
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor="#218b87",
               linestyle="none", label="当日实测 C+D（仅用于评分）"),
        Line2D([0], [0], color="#527996", linestyle="--", label="起报前两日推进线"),
    ], loc="center", ncol=2, frameon=False, fontsize=10)
    name = "spatial_comparison.png" if plane == "xz" else "spatial_comparison_xy.png"
    figure.savefig(results / name, dpi=175)
    plt.close(figure)


def draw_scores(results):
    summary = pd.read_csv(results / "summary.csv")
    lock = json.loads((results / "validation_lock.json").read_text(encoding="utf-8"))
    selected = summary.loc[summary.split.eq("evaluation")].set_index("model", verify_integrity=True)
    order = [name for name in MODELS if name in selected.index]
    selected = selected.loc[order]
    if selected.events.nunique() != 1:
        raise ValueError("Model rankings require the same number of held-out C+D events")
    denominator = int(selected.events.iloc[0])
    locations = np.arange(len(selected))
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.7, 5.2), sharey=True, layout="constrained")
    figure.suptitle(f"6306 严格留后期  |  {denominator} 条 C+D", x=0.04, ha="left", fontsize=16)
    chosen = order.index(lock["declared_choice"])
    left.set_yticks(locations, [MODELS[name] for name in order], fontsize=9)
    left.invert_yaxis()
    values = selected.mass_nll.to_numpy()
    span = max(0.3, values.max() - values.min())
    left.set_xlim(values.min() - 0.13 * span, values.max() + 0.26 * span)
    left.scatter(values, locations, s=36, color="#176368", zorder=3)
    for value, row in zip(values, locations, strict=True):
        left.annotate(f"{value:.3f}", (value, row), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    left.set_xlabel("每震位置 NLL（越低越好）", fontsize=10)
    right.scatter(selected.hit_1, locations, s=30, color="#9770ad", zorder=3, label="1% 体积")
    right.scatter(selected.hit_2p5, locations, s=30, color="#19666a", zorder=3, label="2.5% 体积")
    for value_1, value_2p5, row in zip(selected.hit_1, selected.hit_2p5, locations, strict=True):
        for value in (value_1, value_2p5):
            right.annotate(str(value), (value, row), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    right.set_xlim(0, denominator + 7)
    right.set_xlabel("最高概率密度体积内的命中条数", fontsize=10)
    right.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, frameon=False, fontsize=9)
    for axis in (left, right):
        axis.axhspan(chosen - 0.33, chosen + 0.33, color="#e4f1ef", zorder=0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5ea", linewidth=0.8)
        axis.tick_params(length=0, pad=6)
        for spine in axis.spines.values():
            spine.set_visible(False)
    left.set_title("浅绿底为验证期选定方案", loc="left", fontsize=9, color="#43635d")
    figure.savefig(results / "score_comparison.png", dpi=175)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results_exact")
    args = parser.parse_args()
    configure_font()
    for plane in ("xy", "xz"):
        draw_maps(args.results, plane)
    draw_scores(args.results)


if __name__ == "__main__":
    main()
