"""Plot held-out conditional energy grades on the same spatial forecast grid."""

import argparse
import json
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

from plot_energy_fields import FRAME, INK, LOW_SUPPORT, MUTED, SITES, SUPPORT, VIEWS, map_panel, supported_cells


ROOT = Path(__file__).resolve().parent / "energy_grade_experiment"
VIEW_TITLES = {"xz": "XZ 纵剖面", "xy": "XY 平面", "yz": "YZ 剖面"}
LABEL_DIRECTIONS = ((1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0))
MODEL_NAMES = {
    "fixed_median": "训练期中位数",
    "recent9_median": "前 9 日收缩中位数",
    "recent30_median": "前 30 日收缩中位数",
    "history_ridge": "历史信息岭回归",
    "position_ridge": "位置与历史信息岭回归",
    "environment_ridge": "环境信息岭回归",
    "environment_forest": "环境信息随机森林",
    "supported_local": "按训练期空间覆盖收缩的局部模型",
}


def read_forecast(source):
    with np.load(source, allow_pickle=False) as archive:
        site, date = (str(archive[key].item()) for key in ("site", "date"))
        threshold = float(archive["threshold_j"].item())
        edges = [np.asarray(archive[f"{axis}_edges"], dtype=float) for axis in "xyz"]
        shape = tuple(len(axis) - 1 for axis in edges)
        counts = np.asarray(archive["expected_count_xyz"], dtype=float)
        grades = np.asarray(archive["grade_xyz"], dtype=float)
        observed = np.asarray(archive["observed_xyz"], dtype=float).reshape(-1, 3)
        observed_grade = np.asarray(archive["observed_grade"], dtype=float).reshape(-1)
        if counts.shape != shape or grades.shape != shape or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f"{site}: invalid three-dimensional count or grade array")
        if len(observed) != len(observed_grade) or not np.isfinite(observed).all() or not np.isfinite(observed_grade).all():
            raise ValueError(f"{site}: observed coordinates and grades must align")
        if not np.isfinite(grades[counts > 0]).all():
            raise ValueError(f"{site}: non-finite grade at positive expected count")

        mass = np.multiply(counts, grades, where=counts > 0, out=np.zeros_like(counts))
        projected = {}
        for view, x, y, omitted in VIEWS:
            count = counts.sum(axis=omitted)
            active = supported_cells(count)
            grade = np.asarray(archive[f"grade_{view}"], dtype=float)
            if grade.shape != count.shape:
                raise ValueError(f"{site}: wrong shape for grade_{view}")
            np.testing.assert_allclose(grade[active], mass.sum(axis=omitted)[active] / count[active], rtol=0, atol=1e-5)
            if np.any(grade[active] < np.log10(threshold) - 1e-5):
                raise ValueError(f"{site}: projected grades are below the target energy threshold")
            projected[view] = (x, y, np.where(active, grade, np.nan), count)
    return site, date, threshold, edges, projected, observed, observed_grade, counts.sum()


def place_grade_labels(axis, observed, grades):
    """Place point labels with an offset and leader line in the main XZ view."""
    if not len(grades):
        return
    renderer = axis.figure.canvas.get_renderer()
    frame = axis.get_window_extent(renderer)
    points = axis.transData.transform(observed)
    placed = []
    order = np.lexsort((observed[:, 1], observed[:, 0]))
    for i in order:
        point = observed[i]
        label = axis.annotate(
            f"{grades[i]:.2f}", xy=point, xytext=(0, 0), textcoords="offset points",
            fontsize=8, color=INK, zorder=5, annotation_clip=False,
            bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": FRAME, "lw": 0.55, "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.65, "shrinkA": 0, "shrinkB": 2},
        )
        options = []
        for distance in (7, 16, 27, 41, 57, 76):
            for dx, dy in LABEL_DIRECTIONS:
                position = (dx * distance, dy * distance)
                label.set_position(position)
                label.set_ha("right" if dx < 0 else "left" if dx > 0 else "center")
                label.set_va("top" if dy < 0 else "bottom" if dy > 0 else "center")
                label.update_positions(renderer)
                label.update_bbox_position_size(renderer)
                box = label.get_bbox_patch().get_window_extent(renderer)
                outside = not frame.contains(box.x0, box.y0) or not frame.contains(box.x1, box.y1)
                overlap = sum(box.overlaps(previous) for previous in placed)
                covers_point = ((points[:, 0] > box.x0) & (points[:, 0] < box.x1)
                                & (points[:, 1] > box.y0) & (points[:, 1] < box.y1)).sum()
                cost = 500 * outside + 100 * overlap + 25 * covers_point + distance
                options.append((cost, position, label.get_ha(), label.get_va(), box))
            if any(option[0] == distance for option in options[-len(LABEL_DIRECTIONS):]):
                break
        _, position, ha, va, box = min(options, key=lambda option: option[0])
        label.set_position(position)
        label.set_ha(ha)
        label.set_va(va)
        placed.append(box)


def render(forecast, output):
    site, date, threshold, edges, projected, observed, labels, total_count = forecast
    displayed = np.concatenate([field[np.isfinite(field)] for _, _, field, _ in projected.values()])
    if not len(displayed):
        displayed = np.array([np.log10(threshold)])
    grade_min, grade_max = displayed.min(), displayed.max()
    constant = grade_max - grade_min < 1e-5
    if constant:
        cmap = LinearSegmentedColormap.from_list("uniform_grade", ["#da9257", "#da9257"])
        norm = Normalize(grade_min - 0.05, grade_max + 0.05)
        ticks = [grade_min]
    else:
        cmap = LinearSegmentedColormap.from_list("forecast_grade", ["#fff4da", "#f0c47c", "#d58a55", "#9c523e", "#5f2f33"])
        norm = Normalize(grade_min, grade_max)
        ticks = MaxNLocator(nbins=6)
    cmap.set_bad(LOW_SUPPORT)

    figure = plt.figure(figsize=(13.4, 9.2), facecolor="white")
    layout = figure.add_gridspec(3, 2, left=0.108, right=0.944, bottom=0.144, top=0.771,
                                 height_ratios=[0.045, 1.20, 0.91], hspace=0.48, wspace=0.21)
    for view, spec in (("xz", layout[1, :]), ("xy", layout[2, 0]), ("yz", layout[2, 1])):
        axis = figure.add_subplot(spec)
        x, y, field, _ = projected[view]
        mesh = map_panel(axis, field, edges[x], edges[y], "XYZ"[x], "XYZ"[y], cmap, norm, observed[:, [x, y]], show_y=True)
        axis.set_title(VIEW_TITLES[view], loc="left", fontsize=14 if view == "xz" else 12,
                       fontweight="bold", pad=8)
        if view == "xz":
            main_axis = axis
            grade_mesh = mesh
            main_observed = observed[:, [x, y]]

    cax = figure.add_subplot(layout[0, :])
    cax.set_title(r"预测条件能级  $\log_{10}(E/1\,\mathrm{J})$", fontsize=13, fontweight="bold", pad=8)
    bar = figure.colorbar(grade_mesh, cax=cax, orientation="horizontal", ticks=ticks, format=FormatStrFormatter("%.2f"))
    bar.outline.set_visible(False)
    cax.tick_params(length=2, colors=MUTED, labelsize=9, pad=2)

    figure.text(0.048, 0.941, f"{site} 工作面次日能级预测", fontsize=25, fontweight="bold")
    figure.text(0.049, 0.894, f"目标日 {date}（北京时间）   |   能量 ≥{threshold:,.0f} J 的目录事件", fontsize=12, color=MUTED)
    summary = f"全域预计 {total_count:.2f} 次   |   目录实测 {len(observed)} 次"
    if constant and total_count > 0:
        summary += f"   |   各位置采用同一条件能级 {grade_min:.2f}"
    if site == "1208" and total_count > 0:
        _, _, xz_grade, xz_count = projected["xz"]
        peak = np.unravel_index(np.nanargmax(xz_grade), xz_grade.shape)
        summary += f"   |   XZ 最高预测能级格预计 {xz_count[peak]:.4f} 次"
    figure.text(0.049, 0.852, summary, fontsize=12, color=INK)
    figure.add_artist(Line2D([0.049, 0.944], [0.10, 0.10], transform=figure.transFigure, color=FRAME))
    figure.text(0.049, 0.066, "× 为目标日实测事件，XZ 标注为实测能级。投影能级按预计事件次数加权。", fontsize=10, color=MUTED)
    figure.text(0.049, 0.037, f"灰色为低预计次数投影格。着色区覆盖各投影至少 {SUPPORT:.0%} 的预计次数。", fontsize=10, color=MUTED)
    figure.canvas.draw()
    place_grade_labels(main_axis, main_observed, labels)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def plot_event_comparison(output):
    figure, axes = plt.subplots(2, 2, sharey=True, figsize=(13.2, 8.0), facecolor="white")
    figure.subplots_adjust(left=0.095, right=0.960, top=0.762, bottom=0.135, wspace=0.21, hspace=0.55)
    observed_color, prediction_color = "#17587a", "#a75130"
    for axis, site in zip(axes.flat, SITES, strict=True):
        folder = ROOT / site
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        model = protocol["selected_model"]
        data = pd.read_csv(folder / "留后逐震能级.csv")
        records = data[data.model.eq(model)].sort_values(["day", "event_on_day"])
        if records.empty or records.duplicated(["day", "event_on_day"]).any():
            raise ValueError(f"{site}: no unique ordered held-out events for {model}")
        observed = records.actual_grade.to_numpy()
        predicted = records.predicted_grade.to_numpy()
        mae = np.abs(observed - predicted).mean()
        np.testing.assert_allclose(np.abs(observed - predicted), records.absolute_grade_error, atol=1e-7)
        index = np.arange(1, len(records) + 1)
        axis.vlines(index, observed, predicted, color="#cad8df", lw=0.72, alpha=0.78, zorder=2)
        axis.plot(index, predicted, color=prediction_color, lw=1.35, zorder=3)
        axis.scatter(index, observed, color=observed_color, s=11, alpha=0.9, linewidths=0, zorder=4)
        tick_step = 20
        axis.set_xticks([1, *range(tick_step, len(records) + 1, tick_step)])
        axis.set_xlim(-2, len(records) + 3)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e5eaef", lw=0.8)
        axis.tick_params(length=2, pad=3, colors=MUTED, labelsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(FRAME)
        axis.set_title(f"{site} 工作面", loc="left", fontsize=15, fontweight="bold", pad=25)
        axis.set_title(f"≥{protocol['threshold_j']:,} J  ·  {len(records)} 件", loc="right", fontsize=10, color=MUTED, pad=25)
        axis.text(0, 1.032, f"{MODEL_NAMES[model]}  ·  MAE {mae:.3f}", transform=axis.transAxes, color=MUTED, fontsize=10)

    figure.text(0.043, 0.938, "四个工作面留后逐震能级对照", fontsize=25, fontweight="bold")
    figure.text(0.044, 0.892, "按目标日和日内事件顺序排列，四面纵轴同尺度", fontsize=12, color=MUTED)
    figure.legend(handles=[Line2D([0], [0], color=observed_color, marker="o", linestyle="none", markersize=4, label="实测能级"),
                           Line2D([0], [0], color=prediction_color, linewidth=1.5, label="验证期选定模型的预测能级")],
                  loc="upper right", bbox_to_anchor=(0.967, 0.922), frameon=False, ncol=2, fontsize=10)
    figure.supylabel(r"能级 $\log_{10}(E/1\,\mathrm{J})$", x=0.041, y=0.452, fontsize=12)
    figure.supxlabel("留后事件序号", x=0.528, y=0.065, fontsize=11)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SITES, default=SITES)
    options = parser.parse_args()
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK})
    output_folder = ROOT / "figures"
    for site in options.only:
        source = ROOT / site / "forecast_grade.npz"
        if not source.is_file():
            parser.error(f"Missing forecast grid at {source}")
        output_folder.mkdir(exist_ok=True)
        output = output_folder / f"{site}_能级预测.png"
        render(read_forecast(source), output)
        print(output)
    if set(options.only) == set(SITES):
        output = output_folder / "四面留后能级实测与预测.png"
        plot_event_comparison(output)
        print(output)


if __name__ == "__main__":
    main()
