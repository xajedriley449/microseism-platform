"""Render the count and energy fields of held-out daily forecasts in three views."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, ScalarFormatter


ROOT = Path(__file__).resolve().parent / "energy_experiment"
SITES = ("6306", "1208", "7303", "7304")
VIEWS = (("xy", 0, 1, 2), ("xz", 0, 2, 1), ("yz", 1, 2, 0))
CAPTIONS = ("预计次数（次／格）", "条件能量中位数（kJ）", "预计总能量（kJ／格）")
PALETTES = (
    ("#f1f8f7", "#add4d3", "#599f9f", "#236d73", "#173e4e"),
    ("#fff5de", "#f7c77d", "#db8e4e", "#a55231", "#673029"),
    ("#f6eff8", "#d9c4e1", "#b088bd", "#7f5c91", "#49355d"),
)
INK, MUTED, FRAME, LOW_SUPPORT = "#152636", "#495c6c", "#d2dce4", "#e5eaf0"
SUPPORT = 0.90


def supported_cells(counts):
    ordered = np.sort(counts.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    if cumulative[-1] == 0:
        return np.zeros(counts.shape, dtype=bool)
    stop = np.searchsorted(cumulative, SUPPORT * cumulative[-1], side="left")
    return counts >= ordered[stop]


def projected_fields(grid, counts, energy, threshold):
    fields = []
    for projection, _, _, drop in VIEWS:
        expected_count = counts.sum(axis=drop, dtype=float)
        expected_energy = energy.sum(axis=drop, dtype=float) / 1000
        median_energy = np.asarray(grid[f"conditional_median_j_{projection}"], dtype=float) / 1000
        if median_energy.shape != expected_count.shape:
            raise ValueError(f"Wrong dimensions for the {projection.upper()} conditional median")
        supported = supported_cells(expected_count)
        if not np.isfinite(median_energy[supported]).all() or np.any(median_energy[supported] < threshold / 1000 - 1e-6):
            raise ValueError(f"Invalid {projection.upper()} conditional median on supported cells")
        fields.append((expected_count, np.where(supported, median_energy, np.nan), expected_energy))
    return fields


def scales(fields, threshold):
    count_max = max(values[0].max() for values in fields)
    energy_max = max(values[2].max() for values in fields)
    medians = np.concatenate([values[1][np.isfinite(values[1])] for values in fields])
    median_min = float(medians.min()) if len(medians) else threshold / 1000
    median_max = float(medians.max()) if len(medians) else median_min
    if median_max - median_min < 0.02 * median_max:
        median_max = median_min * 1.04
    return (PowerNorm(0.55, vmin=0, vmax=count_max or 1), Normalize(median_min, median_max),
            PowerNorm(0.55, vmin=0, vmax=energy_max or 1))


def map_panel(axis, panel, horizontal, vertical, x_name, y_name, cmap, norm, observed, show_y):
    mesh = axis.pcolormesh(horizontal, vertical, np.ma.masked_invalid(panel.T), cmap=cmap, norm=norm, shading="flat")
    if len(observed):
        marks = axis.scatter(observed[:, 0], observed[:, 1], color=INK, marker="x", s=21, linewidths=0.95, zorder=3)
        marks.set_path_effects([path_effects.withStroke(linewidth=2.6, foreground="white")])
    axis.set_xlim(horizontal[0], horizontal[-1])
    axis.set_ylim(vertical[0], vertical[-1])
    axis.set_xlabel(f"{x_name}（m）", fontsize=10, color=MUTED, labelpad=2)
    if show_y:
        axis.set_ylabel(f"{y_name}（m）", fontsize=10, color=MUTED, labelpad=3)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    axis.tick_params(axis="x", colors=MUTED, length=2, pad=3, labelsize=9)
    axis.tick_params(axis="y", left=show_y, labelleft=show_y, colors=MUTED, length=2, pad=3, labelsize=9)
    for spine in axis.spines.values():
        spine.set_color(FRAME)
    return mesh


def render(source, output):
    with np.load(source, allow_pickle=False) as grid:
        site, date = (str(grid[key].item()) for key in ("site", "date"))
        threshold = float(grid["threshold_j"].item())
        edges = [np.asarray(grid[f"{axis}_edges"], dtype=float) for axis in "xyz"]
        counts = grid["expected_count_xyz"]
        energy = grid["expected_energy_j_xyz"]
        observed = np.asarray(grid["observed_xyz"], dtype=float).reshape(-1, 3)
        shape = tuple(len(axis) - 1 for axis in edges)
        if any(values.shape != shape or not np.isfinite(values).all() or np.any(values < 0) for values in (counts, energy)):
            raise ValueError(f"{site} has invalid count or energy values for grid {shape}")
        fields = projected_fields(grid, counts, energy, threshold)

    protocol_file = source.with_name("protocol.json")
    protocol = json.loads(protocol_file.read_text(encoding="utf-8")) if protocol_file.is_file() else {}
    static_mark = protocol.get("selected_model") == "static"
    static_median = None
    if static_mark and counts.sum() > 0:
        supported_medians = np.concatenate([values[1][np.isfinite(values[1])] for values in fields])
        static_median = float(supported_medians.mean())
        np.testing.assert_allclose(supported_medians, static_median, rtol=0, atol=1e-4)

    # Use one display scale per quantity across all projections of this forecast.
    cmaps = [LinearSegmentedColormap.from_list(caption, palette) for caption, palette in zip(CAPTIONS, PALETTES, strict=True)]
    norms = list(scales(fields, threshold))
    if static_median is not None:
        cmaps[1] = LinearSegmentedColormap.from_list("constant_mark", ["#e8ad69", "#e8ad69"])
        norms[1] = Normalize(0.98 * static_median, 1.02 * static_median)
    for cmap in cmaps:
        cmap.set_bad(LOW_SUPPORT)
    row_heights = [np.clip(np.ptp(edges[y]) / np.ptp(edges[x]), 0.46, 0.92) for _, x, y, _ in VIEWS]
    figure = plt.figure(figsize=(14.4, 10.2), facecolor="white")
    layout = figure.add_gridspec(4, 3, left=0.116, right=0.960, bottom=0.131, top=0.773,
                                 height_ratios=[0.057, *row_heights], hspace=0.51, wspace=0.16)

    meshes = []
    for row, (projection, x, y, _) in enumerate(VIEWS, start=1):
        meshes.clear()
        for col, (panel, cmap, norm) in enumerate(zip(fields[row - 1], cmaps, norms, strict=True)):
            axis = figure.add_subplot(layout[row, col])
            mesh = map_panel(axis, panel, edges[x], edges[y], "XYZ"[x], "XYZ"[y], cmap, norm,
                             observed[:, [x, y]], show_y=(col == 0))
            meshes.append(mesh)
        bbox = layout[row, 0].get_position(figure)
        figure.text(0.041, 0.5 * (bbox.y0 + bbox.y1), projection.upper(),
                    fontsize=13, fontweight="bold", va="center")

    for col, (caption, mesh) in enumerate(zip(CAPTIONS, meshes, strict=True)):
        cax = figure.add_subplot(layout[0, col])
        cax.set_title(caption, color=INK, fontsize=15, fontweight="bold", pad=10)
        if col == 1 and static_median is not None:
            ticks, fmt = [static_median], FormatStrFormatter("%.2f")
        else:
            ticks = MaxNLocator(nbins=4)
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-2, 3))
        bar = figure.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks, format=fmt)
        bar.outline.set_visible(False)
        cax.tick_params(length=2, colors=MUTED, labelsize=9, pad=2)

    figure.text(0.045, 0.944, f"{site} 工作面次日次数与能量预测", fontsize=25, fontweight="bold")
    subtitle = f"目标日 {date}（北京时间）   |   能量 ≥{threshold:,.0f} J 的目录事件"
    if static_mark:
        subtitle += "   |   条件能量采用该工作面训练期统一分布"
    figure.text(0.046, 0.902, subtitle, fontsize=12, color=MUTED)
    figure.text(0.046, 0.862, f"全域预计 {counts.sum(dtype=float):.2f} 次   |   预计总能量 {energy.sum(dtype=float)/1000:,.1f} kJ"
                f"   |   目录实测 {len(observed)} 次", fontsize=12, color=INK)
    divider = Line2D([0.046, 0.96], [0.069, 0.069], transform=figure.transFigure, color=FRAME)
    figure.add_artist(divider)
    figure.text(0.046, 0.035, f"× 为目标日的目录事件。灰色为低预计次数投影格。中位数着色区覆盖各投影至少 {SUPPORT:.0%} 的预计次数。",
                fontsize=10, color=MUTED)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SITES, default=SITES)
    args = parser.parse_args()
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "text.color": INK})
    output_folder = ROOT / "figures"
    for site in args.only:
        source = ROOT / site / "forecast_grid.npz"
        if not source.exists():
            parser.error(f"Missing forecast grid at {source}")
        output_folder.mkdir(exist_ok=True)
        output = output_folder / f"{site}_次数与强度.png"
        render(source, output)
        print(output)


if __name__ == "__main__":
    main()
