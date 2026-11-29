"""Render an issued forecast from its JSON metadata and NPZ probability grid."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter


def configure_style():
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    yahei = windows_fonts / "msyh.ttc"
    if yahei.exists():
        font_manager.fontManager.addfont(yahei)
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next(
        (font for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if font in available),
        None,
    )
    plt.rcParams.update({
        "font.family": chinese_font or "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#223449",
        "text.color": "#15283e",
        "xtick.color": "#405167",
        "ytick.color": "#405167",
    })
    return bool(chinese_font)


def probability_bars(ax, labels, probabilities, title, color):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(labels),) or np.any(~np.isfinite(probabilities)):
        raise ValueError(f"Invalid probability values for {title}")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"Probabilities outside [0, 1] for {title}")
    bars = ax.bar(labels, probabilities, width=0.6, color=color, zorder=3)
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in probabilities], padding=4)
    ax.set_ylim(0, min(1.12, max(0.05, probabilities.max() * 1.25)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", color="#dce3eb", linewidth=0.7)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")


def spatial_panel(ax, x_edges, vertical_edges, probabilities, axis, title, unit, norm):
    image = ax.pcolormesh(
        x_edges, vertical_edges, np.ma.masked_less_equal(probabilities.T, 0),
        cmap="magma", norm=norm, shading="flat",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#f3f5f7")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(f"X ({unit})")
    ax.set_ylabel(f"{axis} ({unit})")
    for coordinate_axis in (ax.xaxis, ax.yaxis):
        coordinate_axis.set_major_locator(MaxNLocator(nbins=5))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        coordinate_axis.set_major_formatter(formatter)
    return image


def render(case_prefix, output):
    with case_prefix.with_suffix(".json").open(encoding="utf-8-sig") as source:
        case = json.load(source)
    with np.load(case_prefix.with_suffix(".npz")) as grid:
        p_xyz = grid["p_xyz"]
        x_edges, y_edges, z_edges = (grid[f"{axis}_edges_m"] for axis in "xyz")
    if not np.isclose(p_xyz.sum(), 1.0) or np.any(~np.isfinite(p_xyz) | (p_xyz < 0)):
        raise ValueError("p_xyz must contain nonnegative cell masses that sum to one")
    xy, xz = p_xyz.sum(axis=2), p_xyz.sum(axis=1)
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=max(xy.max(), xz.max()))

    chinese = configure_style()
    issue = datetime.fromisoformat(case["issue_at"]).strftime("%Y-%m-%d %H:%M")
    threshold_labels = [f"≥{int(band['lower_j']):,}" for band in case["energy_bands"]]
    time_labels = [label.replace(":00", "") for label in case["time_bins_beijing"]]
    unit = "米" if chinese else "m"
    if chinese:
        mode = "历史回放" if "replay" in case["mode"] else "前瞻研究预测"
        title = f"工作面 {case['site']}  |  {mode}"
        subtitle = (f"北京时间 {issue} 起报，未来 24 小时   |   "
                    f"目标事件 {threshold_labels[0]} J，预计 {case['mu_cd']:.2f} 次")
        map_titles = ("平面位置 · XY 投影", "剖面位置 · XZ 投影")
        map_legend = "给定发生目标事件，投影单格概率"
        time_title, energy_title = "分时段至少一震的概率", "全天至少一震达到能量阈值的概率"
        time_axis, energy_axis = "时段（北京时间）", "能量阈值（J）"
    else:
        mode = "Historical replay" if "replay" in case["mode"] else "Prospective research forecast"
        title = f"Workface {case['site']}  |  {mode}"
        subtitle = (f"Issued {issue} China Standard Time for the next 24 h   |   "
                    f"Expected events {threshold_labels[0]} J: {case['mu_cd']:.2f}")
        map_titles = ("Plan view · XY projection", "Section view · XZ projection")
        map_legend = "Projected cell probability given a target event"
        time_title = "Probability of at least one event by time window"
        energy_title = "Daily probability of at least one event meeting threshold"
        time_axis, energy_axis = "Time window (China Standard Time)", "Energy threshold (J)"

    figure, axes = plt.subplots(
        2, 2, figsize=(12.0, 6.45), layout="constrained", height_ratios=(0.95, 1),
    )
    figure.suptitle(f"{title}\n{subtitle}", fontsize=14, fontweight="bold", ha="left", x=0.025)
    spatial_panel(axes[0, 0], x_edges, y_edges, xy, "Y", map_titles[0], unit, norm)
    image = spatial_panel(axes[0, 1], x_edges, z_edges, xz, "Z", map_titles[1], unit, norm)
    colorbar = figure.colorbar(image, ax=axes[0, :], fraction=0.025, pad=0.02, shrink=0.85)
    colorbar.set_label(map_legend)
    colorbar.locator = MaxNLocator(nbins=5)
    colorbar.formatter = PercentFormatter(xmax=1)
    colorbar.update_ticks()

    forecast = case["forecast"]
    probability_bars(axes[1, 0], time_labels, forecast["time_p_at_least_one"], time_title, "#376f95")
    probability_bars(axes[1, 1], threshold_labels, forecast["energy_p_day_has_exceedance"], energy_title, "#b65f44")
    axes[1, 0].set_xlabel(time_axis)
    axes[1, 1].set_xlabel(energy_axis)
    figure.savefig(output, dpi=155, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_prefix", type=Path, help="Path to the JSON/NPZ pair without extension")
    parser.add_argument("--output", type=Path, help="PNG path, defaults to the same directory as the case")
    args = parser.parse_args()
    render(args.case_prefix, args.output or args.case_prefix.with_suffix(".png"))


if __name__ == "__main__":
    main()
