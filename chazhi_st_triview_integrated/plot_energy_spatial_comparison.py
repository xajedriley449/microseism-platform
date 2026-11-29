"""Compare energy allocations on native-grid projections at one forecast total."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter


ROOT = Path(__file__).resolve().parent / "energy_spatial_comparison"
SITES = ("6306", "1208")
VIEWS = (("xz", "x", "z"), ("xy", "x", "y"), ("yz", "y", "z"))
MODELS = ("count_share", "energy_head_full", "energy_head_selected")
TITLES = {"count_share": "按次数分摊", "energy_head_full": "能量头（校正系数 1）",
          "energy_head_selected": "验证选定的能量头", "difference": "能量头（系数 1）减按次数分摊"}
MODE_LABELS = {"raw": "原始能量权重", "limited_tail": "限制上尾的能量权重", "count_share": "按次数分摊"}
INK, MUTED, BORDER = "#142737", "#4a5c6b", "#d1dce4"
MASS_CMAP = LinearSegmentedColormap.from_list("energy_mass", ["#f2f8f9", "#b8dadd", "#67a7ab", "#326b7b", "#162e46"])
DIFF_CMAP = LinearSegmentedColormap.from_list("energy_change", ["#a04731", "#eab89f", "#f5f6f7", "#a3cad8", "#156284"])


def read_site(site):
    folder = ROOT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8-sig"))
    with np.load(folder / "example_projections.npz", allow_pickle=False) as archive:
        date = str(archive["date"].item())
        total = float(archive["predicted_day_total_j"].item())
        coords = np.asarray(archive["observed_xyz"], dtype=float).reshape(-1, 3)
        energy = np.asarray(archive["observed_j"], dtype=float).reshape(-1)
        if str(archive["site"].item()) != site or len(coords) != len(energy) or not np.isfinite(total) or total < 0:
            raise ValueError(f"{site}: invalid site, total energy or observation arrays")
        if protocol.get("example_date", date) != date:
            raise ValueError(f"{site}: protocol and example forecasts have different dates")
        edges = {axis: np.asarray(archive[f"{axis}_edges"], dtype=float) for axis in "xyz"}
        panels = {}
        for view, x, y in VIEWS:
            shape = (len(edges[y]) - 1, len(edges[x]) - 1)
            for arm in MODELS:
                panel = np.asarray(archive[f"{arm}_{view}_j"], dtype=float)
                if panel.shape != shape or not np.isfinite(panel).all() or np.any(panel < 0):
                    raise ValueError(f"{site}: invalid projected energy for {arm} {view}, expected {shape}")
                np.testing.assert_allclose(panel.sum(), total, rtol=1e-9, atol=1e-7)
                panels[view, arm] = panel
            panels[view, "difference"] = panels[view, "energy_head_full"] - panels[view, "count_share"]
    return date, total, coords, energy, edges, panels, protocol["selection"]


def draw_panel(axis, view, x, y, panel, edges, coords, norm, cmap, show_y):
    mesh = axis.pcolormesh(edges[x], edges[y], panel, cmap=cmap, norm=norm, shading="flat")
    if len(coords):
        markers = axis.scatter(coords[:, "xyz".index(x)], coords[:, "xyz".index(y)], marker="x", s=23,
                               linewidths=0.95, c=INK, zorder=3)
        markers.set_path_effects([effects.withStroke(linewidth=2.5, foreground="white")])
    axis.set_xlim(edges[x][0], edges[x][-1])
    axis.set_ylim(edges[y][0], edges[y][-1])
    axis.set_xlabel(f"{x.upper()}（m）", color=MUTED, fontsize=10, labelpad=2)
    if show_y:
        axis.set_ylabel(f"{y.upper()}（m）", color=MUTED, fontsize=10, labelpad=3)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.tick_params(axis="x", colors=MUTED, length=2, pad=2, labelsize=9)
    axis.tick_params(axis="y", left=show_y, labelleft=show_y, colors=MUTED, length=2, pad=2, labelsize=9)
    for spine in axis.spines.values():
        spine.set_color(BORDER)
    if show_y:
        axis.annotate(view.upper(), xy=(-0.235, 0.5), xycoords="axes fraction", ha="right", va="center",
                      fontsize=12, fontweight="bold")
    return mesh


def add_colorbar(figure, subplot, mesh, title):
    axis = figure.add_subplot(subplot)
    axis.set_title(title, fontsize=10, color=MUTED, pad=6)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    bar = figure.colorbar(mesh, cax=axis, orientation="horizontal", ticks=MaxNLocator(nbins=4), format=fmt)
    bar.outline.set_visible(False)
    axis.tick_params(length=2, colors=MUTED, labelsize=8, pad=2)


def render(site, output):
    date, total, coords, energy, edges, panels, selection = read_site(site)
    strength = float(selection["strength"])
    matched = [arm for arm in MODELS[:2] if all(np.allclose(panels[view, "energy_head_selected"], panels[view, arm],
                                                            rtol=1e-8, atol=1e-8) for view, _, _ in VIEWS)]
    if strength == 0 and "count_share" not in matched:
        raise ValueError(f"{site}: zero strength should reproduce the count-share maps")
    arms = [*MODELS[:2]] if matched else list(MODELS)
    shown = [*arms, "difference"]
    mass_max = max(panels[view, arm].max() for view, _, _ in VIEWS for arm in arms)
    diff_max = max(np.abs(panels[view, "difference"]).max() for view, _, _ in VIEWS)
    mass_norm = PowerNorm(0.42, vmin=0, vmax=mass_max or 1)
    diff_norm = AsinhNorm(diff_max / 16, vmin=-diff_max, vmax=diff_max) if diff_max else Normalize(-1, 1)

    figure = plt.figure(figsize=(14.4 if len(shown) == 3 else 17.0, 10.0), facecolor="white")
    layout = figure.add_gridspec(4, len(shown), left=0.113, right=0.953, bottom=0.143, top=0.781,
                                 height_ratios=[0.065, 1.02, 0.77, 0.77], wspace=0.145, hspace=0.65)
    for row, (view, x, y) in enumerate(VIEWS, start=1):
        for col, arm in enumerate(shown):
            axis = figure.add_subplot(layout[row, col])
            diff = arm == "difference"
            mesh = draw_panel(axis, view, x, y, panels[view, arm], edges, coords,
                              diff_norm if diff else mass_norm, DIFF_CMAP if diff else MASS_CMAP, col == 0)
            if row == 1:
                axis.set_title(TITLES[arm], fontsize=12, fontweight="bold", pad=7)
                if col == 0:
                    mass_mesh = mesh
                if diff:
                    diff_mesh = mesh
    add_colorbar(figure, layout[0, :-1], mass_mesh, "预计能量（J／投影格）")
    add_colorbar(figure, layout[0, -1], diff_mesh, "预计能量差（J／投影格）")

    figure.text(0.043, 0.944, f"{site} 工作面次日能量空间分配对照", fontsize=25, fontweight="bold")
    figure.text(0.044, 0.903, f"目标日 {date}（北京时间）   |   达标事件能量 ≥10,000 J   |   "
                f"固定预测总能量 {total/1000:,.2f} kJ   |   目录实测 {len(coords)} 次，共 {energy.sum()/1000:,.2f} kJ",
                fontsize=11.5, color=MUTED)
    mode = selection["mode"]
    choice = ("验证期选择按次数分摊（校正系数 0）" if strength == 0 else
              f"验证期选择能量头（校正系数 {strength:g}，{MODE_LABELS[mode]}）")
    full = MODE_LABELS[selection["full"]]
    figure.text(0.044, 0.863, f"{choice}   |   系数 1 对照采用{full}", fontsize=12, color=INK)
    figure.add_artist(Line2D([0.044, 0.953], [0.091, 0.091], transform=figure.transFigure, color=BORDER))
    figure.text(0.044, 0.053, "× 为目标日目录事件。各方案和各投影均使用图示同一日总能量。右列显示系数 1 重新分摊带来的变化。",
                fontsize=10, color=MUTED)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=SITES, default=SITES)
    options = parser.parse_args()
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in fonts]
    plt.rcParams.update({"font.family": [*preferred, "DejaVu Sans"], "text.color": INK})
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    for site in options.only:
        output = folder / f"{site}_次日能量空间分配.png"
        render(site, output)
        print(output)


if __name__ == "__main__":
    main()
