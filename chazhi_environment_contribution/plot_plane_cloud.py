"""Render the audited point clouds and historical PCA patches in three dimensions."""

from argparse import ArgumentParser

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from plane_projection_audit import (OUTPUT, display_patches, ellipse, initialize_fonts,
                                    load_cases, section_extent)
from run_mixed_strengths import THRESHOLDS


INK = "#183044"
SECONDARY = "#4D6778"
POINTS = "#73929E"
PATCH = "#6B56A5"
FLAG = "#C45036"
COMPONENTS = ("#007B79", "#2459AA")
CAMERAS = ((11, -84, "近 XZ 方向"), (20, -42, "斜视方向"))


def draw_cloud(axis, case, displayed, example, extent, in_frame, elev, azimuth):
    points = case.points
    axis.set_proj_type("ortho")
    axis.view_init(elev=elev, azim=azimuth)
    axis.set_box_aspect(np.ptp(extent, axis=1), zoom=1.23)
    axis.set(xlim=extent[0], ylim=extent[1], zlim=extent[2])
    axis.set_xlabel("X (m)", labelpad=9, color=SECONDARY)
    axis.set_ylabel("Y (m)", labelpad=9, color=SECONDARY)
    axis.set_zlabel("Z (m)", labelpad=4, color=SECONDARY)
    axis.tick_params(axis="both", labelsize=8, colors=SECONDARY, pad=1.5)
    axis.set_facecolor("white")
    for ruler, marks in ((axis.xaxis, 5), (axis.yaxis, 5), (axis.zaxis, 3)):
        ruler.pane.set_facecolor("#F5F9FC")
        ruler.pane.set_edgecolor("#D6E0E8")
        ruler.set_major_locator(MaxNLocator(nbins=marks))

    background = in_frame.copy()
    if example is not None:
        background[example.support] = False
    axis.scatter(*points[background].T, c=POINTS, s=11, linewidths=0, alpha=.62, depthshade=False)
    for entry in reversed(displayed):
        boundary = ellipse(entry.patch)
        color = FLAG if entry.flagged else PATCH
        emphasized = entry is example
        if entry.flagged:
            surface = Poly3DCollection([boundary], facecolor=FLAG, edgecolor="none", alpha=.09)
            axis.add_collection3d(surface)
        axis.plot(*boundary.T, color=color, lw=2.05 if emphasized else .93,
                  alpha=1 if emphasized else .67, linestyle="--" if entry.flagged else "-")
        if emphasized:
            label = entry.patch.center + np.array([0., 0., .085 * np.ptp(extent[2])])
            axis.text(*label, f" P{entry.number}", color=FLAG, fontsize=9, fontweight="bold", zorder=20,
                      path_effects=[patheffects.withStroke(linewidth=1.7, foreground="white")])

    if example is not None:
        labels, counts = np.unique(example.component_labels, return_counts=True)
        largest = labels[np.argsort(-counts, kind="stable")]
        for idx, label in enumerate(largest[:len(COMPONENTS)]):
            members = points[example.support[example.component_labels == label]]
            axis.scatter(*members.T, c=COMPONENTS[idx], s=31,
                         edgecolors="white", linewidths=.6, depthshade=False, alpha=.98)


def legend_handles(show_groups):
    legend = [Line2D([0], [0], marker="o", ls="", markersize=5.5, color=POINTS, label="历史震源"),
              Line2D([0], [0], color=PATCH, label="原局部 PCA 面片"),
              Line2D([0], [0], color=FLAG, ls="--", lw=1.8, label="跨高程带待复核面片")]
    if show_groups:
        legend.append(Line2D([0], [0], marker="o", ls="", color=COMPONENTS[0],
                             label="标注面片的最大支持组"))
        legend.append(Line2D([0], [0], marker="o", ls="", color=COMPONENTS[1],
                             label="同一面片的第二支持组"))
    return legend


def plot_site(site):
    cases = load_cases(site)
    figure = plt.figure(figsize=(14.2, 12.0), facecolor="white")
    grid = figure.add_gridspec(2, 2, left=.068, right=.928, top=.788, bottom=.088,
                              hspace=.30, wspace=.03)
    figure.text(.070, .952, f"{site} 工作面 · 三维震源点云与局部 PCA 面片",
                fontsize=24, fontweight="bold", color=INK)
    figure.text(.071, .916, "每一行使用同一批起报前九天的震源，从两个方向观察同一组三维几何。",
                fontsize=11.0, color=SECONDARY)
    show_groups = False
    for i, case in enumerate(cases):
        displayed = display_patches(case)
        extent = section_extent(case)
        in_frame = ((case.points >= extent[:, 0]) & (case.points <= extent[:, 1])).all(axis=1)
        assert all(in_frame[entry.support].all() for entry in displayed)
        flagged = [entry for entry in displayed if entry.flagged]
        example = flagged[0] if flagged else None
        show_groups |= example is not None
        row_bounds = grid[i, 0].get_position(figure)
        figure.text(.071, row_bounds.y1 + .048, f"{case.date} 00:00 起报", fontsize=14,
                    color=INK, fontweight="bold")
        status = f"历史震源 {len(case.points)} 件，局部窗外 {int((~in_frame).sum())} 件，显示 {len(displayed)}/{len(case.patches)} 个原面片"
        if example is not None:
            support = " + ".join(map(str, sorted(example.component_sizes, reverse=True)))
            status += f"，图中 {len(flagged)} 个待复核面片，标注 P{example.number} 的支持点组成 {support}"
        else:
            status += "，按本次高程间隔判据，图中待复核 0 个"
        figure.text(.071, row_bounds.y1 + .023, status, fontsize=9.8, color=SECONDARY)
        for j, (elev, azimuth, view) in enumerate(CAMERAS):
            side = figure.add_subplot(grid[i, j], projection="3d")
            side.set_title(view, fontsize=10.5, color=INK, fontweight="bold", pad=3)
            draw_cloud(side, case, displayed, example, extent, in_frame, elev, azimuth)

    figure.legend(handles=legend_handles(show_groups), loc="upper left", bbox_to_anchor=(.063, .890),
                  ncol=5, frameon=False, fontsize=9.8, handletextpad=.5, columnspacing=1.18)
    figure.text(.071, .045, "中央椭圆显示面片的方向和面内尺度。红色虚线提示面片跨越垂向分开的两组支持点。",
                fontsize=9.8, color=SECONDARY)
    figure.text(.071, .025, "坐标为工作面米制坐标。两列在同一行共享比例，仅更换观察方向。",
                fontsize=9.8, color=SECONDARY)
    path = OUTPUT / f"{site}_三维点云与面片.png"
    figure.savefig(path, dpi=190, facecolor="white")
    plt.close(figure)
    return path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    args = parser.parse_args()
    initialize_fonts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for site in args.only or THRESHOLDS:
        print(plot_site(site), flush=True)


if __name__ == "__main__":
    main()
