"""Plot the registered 6306 drawing and catalog across their three XY frames."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
STAGE2 = ROOT.parent / "chazhi_6306_new2" / "6306_stage02_registration_v3"
STAGE5 = STAGE2.parent / "stage05_domain"
OUT = ROOT / "results" / "new6_thesis_geometry_v1"

sys.path.insert(0, str(ROOT / "src"))
from spatial_metric_repair import domain_axes

sys.path.insert(0, str(STAGE2))
from reproduce import world_local

ROAD = "#173951"
CONTEXT = "#9aa9b4"
GRID = "#b2bcbe"
LOW = "#367b8b"
HIGH = "#b1512f"
TEXT = "#172e3f"
EXAMPLE_ROW = "7719"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_inputs():
    source = ROOT / "data" / "source"
    manifest = {item["file"]: item for item in json.loads((source / "manifest.json").read_text(encoding="utf-8"))}
    registration_path = STAGE2 / "results" / "cad_registration.json"
    geometry_path = STAGE2 / "results" / "registered_geometry.jsonl"
    inputs = (
        (source / "events_local.csv", manifest["events_local.csv"]["snapshot_sha256"]),
        (registration_path, manifest["cad_registration.json"]["snapshot_sha256"]),
        (geometry_path, manifest["cad_elements.json"]["source_sha256"]),
    )
    for path, digest in inputs:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input hash mismatch: {path}")

    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    events = records(source / "events_local.csv")
    with geometry_path.open(encoding="utf-8") as stream:
        geometry = [json.loads(line) for line in stream]
    boundary_evidence = STAGE5 / "inputs" / "cad_boundary_evidence.json"
    features = json.loads((STAGE5 / "outputs" / "engineering_reference_polygons.geojson").read_text(encoding="utf-8"))
    boundary_handles = set(next(f["properties"]["handles"] for f in features["features"]
                                if f["properties"]["id"] == "6306_reference"))
    reference = {g["top_handle"]: g for g in json.loads(boundary_evidence.read_text(encoding="utf-8"))
                 if g["top_handle"] in boundary_handles}
    if set(reference) != boundary_handles:
        raise ValueError("Missing a 6306 drawing element")
    grid_table = records(STAGE2 / "results" / "grid_validation.csv")
    return registration, events, geometry, reference, grid_table


def configure_plot():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC")
    font = next((name for name in preferred if name in installed), None)
    if font is None:
        raise RuntimeError("A CJK font is required to render the figure")
    plt.rcParams.update({
        "font.family": font, "font.size": 10, "axes.labelsize": 10.5,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelcolor": TEXT,
        "xtick.labelsize": 9.25, "ytick.labelsize": 9.25, "axes.unicode_minus": False,
        "xtick.color": "#4d626f", "ytick.color": "#4d626f", "text.color": TEXT,
        "pdf.fonttype": 42, "pdf.compression": 6,
    })


def main():
    registration, rows, geometry, reference, grid_table = load_inputs()
    transform = registration["world_to_face_local"]
    origin = np.array(transform["origin_world_xy_m"])
    matrix = np.array(registration["cad_to_world_column_vector_matrix"])
    translation = np.array(registration["cad_to_world_translation_m"])
    cad_origin = (origin - translation) @ matrix
    world = np.array([(float(row["world_x_m"]), float(row["world_y_m"])) for row in rows])
    local = world_local(world, transform)
    saved_local = np.array([(float(row["local_x_m"]), float(row["local_y_m"])) for row in rows])
    error = float(np.max(np.abs(local - saved_local)))
    if error > 1e-8:
        raise ValueError(f"Catalog local-coordinate mismatch: {error} m")

    edges = domain_axes(ROOT / "config" / "domain.json")
    xyz = np.column_stack((saved_local, [float(row["z_m"]) for row in rows]))
    lower = np.array([axis[0] for axis in edges])
    upper = np.array([axis[-1] for axis in edges])
    inside = np.logical_and(xyz >= lower, xyz <= upper).all(axis=1)
    high = (np.array([float(row["energy_j"]) for row in rows]) >= 10_000) & inside
    other = inside & ~high
    example = next(i for i, row in enumerate(rows) if row["source_row"] == EXAMPLE_ROW)
    example_key = next(row for row in records(ROOT / "results" / "new6_spatial_aligned_final_v1"
                                               / "canonical_event_keys.csv")
                       if row["source_row"] == EXAMPLE_ROW)
    indices = tuple(min(int(np.searchsorted(axis, coord, side="right") - 1), len(axis) - 2)
                    for axis, coord in zip(edges, xyz[example]))
    if (not (high[example] and (int(other.sum()), int(high.sum())) == (12641, 691))
            or rows[example]["event_id"] != example_key["event_id"]
            or indices != tuple(int(example_key[key]) for key in ("ix", "iy", "iz"))):
        raise ValueError("Catalog sample or aligned voxel index differs from the thesis evidence")

    cad_to_offsets = (
        lambda cad: cad - cad_origin,
        lambda cad: cad @ matrix.T + translation - origin,
        lambda cad: world_local(cad @ matrix.T + translation, transform),
    )
    theta = np.deg2rad(transform["clockwise_degrees"])
    inverse_local = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    display_window = np.array([[-120, -100], [1530, -100], [1530, 575], [-120, 575]])
    crop_cad = (display_window @ inverse_local.T + origin - translation) @ matrix
    cad_context = [np.asarray(g["cad_wcs_xyz"], dtype=float)[:, :2] for g in geometry
                   if g["layer"] in {"煤巷", "岩巷", "工作面回采记录"} and g["top_handle"] not in reference]
    cad_reference = []
    for handle, record in reference.items():
        line = np.asarray(record["cad_wcs_xyz"], dtype=float)[:, :2]
        # Stage 05 uses only the cut-side edge of the 2020 extraction hatch.
        cad_reference.append(line[1:8] if handle == "1EF2B" else line)

    # Use the register's accepted grid-line values to show the 500 m CAD network.
    world_grid = []
    for axis, coordinate in sorted({(r["axis"], float(r["grid_value"])) for r in grid_table}):
        if axis == "X" and abs(coordinate - origin[0]) < 1700:
            world_grid.append([[coordinate, origin[1] - 1600], [coordinate, origin[1] + 1600]])
        if axis == "Y" and abs(coordinate - origin[1]) < 950:
            world_grid.append([[origin[0] - 1700, coordinate], [origin[0] + 2000, coordinate]])
    cad_grid = (np.array(world_grid) - translation) @ matrix

    configure_plot()
    fig = plt.figure(figsize=(8.75, 5.5), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=.1, right=.98, top=.885, bottom=.145, hspace=.61,
                            wspace=.35, width_ratios=(1, 1.25), height_ratios=(1.18, 1))
    axes = (fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1]))
    titles = ("（a）原始 CAD 图纸", "（b）矿区坐标下叠加", "（c）工作面局部坐标")
    subtitles = ("6306 巷道与图纸坐标网", "图纸逆时针旋转 60°，再平移对齐",
                 "图纸与事件共用原点 O，顺时针旋转 10.28178°")
    labels = ((r"$(C_x-C_{0x})$ / m", r"$(C_y-C_{0y})$ / m"),
              (r"$(X-O_X)$ / m", r"$(Y-O_Y)$ / m"), (r"$x$ / m", r"$y$ / m"))
    views = (((-150, 1530), (-1320, 610)), ((-190, 1545), (-70, 760)), ((-140, 1535), (-105, 575)))
    for i, ax in enumerate(axes):
        offsets = cad_to_offsets[i]
        clipping = Polygon(offsets(crop_cad), closed=True, transform=ax.transData)
        if i != 2:
            ax.add_collection(LineCollection([offsets(line) for line in cad_grid], colors=GRID,
                                             linewidths=.62, linestyles="dotted", zorder=1))
        context = LineCollection([offsets(line) for line in cad_context], colors=CONTEXT,
                                 linewidths=.34, alpha=.69, zorder=2)
        context.set_clip_path(clipping)
        context.set_clip_box(ax.bbox)
        ax.add_collection(context)
        ax.add_collection(LineCollection([offsets(line) for line in cad_reference], colors=ROAD,
                                         linewidths=1.12, zorder=5))
        ax.set_title(titles[i], loc="left", pad=21, color=TEXT)
        ax.annotate(subtitles[i], (0, 1), (0, 5), xycoords="axes fraction", textcoords="offset points",
                    ha="left", va="bottom", fontsize=9.25, color="#415969")
        ax.set(xlim=views[i][0], ylim=views[i][1], xlabel=labels[i][0], ylabel=labels[i][1])
        ax.xaxis.set_major_locator(MultipleLocator(500))
        ax.yaxis.set_major_locator(MultipleLocator(500 if i == 0 else 250))
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("NW")
        ax.tick_params(length=3, width=.6, pad=2.5)
        for spine in ax.spines.values():
            spine.set(color="#9aabb7", linewidth=.6)

        origin_label = r"$C_0$" if i == 0 else r"$O$"
        ax.scatter(0, 0, s=22, color=ROAD, marker="+", linewidth=1, zorder=8)
        origin_offset = (-12, -5) if i == 1 else (-8, -12)
        ax.annotate(origin_label, (0, 0), origin_offset, textcoords="offset points", fontsize=10, zorder=9)
        if i != 0:
            points = world - origin if i == 1 else local
            for subset, color, size, alpha in ((other, LOW, 2.1, .19), (high, HIGH, 6.5, .55)):
                ax.scatter(*points[subset].T, s=size, c=color, alpha=alpha,
                           linewidths=0, zorder=3, rasterized=True)
            ax.scatter(*points[example], s=38, facecolors="none", edgecolors="#902b16",
                       linewidths=1.2, zorder=8)
            ax.annotate("E", points[example], (9, 9), textcoords="offset points", color="#902b16",
                        fontsize=10, fontweight="bold", zorder=9,
                        arrowprops={"arrowstyle": "-", "lw": .6, "color": "#902b16"})

    axes[2].add_patch(Rectangle(lower[:2], *(upper[:2] - lower[:2]), edgecolor="#26383c",
                                linewidth=.88, linestyle=(0, (4, 3)), fill=False, zorder=6))
    fig.legend(handles=[
        Line2D([], [], color=ROAD, lw=1.3, label="6306 主要图元"),
        Line2D([], [], color=LOW, marker="o", ms=4, lw=0, label="A+B 事件"),
        Line2D([], [], color=HIGH, marker="o", ms=4, lw=0, label="C+D 事件"),
        Line2D([], [], color="#26383c", linestyle=(0, (4, 3)), lw=1, label="计算域的 XY 边界"),
    ], loc="lower center", bbox_to_anchor=(.53, .018), ncol=4, handlelength=2, frameon=False)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "fig_2_2_cad_event_registration"
    fig.savefig(stem.with_suffix(".png"), dpi=420, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Figure: {stem}")
    print(f"Events shown: {other.sum()} A+B, {high.sum()} C+D. Max XY recomputation error: {error:.3g} m.")
    print(f"Sample E: source_row={EXAMPLE_ROW}, xyz={xyz[example]}, zero-based (ix, iy, iz)={indices}.")


if __name__ == "__main__":
    main()
