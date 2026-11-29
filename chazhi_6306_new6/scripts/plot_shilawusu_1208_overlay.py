"""Plot registered 1208 events over the vector linework of the mine-map DXF."""

import argparse
import csv
import json
from pathlib import Path

import ezdxf
from ezdxf.path import make_path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator
import numpy as np


ROADWAY_LAYER = "18---巷道"
RECOVERY_HANDLES = ("105A7", "105A8", "105A9", "105B6")
ROADWAY_LABELS = {
    "2053": ("1208辅运巷", "42A9"),
    "2052": ("1208中间巷", "B18E"),
    "2051": ("1208胶运巷", "B081"),
}
MAP_ENTITY_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "SPLINE"}
OUTPUT_FILENAME = "1208_events_cad_overlay.png"
CONTINUATION_FILENAME = "1208_continuation_cad_overlay.png"

INK = "#162b3a"
MUTED = "#4c6474"
ROADWAY_COLOR = "#72818b"
RECOVERY_COLOR = "#158477"
CUT_COLOR = "#b64a31"
DETAIL_COLOR = "#276593"
CATALOG_STYLE = {
    "original": ("原目录", "#69727e", 6, 0.42),
    "continuation": ("补充目录", "#d34c18", 8, 0.66),
}


def read_event_rows(events_path):
    with events_path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def event_geometry(rows):
    fields = ("cad_x_m", "cad_y_m", "local_x_m", "local_y_m", "energy_j")
    if not rows or not (set(fields) | {"date"}).issubset(rows[0]):
        raise ValueError("Expected a nonempty registered CSV with CAD XY, local XY, date and energy_j.")
    values = np.array([[float(row[field]) for field in fields] for row in rows])
    if not np.isfinite(values).all() or np.any(values[:, 4] < 0):
        raise ValueError("Plot coordinates and energies must be finite, with nonnegative energies.")
    dates = [row["date"] for row in rows]
    return values[:, :2], values[:, 2:4], values[:, 4], min(dates), max(dates)


def load_events(events_path):
    return event_geometry(read_event_rows(events_path))


def load_frame(frame_path):
    frame = json.loads(frame_path.read_text(encoding="utf-8-sig"))
    origin = np.array(frame["origin_cad_wcs_xy_m"], dtype=float)
    matrix = np.array(frame["cad_wcs_to_face_column_matrix"], dtype=float)
    if origin.shape != (2,) or matrix.shape != (2, 2) or not np.isfinite(origin).all():
        raise ValueError("Frame must supply a finite XY origin and a 2×2 CAD-to-local rotation.")
    if not np.allclose(matrix @ matrix.T, np.eye(2)) or not np.isclose(np.linalg.det(matrix), 1):
        raise ValueError("Invalid CAD-to-local rotation matrix.")
    return origin, matrix, frame["origin_entity_handle"]


def entity_linework(entity):
    return np.array([(p.x, p.y) for p in make_path(entity).flattening(0.35)])


def read_linework(dxf_path, cut_handle, context_lower, context_upper):
    doc = ezdxf.readfile(dxf_path)
    model = doc.modelspace()
    cut = entity_linework(model.entitydb[cut_handle])
    recovery = [entity_linework(model.entitydb[handle]) for handle in RECOVERY_HANDLES]
    roadways = []
    for entity in model:
        if entity.dxf.layer != ROADWAY_LAYER or entity.dxftype() not in MAP_ENTITY_TYPES:
            continue
        points = entity_linework(entity)
        if len(points) < 2:
            continue
        if np.all(points.max(axis=0) >= context_lower) and np.all(points.min(axis=0) <= context_upper):
            roadways.append(points)
    if not roadways:
        raise ValueError("No 1208 roadway linework found in the supplied mining-plan DXF.")

    label_points = {}
    for handle, (label, edge_handle) in ROADWAY_LABELS.items():
        entity = model.entitydb[handle]
        if entity.dxf.text != label:
            raise ValueError(f"DXF does not contain the expected roadway label at {handle}.")
        edge = model.entitydb[edge_handle]
        start, end = edge.dxf.start, edge.dxf.end
        fraction = np.clip((entity.dxf.insert.y - start.y) / (end.y - start.y), 0, 1)
        position = start.lerp(end, fraction)
        label_points[label] = np.array([position.x, position.y])
    return cut, recovery, roadways, label_points


def point_mask(points, lower, upper):
    return np.all((points >= lower) & (points <= upper), axis=1)


def chinese_font():
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "WenQuanYi Zen Hei"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise RuntimeError("Install Microsoft YaHei, Noto Sans CJK SC or SimHei to render the Chinese map labels.")


def draw_basemap(ax, roadways, recovery, cut, lower, upper):
    ax.add_collection(LineCollection(roadways, colors=ROADWAY_COLOR, linewidths=0.56, alpha=0.67, zorder=1))
    ax.add_collection(LineCollection(recovery, colors=RECOVERY_COLOR, linewidths=1.12, alpha=0.85, zorder=2))
    ax.plot(*cut.T, color=CUT_COLOR, linewidth=1.85, solid_capstyle="round", zorder=5)
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal", facecolor="#f6f9fb")
    ax.set_axisbelow(True)
    ax.grid(color="#dce6ee", linewidth=0.58)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.65)
    ax.ticklabel_format(style="plain", useOffset=False)
    for spine in ax.spines.values():
        spine.set_color("#b6c7d3")
        spine.set_linewidth(0.7)


def draw_panel(ax, roadways, recovery, cut, points, energy, energy_norm, lower, upper):
    draw_basemap(ax, roadways, recovery, cut, lower, upper)
    visible = np.flatnonzero(point_mask(points, lower, upper))
    visible = visible[np.argsort(energy[visible], kind="stable")]
    display_energy = np.maximum(energy[visible], energy_norm.vmin)
    sizes = np.where(display_energy >= 1e5, 21, 7)
    ax.scatter(*points[visible].T, c=display_energy, s=sizes, cmap="plasma", norm=energy_norm,
               alpha=0.66, linewidths=0, rasterized=True, zorder=3)
    return len(visible)


def decorate_context(ax, origin, cad_offset, detail_outline):
    ax.plot(*detail_outline.T, color=DETAIL_COLOR, linewidth=1.10, linestyle=(0, (5, 3)), zorder=4)
    ax.scatter(*origin, color=CUT_COLOR, marker="o", s=21, edgecolor="white", linewidth=0.45, zorder=6)
    ax.annotate("切眼候选端点", origin, xytext=(-15, 14), textcoords="offset points",
                ha="right", fontsize=8, color=CUT_COLOR,
                arrowprops={"arrowstyle": "-", "linewidth": 0.65, "color": CUT_COLOR})
    ax.annotate("北", (0.91, 0.92), xytext=(0.91, 0.84), xycoords="axes fraction", ha="center",
                fontsize=9, color=INK, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.0})
    ax.set_xlabel(f"CAD 东坐标减去 {cad_offset[0]:,.0f}（m）", fontsize=9, labelpad=5)
    ax.set_ylabel(f"CAD 北坐标减去 {cad_offset[1]:,.0f}（m）", fontsize=9, labelpad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))


def decorate_detail(ax, label_points, lower, upper):
    for label, local_position in label_points.items():
        if point_mask(local_position[None, :], lower, upper)[0]:
            ax.annotate(label, local_position, xytext=(upper[0] - 35, local_position[1] + 13),
                        fontsize=8.5, color=INK, ha="right", va="bottom", zorder=6,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
                        bbox={"facecolor": "#f6f9fb", "edgecolor": "none", "pad": 0.85})
    ax.set_xlabel("局部 X（m），沿工作面轴向，北为正", fontsize=10, labelpad=6)
    ax.set_ylabel("局部 Y（m），西为正", fontsize=10, labelpad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


def map_legend():
    return [
        Line2D([], [], color=ROADWAY_COLOR, linewidth=1.1, label="CAD 巷道"),
        Line2D([], [], color=RECOVERY_COLOR, linewidth=1.4, label="CAD 回采边线"),
        Line2D([], [], color=CUT_COLOR, linewidth=1.8, label="南侧切眼候选"),
        Line2D([], [], color=DETAIL_COLOR, linewidth=1.1, linestyle="--", label="局部放大范围"),
    ]


def plot_overlay(dxf_path, events_path, frame_path, output_dir):
    """Render one PNG. All coordinates come from the supplied CSV, JSON and DXF."""
    dxf_path, events_path, frame_path, output_dir = map(Path, (dxf_path, events_path, frame_path, output_dir))
    cad_xy, local_xy, energy, first_day, last_day = load_events(events_path)
    origin, matrix, cut_handle = load_frame(frame_path)
    if not np.allclose((cad_xy - origin) @ matrix.T, local_xy, rtol=0, atol=0.01):
        raise ValueError("Registered CSV local XY does not match the supplied CAD-to-local frame.")

    context_lower = np.minimum(cad_xy.min(axis=0), origin) - [430, 170]
    context_upper = np.maximum(cad_xy.max(axis=0), origin) + [430, 180]
    cut_cad, recovery_cad, roadways_cad, label_points = read_linework(dxf_path, cut_handle, context_lower, context_upper)
    if not np.any(np.linalg.norm(cut_cad - origin, axis=1) <= 0.01):
        raise ValueError(f"Frame origin is not on the expected cut entity {cut_handle}.")

    def to_local(points):
        return (points - origin) @ matrix.T

    detail_lower = np.quantile(local_xy, 0.01, axis=0) - [100, 100]
    detail_upper = np.quantile(local_xy, 0.99, axis=0) + [100, 100]
    detail_lower[1] = min(detail_lower[1], -110)
    detail_upper[1] = max(detail_upper[1], abs(to_local(cut_cad)[:, 1]).max() + 145)
    xmin, ymin = detail_lower
    xmax, ymax = detail_upper
    detail_outline = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]])
    cad_offset = np.floor(origin / 1000) * 1000
    energy_norm = LogNorm(vmin=100, vmax=max(1000, 10 ** np.ceil(np.log10(max(1, energy.max())))))

    style = {"font.family": chinese_font(), "axes.unicode_minus": False, "text.color": INK,
             "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(14.3, 9.1))
        ax_cad = fig.add_axes([0.075, 0.17, 0.29, 0.63], anchor="C")
        ax_local = fig.add_axes([0.381, 0.298, 0.575, 0.495], anchor="C")
        try:
            cad_count = draw_panel(
                ax_cad, [p - cad_offset for p in roadways_cad], [p - cad_offset for p in recovery_cad],
                cut_cad - cad_offset, cad_xy - cad_offset, energy, energy_norm,
                context_lower - cad_offset, context_upper - cad_offset,
            )
            decorate_context(ax_cad, origin - cad_offset, cad_offset,
                             detail_outline @ matrix + origin - cad_offset)
            ax_cad.set_title(f"CAD 总览 · 北向上\n显示 {cad_count:,} / {len(cad_xy):,} 个事件",
                             loc="left", pad=11, fontsize=11, linespacing=1.50)

            local_count = draw_panel(ax_local, [to_local(p) for p in roadways_cad],
                                     [to_local(p) for p in recovery_cad], to_local(cut_cad),
                                     local_xy, energy, energy_norm, detail_lower, detail_upper)
            decorate_detail(ax_local, {label: to_local(p) for label, p in label_points.items()},
                            detail_lower, detail_upper)
            ax_local.set_title(f"事件集中区 · 局部 X 向右\n显示 {local_count:,} / {len(cad_xy):,} 个事件",
                               loc="left", pad=11, fontsize=11, linespacing=1.50)

            fig.text(0.083, 0.95, "石拉乌素煤矿 1208 工作面微震事件叠图", fontsize=21,
                     fontweight="bold", va="top")
            fig.text(0.083, 0.903, f"{first_day} 至 {last_day}  ·  {len(cad_xy):,} 个目录事件  ·  2023 年 2 月采掘工程平面图",
                     fontsize=10, color=MUTED, va="top")
            fig.legend(handles=map_legend(), loc="upper left", bbox_to_anchor=(0.385, 0.235), ncol=4,
                       labelspacing=0.4, handlelength=2.0, columnspacing=1.5, fontsize=9, frameon=False)
            color_ax = fig.add_axes([0.392, 0.147, 0.543, 0.017])
            colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=energy_norm, cmap="plasma"),
                                    cax=color_ax, orientation="horizontal", extend="min", format=LogFormatterMathtext())
            colorbar.set_label("目录能量（J，对数刻度，低于 100 J 同色）", color=INK, fontsize=9, labelpad=4)
            colorbar.ax.tick_params(labelsize=8, width=0.65, colors=MUTED, length=2.5)
            colorbar.outline.set_linewidth(0.55)
            fig.text(0.083, 0.037, "局部原点为南侧切眼候选端点，研究区边界待定。",
                     fontsize=9, color=MUTED)

            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / OUTPUT_FILENAME
            fig.savefig(output_path, dpi=200)
        finally:
            plt.close(fig)
    return output_path


def draw_catalog_points(ax, points, catalog_period, lower, upper):
    visible = point_mask(points, lower, upper)
    counts = []
    for period, (label, color, size, alpha) in CATALOG_STYLE.items():
        in_period = catalog_period == period
        selected = in_period & visible
        ax.scatter(*points[selected].T, color=color, s=size, alpha=alpha,
                   linewidths=0, rasterized=True, zorder=3)
        counts.append(f"{label} {selected.sum():,} / {in_period.sum():,}")
    return "    ".join(counts)


def plot_continuation_overlay(dxf_path, events_path, frame_path, output_dir):
    """Render one comparison PNG from a registered original/continuation CSV."""
    dxf_path, events_path, frame_path, output_dir = map(Path, (dxf_path, events_path, frame_path, output_dir))
    rows = read_event_rows(events_path)
    cad_xy, local_xy, _, _, _ = event_geometry(rows)
    periods = np.array([row.get("catalog_period", "") for row in rows])
    if set(periods) != set(CATALOG_STYLE):
        raise ValueError("The registered CSV must contain only original and continuation catalog periods, with both present.")
    origin, matrix, cut_handle = load_frame(frame_path)

    def to_local(points):
        return (points - origin) @ matrix.T

    if not np.allclose(to_local(cad_xy), local_xy, rtol=0, atol=0.01):
        raise ValueError("Registered CSV local XY does not match the supplied CAD-to-local frame.")

    context_lower = np.minimum(cad_xy.min(axis=0), origin) - [430, 170]
    context_upper = np.maximum(cad_xy.max(axis=0), origin) + [430, 180]
    cut, recovery, roadways, label_points = read_linework(dxf_path, cut_handle, context_lower, context_upper)
    if not np.any(np.linalg.norm(cut - origin, axis=1) <= 0.01):
        raise ValueError(f"Frame origin is not on the expected cut entity {cut_handle}.")
    cut_local = to_local(cut)
    local_labels = {label: to_local(point) for label, point in label_points.items()}
    local_label_xy = np.array(list(local_labels.values()))

    bounds = np.array([np.quantile(local_xy[periods == period], (0.01, 0.99), axis=0)
                       for period in CATALOG_STYLE])
    detail_lower = np.minimum(bounds[:, 0].min(axis=0) - 100, local_label_xy.min(axis=0) - [65, 110])
    detail_upper = np.maximum(bounds[:, 1].max(axis=0) + 100, local_label_xy.max(axis=0) + [110, 145])
    xmin, ymin = detail_lower
    xmax, ymax = detail_upper
    detail_outline = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]])
    cad_offset = np.floor(origin / 1000) * 1000

    date_caption = []
    catalog_markers = []
    for period, (label, color, _, _) in CATALOG_STYLE.items():
        dates = [row["date"] for row in rows if row["catalog_period"] == period]
        date_caption.append(f"{label} {min(dates)} 至 {max(dates)}")
        catalog_markers.append(Line2D([], [], color=color, marker="o", markeredgewidth=0, markersize=6,
                                     linestyle="none", label=label))

    style = {"font.family": chinese_font(), "axes.unicode_minus": False, "text.color": INK,
             "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(14.3, 8.7))
        ax_cad = fig.add_axes([0.075, 0.17, 0.29, 0.625], anchor="C")
        ax_local = fig.add_axes([0.381, 0.215, 0.575, 0.575], anchor="C")
        try:
            cad_lower, cad_upper = context_lower - cad_offset, context_upper - cad_offset
            draw_basemap(ax_cad, [p - cad_offset for p in roadways], [p - cad_offset for p in recovery],
                         cut - cad_offset, cad_lower, cad_upper)
            cad_caption = draw_catalog_points(ax_cad, cad_xy - cad_offset, periods, cad_lower, cad_upper)
            decorate_context(ax_cad, origin - cad_offset, cad_offset, detail_outline @ matrix + origin - cad_offset)
            ax_cad.set_title(f"CAD 总览 · 北向上\n{cad_caption}", loc="left", pad=11, fontsize=10.5, linespacing=1.45)

            draw_basemap(ax_local, [to_local(p) for p in roadways], [to_local(p) for p in recovery],
                         cut_local, detail_lower, detail_upper)
            local_caption = draw_catalog_points(ax_local, local_xy, periods, detail_lower, detail_upper)
            decorate_detail(ax_local, local_labels, detail_lower, detail_upper)
            ax_local.set_title(f"工作面放大 · 局部 X 向右\n{local_caption}",
                               loc="left", pad=11, fontsize=10.5, linespacing=1.45)

            fig.text(0.083, 0.95, "石拉乌素煤矿 1208 工作面微震目录对照", fontsize=21, fontweight="bold", va="top")
            fig.text(0.083, 0.901, "    ·    ".join(date_caption), fontsize=10, color=MUTED, va="top")
            fig.legend(handles=catalog_markers + map_legend(), loc="upper left", bbox_to_anchor=(0.38, 0.147),
                       ncol=3, handlelength=2.0, columnspacing=1.6, labelspacing=0.85, fontsize=9, frameon=False)
            fig.text(0.083, 0.037, "底图为 2023 年 2 月采掘工程平面图。局部原点为南侧切眼候选端点。",
                     fontsize=9, color=MUTED)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / CONTINUATION_FILENAME
            fig.savefig(output_path, dpi=200)
        finally:
            plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(plot_overlay(args.dxf, args.events, args.frame, args.output_dir))


if __name__ == "__main__":
    main()
