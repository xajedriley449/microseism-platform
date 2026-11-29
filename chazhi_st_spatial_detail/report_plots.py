"""Plot exact held-out probability grids and check physical footprint morphology."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "chazhi_st_four_face_engineering" / "results"
FACES = ("6306", "1208", "7303", "7304")
REFERENCE_DATES = {
    "6306": "2023-06-09", "1208": "2023-04-01", "7303": "2023-10-01", "7304": "2025-04-15",
}
LABELS = {
    "gaussian": "固定形状高斯", "analog_kde": "相似工况核密度", "pooled_kde": "合并核密度",
    "unet": "工程条件 U-Net", "unet_ab": "U-Net ＋ A+B 辅助",
    "gaussian_nn": "旧版高斯＋神经修正", "direct_nn": "旧版直接神经网络",
    "directional_kde": "方向核 · 相似工况", "directional_pooled": "方向核 · 合并",
    "anchored_kde": "源面选定的基础场", "anchored_nn": "基础场＋神经残差",
}
MODEL_STYLES = {
    "gaussian": ("#687984", "s"), "pooled_kde": ("#b35724", "^"), "analog_kde": ("#1a7b93", "D"),
    "unet": ("#397747", "o"), "unet_ab": ("#82588d", "v"), "gaussian_nn": ("#a17d13", "P"),
    "direct_nn": ("#af5455", "X"), "directional_kde": ("#3d5189", "*"),
    "directional_pooled": ("#8d604e", "p"),
    "anchored_kde": ("#636d22", "h"), "anchored_nn": ("#923d52", "*"),
}
ARMS = ("gaussian", "pooled_kde", "analog_kde", "unet", "unet_ab")
CATEGORY = {"cd": 10_000, "e5000": 5_000}
ANCHOR_ARMS = ("anchored_kde", "anchored_nn")
OVERLAY_STYLE = {
    "outline_segments": ("工作面边界", "#d9ebef", "-", .75),
    "road_segments": ("巷道或设计巷道线", "#7cd0aa", "-", .80),
    "fault_segments": ("核实的断层", "#f9ba8e", "-.", .90),
    "goaf_segments": ("已核实的采空区边界", "#dfbfdd", ":", .90),
    "reference_fault_segments": ("后期资料断层", "#f9ba8e", ":", .85),
    "reference_goaf_segments": ("后期资料采空区边界", "#dfbfdd", ":", .85),
}
EVENT_EDGE = "#81ffee"
FRONT_COLOR = "#85cffa"
HPD_COLOR = "#fff0b7"


def face_threshold(threshold, face):
    return threshold[face] if isinstance(threshold, dict) else threshold


def energy_label(threshold):
    return f"能量 ≥ {threshold / 1000:g} kJ"


def protocol_label(threshold):
    return "工作面固定能量阈值" if isinstance(threshold, dict) else energy_label(threshold)


def protocol_rows(frame, threshold, cohort):
    wanted = frame.site.map(threshold) if isinstance(threshold, dict) else threshold
    return frame.loc[frame.threshold_j.eq(wanted) & frame.cohort.eq(cohort)]


def validate_grid(field, x_edges, y_edges):
    dx, dy = np.diff(x_edges), np.diff(y_edges)
    if any(not len(size) or np.any(~np.isfinite(size) | (size <= 0)) for size in (dx, dy)):
        raise ValueError("Coordinates require finite, positive widths in metres")
    mass = np.asarray(field, dtype=float)
    if mass.shape != (len(dx), len(dy)) or np.any(~np.isfinite(mass) | (mass < 0)):
        raise ValueError(f"Invalid probability grid; expected shape {(len(dx), len(dy))}")
    if not np.isclose(mass.sum(), 1, rtol=0, atol=2e-5):
        raise ValueError(f"Probability grid must sum to one, got {mass.sum():.6f}")
    return mass / mass.sum(), np.multiply.outer(dx, dy)


def ranked_cells(mass, area):
    # Stable order matches the scorer for ties: Y first, then X.
    return np.argsort(-(mass / area).T.ravel(), kind="stable")


def area_mask(mass, area, order, share=.05):
    footprint = np.cumsum(area.T.ravel()[order])
    stop = np.searchsorted(footprint, share * area.sum(), side="left") + 1
    mask = np.zeros(mass.size, dtype=bool)
    mask[order[:stop]] = True
    return mask.reshape(mass.shape[::-1]).T


def cell_centers(edges):
    return (edges[1:] + edges[:-1]) / 2


def morphology(field, x_edges, y_edges):
    """Describe 5%-area support and 50%/80% mass footprints on the native XY grid.

    A robust patch uses edge connectivity, at least 400 m² and room for a 15 m
    diameter disk estimated on the native grid. Anisotropy is the long/short
    axis ratio of the selected support. Solidity is area divided by convex area.
    """
    x_edges, y_edges = np.asarray(x_edges, dtype=float), np.asarray(y_edges, dtype=float)
    mass, area = validate_grid(field, x_edges, y_edges)
    order = ranked_cells(mass, area)
    mask = area_mask(mass, area, order)
    cumulative_mass = np.cumsum(mass.T.ravel()[order])
    cumulative_area = np.cumsum(area.T.ravel()[order])
    dx, dy = np.diff(x_edges), np.diff(y_edges)
    ix, iy = np.nonzero(mask)
    selected_areas = area[mask]
    points = np.column_stack((cell_centers(x_edges)[ix], cell_centers(y_edges)[iy]))
    centered = points - np.average(points, weights=selected_areas, axis=0)
    covariance = (centered.T * selected_areas) @ centered / selected_areas.sum()
    covariance += np.diag(np.average(np.column_stack((dx[ix] ** 2, dy[iy] ** 2)) / 12,
                                      weights=selected_areas, axis=0))
    c_min, c_max = np.linalg.eigvalsh(covariance)
    corners = np.concatenate([
        np.column_stack((x_edges[ix + offset_x], y_edges[iy + offset_y]))
        for offset_x, offset_y in ((0, 0), (1, 0), (0, 1), (1, 1))
    ])
    try:
        hull_area = ConvexHull(corners).volume
    except QhullError:
        hull_area = np.nan
    components, count = ndimage.label(mask)
    sizes = np.bincount(components[mask], weights=selected_areas, minlength=count + 1)
    pitch = (float(np.median(dx)), float(np.median(dy)))
    interior = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=pitch)[1:-1, 1:-1]
    room = ndimage.maximum(interior, components, np.arange(1, count + 1)) - min(pitch) / 2
    robust = int(np.count_nonzero((sizes[1:] >= 400) & (room >= 7.5)))
    density = mass / area
    cutoff = density[mask].min()
    cutoff_ties = np.abs(density - cutoff) <= np.finfo(float).eps * 16 * abs(cutoff)
    return {
        "hpd5_area_m2": selected_areas.sum(),
        "hpd5_mass": mass[mask].sum(),
        "hpd5_components": int(count),
        "hpd5_robust_components": robust,
        "hpd5_axis_ratio": np.sqrt(c_max / c_min),
        "hpd5_solidity": selected_areas.sum() / hull_area,
        "hpd5_touches_grid_edge": bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()),
        "hpd5_cutoff_tied_area_pct": 100 * area[cutoff_ties].sum() / area.sum(),
        "mass50_area_m2": cumulative_area[np.searchsorted(cumulative_mass, .50)],
        "mass80_area_m2": cumulative_area[np.searchsorted(cumulative_mass, .80)],
        "grid_area_m2": area.sum(),
    }


def read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def case_inventory(folder, face):
    subfolder = folder / face
    cases = {}
    for path in [subfolder / "example.npz", *sorted((subfolder / "cases").glob("*.npz"))]:
        if path.exists():
            data = read_archive(path)
            if "date" in data:
                cases[str(data["date"])] = data
    return cases


def match_xy(first, second):
    for key in ("x_edges", "y_edges"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f"{key} differ across archives")
    for block in (first, second):
        if np.asarray(block["observed_xy"]).size % 2:
            raise ValueError("Observed locations require finite XY pairs")
    a, b = (np.reshape(case["observed_xy"], (-1, 2)) for case in (first, second))
    if len(a) != len(b) or not np.allclose(a[np.lexsort(a.T)], b[np.lexsort(b.T)], rtol=0, atol=1e-5):
        raise ValueError("Held-out observed XY locations differ across archives")


def collect_cases(folders, arms, threshold):
    plates = [[], []]
    for face in FACES:
        available = {}
        for folder in folders:
            for date, data in case_inventory(folder, face).items():
                expected_threshold = face_threshold(threshold, face)
                actual_threshold = float(data.get("threshold_j", np.nan if isinstance(threshold, dict) else threshold))
                if actual_threshold != expected_threshold:
                    raise ValueError(f"{face} {date} threshold disagrees in {folder}")
                if "site" in data and str(data["site"]) != face:
                    raise ValueError(f"{face} {date} site disagrees in {folder}")
                common = available.setdefault(date, {})
                if common:
                    try:
                        match_xy(common, data)
                    except ValueError as exc:
                        raise ValueError(f"{face} {date} cannot compare {folder}: {exc}") from exc
                for key, value in data.items():
                    common.setdefault(key, value)
        complete = {date: case for date, case in available.items() if all(f"{arm}_xy" in case for arm in arms)}
        fixed = REFERENCE_DATES[face]
        if fixed in complete:
            plates[0].append((face, complete[fixed]))
        event_days = [date for date, case in complete.items() if date != fixed and len(case["observed_xy"])]
        if event_days:
            plates[1].append((face, complete[min(event_days)]))
    return plates


def footprint_edges(mask, x, y):
    ix, iy = np.nonzero(np.diff(np.pad(mask, ((1, 1), (0, 0))), axis=0))
    vertical = np.stack((np.column_stack((x[ix], y[iy])), np.column_stack((x[ix], y[iy + 1]))), axis=1)
    ix, iy = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    horizontal = np.stack((np.column_stack((x[ix], y[iy])), np.column_stack((x[ix + 1], y[iy]))), axis=1)
    return np.concatenate((vertical, horizontal))


def local_extent(case):
    x, y = case["x_edges"], case["y_edges"]
    front = float(case.get("face_x", np.nan))
    if not np.isfinite(front):
        return x[[0, -1]], y[[0, -1]]
    observed_x = np.asarray(case["observed_xy"]).reshape(-1, 2)[:, 0]
    extent = (max(x[0], min([front - 390, *(observed_x - 65)])),
              min(x[-1], max([front + 390, *(observed_x + 65)])))
    return extent, y[[0, -1]]


def plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    for path, family in (("C:/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
                         ("C:/Windows/Fonts/Deng.ttf", "DengXian")):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.unicode_minus": False, "text.color": "#193141", "pdf.fonttype": 42,
                         "axes.labelcolor": "#435b69", "xtick.color": "#536674", "ytick.color": "#536674"})
    return plt


def reference_lines(axis, case, allow_later=False):
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    handles = {}
    for key, (label, color, style, width) in OVERLAY_STYLE.items():
        if key.startswith("reference_") and not allow_later:
            continue
        segments = np.asarray(case.get(key, []), dtype=float).reshape(-1, 2, 2)
        if len(segments):
            axis.add_collection(LineCollection(segments, colors=color, linestyles=style, linewidths=width,
                                               alpha=.82, zorder=4))
            handles[key] = Line2D([0], [0], color=color, linestyle=style, label=label)
    front = float(case.get("face_x", np.nan))
    bounds = np.asarray(case.get("face_y_bounds", [np.nan, np.nan])).reshape(-1)
    survey = np.asarray(case.get("front_segments", []), dtype=float).reshape(-1, 2, 2)
    survey = survey[np.isfinite(survey).all(axis=(1, 2))]
    if not len(survey) and np.isfinite(front) and len(bounds) == 2 and np.isfinite(bounds).all():
        survey = np.array([[[front, bounds[0]], [front, bounds[1]]]])
    if len(survey):
        axis.add_collection(LineCollection(survey, colors=FRONT_COLOR, linestyles=(0, (4, 3)), linewidths=1.15, zorder=5))
        handles["front"] = Line2D([0], [0], color=FRONT_COLOR, linestyle="--", label="提前两天可用的推进线")
    if case.get("plot_past_events"):
        for key, marker, color, label in (
            ("past_low_xy", "x", "#b6c8dd", "滞后低能级事件"),
            ("past_primary_xy", "+", "#f5bd9d", "滞后目标能级事件"),
        ):
            points = np.asarray(case.get(key, []), dtype=float).reshape(-1, 2)
            if len(points):
                axis.scatter(*points.T, s=10, marker=marker, color=color, linewidths=.65, alpha=.55, zorder=5.6)
                handles[key] = Line2D([0], [0], marker=marker, color=color, linestyle="none", label=label, markersize=5)
    target = np.asarray(case["observed_xy"]).reshape(-1, 2)
    if len(target):
        axis.scatter(*target.T, s=27, facecolors="none", edgecolors="#16252b", linewidths=2.8, zorder=7)
        axis.scatter(*target.T, s=27, facecolors="none", edgecolors=EVENT_EDGE, linewidths=1.15, zorder=8)
        handles["event"] = Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=EVENT_EDGE,
                                    linestyle="none", label="当日真实评分事件")
    handles["area"] = Line2D([0], [0], color=HPD_COLOR, label="最高密度区（全域面积 5%）")
    return handles


def draw_plate(plate, arms, threshold, output, selection, *, local=False, allow_later=False,
               arms_by_face=None, fold_hits=None):
    plt = plot_setup()
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    figure = plt.figure(figsize=(3.55 * len(arms) + 1, 2.85 * len(plate) + 1.24),
                        layout="constrained", facecolor="#f9fbfc")
    figure.get_layout_engine().set(w_pad=.12, h_pad=.075, hspace=.025, wspace=.04)
    annotated = any(case.get("plot_label") for _, case in plate)
    scene_heights = [.095, 1] * len(plate) if annotated else [1] * len(plate)
    layout = figure.add_gridspec(len(scene_heights) + 2, len(arms) + 1, height_ratios=scene_heights + [.16, .055],
                                 width_ratios=[1] * len(arms) + [.045])
    missing_front = any(not np.isfinite(float(case.get("face_x", np.nan))) for _, case in plate)
    view = "局部及全域" if local and missing_front else "推进线邻域" if local else "全域"
    figure.suptitle(f"{selection}　·　{protocol_label(threshold)}　·　{view}",
                    x=.035, ha="left", fontsize=17, weight="semibold")
    legend = {}
    records = []
    for row, (face, case) in enumerate(plate):
        x, y = case["x_edges"], case["y_edges"]
        date, event_count = str(case["date"]), len(case["observed_xy"])
        cutoff = face_threshold(threshold, face)
        grid_row = 2 * row + 1 if annotated else row
        identity = (f"{face}   {date}   ≥{cutoff / 1000:g} kJ   {event_count} 条评分事件"
                    if isinstance(threshold, dict) else f"{face}   {date}   {event_count} 条评分事件")
        if annotated:
            if case.get("plot_label"):
                identity += f"   ·   {case['plot_label']}"
            banner = figure.add_subplot(layout[grid_row - 1, :])
            banner.set_axis_off()
            banner.text(0, .42, identity, transform=banner.transAxes, fontsize=10, color="#325c73",
                        weight="semibold", va="center")
        row_arms = arms if arms_by_face is None else arms_by_face[face]
        if len(row_arms) != len(arms):
            raise ValueError("Each row needs the same number of models")
        grids = {arm: validate_grid(case[f"{arm}_xy"], x, y) for arm in row_arms}
        peak = max((mass / area).max() for mass, area in grids.values()) * 1e6
        scale = LogNorm(peak / 1000, peak)
        limits = local_extent(case) if local else (x[[0, -1]], y[[0, -1]])
        for col, arm in enumerate(row_arms):
            axis = figure.add_subplot(layout[grid_row, col])
            mass, area = grids[arm]
            values = np.maximum((mass / area).T * 1e6, scale.vmin)
            panel = axis.pcolormesh(x, y, values, cmap="magma", norm=scale, rasterized=True, shading="flat")
            highest = area_mask(mass, area, ranked_cells(mass, area))
            # Draw the selected grid-cell edges exactly, including disjoint patches.
            boundary = footprint_edges(highest, x, y)
            axis.add_collection(LineCollection(boundary, colors="#35404e", linewidths=1.43, alpha=.80, zorder=5.8))
            axis.add_collection(LineCollection(boundary, colors=HPD_COLOR, linewidths=.73, alpha=.96, zorder=6))
            legend.update(reference_lines(axis, case, allow_later))
            axis.set(xlim=limits[0], ylim=limits[1], aspect="equal")
            title = LABELS[arm]
            if fold_hits is not None:
                hit, total = fold_hits[(face, arm)]
                title += f"　·　全期命中 {hit}/{total}"
            axis.set_title(title, loc="left", fontsize=9.5 if fold_hits is not None else 10.5,
                           weight="semibold", pad=4.3)
            if col == 0:
                if not annotated:
                    axis.text(0, 1.17, identity, transform=axis.transAxes,
                              fontsize=10, color="#325c73", weight="semibold", va="bottom")
                axis.set_ylabel("本地 Y（m）", fontsize=8)
            else:
                axis.tick_params(labelleft=False)
            axis.set_xlabel("本地 X（m）", fontsize=8, labelpad=2)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.tick_params(length=2, width=.55, labelsize=7.5, pad=2.5)
            for spine in axis.spines.values():
                spine.set_color("#8cabb5")
                spine.set_linewidth(.45)
            if not local:
                points = np.asarray(case["observed_xy"]).reshape(-1, 2)
                inside = np.all((points >= [x[0], y[0]]) & (points <= [x[-1], y[-1]]), axis=1)
                ix = np.clip(np.searchsorted(x, points[inside, 0], side="right") - 1, 0, len(x) - 2)
                iy = np.clip(np.searchsorted(y, points[inside, 1], side="right") - 1, 0, len(y) - 2)
                records.append({"face": face, "date": date, "threshold_j": cutoff, "events": event_count,
                                "model": arm, "observed_inside_grid": int(inside.sum()),
                                "observed_inside_hpd5": int(highest[ix, iy].sum()), **morphology(mass, x, y)})
        bar = figure.colorbar(panel, cax=figure.add_subplot(layout[grid_row, -1]), extend="min")
        bar.set_label("条件空间密度（km⁻²）", size=8, labelpad=4)
        bar.ax.tick_params(labelsize=7.5, length=2.5)
        bar.outline.set_linewidth(.5)
    axis = figure.add_subplot(layout[-2, :])
    axis.set_axis_off()
    handle_order = ["area", "front", "event", "past_low_xy", "past_primary_xy", *OVERLAY_STYLE]
    axis.legend(handles=[legend[key] for key in handle_order if key in legend], loc="center", ncol=4,
                fontsize=8, frameon=True, facecolor="#273b45", labelcolor="#eaf3f7", edgecolor="none",
                framealpha=1, columnspacing=1.4, handlelength=2.25)
    note = "每行同一对数色标 · 条件为该日发生目标事件 · 按原网格绘制"
    if local:
        note += " · 无可用推进线时展示全域" if missing_front else " · 窗宽含推进线邻域及评分点"
    if fold_hits is not None:
        note += " · 全期命中按每日条件密度最高的 5% 面积计算"
    footer = figure.add_subplot(layout[-1, :])
    footer.set_axis_off()
    footer.text(.5, .5, note, ha="center", va="center", fontsize=7.5, transform=footer.transAxes)
    for suffix in (".png", ".pdf"):
        figure.savefig(output.with_suffix(suffix), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return records


def check_paired_records(folders, threshold, arms, cohort):
    for filename, columns in (("daily_scores.csv", ["date", "events"]),
                              ("event_scores.csv", ["date", "event_id", "ix", "iy"])):
        reference = {}
        for folder in folders:
            path = folder / filename
            if not path.exists():
                continue
            frame = pd.read_csv(path, dtype={"site": str}, usecols=["site", "model", "threshold_j", "cohort", *columns])
            rows = protocol_rows(frame, threshold, cohort)
            rows = rows.loc[rows.model.isin(arms)]
            for (site, model), records in rows.groupby(["site", "model"]):
                ordered = records[columns].sort_values(columns, kind="stable").reset_index(drop=True)
                if not reference.setdefault(site, ordered).equals(ordered):
                    raise ValueError(f"{site} {model} in {folder} has mismatched paired records in {filename}")


def merged_summary(folders, threshold, arms, cohort):
    tables = []
    for folder in folders:
        path = folder / "summary.csv"
        if path.exists():
            source = pd.read_csv(path, dtype={"site": str})
            rows = protocol_rows(source, threshold, cohort)
            tables.append(rows.loc[rows.model.isin(arms)])
    if not tables:
        return None
    joined = pd.concat(tables, ignore_index=True).drop_duplicates(["site", "model"], keep="first")
    if joined.empty:
        return None
    check_paired_records(folders, threshold, arms, cohort)
    for face, rows in joined.groupby("site"):
        if rows[["test_days", "events", "area_m2"]].nunique().max() != 1:
            raise ValueError(f"{face} score rows have different evaluation support")
    joined["capture_5_pct"] = 100 * joined.hit_5 / joined.events.replace(0, np.nan)
    reference = joined.loc[joined.model.eq("gaussian")].set_index("site").mass_nll
    joined["delta_mass_nll"] = joined.mass_nll - joined.site.map(reference)
    return joined


def draw_comparison(summary, arms, output, title, panels, face_labels, *, takeaway=None):
    plt = plot_setup()
    from matplotlib.lines import Line2D

    ordered_faces = [face for face in FACES if face in set(summary.site)]
    figure, axes = plt.subplots(1, len(panels), figsize=(12.5, 4.35), sharey=True,
                                layout="constrained", facecolor="#f9fbfc")
    figure.suptitle(title, x=.045, ha="left", fontsize=16, weight="semibold")
    score = summary.set_index(["site", "model"])
    y = np.arange(len(ordered_faces))
    axes[0].set_yticks(y, [face_labels[face] for face in ordered_faces])
    axes[0].set_ylim(len(y) - .47, -.53)
    for axis, (column, label, unit, lower, upper) in zip(axes, panels):
        axis.set_facecolor("#f9fbfc")
        axis.set_title(label, loc="left", fontsize=10.5, weight="semibold")
        axis.set_xlabel(unit, fontsize=8.5)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e1eaed", linewidth=.85)
        axis.yaxis.set_tick_params(length=0)
        axis.tick_params(labelsize=8.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if column == "delta_mass_nll":
            axis.axvline(0, color="#81929c", linewidth=.9)
        for arm, shift in zip(arms, np.linspace(-.24, .24, len(arms))):
            table = score.loc[score.index.get_level_values("model") == arm].droplevel("model")
            values = table[column].reindex(ordered_faces).to_numpy()
            color, marker = MODEL_STYLES[arm]
            axis.scatter(values, y + shift, color=color, marker=marker, s=36,
                         linewidths=.6, edgecolors="white", zorder=4)
        axis.set_xlim(left=lower, right=upper)
    legend = [Line2D([0], [0], color=MODEL_STYLES[arm][0], marker=MODEL_STYLES[arm][1], markersize=6,
                     linestyle="none", label=LABELS[arm]) for arm in arms if arm in set(summary.model)]
    figure.legend(handles=legend, loc="outside lower center", ncol=max(1, len(legend)), frameon=False,
                  fontsize=8.5, title=takeaway, title_fontsize=7.5)
    figure.savefig(output.with_suffix(".png"), dpi=200, facecolor=figure.get_facecolor())
    figure.savefig(output.with_suffix(".pdf"), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def draw_scores(summary, arms, threshold, output):
    panels = (("delta_mass_nll", "每震位置 NLL 差", "相对固定形状高斯 · 越小越好", None, None),
              ("capture_5_pct", "最高密度 5% 区域的事件命中率", "事件命中率（%） · 越大越好", 0, None),
              ("area_for_80pct_events_pct", "覆盖 80% 事件所需面积", "占全域面积（%） · 越小越好", 0, None))
    labels = {face: face_string(face, threshold, f"{int(row.events):,} 条") for face, row in
              summary.drop_duplicates("site").set_index("site").iterrows()}
    draw_comparison(summary, arms, output, f"整面留出评分　·　{protocol_label(threshold)}", panels, labels)


def matched_season_shapes(nn, analog, arms):
    files = [analog / "morphology_sample.csv", *[nn / face / "morphology_sample.csv" for face in FACES]]
    return summarize_season_shapes(files, arms)


def summarize_season_shapes(files, arms):
    required = ["site", "date", "model", "hpd5_robust_components", "hpd5_axis_ratio", "hpd5_solidity",
                "hpd5_touches_grid_edge", "grid_area_m2", "mass80_area_m2"]
    tables = []
    for path in files:
        if path.exists():
            table = pd.read_csv(path, dtype={"site": str})
            if set(required).issubset(table.columns):
                if "season_sample" in table:
                    table = table.loc[table.season_sample.eq(True)]
                tables.append(table[required])
    if not tables:
        return None
    combined = pd.concat(tables, ignore_index=True).drop_duplicates(["site", "date", "model"], keep="last")
    combined = combined.loc[combined.model.isin(arms)].copy()
    support = combined.groupby(["site", "date"]).model.transform("nunique")
    pairing = combined.loc[support.eq(len(arms))].copy()
    if pairing.empty:
        return None
    pairing["separated_hpd5_pct"] = 100 * pairing.hpd5_robust_components.ge(2)
    pairing["mass80_area_pct"] = 100 * pairing.mass80_area_m2 / pairing.grid_area_m2
    pairing["edge_pct"] = 100 * pairing.hpd5_touches_grid_edge
    return pairing.groupby(["site", "model"], as_index=False).agg(
        dates=("date", "size"), separated_hpd5_pct=("separated_hpd5_pct", "mean"),
        median_axis_ratio=("hpd5_axis_ratio", "median"), median_solidity=("hpd5_solidity", "median"),
        median_mass80_area_pct=("mass80_area_pct", "median"), edge_pct=("edge_pct", "mean"),
    )


def draw_season_shapes(summary, arms, threshold, output):
    panels = (("separated_hpd5_pct", "最高密度区含多个大斑块", "抽样日期占比（%）", -.5, 101),
              ("median_solidity", "最高密度区填充程度", "区域面积 / 凸包面积 · 中位数", 0, 1.015),
              ("median_mass80_area_pct", "包含 80% 预测概率的面积", "全域面积占比（%） · 中位数", 0, None))
    labels = {face: face_string(face, threshold, f"{int(row.dates)} 日") for face, row in
              summary.drop_duplicates("site").set_index("site").iterrows()}
    note = "大斑块要求网格边相连，面积 ≥ 400 m²，估计宽度 ≥ 15 m。"
    draw_comparison(summary, arms, output, f"全期均匀抽样的预测图形　·　{protocol_label(threshold)}",
                    panels, labels, takeaway=note)


def face_string(face, threshold, support):
    cutoff = f"≥{face_threshold(threshold, face) / 1000:g} kJ　" if isinstance(threshold, dict) else ""
    return f"{face}　{cutoff}{support}"


def draw_focus(cases, summary, output, threshold, comparisons):
    needed = {(face, arm) for face, arms in comparisons.items() for arm in arms}
    hits = {(row.site, row.model): (int(row.hit_5), int(row.events)) for row in summary.itertuples()
            if (row.site, row.model) in needed}
    if needed != hits.keys() or any(face not in cases for face in comparisons):
        return False
    draw_plate([(face, cases[face]) for face in comparisons], next(iter(comparisons.values())), threshold, output,
               "高密度区形态与全期命中", local=True, arms_by_face=comparisons, fold_hits=hits)
    return True


def audit_illustrated_scores(shape_rows, folders, threshold, cohort):
    keys = ["site", "date", "model", "threshold_j"]
    matched = shape_rows.rename(columns={"face": "site"})
    columns = {"daily_scores.csv": ["events"], "event_scores.csv": ["event_id", "hit_5"]}
    official = {}
    for filename, fields in columns.items():
        frames = []
        for folder in folders:
            path = folder / filename
            if path.exists():
                record = pd.read_csv(path, dtype={"site": str}, usecols=[*keys, "cohort", *fields])
                frames.append(protocol_rows(record, threshold, cohort))
        if not frames:
            raise ValueError(f"No official scored records found in {filename}")
        official[filename] = pd.concat(frames, ignore_index=True)
    days = official["daily_scores.csv"].drop_duplicates(keys).rename(columns={"events": "scored_events"})
    events = official["event_scores.csv"].drop_duplicates([*keys, "event_id"])
    event_counts = events.groupby(keys, as_index=False).agg(scored_locations=("event_id", "size"),
                                                            scored_hpd5_hits=("hit_5", "sum"))
    audit = matched.merge(days[[*keys, "scored_events"]], on=keys, how="left", validate="one_to_one")
    audit = audit.merge(event_counts, on=keys, how="left", validate="one_to_one")
    audit[["scored_locations", "scored_hpd5_hits"]] = audit[["scored_locations", "scored_hpd5_hits"]].fillna(0).astype(int)
    audit["event_count_matches"] = audit.events.eq(audit.scored_events) & audit.events.eq(audit.scored_locations)
    audit["hpd5_hits_match"] = audit.observed_inside_hpd5.eq(audit.scored_hpd5_hits)
    matches = audit.event_count_matches & audit.hpd5_hits_match
    if not matches.all():
        details = audit.loc[~matches, [*keys, "events", "scored_events", "scored_locations",
                                      "observed_inside_hpd5", "scored_hpd5_hits"]]
        raise ValueError(f"Illustrated events or high-density footprint disagree with evaluator\n{details}")
    return audit.rename(columns={"site": "face"})


def checked_pairs(summary, arms):
    present = set() if summary is None else set(zip(summary.site, summary.model))
    return {(face, arm) for face in FACES for arm in arms} - present


def render_report(plates, summary, shapes, arms, threshold, output, folders, *, cohort, local,
                  allow_later=False, permit_partial=False, fixed=False):
    if not permit_partial and any(len(plate) != len(FACES) for plate in plates):
        missing = [sorted(set(FACES).difference(face for face, _ in plate)) for plate in plates]
        raise ValueError(f"Missing matched test cases (reference, first observed): {missing}")
    if not permit_partial and (missing := checked_pairs(summary, arms)):
        raise ValueError(f"Missing matched model scores: {sorted(missing)}")
    output.mkdir(parents=True, exist_ok=True)
    morphology_rows = []
    for plate, suffix, title in zip(plates, ["reference_maps", "first_event_maps"],
                                   ["预先指定日期的平面落点分布", "首个有评分事件日期的平面落点分布"]):
        if plate:
            morphology_rows.extend(draw_plate(plate, arms, threshold, output / suffix, title, allow_later=allow_later))
            if local:
                draw_plate(plate, arms, threshold, output / f"{suffix}_zoom", title, local=True, allow_later=allow_later)
            print(f"{output / suffix} {len(plate)} faces")
    if morphology_rows:
        audit = pd.DataFrame(morphology_rows)
        if fixed:
            audit = audit_illustrated_scores(audit, folders, threshold, cohort)
            print(f"Audited {len(audit)} illustrated face-date-model rows with zero mismatches")
        audit.to_csv(output / "illustrated_morphology.csv", index=False, encoding="utf-8-sig")
    if summary is not None:
        summary.to_csv(output / "matched_scores.csv", index=False, encoding="utf-8-sig")
        draw_scores(summary, arms, threshold, output / "matched_scores")
        print(f"{output / 'matched_scores'} {len(summary)} rows")
        if fixed:
            cases = {**dict(plates[1]), **{case[0]: case[1] for case in plates[0] if case[0] == "6306"}}
            comparisons = {"6306": ("gaussian", "pooled_kde", "unet"), "7304": ("gaussian", "unet", "unet_ab")}
            focus = output / "focus_6306_7304"
        else:
            cases = dict(plates[0]) if threshold == 5000 else {}
            comparisons = {"7303": ("gaussian", "pooled_kde", "unet"), "6306": ("gaussian", "unet", "unet_ab")}
            focus = output / "focus_7303_6306"
        if draw_focus(cases, summary, focus, threshold, comparisons):
            print(focus)
    if shapes is not None:
        if fixed:
            shapes.insert(1, "threshold_j", shapes.site.map(threshold))
        shapes.to_csv(output / "season_shape_summary.csv", index=False, encoding="utf-8-sig")
        draw_season_shapes(shapes, arms, threshold, output / "season_shapes")
        print(f"{output / 'season_shapes'} {len(shapes)} rows")


def fixed_report(args):
    from fixed_protocol import THRESHOLD_J

    root = args.fixed_root
    sources = [root / name for name in ("nn", "analog", "anchored")]
    folds = [folder / face for folder in sources for face in FACES]
    output = args.output or root / "visuals"
    plates = collect_cases(sources, args.arms, THRESHOLD_J)
    score_arms = (*args.arms, *(arm for arm in ANCHOR_ARMS if arm not in args.arms))
    summary = merged_summary(folds, THRESHOLD_J, score_arms, args.cohort)
    shapes = summarize_season_shapes([fold / "morphology_sample.csv" for fold in folds], args.arms)
    render_report(plates, summary, shapes, args.arms, THRESHOLD_J, output, folds, cohort=args.cohort,
                  local=True, allow_later=args.allow_later, permit_partial=args.permit_partial, fixed=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true", help="Use the fixed threshold for each declared workface")
    parser.add_argument("--fixed-root", type=Path, default=HERE / "fixed")
    parser.add_argument("--category", choices=CATEGORY, help="Render archived same-threshold results")
    parser.add_argument("--nn", type=Path, default=HERE / "nn")
    parser.add_argument("--analog", type=Path, default=HERE / "analog")
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort", default="main")
    parser.add_argument("--arms", nargs="+", choices=LABELS, default=ARMS)
    parser.add_argument("--local", action="store_true", help="Also render matched extents near each advance line")
    parser.add_argument("--allow-later", action="store_true", help="Overlay labelled later engineering assets")
    parser.add_argument("--permit-partial", action="store_true", help="Allow incomplete four-face plates")
    args = parser.parse_args()
    if args.fixed or args.category is None:
        fixed_report(args)
        return
    threshold = CATEGORY[args.category]
    sources = [folder / args.category for folder in (args.nn, args.analog, args.prior)]
    output = (args.output or HERE / "visuals") / args.category
    plates = collect_cases(sources, args.arms, threshold)
    summary = merged_summary(sources, threshold, args.arms, args.cohort)
    shapes = matched_season_shapes(*sources[:2], args.arms)
    render_report(plates, summary, shapes, args.arms, threshold, output, sources, cohort=args.cohort,
                  local=args.local, allow_later=args.allow_later, permit_partial=args.permit_partial)


if __name__ == "__main__":
    main()
