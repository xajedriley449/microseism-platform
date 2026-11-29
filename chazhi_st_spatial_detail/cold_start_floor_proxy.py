"""Audit a proposed 7303 -> 7304 floor-elevation sensitivity before training."""

from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory, gettempdir
from types import SimpleNamespace
import warnings

import ezdxf
from ezdxf.path import make_path
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import LineString, Point, box

from cold_start_plan import make_target_spec
from cold_start_strata import AVAILABILITY_2023_MAP, OUTPUT, ZHAOLOU_FRAMES, ZHAOLOU_MAP, local_points, read_json
from extract_geometry import export_dxf


LAYER = "t20底板等高线"
DAYS_LAG = 2
FIRST_ISSUE = str(np.datetime64(AVAILABILITY_2023_MAP) + np.timedelta64(DAYS_LAG, "D"))
TRACE_STEP_M = 12.
MAX_TRIANGLE_EDGE_M = 300.
MAX_NEAREST_POINT_M = 150.
TRACE_TYPES = {"LWPOLYLINE", "POLYLINE", "LINE", "SPLINE"}
FOLDER = OUTPUT / "dated_floor_proxy"


def labeled_traces(dxf):
    drawing = ezdxf.readfile(dxf)
    traces, labels = {}, []
    for entity in drawing.modelspace():
        if entity.dxf.layer != LAYER:
            continue
        handle, typ = entity.dxf.handle, entity.dxftype()
        if typ == "TEXT" and re.fullmatch(r"-\d+(\.\d+)?", entity.dxf.text.strip()):
            first = entity.dxf.insert
            other = entity.dxf.get("align_point", first)
            labels.append((handle, float(entity.dxf.text), np.asarray([first.vec2, other.vec2])))
        if typ in TRACE_TYPES:
            points = np.asarray([(point.x, point.y) for point in make_path(entity).flattening(.65)])
            if len(points) >= 2:
                traces[handle] = points

    output, associations = {}, []
    for name, frame in read_json(ZHAOLOU_FRAMES).items():
        origin, axes = frame["origin_cad_xy"], frame["local_axes_cad_columns"]
        first, last, low, high = frame["panel_bounds"]
        region = box(first - 180, low - 180, last + 180, high + 180)
        local = {key: LineString(local_points(coords, origin, axes)) for key, coords in traces.items()}
        local = {key: line for key, line in local.items() if line.length > 3 and line.intersects(region)}
        candidates = {}
        for handle, value, xy in labels:
            mark, anchor = (Point(p) for p in local_points(xy, origin, axes))
            if not region.covers(mark):
                continue
            if mark.distance(anchor) > 70:
                anchor = mark
            ranked = sorted((min(line.distance(mark), line.distance(anchor)), key) for key, line in local.items())
            (first_distance, key), (second_distance, _) = ranked[:2]
            accepted = first_distance <= 12 and second_distance - first_distance >= 10 and local[key].length >= 25
            associations.append({"face": name, "text_handle": handle, "value_m": value, "trace_handle": key,
                                 "closest_distance_m": first_distance, "second_distance_m": second_distance,
                                 "trace_length_m": local[key].length, "geometry_rule_accepted": accepted})
            if accepted:
                candidates.setdefault(key, set()).add(value)
        output[name] = {key: (local[key], next(iter(values))) for key, values in candidates.items() if len(values) == 1}
    return output, pd.DataFrame(associations), drawing.header.get("$TDUPDATE")


def sampled_traces(traces):
    clouds = []
    levels = []
    for trace, level in traces.values():
        nodes = np.linspace(0, trace.length, int(np.ceil(trace.length / TRACE_STEP_M)) + 1)
        coords = np.asarray([trace.interpolate(node).coords[0] for node in nodes])
        clouds.append(coords)
        levels.append(np.full(len(coords), level))
    points, values = np.concatenate(clouds), np.concatenate(levels)
    distinct, index = np.unique(np.round(points, decimals=3), axis=0, return_index=True)
    return distinct, values[index]


class Floor:
    def __init__(self, traces):
        xy, self.levels = sampled_traces(traces)
        self.mesh = Delaunay(xy)
        self.distance = cKDTree(xy)
        triangles = xy[self.mesh.simplices]
        lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=-1)
        self.usable = (lengths.max(axis=1) <= MAX_TRIANGLE_EDGE_M) & (np.ptp(self.levels[self.mesh.simplices], axis=1) > 0)

    def evaluate(self, xy):
        tri = self.mesh.find_simplex(xy)
        clipped = tri.clip(min=0)
        usable = (tri >= 0) & self.usable[clipped] & (self.distance.query(xy)[0] <= MAX_NEAREST_POINT_M)
        index = tri[usable]
        transform = self.mesh.transform[index]
        bary = np.einsum("nij,nj->ni", transform[:, :2], xy[usable] - transform[:, 2])
        weights = np.column_stack((bary, 1. - bary.sum(axis=1)))
        out = np.full(len(xy), np.nan)
        out[usable] = np.einsum("ij,ij->i", self.levels[self.mesh.simplices[index]], weights)
        return out


def floor_grid(model, edges, panel):
    x, y = tuple((axis[:-1] + axis[1:]) / 2 for axis in edges)
    gx, gy = np.meshgrid(x, y, indexing="ij")
    floor = model.evaluate(np.column_stack((gx.ravel(), gy.ravel()))).reshape(gx.shape)
    x0, x1, y0, y1 = panel
    inside = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
    panel_values = floor[inside]
    has_panel = np.isfinite(panel_values).any()
    is_known = np.isfinite(floor)
    median = float(np.nanmedian(panel_values)) if has_panel else None
    stats = {"known_grid_cells": int(np.isfinite(floor).sum()), "grid_cells": int(floor.size),
             "known_panel_cells": int(np.isfinite(panel_values).sum()), "panel_cells": int(panel_values.size),
             "supported_floor_median_m": median,
             "supported_floor_range_m": [float(np.nanmin(floor)), float(np.nanmax(floor))] if is_known.any() else None}
    return floor, stats


def trace_validation(traces):
    rows = []
    for handle, (trace, level) in traces.items():
        retained = {key: record for key, record in traces.items() if key != handle}
        if len({value for _, value in retained.values()}) < 2:
            continue
        points, expected = sampled_traces({handle: (trace, level)})
        values = Floor(retained).evaluate(points)
        support = np.isfinite(values)
        rows.append({"trace_handle": handle, "known_level_m": level, "validation_points": len(points),
                     "predicted_validation_points": int(support.sum()),
                     "mean_abs_error_m_on_supported": float(np.abs(values[support] - expected[support]).mean()) if support.any() else None})
    return rows


def draw_coverage(specs, surfaces, traces):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for axis, (name, spec) in zip(axes, specs.items(), strict=True):
        floor, stats = surfaces[name]
        x0, x1, y0, y1 = spec.panel_bounds
        x, y = spec.edges
        plot = axis.pcolormesh(x, y, np.ma.masked_invalid(floor.T), cmap="cividis", vmin=-980, vmax=-820, shading="flat")
        for trace, _ in traces[name].values():
            axis.plot(*trace.xy, color="#6c5545", lw=1.1, alpha=.95)
        axis.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ls="--", lw=1.5, edgecolor="#171717"))
        axis.set(title=f"{name} · {stats['known_panel_cells']:,} of {stats['panel_cells']:,} panel cells supported",
                 xlabel="Along face advance (m)", ylabel="Across face advance (m)",
                 xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal")
    figure.suptitle("Where dated floor contours support local interpolation")
    figure.colorbar(plot, ax=axes, shrink=.66, label="CAD coal-floor elevation (m)")
    figure.supxlabel("Dashed outline shows the nominal workface. Brown lines are labeled native contours. Blank areas lack local support.", fontsize=10)
    figure.savefig(FOLDER / "floor_coverage.png", dpi=175)
    plt.close(figure)


def run(args):
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.reuse_extracted:
        records = read_json(FOLDER / "contour_traces.geojson")
        traces = {name: {} for name in ("7303", "7304")}
        for obj in records["features"]:
            prop = obj["properties"]
            traces[prop["face"]][prop["native_trace_handle"]] = (LineString(obj["geometry"]["coordinates"]), prop["floor_m"])
    else:
        native = args.dxf or Path(gettempdir()) / "codex-zhaolou7304-ifpmzbcs/mine/drawing.dxf"
        context = nullcontext(native) if native.exists() else TemporaryDirectory(prefix="cold_start_strata_cad_")
        with context as search:
            native = search if isinstance(search, Path) else export_dxf(Path(search))
            traces, associations, update = labeled_traces(native)
        associations.to_csv(FOLDER / "contour_label_associations.csv", index=False)
        features = [{"type": "Feature", "properties": {"face": face, "native_trace_handle": key, "floor_m": level},
                     "geometry": {"type": "LineString", "coordinates": list(trace.coords)}}
                    for face, lines in traces.items() for key, (trace, level) in lines.items()]
        records = {"type": "FeatureCollection", "native_cad": str(ZHAOLOU_MAP), "native_header_update_julian_day": update,
                   "cad_layer": LAYER, "coordinates": "Local engineering XY metres, see zhaolou_frames.json", "features": features}
        (FOLDER / "contour_traces.geojson").write_text(json.dumps(records, ensure_ascii=False) + "\n", encoding="utf-8")
    checks = pd.DataFrame([{"face": face, **row} for face, records in traces.items() for row in trace_validation(records)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)
        checks.to_csv(FOLDER / "leave_one_trace_out.csv", index=False)

    nominal = {name: make_target_spec(SimpleNamespace(name=name, dates=np.array(["2026-01-01"]))) for name in traces}
    surfaces = {name: floor_grid(Floor(traces[name]), spec.edges, spec.panel_bounds) for name, spec in nominal.items()}
    metadata = {"scope": "Exploratory 7303 -> 7304 same-mine CAD floor-relief proxy only, not observed roof, strata or burial.",
                "source_map_available_from": AVAILABILITY_2023_MAP, "source_first_admissible_issue": FIRST_ISSUE,
                "source_exclusive_prelaunch_cutoff": nominal["7304"].strict_before,
                "contour_levels_by_face_m": {name: sorted({z for _, z in lines.values()}) for name, lines in traces.items()},
                "nominal_grid_finite_coverage": {name: surfaces[name][1] for name in nominal},
                "leave_one_trace_out_validation_points": checks.groupby("face")["validation_points"].sum().to_dict(),
                "leave_one_trace_out_supported_points": checks.groupby("face")["predicted_validation_points"].sum().to_dict(),
                "interpolation": {"nearest_label_trace_max_distance_m": 12., "nearest_label_trace_min_gap_to_second_m": 10.,
                                  "delaunay_distinct_levels": True, "triangle_edge_max_m": MAX_TRIANGLE_EDGE_M,
                                  "nearest_triangle_sample_max_m": MAX_NEAREST_POINT_M}}
    arrays = {f"{name}_{label}": value for name, spec in nominal.items()
              for label, value in zip(("x_edges", "y_edges", "floor_proxy_m"), (*spec.edges, surfaces[name][0]), strict=True)}
    np.savez_compressed(FOLDER / "engineering_only_floor_coverage.npz", **arrays)
    draw_coverage(nominal, surfaces, traces)
    jointly_supported = all(surface[1]["known_panel_cells"] > 0 for surface in surfaces.values())
    metadata.update({"status": "panel_presence_gate_met" if jointly_supported else "no_joint_spatial_support",
                     "model_fit": False, "target_event_catalogue_read": False})
    if not jointly_supported:
        metadata["failure"] = ("At least one nominal panel does not lie between locally nearby distinct independently "
                               "labeled floor contours. No eligible source feature for a matched proxy ablation.")
    (FOLDER / "protocol_and_results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", type=Path)
    parser.add_argument("--reuse-extracted", action="store_true")
    run(parser.parse_args())
