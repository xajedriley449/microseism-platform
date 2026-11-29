"""Audit and export registered Dongtan 6306 plan-view geometry."""
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "chazhi_6306_new2"
FREEZE = SRC / "6306_stage02_registration_v3/results"
OUT = ROOT / "artifacts/cad"
PLAN_DATE = "2024-04-30"
ROAD_EVIDENCE = "2021-01-11"
ROAD_GROUP = "6306_upper_coal"
FIELDNAMES = [
    "feature_id", "kind", "x1", "y1", "x2", "y2", "layer", "source_id",
    "graph_group", "grade", "available_from", "historical_evidence_from",
    "date_evidence",
]

# Nominal paired strips. Pull-outs, draw symbols and road-side branches are
# excluded from the centerline construction.
ROAD_EDGES = {
    "transport_inner": ("2E560", "2E528", "2E527", "2E525", "2EEBE"),
    "transport_outer": ("2E526", "2EEC0"),
    "rail_inner": ("2E6A0", "2E69F", "2E69E"),
    "rail_outer": ("2E69D",),
    "crosscut_inner": ("2E55F", "2E5AA", "2E5A6"),
    "crosscut_outer": ("2E52C", "2E59A"),
}
FAULTS = {
    "LF22_candidate": ("181E1", "181E2", "181E7", "181E8", "181E9",
                       "181EA", "181ED", "181EE"),
    "LF48_candidate": ("1903C", "1903D", "19040", "19045", "19046", "19047"),
}
FAULT_LABELS = {"LF22_candidate": "16F22", "LF48_candidate": "19048"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registered_linework(registration):
    source = FREEZE / "registered_geometry.jsonl"
    if digest(source) != "0072d19deb10b2655d7dd17bc3ac75ecde59cd748d7337c15217dfec2d39995b":
        raise ValueError("The source registered geometry snapshot does not match new6.")
    frame = registration["world_to_face_local"]
    theta = math.radians(frame["clockwise_degrees"])
    rotate = np.array([[math.cos(theta), math.sin(theta)],
                       [-math.sin(theta), math.cos(theta)]])
    matrix = np.array(registration["cad_to_world_column_vector_matrix"])
    translation = registration["cad_to_world_translation_m"]
    origin = frame["origin_world_xy_m"]
    records = []
    max_err = 0.0
    with source.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            xy = np.asarray(record["cad_wcs_xyz"])[:, :2]
            local = (xy @ matrix.T + translation - origin) @ rotate.T
            max_err = max(max_err, float(np.max(np.abs(local - record["face_local_uv_m"]))))
            record["xy"] = local
            records.append(record)
    if max_err > 1e-6:
        raise ValueError(f"CAD reprojection mismatch {max_err} m")
    return records, max_err


def nominal_side(record_index, handles, axis):
    """Fit a drawn wall's long runs, weighting each run by length."""
    starts, ends = [], []
    for handle in handles:
        xy = record_index[handle]["xy"]
        by_axis = xy if axis == 0 else xy[:, ::-1]
        delta = np.diff(by_axis, axis=0)
        use = (np.abs(delta[:, 0]) > 12) & (np.abs(delta[:, 1]) < 0.01 * np.abs(delta[:, 0]))
        starts.extend(by_axis[:-1][use])
        ends.extend(by_axis[1:][use])
    starts, ends = np.asarray(starts), np.asarray(ends)
    weights = np.sqrt(np.repeat(np.abs(ends[:, 0] - starts[:, 0]), 2))
    xy = np.stack([starts, ends], axis=1).reshape(-1, 2)
    design = np.column_stack((np.ones(len(xy)), xy[:, 0]))
    intercept, slope = np.linalg.lstsq(design * weights[:, None], xy[:, 1] * weights, rcond=None)[0]
    return np.array([intercept, slope]), [float(xy[:, 0].min()), float(xy[:, 0].max())]


def route_centerlines(record_index):
    sides = {side: nominal_side(record_index, handles, int(side.startswith("crosscut")))
             for side, handles in ROAD_EDGES.items()}
    routes = {}
    for key in ("transport", "rail", "crosscut"):
        inner, outer = sides[f"{key}_inner"], sides[f"{key}_outer"]
        routes[key] = (0.5 * (inner[0] + outer[0]), inner[1], outer[1])
    connector, _, _ = routes["crosscut"]
    junctions = {}
    paths = {}
    for road in ("transport", "rail"):
        (intercept, slope), inner, outer = routes[road]
        x = (connector[0] + connector[1] * intercept) / (1 - connector[1] * slope)
        y = intercept + slope * x
        junctions[road] = (x, y)
        end = min(inner[1], outer[1])
        paths[road] = [(x, y), (end, intercept + slope * end)]
    paths["crosscut"] = [junctions["transport"], junctions["rail"]]
    widths = {}
    for road in ("transport", "rail", "crosscut"):
        inner, outer = sides[f"{road}_inner"][0], sides[f"{road}_outer"][0]
        independent_coord = 130 if road == "crosscut" else 700
        widths[road] = float(abs((inner - outer) @ [1, independent_coord]))
    config = {
        "coincident_junctions_xy_m": junctions,
        "roadway_centerline_separation_m_at_x700": float(abs(
            (routes["rail"][0] - routes["transport"][0]) @ [1, 700])),
        "nominal_path_lengths_m": {k: math.dist(*v) for k, v in paths.items()},
        "nominal_roadway_strip_width_m": widths,
        "axis_coordinate_bounds_of_measured_wall_runs": {k: v[1] for k, v in sides.items()},
    }
    if not 264 < config["roadway_centerline_separation_m_at_x700"] < 268:
        raise ValueError("Rail and transport geometry doesn't match design spacing.")
    return paths, config


def segments(points, feature_id, kind, layer, source_id, grade,
             history="", evidence="", group=""):
    for a, b in zip(points[:-1], points[1:]):
        if math.dist(a, b) >= 1e-3:
            yield {
                "feature_id": feature_id, "kind": kind, "x1": a[0], "y1": a[1],
                "x2": b[0], "y2": b[1], "layer": layer, "source_id": source_id,
                "graph_group": group, "grade": grade, "available_from": PLAN_DATE,
                "historical_evidence_from": history, "date_evidence": evidence,
            }


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_check(rows, outskirts, route_checks, bounds):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    palette = {
        "road_edge": ("#a0a9b2", "Drawn roadway walls", 0.8, "solid"),
        "road_centerline": ("#176178", "Inferred road centerline", 1.8, "solid"),
        "goaf_edge": ("#567a46", "6305 historical goaf outline", 1.3, "solid"),
        "fault_trace": ("#b26035", "Candidate fault traces", 1.5, "solid"),
    }
    fig, (overview, detail) = plt.subplots(1, 2, figsize=(11.8, 4.65),
                                           gridspec_kw={"width_ratios": (3.1, 1)})
    for ax, limits, title in (
        (overview, ((-95, 1510), (-60, 565)), "6306 plan geometry"),
        (detail, ((-37, 60), (-43, 300)), "West junctions"),
    ):
        ax.add_patch(Rectangle(bounds[:2], bounds[2] - bounds[0], bounds[3] - bounds[1],
                               fill=False, ls="--", lw=0.8, ec="#858585"))
        for kind, (color, _, width, style) in palette.items():
            lines = [[(r["x1"], r["y1"]), (r["x2"], r["y2"])]
                     for r in outskirts + rows if r["kind"] == kind]
            ax.add_collection(LineCollection(lines, colors=color, linewidths=width, linestyles=style))
        junctions = np.asarray(list(route_checks["coincident_junctions_xy_m"].values()))
        ax.scatter(*junctions.T, s=13, c="#176178", edgecolors="white", lw=0.4, zorder=5)
        ax.set(xlim=limits[0], ylim=limits[1], xlabel="Face-local X (m)",
               ylabel="Face-local Y (m)", title=title, aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=c, lw=w, label=label) for c, label, w, _ in palette.values()]
    handles.append(Line2D([], [], color="#858585", lw=0.8, ls="--", label="Prediction domain"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.18, top=0.91, wspace=0.05)
    fig.savefig(OUT / "cad_plan_check.png", dpi=175)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    registration_path = FREEZE / "cad_registration.json"
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    (dxf,) = (SRC / "data/raw/materials").rglob("*采掘工程平面图.dxf")
    if digest(dxf) != registration["original_dxf_sha256"]:
        raise ValueError("Mine-plan DXF hash mismatch.")
    geometry, max_error = registered_linework(registration)
    expected = {h for group in (*ROAD_EDGES.values(), *FAULTS.values()) for h in group}
    indexed = {e["top_handle"]: e for e in geometry if e["top_handle"] in expected}
    if expected != set(indexed):
        raise ValueError(f"Missing CAD handles: {expected - set(indexed)}")

    routes, route_checks = route_centerlines(indexed)
    roads = []
    outskirts = []
    for route, points in routes.items():
        ids = ROAD_EDGES[f"{route}_inner"] + ROAD_EDGES[f"{route}_outer"]
        timing = (
            "2021-01-11 retained restart measure references the cut-eye entrance; "
            "design source gives inconsistent plan angles and full junction geometry is inferred"
            if route == "crosscut" else
            "2021-01-11 retained restart measure documents rail/transport existence; "
            "design P42/P66 and 2021-FC-007 corroborate their layout; "
            "2024-04 alignment, inferred junctions and full historical extent unverified"
        )
        roads.extend(segments(
            points, f"6306_{route}", "road_centerline", "煤巷",
            "|".join(ids), "interpreted_centerline", ROAD_EVIDENCE, timing, ROAD_GROUP,
        ))
    for name, handles in ROAD_EDGES.items():
        for h in handles:
            outskirts.extend(segments(indexed[h]["xy"], name, "road_edge", "煤巷", h,
                                       "drawn_road_edge", ROAD_EVIDENCE,
                                       "2024-04 exact road-wall alignment; older documents corroborate road existence"))

    fault_rows = []
    for feature_id, handles in FAULTS.items():
        for handle in handles:
            record = indexed[handle]
            history = "2023-02-08" if feature_id == "LF48_candidate" else ""
            fault_rows.extend(segments(
                record["xy"], feature_id, "fault_trace", record["layer"], handle,
                "interpreted_fault_trace", history,
                f"{FAULT_LABELS[feature_id]} plan label; DXF strokes are candidate trace margins; "
                + ("2022-FC-012 retained 2023-02-08 corroborates LF48 near cut; exact offset differs; "
                   if history else "design P61 names LF22; report revision date unresolved; ")
                + "historical trace geometry/z extent unverified",
            ))

    evidence_path = SRC / "stage05_domain/outputs/engineering_reference_polygons.geojson"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))["features"]
    goaf = next(f for f in evidence if f["properties"]["id"] == "6305_mined_reference")
    props = goaf["properties"]
    if props["source_dxf_sha256"] != registration["original_dxf_sha256"]:
        raise ValueError("Goaf polygon and registration use different mine-plan snapshots.")
    goaf_edges = list(segments(
        goaf["geometry"]["coordinates"][0], props["id"], "goaf_edge",
        "区域颜色|回采记录", "|".join(props["handles"]), "interpreted_goaf_boundary",
        "2018-08-31", "18EBF map labels 2018-08-31 stop; 2021-FC-020 confirms already mined; "
        "outline traced on 2024-04 source",
    ))

    rows = roads + fault_rows + goaf_edges
    write_csv(OUT / "segments.csv", rows, FIELDNAMES)
    write_csv(OUT / "graph_segments.csv", roads, FIELDNAMES)
    write_csv(OUT / "road_edges_audit.csv", outskirts, FIELDNAMES)

    bounds3 = json.loads((ROOT.parent / "chazhi_6306_new6/config/domain.json").read_text(encoding="utf-8"))
    bounds = [bounds3["x_min_m"], bounds3["y_min_m"], bounds3["x_max_m"], bounds3["y_max_m"]]
    layer_roi = Counter()
    for record in geometry:
        xy = record["xy"]
        if np.all(xy.min(axis=0) <= bounds[2:]) and np.all(xy.max(axis=0) >= bounds[:2]):
            layer_roi[record["layer"]] += 1

    audit = {
        "calendar": "Asia/Shanghai",
        "coordinate_system": "new6 unshifted canonical face-local XY metres; plan geometry only",
        "domain_xy_bounds_m": bounds,
        "dxf_source": dxf.relative_to(ROOT.parent).as_posix(),
        "dxf_sha256": digest(dxf),
        "registration_path": registration_path.relative_to(ROOT.parent).as_posix(),
        "registration_sha256": digest(registration_path),
        "registered_geometry_sha256": digest(FREEZE / "registered_geometry.jsonl"),
        "recomputed_cad_xy_max_difference_m": max_error,
        "grid_reference_max_holdout_residual_m": registration["grid_validation"]["holdout_max_abs_error_m"],
        "grid_spacing_cad_units_means_m": [registration["grid_validation"][a]["median_grid_spacing_cad_units"] for a in ("X", "Y")],
        "field_survey_verified": False,
        "cad_z_datum_used": False,
        "layer_record_counts_bbox_intersection": dict(sorted(layer_roi.items())),
        "segment_counts": dict(Counter(r["kind"] for r in rows)),
        "feature_counts": dict(Counter(kind for kind, _ in {(r["kind"], r["feature_id"]) for r in rows})),
        "fault_handles": FAULTS,
        "fault_label_handles": FAULT_LABELS,
        "goaf_polygon_source": evidence_path.relative_to(ROOT.parent).as_posix(),
        "goaf_area_m2": props["area_m2"],
        "xy_roadway_checks": route_checks,
        "retrospective_geometry_only": True,
        "historical_evidence_date_meaning": "Earliest stated physical/retained document evidence by feature, not the release date of exact plan alignment.",
        "plan_availability_date_meaning": "2024-04-30 is conservative drawing edition month-end proxy; exact receipt date unknown.",
        "historical_eval_end": bounds3["calendar"][1],
        "strict_asof_eligible_segment_count": 0,
    }
    (OUT / "cad_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_check(rows, outskirts, route_checks, bounds)
    print(audit["segment_counts"], route_checks, flush=True)


if __name__ == "__main__":
    main()
