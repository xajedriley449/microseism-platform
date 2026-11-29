"""Audit distinct coal-floor evidence in the mine plan against borehole controls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, distance

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REGISTERED = ROOT / "chazhi_6306_new2/6306_stage02_registration_v3/results"
BOREHOLES = ROOT / "chazhi_st_geology_graph/artifacts/strata/coal_roof_anchors.csv"
FLOOR_LAYER = "3上煤底板标高"
PLAN = ROOT / "chazhi_6306_new6/data/source/project.json"


def surface(xy, heights, query, reach):
    """A labelled surface inside a source hull, with a maximum distance limit."""
    ranges = distance.cdist(query, xy)
    nearest = ranges.min(axis=1)
    supported = (Delaunay(xy).find_simplex(query) >= 0) & (nearest <= reach)
    weights = 1.0 / np.maximum(ranges, 1.e-8) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    return np.where(supported, weights @ heights, np.nan), nearest


def registered_floor():
    frame = pd.read_csv(REGISTERED / "registered_labels.csv")
    labels = frame[frame.layer.eq(FLOOR_LAYER)].copy()
    labels["value"] = pd.to_numeric(labels.text, errors="coerce")
    shift = [250., 250.]
    bounds = [[-50., 0.], [1470., 535.]]
    labels = labels.loc[(labels.value.between(-780., -490.))
                        & (labels.local_u_m.between(bounds[0][0] - shift[0], bounds[1][0] + shift[0]))
                        & (labels.local_v_m.between(bounds[0][1] - shift[1], bounds[1][1] + shift[1]))]
    circles = []
    with (REGISTERED / "registered_geometry.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            if obj["layer"] != FLOOR_LAYER or obj["type"] != "CIRCLE":
                continue
            # Registered closing point repeats the first sample and is omitted for the centre.
            points = np.array(obj["face_local_uv_m"])
            centre = points[:-1].mean(axis=0)
            circles.append({"circle_handle": obj["top_handle"], "x_m": centre[0], "y_m": centre[1]})
    point = pd.DataFrame(circles)
    assert point.circle_handle.is_unique
    paths = distance.cdist(labels[["local_u_m", "local_v_m"]], point[["x_m", "y_m"]])
    near = paths.argmin(axis=1)
    labels = labels.assign(circle_distance_m=paths.min(axis=1), label_handle=labels.source_handle,
                           **point.iloc[near].reset_index(drop=True).to_dict(orient="list"))
    labels["status"] = "circle_unmatched_or_ambiguous"
    prelim = labels.circle_distance_m.lt(20.)
    prelim &= ~labels.circle_handle.duplicated(keep=False)
    labels.loc[prelim, "status"] = "circle_matched"
    labels.to_csv(HERE / "figure_floor_annotation_audit.csv", index=False, encoding="utf-8-sig")
    return labels.loc[prelim], labels


def new_6d2_evidence():
    existing = json.loads(PLAN.read_text(encoding="utf-8"))
    transformation = existing["transform"]
    meta = json.loads((HERE / "6D2.native.json").read_text(encoding="utf-8"))
    by_handle = {row["handle"]: row["text"] for row in meta["entries"]}
    position = np.array([float(by_handle["85FE"].split(":")[1]), float(by_handle["85F5"].split(":")[1])])
    delta = position - np.array(transformation["origin_world_xy_m"])
    angle = np.deg2rad(transformation["clockwise_degrees"])
    xy = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]) @ delta
    elevation = float(by_handle["8606"].split(":")[1])
    bottom_depth, thickness = (float(by_handle[ref]) for ref in ("103F", "D83"))
    return {"borehole_id": "6D2", "source": meta["source"], "sha256": meta["sha256"],
            "xy_world_source_handles": {"X": "85F5", "Y": "85FE"},
            "collar_elevation_handle": "8606", "roof_label_handle": "1560",
            "bottom_depth_handle": "103F", "thickness_handle": "D83",
            "local_x_m": xy[0], "local_y_m": xy[1], "depth_top_m": bottom_depth - thickness,
            "depth_bottom_m": bottom_depth, "conditional_top_z_m": elevation - bottom_depth + thickness,
            "conditional_bottom_z_m": elevation - bottom_depth,
            "native_last_update": meta["native_dates"]["TDUPDATE"],
            "support_6306_domain": bool(-50 <= xy[0] <= 1470 and 0 <= xy[1] <= 535)}


def inspect():
    matched, labels = registered_floor()
    old = pd.read_csv(BOREHOLES)
    new = new_6d2_evidence()
    floor = old.roof_z_proxy_m.to_numpy() - old.coal_thickness_m.to_numpy()
    values, nearest = surface(matched[["x_m", "y_m"]].to_numpy(), matched.value.to_numpy(),
                              old[["x_m", "y_m"]].to_numpy(), 180.)
    comparison = old.assign(borehole_floor_conditional_z_m=floor, mine_plan_floor_proxy_z_m=values,
                            nearest_matched_plan_floor_m=nearest, plan_minus_borehole_m=values - floor)
    comparison.to_csv(HERE / "floor_crosscheck.csv", index=False, encoding="utf-8-sig")
    errors = (values - floor)[np.isfinite(values)]
    result = {"plan_source": "东滩煤矿2024年4月采掘工程平面图, after evaluation period",
              "label_search_radius_m": 20.0, "labels_in_padded_domain": len(labels),
              "text_to_circle_matches": len(matched), "comparisons_in_support": len(errors),
              "floor_difference_rmse_m": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
              "floor_difference_max_abs_m": float(np.max(np.abs(errors))) if len(errors) else None,
              "additional_borehole": new}
    (HERE / "geological_structure_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    inspect()
