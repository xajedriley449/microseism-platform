"""Verify the 6306 borehole anchors and expose the conditional 3上煤 roof proxy."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts" / "strata"
ANCHOR_PATH = OUTPUT / "coal_roof_anchors.csv"
OLD = ROOT.parent / "chazhi_6306_new2"
MAIN = ROOT.parent / "chazhi_6306_new6"
ANCHOR_SOURCE = ROOT.parent / "chazhi_6306_new4" / "data" / "reference" / "coal3_anchors.csv"
BATCHES = (
    OLD / "stage03_boreholes",
    OLD / "stage03_boreholes_batch2",
)
SUPPORT_RADIUS_M = 350.0


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as reader:
        return list(csv.DictReader(reader))


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as writer:
        table = csv.DictWriter(writer, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def _idw(distances_m: np.ndarray, values: np.ndarray) -> np.ndarray:
    nearest = distances_m.argmin(axis=-1)
    exact = distances_m.min(axis=-1) < 1e-9
    weights = 1.0 / np.maximum(distances_m, 1e-9) ** 2
    interpolated = (weights @ values) / weights.sum(axis=-1)
    return np.where(exact, values[nearest], interpolated)


def roof_proxy(xy_m, anchor_path: Path = ANCHOR_PATH):
    """Return (roof_z_proxy_m, support_mask, nearest_m) at local metric XY.

    XY can have arbitrary leading dimensions and must end in a 2-vector.
    Roof elevation is NaN outside the collar hull, beyond 350 m from a
    collar, or for nonfinite XY. Apply any Z offset only to this proxy.
    """
    rows = _rows(Path(anchor_path))
    positions = np.array([[float(r["x_m"]), float(r["y_m"])] for r in rows])
    heights = np.array([float(r["roof_z_proxy_m"]) for r in rows])

    coordinates = np.asarray(xy_m, dtype=float)
    if not coordinates.ndim or coordinates.shape[-1] != 2:
        raise ValueError("xy_m must end in a 2-vector")

    flat = coordinates.reshape(-1, 2)
    finite = np.isfinite(flat).all(axis=-1)
    nearest = np.full(len(flat), np.nan)
    heights_out = np.full(len(flat), np.nan)
    supported = np.zeros(len(flat), dtype=bool)
    distances = np.linalg.norm(flat[finite, None, :] - positions[None, :, :], axis=-1)
    nearest[finite] = distances.min(axis=-1)
    inside = Delaunay(positions).find_simplex(flat[finite]) >= 0
    supported[finite] = inside & (nearest[finite] <= SUPPORT_RADIUS_M)
    heights_out[supported] = _idw(distances[supported[finite]], heights)
    shape = coordinates.shape[:-1]
    return heights_out.reshape(shape), supported.reshape(shape), nearest.reshape(shape)


def _native_number(doc, handle: str) -> float:
    return float(re.sub(r"\s+", "", doc.entitydb[handle].dxf.text))


def _completion(doc) -> tuple[str, str]:
    label = doc.entitydb["139"]
    if "竣工日期" not in label.dxf.text:
        raise ValueError("Unexpected borehole title block")
    row = label.dxf.insert.y
    entries = [
        text for text in doc.modelspace().query("TEXT")
        if abs(text.dxf.insert.y - row) < 1e-8 and 68.9 < text.dxf.insert.x < 70
    ]
    if len(entries) != 1:
        raise ValueError("Cannot isolate the original completion date")
    entry = entries[0]
    y, m, d = map(int, re.findall(r"\d+", entry.dxf.text))
    return date(y, m, d).isoformat(), entry.dxf.handle


def verify_anchors() -> tuple[list[dict], list[dict]]:
    import ezdxf

    combined = BATCHES[-1] / "outputs"
    collars = _rows(combined / "all_eight_collars.csv")
    bank_rows = _rows(combined / "all_coal3_comparison.csv")
    selected = {r["borehole_id"]: r for r in _rows(ANCHOR_SOURCE)}
    candidates = {r["interval_id"]: r for r in bank_rows}
    source_registration = MAIN / "data" / "source" / "project.json"
    transform = json.loads(source_registration.read_text(encoding="utf-8"))["transform"]
    origin = np.array(transform["origin_world_xy_m"])
    angle = math.radians(transform["clockwise_degrees"])
    clockwise = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    anchor_rows = []
    evidence_rows = []
    for collar in collars:
        hole = collar["borehole_id"]
        drawing = next(p for b in BATCHES if (p := b / "inputs" / "dxf" / collar["source_file"]).is_file())
        digest = hashlib.sha256(drawing.read_bytes()).hexdigest()
        if digest != collar["source_sha256"]:
            raise ValueError(f"Source DXF changed for {hole}")
        doc = ezdxf.readfile(drawing)
        completed, completion_handle = _completion(doc)
        header = json.loads(collar["header_refs"])
        source_x, source_y, collar_z, terminal_depth = (
            _native_number(doc, header[key]["handle"])
            for key in ("source_X", "source_Y", "collar_z", "terminal_depth")
        )
        local_xy = clockwise @ (np.array([source_y + 19000000.0, source_x]) - origin)
        prior_xy = np.array([float(collar["local_u_m"]), float(collar["local_v_m"])])
        reg_delta = float(np.linalg.norm(local_xy - prior_xy))
        if reg_delta > 1e-6:
            raise ValueError(f"Legacy local registration mismatch for {hole}")
        anchor = selected.get(hole)
        evidence = {
            "borehole_id": hole,
            "source_dxf": drawing.relative_to(ROOT.parent).as_posix(),
            "source_sha256": digest,
            "completion_date_bjt": completed,
            "completion_handle": completion_handle,
            "source_title_x_m": source_x,
            "source_title_y_m": source_y,
            "collar_elevation_m": collar_z,
            "terminal_depth_m": terminal_depth,
            "x_m": local_xy[0],
            "y_m": local_xy[1],
            "plan_symbol_handle": collar["plan_symbol_handle"],
            "plan_symbol_layer": collar["plan_symbol_layer"],
            "collar_plan_xy_delta_m": float(collar["collar_plan_xy_discrepancy_m"]),
            "recomputed_local_xy_delta_m": reg_delta,
            "has_3shangmei": bool(anchor),
        }
        evidence_rows.append(evidence)
        if anchor is None:
            if any(row["borehole_id"] == hole for row in bank_rows):
                raise ValueError(f"Missing source-selection rule for {hole}")
            continue
        source = candidates[anchor["source_interval_id"]]
        bottom_depth = _native_number(doc, source["bottom_handle"])
        thickness = _native_number(doc, source["thickness_handles"])
        top_depth = bottom_depth - thickness
        roof_z = collar_z - top_depth
        if not math.isclose(roof_z, float(anchor["conditional_coal_top_z_m"]), abs_tol=1e-8):
            raise ValueError(f"Roof depth cannot be reproduced for {hole}")
        span = np.ptp([
            float(row["top_depth_m"]) for row in bank_rows if row["borehole_id"] == hole
        ])
        anchor_rows.append({
            "borehole_id": hole,
            "x_m": local_xy[0],
            "y_m": local_xy[1],
            "roof_z_proxy_m": roof_z,
            "coal_thickness_m": thickness,
            "available_by_bjt": "",
            "strict_eligible": False,
            "completion_date_bjt": completed,
            "source_interval_id": anchor["source_interval_id"],
            "source_bank": source["bank"],
            "bottom_depth_handle": source["bottom_handle"],
            "thickness_handle": source["thickness_handles"],
            "top_depth_m": top_depth,
            "bottom_depth_m": bottom_depth,
            "roof_depth_bank_span_m": span,
            "common_seismic_z_datum_verified": False,
            "borehole_trajectory_verified": False,
        })
    if {row["borehole_id"] for row in anchor_rows} != set(selected):
        raise ValueError("Missing verified anchor")
    return anchor_rows, evidence_rows


def _centers(start, end, nominal):
    edges = np.r_[np.arange(start, end, nominal), end]
    return (edges[:-1] + edges[1:]) / 2.0


def _audit_summary(anchors, evidence):
    positions = np.array([[r["x_m"], r["y_m"]] for r in anchors])
    heights = np.array([r["roof_z_proxy_m"] for r in anchors])
    interpolated, known, distance = roof_proxy(positions)
    if not known.all() or not np.allclose(interpolated, heights) or distance.max() > 1e-9:
        raise AssertionError("IDW must reproduce each anchor")
    outside, known, _ = roof_proxy([[10000, 10000], [math.nan, 0]])
    if known.any() or not np.isnan(outside).all():
        raise AssertionError("Out-of-support queries must remain unknown")

    withheld = []
    for i, row in enumerate(anchors):
        keep = np.arange(len(anchors)) != i
        distance = np.linalg.norm(positions[keep] - positions[i], axis=-1)
        z = _idw(distance, heights[keep]).item()
        supported = Delaunay(positions[keep]).find_simplex(positions[i]).item() >= 0
        supported = supported and distance.min() <= SUPPORT_RADIUS_M
        withheld.append({
            "borehole_id": row["borehole_id"],
            "roof_idw_z_m_unmasked": z,
            "roof_z_proxy_m": heights[i],
            "error_m": z - heights[i],
            "nearest_remaining_m": distance.min(),
            "passes_hull_and_radius": bool(supported),
        })
    _write_rows(OUTPUT / "roof_leave_one_hole_out.csv", withheld)
    metrics = {
        "raw_column_count": len(evidence),
        "coal_roof_anchor_count": len(anchors),
        "anchor_roof_range_m": [heights.min().item(), heights.max().item()],
        "recorded_completion_max": max(r["completion_date_bjt"] for r in anchors),
        "availability_or_3d_datum_strict_eligible_count": 0,
        "holdout_idw_rmse_m_unmasked": math.sqrt(np.mean([r["error_m"] ** 2 for r in withheld])),
        "holdout_max_abs_m_unmasked": max(abs(r["error_m"]) for r in withheld),
        "holdout_passing_hull_and_radius": sum(r["passes_hull_and_radius"] for r in withheld),
        "maximum_collar_plan_xy_difference_m": max(r["collar_plan_xy_delta_m"] for r in evidence),
        "support_distance_m": SUPPORT_RADIUS_M,
        "roof_z_offset_m": 0.0,
    }

    domain = json.loads((MAIN / "config" / "domain.json").read_text(encoding="utf-8-sig"))
    x = _centers(domain["x_min_m"], domain["x_max_m"], domain["xy_cell_m"])
    y = _centers(domain["y_min_m"], domain["y_max_m"], domain["xy_cell_m"])
    raster = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1)
    roof, mask, nearest = roof_proxy(raster)
    np.savez_compressed(
        OUTPUT / "coal_roof_grid.npz",
        x_centers_m=x,
        y_centers_m=y,
        coal_roof_z_yx_m=roof,
        support_yx=mask,
        nearest_borehole_yx_m=nearest,
    )
    metrics["new6_xy_center_support_n"] = int(mask.sum())
    metrics["new6_xy_center_total_n"] = mask.size

    metrics["event_counts_by_split"] = {}
    rows = _rows(MAIN / "data" / "source" / "events_local.csv")
    axes = ("x", "y", "z")
    coordinate_columns = ("local_x_m", "local_y_m", "z_m")
    bounds = [(domain[f"{axis}_min_m"], domain[f"{axis}_max_m"]) for axis in axes]
    chosen = [
        row for row in rows
        if float(row["energy_j"]) >= 10000 and all(
            low <= float(row[column]) <= high
            for column, (low, high) in zip(coordinate_columns, bounds, strict=True)
        )
    ]
    event_xy = [[float(r["local_x_m"]), float(r["local_y_m"])] for r in chosen]
    _, event_mask, _ = roof_proxy(event_xy)
    for row, supported in zip(chosen, event_mask, strict=True):
        year = int(row["timestamp"][:4])
        split = "train" if year <= 2021 else "validation" if year == 2022 else "evaluation"
        counts = metrics["event_counts_by_split"].setdefault(split, {"total_cd": 0, "xy_supported_cd": 0})
        counts["total_cd"] += 1
        counts["xy_supported_cd"] += int(supported)
    (OUTPUT / "roof_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    anchor_rows, evidence_rows = verify_anchors()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _write_rows(ANCHOR_PATH, anchor_rows)
    _write_rows(OUTPUT / "column_source_audit.csv", evidence_rows)
    _audit_summary(anchor_rows, evidence_rows)
