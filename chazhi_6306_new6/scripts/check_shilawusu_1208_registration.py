"""Register a candidate 1208 face frame in CAD only and test catalog cross-checks."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "data/external/shilawusu_1208"
CAD = SITE / "geometry/cad_geometry_audit.json"
INTAKE = SITE / "intake"
EVENTS = INTAKE / "events_intake.csv"
ADVANCE = INTAKE / "production_daily_candidate.csv"
DONGTAN = ROOT.parent / "chazhi_6306_new2/6306_stage02_registration_v3/results/cad_registration.json"
CUT_HANDLE = "1059F"
RECOVERY_HANDLES = ("105A7", "105A8", "105A9", "105B6")
# CAD +Y is north. Local +X is north along advance and local +Y faces west.
CAD_TO_FACE = np.array([[0., 1.], [-1., 0.]])
HOLDOUT_START = "2022-07-01"
LOCATION = re.compile(r"(?:1208|08)面([前后])(\d+(?:\.\d+)?)[mM米]")
ROADWAY = re.compile(r"(辅运|胶运)(?:以)?([里外])(\d+(?:\.\d+)?)[mM米]")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_candidate():
    raw = json.loads(CAD.read_text(encoding="utf8"))
    candidates = raw["map_cad_entities"]["face_and_recovery_extent_candidates"]
    vertices = {r["handle"]: np.array(r["vertices_xy"], dtype=float) for r in candidates}
    cut = vertices[CUT_HANDLE]
    # East endpoint becomes the lower-left cut corner after the face rotation.
    origin = cut[np.argmax(cut[:, 0])]
    local = {handle: (coords - origin) @ CAD_TO_FACE.T for handle, coords in vertices.items()}
    np.testing.assert_allclose(CAD_TO_FACE @ CAD_TO_FACE.T, np.eye(2))
    assert np.linalg.det(CAD_TO_FACE) == 1
    width = float(np.linalg.norm(cut[0] - cut[1]))
    np.testing.assert_allclose(width, np.linalg.norm(local[CUT_HANDLE][0] - local[CUT_HANDLE][1]), atol=1e-10)
    # Independently compare the two long sides of the longest recovery fragment.
    segment = vertices["105A7"]
    long_vectors = [segment[2] - segment[1], segment[3] - segment[0]]
    centerline = np.mean(long_vectors, axis=0)
    angle = math.degrees(math.atan2(*centerline[::-1]))
    assert abs(angle - 90) < 0.02
    return origin, local, width, angle


def catalog_remarks_check(cut_width):
    """Test notes as approximate constraints without promoting the fit to a coordinate tie."""
    advance = {r["date"]: float(r["cumulative_advance_m"]) for r in read_csv(ADVANCE) if r["step_mismatch"] != "1"}
    coordinates, labels, days = [], [], []
    for event in read_csv(EVENTS):
        location = LOCATION.fullmatch(event["location_note"].strip())
        roadway = ROADWAY.fullmatch(event["roadway_note"].strip())
        day = event["date"]
        if not (location and roadway and day in advance):
            continue
        ahead = float(location[2]) * (1 if location[1] == "前" else -1)
        inside = float(roadway[3]) * (1 if roadway[2] == "里" else -1)
        across_from_auxiliary = inside if roadway[1] == "辅运" else cut_width - inside
        coordinates.append((float(event["source_x_m"]), float(event["source_y_m"])))
        labels.append((advance[day] + ahead, across_from_auxiliary))
        days.append(day)

    xy, targets = np.array(coordinates), np.array(labels)
    train = np.array(days) < HOLDOUT_START
    test = ~train
    design = np.column_stack((xy - xy[train].mean(0), np.ones(len(xy))))
    results = {}
    for axis, name in enumerate(("advance_plus_face_note", "lateral_from_auxiliary_note")):
        reference = targets[:, axis]
        linear = np.linalg.lstsq(design[train], reference[train], rcond=None)[0]
        # Unconstrained coefficients are deliberately diagnostic. A real shared metre grid
        # requires a validated rigid transform, not coefficients fitted to workface notes.
        fit = least_squares(lambda p: design[train] @ p - reference[train], linear, loss="soft_l1", f_scale=10)
        assert fit.success
        errors = abs(design[test] @ fit.x - reference[test])
        results[name] = {"linear_xy_coefficients": fit.x[:2].tolist(),
                         "slope_norm": float(np.linalg.norm(fit.x[:2])),
                         "heldout_median_abs_error_m": float(np.median(errors)),
                         "heldout_p90_abs_error_m": float(np.quantile(errors, 0.9))}
    return {"usable_note_rows": len(xy), "fit_rows": int(train.sum()), "heldout_rows": int(test.sum()),
            "heldout_first_date": HOLDOUT_START, "diagnostics": results,
            "interpretation": "catalog notes and reported chainage are approximate; no confirmed common control point"}


def draw_frame(path, local):
    fig, ax = plt.subplots(figsize=(11, 3.1), layout="constrained")
    for handle in RECOVERY_HANDLES:
        xy = local[handle]
        ax.plot(*xy.T, color="#17847e", linewidth=1.8)
    cut = local[CUT_HANDLE]
    ax.plot(*cut.T, color="#c25440", linewidth=2.5, label="South cut candidate (1059F)")
    ax.scatter([0], [0], color="#192a36", zorder=5)
    ax.annotate("Selected vertex (0, 0)", (0, 0), xytext=(30, -68), textcoords="data",
                fontsize=9, arrowprops={"arrowstyle": "-", "color": "#192a36"})
    ax.set(xlabel="Local X along advance (m)", ylabel="Local Y (m)",
           title="1208 candidate face frame in CAD coordinates", xlim=(-100, 2870), ylim=(-105, 390))
    ax.grid(alpha=0.23)
    ax.legend(loc="upper right", frameon=False)
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    origin, local, width, angle = frame_candidate()
    east = json.loads(DONGTAN.read_text(encoding="utf8"))
    assert east["cad_grid_verified"]
    out = SITE / "geometry/cad_local_frame_candidate.json"
    payload = {"status": "CAD_native_candidate_frame",
               "source_sha256": {p.name: file_hash(p) for p in (CAD, EVENTS, ADVANCE, DONGTAN)},
               "dongtan_reference": {"cad_to_catalog_grid_matrix": east["cad_to_world_column_vector_matrix"],
                                     "cad_to_catalog_grid_offset_m": east["cad_to_world_translation_m"],
                                     "catalog_grid_to_face": east["world_to_face_local"],
                                     "grid_holdout_error_max_m": east["grid_validation"]["holdout_max_abs_error_m"]},
               "origin_cad_wcs_xy_m": origin.tolist(), "origin_entity_handle": CUT_HANDLE,
               "origin_end": "east endpoint of south cut candidate; lower-left after rotation",
               "clockwise_degrees": 90, "cad_wcs_to_face_column_matrix": CAD_TO_FACE.tolist(),
               "formula": "X_local=Y_cad-Y_origin; Y_local=X_origin-X_cad",
               "longitudinal_reference_handles": ["B6BF", "100BA", "105A7"],
               "longest_recovery_fragment_centerline_ccw_deg": angle,
               "south_cut_candidate_length_m": width, "south_cut_candidate_local_endpoints_m": local[CUT_HANDLE].tolist(),
               "catalog_remarks_check": catalog_remarks_check(width),
               "catalog_to_cad_transform": None, "mapped_advance_origin": None, "analysis_domain": None}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    draw_frame(out.with_suffix(".png"), local)
    print(f"Verified candidate CAD origin {origin.tolist()}, 90 deg clockwise, recovery check {angle:.6f} deg.")


if __name__ == "__main__":
    main()
