"""Check whether measured 6306 coal thickness supports a chronological field ablation."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from cold_start_plan import make_target_spec
from cold_start_strata import OUTPUT, POINT_RADIUS_M, ROOT, STRATA_6306, read_json
from combination_design import face_segments, load_all
from fixed_protocol import primary_event_mask, threshold_for


FOLDER = OUTPUT / "6306_coal_thickness"
COHORT = ROOT / "chazhi_environment_contribution/inputs/release_strict_6306.csv"
ADDITIONAL_HOLE = ROOT / "chazhi_st_etas_challenge/engineering_remediation_6306/strata/geological_structure_audit.json"
MIN_SUPPORTED_VALIDATION_HOLES = 3


def geometry(anchors, xy):
    distance = np.linalg.norm(xy[:, None, :] - anchors[None, :, :], axis=-1)
    inside = Delaunay(anchors).find_simplex(xy) >= 0
    nearest = distance.min(axis=1)
    return distance, inside, nearest


def pass_support(inside, distance):
    return inside & (distance <= POINT_RADIUS_M)


def interpolate(distance, thickness):
    weights = np.maximum(distance, 1e-9) ** -2
    return (weights @ thickness) / weights.sum(axis=1)


def thickness_validation(anchors, thickness, readings):
    rows = []
    for index, name in enumerate(readings.borehole_id):
        kept = np.arange(len(anchors)) != index
        distances, inside, near = geometry(anchors[kept], anchors[[index]])
        prediction = interpolate(distances, thickness[kept])[0]
        rows.append({"borehole": name, "logged_coal_thickness_m": thickness[index],
                     "unmasked_loo_idw_thickness_m": prediction, "loo_mean_baseline_m": thickness[kept].mean(),
                     "inside_remaining_hull": bool(inside[0]), "nearest_remaining_collar_m": near[0],
                     "passes_hull_and_350m": bool(pass_support(inside, near)[0])})
    return pd.DataFrame(rows)


def summarize_validation(rows):
    report = {}
    for name, cohort in (("all_unmasked", rows), ("within_loo_support", rows.loc[rows.passes_hull_and_350m])):
        actual = cohort.logged_coal_thickness_m
        report[name] = {"n": len(cohort), "idw_rmse_m": float(np.sqrt(np.mean((actual - cohort.unmasked_loo_idw_thickness_m)**2))),
                        "remaining_hole_mean_rmse_m": float(np.sqrt(np.mean((actual - cohort.loo_mean_baseline_m)**2)))}
    return report


def coverage_of_matched_cohort(anchors):
    site = load_all(("6306",))["6306"]
    release = pd.read_csv(COHORT, dtype={"date": str})
    front_known = np.isfinite(face_segments(site)).all(axis=(1, 2))
    date = site.dates[site.event_day]
    mask = primary_event_mask(site)
    x0, x1, y0, y1 = make_target_spec(SimpleNamespace(name="6306", dates=site.dates)).panel_bounds
    x, y = site.event_xy.T
    panel = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    _, hull, nearest = geometry(anchors, site.event_xy)
    known = pass_support(hull, nearest)
    result = []
    for split, records in release.loc[release.eligible_strict.eq(1)].groupby("split", sort=False):
        days = np.isin(site.dates, records.date) & site.eligible
        for need_front in (False, True):
            select = days & front_known if need_front else days
            events = select[site.event_day] & mask
            subset = events & known
            result.append({"period": split, "require_D2_front": need_front, "eligible_issue_days": int(select.sum()),
                           "first_day": min(site.dates[select]), "last_day": max(site.dates[select]),
                           "recorded_ge_10kJ_events": int(events.sum()), "ge_10kJ_days_with_event": len(np.unique(date[events])),
                           "events_inside_coal_thickness_geometry_mask": int(subset.sum()),
                           "days_with_event_inside_geometry_mask": len(np.unique(date[subset])),
                           "events_inside_panel_and_geometry_mask": int((subset & panel).sum()),
                           "months_with_event_inside_geometry_mask": len(np.unique(date[subset].astype("datetime64[M]")))})
    return pd.DataFrame(result)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    readings = pd.read_csv(STRATA_6306 / "coal_roof_anchors.csv")
    thickness = readings.coal_thickness_m.to_numpy()
    anchors = readings[["x_m", "y_m"]].to_numpy()
    loo = thickness_validation(anchors, thickness, readings)
    loo.to_csv(FOLDER / "leave_one_coal_thickness_out.csv", index=False)
    support = coverage_of_matched_cohort(anchors)
    support.to_csv(FOLDER / "chronological_event_support.csv", index=False)

    check = read_json(ADDITIONAL_HOLE)["additional_borehole"]
    xy = np.asarray([[check["local_x_m"], check["local_y_m"]]])
    _, hull, near = geometry(anchors, xy)
    external = {"name": check["borehole_id"], "source": check["source"], "collar_xy_m": xy[0].tolist(),
                "logged_coal_thickness_m": round(check["depth_bottom_m"] - check["depth_top_m"], 2),
                "inside_legacy_hull": bool(hull[0]), "nearest_legacy_collar_m": float(near[0]),
                "passes_hull_and_350m": bool(pass_support(hull, near)[0])}
    validation = summarize_validation(loo)
    qualified = validation["within_loo_support"]["n"] + int(external["passes_hull_and_350m"])
    provenance = {"study": "Within-6306 engineering-only feasibility audit, dated early/validation/held catalogue split; no cross-workface evidence.",
                  "measurement": "3-upper coal intervals digitized from original CAD drilling or logging columns. Values are physical borehole thickness observations; coal-intercept XY remains conditional on mapped collar because surveyed trajectories are absent. A common seismic Z datum is unnecessary for this 2D variable, whereas surface availability and intercept horizontal alignment still matter.",
                  "earliest_observed_drilling_completion": min(readings.completion_date_bjt),
                  "last_observed_drilling_completion": max(readings.completion_date_bjt),
                  "timestamp_limitation": "Column observation dates precede the source period. Historical distribution/access metadata are absent.",
                  "thickness_range_m": [float(thickness.min()), float(thickness.max())],
                  "support_rule": "Original fixed 350 m radius and inside retained point hull; inverse-distance squared. No extrapolated values are admitted.",
                  "prerequisite_for_trial": "At least three spatially supported independent retained-hull check holes to inspect repeatability across multiple nearby positions before outcome scores. This is a study design decision, not a mining standard.",
                  "minimum_independent_checks": MIN_SUPPORTED_VALIDATION_HOLES,
                  "n_qualified_checks": qualified, "held_hole_thickness_validation": validation,
                  "outside_hole_check_6D2": external, "threshold_6306_j": threshold_for("6306"),
                  "event_support_only": "Previously frozen dates and energy threshold. No risk model is trained or evaluated.",
                  "status": "insufficient_independent_spatial_validation" if qualified < MIN_SUPPORTED_VALIDATION_HOLES else "spatial_count_gate_met"}
    (FOLDER / "protocol_and_support.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"validation": validation, "6D2": external}, ensure_ascii=False, indent=2))
    print(support.to_string(index=False))


if __name__ == "__main__":
    main()
