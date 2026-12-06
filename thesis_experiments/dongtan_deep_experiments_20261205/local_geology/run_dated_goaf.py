"""Reconstruct an archive-dated 6305 goaf proxy and cross it with 6306's active face."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import ezdxf
from ezdxf.path import make_path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import shapely
from shapely.geometry import Polygon, mapping

from run_local_roof import (
    CACHE, HERE, L2_OPTIONS, ROOT, center, digest, load_front, paired_interval, read_csv,
    read_json, save_table, score, write_json,
)
from run_dated_faults import DRAWING, REGISTRATION, FRAME, TIE_DWG, TIE_WORLD

FIRST = "2023-09-18"
TRAIN_END = "2023-10-31"
STUDY_END = "2024-01-18"
POLYGONS = ROOT / "chazhi_6306_new2/stage05_domain/outputs/engineering_reference_polygons.geojson"


def archived_polygon():
    registration = read_json(REGISTRATION)
    assert registration["native_archive_times"]["TDUPDATE"][:10] == "2023-09-15"
    assert registration["max_independent_control_error_m"] < 1e-5
    assert digest(DRAWING) == registration["dxf_sha256"]
    frame = read_json(FRAME)["world_to_face_local"]
    dwg_rotation = np.exp(1j * np.deg2rad(registration["rotation_dwg_to_world_deg"])) * registration["scale"]
    local_rotation = np.exp(-1j * np.deg2rad(frame["clockwise_degrees"]))
    origin = complex(*frame["origin_world_xy_m"])
    doc = ezdxf.readfile(DRAWING)
    evidence = {
        "8CD": "east archived extraction record", "B20": "west transverse roadway reference",
        "B0F": "south main roadway", "B76": "south main roadway", "B05": "south main roadway",
        "B84": "south overlapping alternate roadway across the B0F to B76 gap",
        "B5C": "north roadway", "B62": "north roadway", "B70": "north roadway",
    }
    traces, rows = {}, []
    for key, purpose in evidence.items():
        entity = doc.entitydb[key]
        points = np.array([complex(p.x, p.y) for p in make_path(entity).flattening(.5)])
        loc = (dwg_rotation * (points - TIE_DWG) + TIE_WORLD - origin) * local_rotation
        traces[key] = np.column_stack([loc.real, loc.imag])
        rows.append({"handle": key, "layer": entity.dxf.layer, "purpose": purpose,
                     "local_xy_m": traces[key].tolist()})
    assert doc.entitydb["8CD"].dxf.layer == "回采记录"
    stop = traces["8CD"][np.argsort(traces["8CD"][:, 1])]
    west = traces["B20"][np.argsort(traces["B20"][:, 1])]
    south_before_stop = traces["B05"][np.argmin(traces["B05"][:, 0])]
    north_after_stop = traces["B70"][np.argmin(traces["B70"][:, 0])]
    bridge = traces["B84"][np.argsort(traces["B84"][:, 0])]
    gap_x = (traces["B0F"][:, 0].max(), traces["B76"][:, 0].min())
    bridge = np.column_stack((gap_x, np.interp(gap_x, bridge[:, 0], bridge[:, 1])))
    points = np.concatenate((
        traces["B0F"], bridge, traces["B76"], south_before_stop[None], stop,
        north_after_stop[None], traces["B62"][::-1], traces["B5C"][::-1], west[::-1],
    ))
    poly = Polygon(points)
    assert poly.is_valid and 300_000 < poly.area < 450_000
    return poly, rows


def goaf_features(poly, x, y):
    xx, yy = np.meshgrid(x, y)
    xy = shapely.points(xx, yy)
    boundary = poly.boundary
    distance = shapely.distance(xy, boundary)
    foot = shapely.get_coordinates(
        shapely.line_interpolate_point(boundary, shapely.line_locate_point(boundary, xy))
    ).reshape(*xx.shape, 2)
    near = np.exp(-0.5 * (distance / 100.)**2)
    broad = np.exp(-0.5 * (distance / 150.)**2)
    inside = shapely.covers(poly, xy)
    inward = inside * broad
    normal_y = np.tanh((yy - foot[..., 1]) / 80.) * broad
    return np.stack([near, inward, normal_y]), foot[..., 0]


def make_design(features, x_coord, foot_x, front, arm):
    near, inside, normal_y = features
    if front is None:
        signed = np.zeros_like(near)
        leading = np.zeros_like(near)
    else:
        signed = np.tanh((x_coord - front) / 80.)
        leading = np.exp(-0.5 * ((foot_x - front) / 120.)**2)
    if arm == "front_only":
        cols = (signed, np.exp(-0.5 * ((x_coord - front) / 120.)**2) if front is not None else signed)
    elif arm == "outline":
        cols = (near, inside, normal_y)
    else:
        cols = (near, inside, normal_y, near * leading, inside * signed)
    return np.stack(cols, axis=-1).reshape(-1, len(cols))


def fit_candidate(seismic, design, stages, indices, ridge, train_mask):
    """Conservative corrections trained against frozen normalized day-specific XY mass."""
    selected = np.flatnonzero(train_mask)
    local_day, day_count = np.unique(stages[selected], return_counts=True)
    matrix, base = design[local_day], seismic[local_day]
    observed = design[stages[selected], indices[selected]].mean(axis=0)
    weights = day_count / day_count.sum()

    def objective(coefficient):
        tilt = np.einsum("ijk,k->ij", matrix, coefficient)
        log_partition = logsumexp(base + tilt, axis=1)
        reweighted = np.exp(base + tilt - log_partition[:, None])
        gradients = np.einsum("ij,ijk->ik", reweighted, matrix)
        penalty = ridge * (coefficient @ coefficient) / 2.
        return (weights @ log_partition - observed @ coefficient + penalty,
                weights @ gradients - observed + ridge * coefficient)

    result = minimize(objective, np.zeros(design.shape[-1]), method="L-BFGS-B", jac=True,
                      bounds=[(-4., 4.)] * design.shape[-1], options={"gtol": 1e-7, "maxls": 50})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def deltas(seismic, design, stages, indices, coefficient):
    tilted = np.einsum("ijk,k->ij", design, coefficient)
    return logsumexp(seismic + tilted, axis=1)[stages] - tilted[stages, indices]


def lock_candidate(seismic, design, stages, indices, months, train):
    scores = {}
    for ridge in L2_OPTIONS:
        oof = np.zeros(len(indices))
        for month in np.unique(months[train]):
            held = months == month
            coefficient = fit_candidate(seismic, design, stages, indices, ridge, train & ~held)
            oof[held] = deltas(seismic, design, stages, indices, coefficient)[held]
        scores[ridge] = float(oof[train].mean())
    best = min(scores, key=lambda r: (scores[r], -r))
    active = fit_candidate(seismic, design, stages, indices, best, train)
    frozen = active if scores[best] < 0 else np.zeros_like(active)
    return frozen, active, {"ridge": best, "calendar_validation_delta": scores[best],
                            "scores": scores, "enabled": bool(frozen.any()),
                            "active": active.tolist(), "frozen": frozen.tolist()}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    archive_poly, traces = archived_polygon()
    combined = {p["properties"]["id"]: p for p in read_json(POLYGONS)["features"]}
    later_poly = shapely.geometry.shape(combined["6305_mined_reference"]["geometry"])
    later_evidence = combined["6305_mined_reference"]["properties"]
    assert later_evidence["stop_date_text"] == "2018.08.31日停采"
    write_json(out / "source_geometry.json", {
        "source": str(DRAWING.relative_to(ROOT)),
        "archive_date": "2023-09-15",
        "availability": "Native archive date only; no distribution receipt. Source line 8CD is a non-closed extraction-mark on 2023-09-15 map.",
        "geometry_basis": "Roadway edges with minor gaps and conservative connectors. The later 2024 drawing independently provides a 2018-08-31 stopping annotation. The 2024 polygon is evaluated only as postdated geometry sensitivity.",
        "relative_iou_with_2024_drawn_polygon": float(archive_poly.intersection(later_poly).area / archive_poly.union(later_poly).area),
        "archive_area_m2": archive_poly.area,
        "mapped_2024_area_m2": later_poly.area,
        "registration_max_independent_error_m": registration_value(),
        "archive_6305_proxy": mapping(archive_poly),
        "later_6305_proxy": mapping(later_poly),
        "evidence": traces,
        "fit": "Compare against disabled correction and select ridge in the first 17 post-archive events only, then freeze for following cohorts.",
        "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                           (DRAWING, REGISTRATION, FRAME, POLYGONS, CACHE / "cohort.json")},
    })
    full_cohort = read_json(CACHE / "cohort.json")
    all_mass = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    x, y, _ = map(center, edges)
    selected_days = [j for j, d in enumerate(full_cohort) if FIRST <= d["date"] <= STUDY_END or d["split"] == "extension"]
    cohort = [full_cohort[j] for j in selected_days]
    fronts = load_front(cohort)
    mass_xy = np.stack([all_mass[j].sum(axis=0, dtype=np.float64).ravel() for j in selected_days])
    mass_xy /= mass_xy.sum(axis=1, keepdims=True)
    assert np.all(mass_xy > 0.)
    seismic = np.log(mass_xy)
    rows = [{**r, "date": day["date"], "cohort": ("extension" if day["split"] == "extension" else
            "archive_first" if day["date"] <= TRAIN_END else "archive_later")}
            for day in cohort for r in day["events"]]
    train = np.array([r["cohort"] == "archive_first" for r in rows])
    hold = np.array([r["cohort"] == "archive_later" for r in rows])
    later = np.array([r["cohort"] == "extension" for r in rows])
    months = np.array([r["date"][:7] for r in rows])
    stages = np.repeat(np.arange(len(cohort)), [len(d["events"]) for d in cohort])
    indices = np.ravel_multi_index(np.asarray([r["cell"][1:] for r in rows]).T, (len(y), len(x)))
    assert (train.sum(), hold.sum(), later.sum()) == (17, 12, 10)
    real, foot = goaf_features(archive_poly, x, y)
    postdated, post_foot = goaf_features(later_poly, x, y)
    xx = np.broadcast_to(x, (len(y), len(x)))
    candidates = {
        "archive_outline": (real, foot, "outline"),
        "archive_outline_with_advance": (real, foot, "interact"),
        "front_only": (real, xx, "front_only"),
        "later_map_outline_diagnostic": (postdated, post_foot, "outline"),
    }
    placebo = {(dy, dx): (np.roll(real, (dy, dx), axis=(1, 2)),
                          xx + np.roll(foot - xx, (dy, dx), axis=(0, 1)), "interact")
               for dy, dx in ((0, 48), (0, -48), (35, 0), (-35, 0), (27, 58), (-27, -58))}
    locks, scored, analytic, placebo_results = {}, {"baseline": []}, {}, []
    baseline = []
    archived = {r["event_id"]: r for r in read_csv(CACHE / "event_scores.csv")
                if r["model"] == "baseline" and r["group"] == "C+D"}
    for day, index in zip(cohort, selected_days, strict=True):
        field = np.asarray(all_mass[index], dtype=np.float64)
        field /= field.sum()
        day_scores = score(field, edges, day["events"])
        for event, metrics in zip(day["events"], day_scores, strict=True):
            expected = archived[event["event_id"]]
            np.testing.assert_allclose(metrics[0], float(expected["xyz_density_nll"]), atol=1e-10, rtol=0.)
            assert metrics[5] == int(expected["hit_1pct"]) and metrics[6] == int(expected["hit_5pct"])
        baseline.extend(day_scores)
    scored["baseline"] = np.asarray(baseline)
    for name, (features, foot_x, arm) in [*candidates.items(), *placebo.items()]:
        design = np.stack([make_design(features, xx, foot_x, f["front_x_m"], arm) for f in fronts])
        best, active, lock = lock_candidate(seismic, design, stages, indices, months, train)
        stat, active_stat = deltas(seismic, design, stages, indices, best), deltas(seismic, design, stages, indices, active)
        if isinstance(name, tuple):
            placebo_results.append({"shift_y_cells": name[0], "shift_x_cells": name[1], "enabled": lock["enabled"],
                                    "calendar_validation_delta": lock["calendar_validation_delta"],
                                    "evaluation_delta": float(stat[hold].mean()), "extension_delta": float(stat[later].mean()),
                                    "active_evaluation_delta": float(active_stat[hold].mean())})
            continue
        locks[name] = lock
        print(name, lock, flush=True)
        versions = [(name, best, stat)] if lock["enabled"] else [
            (name, best, stat), (name + "_active_diagnostic", active, active_stat)]
        for label, prediction, expected in versions:
            field_scores = []
            max_invariance = 0.
            for j, day in enumerate(cohort):
                field = np.asarray(all_mass[selected_days[j]], dtype=np.float64)
                factor = np.exp(design[j] @ prediction).reshape(len(y), len(x))
                updated = field * factor[None]
                updated /= updated.sum()
                cols = field.sum(axis=0)
                new_cols = updated.sum(axis=0)
                for event in day["events"]:
                    z, yi, xi = event["cell"]
                    max_invariance = max(max_invariance, abs(
                        updated[z, yi, xi] / new_cols[yi, xi] - field[z, yi, xi] / cols[yi, xi]))
                field_scores.extend(score(updated, edges, day["events"]))
            scored[label] = np.asarray(field_scores)
            analytic[label] = expected
            locks[name][label + "_maximum_event_column_height_error"] = max_invariance
            assert max_invariance < 1e-12
    detail, summary = [], []
    for name, values in scored.items():
        delta = values[:, 0] - scored["baseline"][:, 0]
        if name != "baseline":
            np.testing.assert_allclose(delta, analytic[name], atol=1e-10, rtol=0.)
        for row, result, change in zip(rows, values, delta, strict=True):
            detail.append({"model": name, **row, "xyz_nll": result[0], "xy_nll": result[1],
                           "z_given_xy_nll": result[2], "xz_nll": result[3], "yz_nll": result[4],
                           "hit_1pct": int(result[5]), "hit_5pct": int(result[6]), "delta": float(change)})
        for group, subset in (("archive_first", train), ("archive_later", hold), ("extension", later)):
            ci = paired_interval(delta[subset], months[subset])
            nll = values[subset, :5].mean(axis=0)
            summary.append({"model": name, "cohort": group, "events": int(subset.sum()), "xyz_nll": nll[0],
                            "xy_nll": nll[1], "z_given_xy_nll": nll[2], "xz_nll": nll[3], "yz_nll": nll[4],
                            "delta": float(delta[subset].mean()), "ci_low": ci[0], "ci_high": ci[1],
                            "hit_1pct": int(values[subset, 5].sum()), "hit_5pct": int(values[subset, 6].sum())})
    save_table(out / "summary.csv", summary)
    save_table(out / "event_scores.csv", detail)
    save_table(out / "placebos.csv", placebo_results)
    save_table(out / "date_front_provenance.csv", fronts)
    write_json(out / "locked_models.json", locks)


def registration_value():
    return read_json(REGISTRATION)["max_independent_control_error_m"]


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "goaf_results")
    run(cli.parse_args().out)
