"""Retrospective mapped-structure test on frozen, strictly D-2 ConvGRU fields."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
CAD = ROOT / "chazhi_st_geology_graph/artifacts/cad/segments.csv"
POLYGONS = ROOT / "chazhi_6306_new2/stage05_domain/outputs/engineering_reference_polygons.geojson"
ROOF = ROOT / "chazhi_st_geology_graph/artifacts/strata/coal_roof_grid.npz"
ROOF_EVIDENCE = ROOF.with_name("roof_summary.json")
CANDIDATE_L2 = (0.05, 0.2, 1., 4.)
SPLIT_COUNTS = {"validation": 36, "evaluation": 139, "extension": 10}
BUDGETS = (0.01, 0.05)
SHIFTS_YX = ((0, 48), (0, -48), (35, 0), (-35, 0), (27, 58), (-27, 58),
             (27, -58), (-27, -58), (41, 90), (-41, 90), (41, -90), (-41, -90))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def rbf(distance, meters):
    return np.exp(-0.5 * (distance / meters) ** 2)


def fault_metrics(grid, segments):
    starts, ends = segments[:, :2], segments[:, 2:]
    midpoints = (starts + ends) / 2
    centered = midpoints - midpoints.mean(axis=0)
    trace_axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    if trace_axis[np.argmax(np.abs(trace_axis))] < 0:
        trace_axis *= -1
    flip = ((ends - starts) @ trace_axis) < 0
    starts, ends = np.where(flip[:, None], ends, starts), np.where(flip[:, None], starts, ends)
    vertices = np.concatenate((starts, ends))
    position = vertices @ trace_axis
    tips = vertices[[position.argmin(), position.argmax()]]
    distance = np.full(len(grid), np.inf)
    side = np.zeros(len(grid))
    for start, end in zip(starts, ends, strict=True):
        vector = end - start
        vec_length = np.linalg.norm(vector)
        relative = grid - start
        fraction = np.clip((relative @ vector) / vec_length**2, 0., 1.)
        foot_distance = np.linalg.norm(relative - fraction[:, None] * vector, axis=1)
        closer = foot_distance < distance
        distance[closer] = foot_distance[closer]
        side[closer] = ((vector[0] * relative[:, 1] - vector[1] * relative[:, 0]) / vec_length)[closer]
    tip_distance = np.linalg.norm(grid[:, None] - tips[None], axis=2).min(axis=1)
    return distance, side, tip_distance, tips


def geometry_features(x, y):
    xx, yy = np.meshgrid(x, y)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    features, shapes, fault_near = {}, {}, []
    rows = read_csv(CAD)
    date_lines = [line for line in rows if line["kind"] == "fault_trace"]
    assert {line["available_from"] for line in date_lines} == {"2024-04-30"}
    for fault in ("LF22_candidate", "LF48_candidate"):
        selected = [row for row in date_lines if row["feature_id"] == fault]
        segments = np.array([[float(row[key]) for key in ("x1", "y1", "x2", "y2")] for row in selected])
        shapes[fault] = segments
        dist, side, tip, tips = fault_metrics(xy, segments)
        name = fault.split("_")[0]
        features[f"{name}_near60"] = rbf(dist, 60.)
        features[f"{name}_near150"] = rbf(dist, 150.)
        features[f"{name}_side"] = np.tanh(side / 40.) * rbf(dist, 120.)
        features[f"{name}_terminal"] = rbf(tip, 80.)
        fault_near.append(rbf(dist, 100.))
        assert np.isfinite(tips).all()
    points = shapely.points(xy)
    mine_shapes = {f["properties"]["id"]: shapely.geometry.shape(f["geometry"])
                   for f in read_json(POLYGONS)["features"]}
    for face, key in (("6305", "6305_mined_reference"), ("6304", "6304_mined_envelope")):
        polygon = mine_shapes[key]
        boundary = polygon.boundary
        distance = shapely.distance(points, boundary)
        contact = shapely.line_interpolate_point(boundary, shapely.line_locate_point(boundary, points))
        foot = shapely.get_coordinates(contact)
        features[f"goaf{face}_near100"] = rbf(distance, 100.)
        features[f"goaf{face}_inside"] = shapely.covers(polygon, points) * rbf(distance, 150.)
        features[f"goaf{face}_normal_x"] = np.tanh((xy[:, 0] - foot[:, 0]) / 80.) * rbf(distance, 150.)
        features[f"goaf{face}_normal_y"] = np.tanh((xy[:, 1] - foot[:, 1]) / 80.) * rbf(distance, 150.)
        shapes[f"goaf{face}"] = np.asarray(polygon.exterior.coords)
    faults = tuple(key for key in features if key.startswith("LF"))
    simple = tuple(key for key in faults if "_near" in key)
    goaf = tuple(key for key in features if key.startswith("goaf") and features[key].std() > 1e-10)
    families = {"fault_distance": simple, "fault_geometry": faults, "goaf_geometry": goaf,
                "fault_goaf": faults + goaf}
    near = np.maximum(fault_near[0], fault_near[1])
    return features, families, shapes, near


@dataclass(frozen=True)
class Source:
    dates: list
    mass: object
    pxy: np.ndarray
    pxy_upper: np.ndarray
    roof_upper: np.ndarray
    roof_support: np.ndarray
    volume: np.ndarray
    cells: np.ndarray
    day_index: np.ndarray
    events: list


def load_source(edges):
    dates = read_json(CACHE / "cohort.json")
    mass = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    x, y, z = ((values[:-1] + values[1:]) / 2 for values in edges)
    with np.load(ROOF) as roof:
        np.testing.assert_allclose(roof["x_centers_m"], x, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(roof["y_centers_m"], y, atol=1e-9, rtol=0.)
        heights = roof["coal_roof_z_yx_m"]
        support = roof["support_yx"].astype(bool)
    # Observational height interaction. The partition neither defines a fault surface
    # nor implies a geological meaning for the arbitrary 80 m statistical threshold.
    upper = (z[:, None, None] > heights[None] + 80.) & support[None]
    assert mass.shape == (len(dates), len(z), len(y), len(x))
    mass_xy = np.stack([item.sum(axis=0, dtype=np.float64).ravel() for item in mass])
    mass_upper = np.stack([np.einsum("zyx,zyx->yx", item, upper, dtype=np.float64).ravel()
                           for item in mass])
    np.testing.assert_allclose(mass_xy.sum(axis=1), 1., rtol=0., atol=2e-5)
    assert np.all(mass_upper <= mass_xy)
    dx, dy, dz = map(np.diff, edges)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    pairs = [(day_number, {**event, "split": day["split"], "date": day["date"]})
             for day_number, day in enumerate(dates) for event in day["events"]]
    events = [event for _, event in pairs]
    assert {name: sum(item["split"] == name for item in events) for name in SPLIT_COUNTS} == SPLIT_COUNTS
    assert len({event["event_id"] for event in events}) == len(events)
    return Source(dates, mass, mass_xy, mass_upper, upper, support, volume,
                  np.array([event["cell"] for event in events]),
                  np.array([day for day, _ in pairs]), events)


@dataclass(frozen=True)
class Correction:
    features: np.ndarray
    mass: np.ndarray
    event_cells: np.ndarray
    names: tuple
    partitioned: bool = False


def standardize(values):
    spread = values.std(axis=0)
    assert (spread > 0).all()
    return np.ascontiguousarray((values - values.mean(axis=0)) / spread)


def prepare(source, values, names, roof_modifier=None):
    cells = source.cells
    flat = np.ravel_multi_index(cells[:, 1:].T, source.volume.shape[1:])
    if roof_modifier is None:
        return Correction(standardize(values), source.pxy, flat, names)
    valid = source.roof_support.ravel()
    lower_feature = (-roof_modifier * valid)[:, None]
    upper_feature = (roof_modifier * valid)[:, None]
    stacked = np.concatenate((np.column_stack((values, lower_feature)),
                              np.column_stack((values, upper_feature))), axis=0)
    distribution = np.concatenate((source.pxy - source.pxy_upper, source.pxy_upper), axis=1)
    partition = source.roof_upper[tuple(cells.T)] * source.pxy.shape[1]
    return Correction(standardize(stacked), distribution, flat + partition,
                      names + ("near_fault_height_relative_to_roof",), True)


def denominator(matrix, design, coefficient):
    log_factor = design @ coefficient
    maximum = np.max(log_factor)
    ratio = np.exp(log_factor - maximum)
    norm = matrix @ ratio
    assert (norm > 0.).all()
    return np.log(norm) + maximum, ratio, norm


def fit(correction, source, selection, regularization):
    design, mass = correction.features, correction.mass
    days, counts = np.unique(source.day_index[selection], return_counts=True)
    rows = mass[days]
    actual_average = design[correction.event_cells[selection]].mean(axis=0)
    day_weight = counts / counts.sum()

    def objective(coefficient):
        log_normalizer, ratio, norm = denominator(rows, design, coefficient)
        norm_term = (day_weight / norm) @ rows
        gradient = (norm_term * ratio) @ design - actual_average + regularization * coefficient
        loss = day_weight @ log_normalizer - actual_average @ coefficient + (
            regularization / 2 * (coefficient @ coefficient)
        )
        return loss, gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 120})
    assert result.success and np.isfinite(result.fun), result.message
    return result.x


def delta(correction, source, coefficient):
    log_normalizer, _, _ = denominator(correction.mass, correction.features, coefficient)
    return (log_normalizer[source.day_index]
            - correction.features[correction.event_cells] @ coefficient
            - np.log(correction.mass.sum(axis=1))[source.day_index])


def choose(correction, source):
    same_period = np.array([event["split"] == "validation" for event in source.events])
    months = np.array([event["date"][:7] for event in source.events])
    candidates = []
    for regularization in CANDIDATE_L2:
        differences = np.zeros(len(source.events))
        for month in np.unique(months[same_period]):
            support = same_period & (months != month)
            check = same_period & (months == month)
            coeff = fit(correction, source, support, regularization)
            differences[check] = delta(correction, source, coeff)[check]
        candidates.append((float(differences[same_period].mean()), -regularization))
    best_score, neg_l2 = min(candidates)
    positive_fit = fit(correction, source, same_period, -neg_l2)
    selected = positive_fit if best_score < 0. else np.zeros_like(positive_fit)
    return selected, positive_fit, {"calendar_cv_delta": best_score, "best_active_ridge": -neg_l2,
                                   "enabled": bool(best_score < 0.),
                                   "cv_candidates": {str(-l2): score for score, l2 in candidates}}


def precise_score(source, log_factor):
    probabilities = np.exp(log_factor)
    result = []
    volume = source.volume.ravel()
    budgets = np.asarray(BUDGETS) * volume.sum()
    cells = np.ravel_multi_index(source.cells.T, source.volume.shape)
    for i in range(len(source.dates)):
        mass = (np.asarray(source.mass[i], dtype=np.float64) * probabilities).ravel()
        normalized = mass / mass.sum()
        density = normalized / volume
        for j in np.flatnonzero(source.day_index == i):
            cell = cells[j]
            val = density[cell]
            before = (density > val)
            before[:cell] |= density[:cell] == val
            cum = volume[before].sum() + volume[cell]
            result.append((-np.log(val), *(np.asarray(cum <= budgets, dtype=int).tolist())))
    return np.array(result)


def score_model(correction, source, coefficient):
    log_factor = correction.features @ coefficient
    shape = source.volume.shape[1:]
    if correction.partitioned:
        lower, upper = log_factor.reshape(2, *shape)
        log_factor = np.where(source.roof_upper, upper[None], lower[None])
    else:
        log_factor = log_factor.reshape(shape)
    return precise_score(source, log_factor)


def verify_reference(source, score):
    original = {row["event_id"]: row for row in read_csv(CACHE / "event_scores.csv")
                if row["model"] == "baseline" and row["group"] == "C+D"}
    assert len(original) == len(source.events)
    for event, (nll, hit1, hit5) in zip(source.events, score, strict=True):
        row = original[event["event_id"]]
        assert abs(float(row["xyz_density_nll"]) - nll) < 1e-10
        assert int(row["hit_1pct"]) == hit1 and int(row["hit_5pct"]) == hit5


def paired_interval(values, months):
    identifiers = np.unique(months)
    summed = np.array([values[months == month].sum() for month in identifiers])
    counts = np.array([sum(months == month) for month in identifiers])
    indices = np.random.default_rng(20261205).integers(len(identifiers), size=(4000, len(identifiers)))
    replicate = summed[indices].sum(1) / counts[indices].sum(1)
    return np.quantile(replicate, [0.025, 0.975]).tolist()


def summarise(source, baseline, results):
    items = []
    base_selection = np.array([event["split"] for event in source.events])
    bands = np.array([event["band"] for event in source.events])
    months = np.array([event["date"][:7] for event in source.events])
    for name, score in results.items():
        for split in SPLIT_COUNTS:
            for group, cutoff in (("C+D", 2), ("D", 3)):
                selected = (base_selection == split) & (bands >= cutoff)
                differ = score[selected, 0] - baseline[selected, 0]
                interval = paired_interval(differ, months[selected]) if sum(selected) >= 3 else ["", ""]
                items.append({"model": name, "split": split, "group": group,
                              "events": int(sum(selected)), "nll": float(score[selected, 0].mean()),
                              "delta_nll": float(differ.mean()), "ci_low": interval[0], "ci_high": interval[1],
                              "hit_1pct": int(score[selected, 1].sum()), "hit_5pct": int(score[selected, 2].sum())})
    return items


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "results")
    out = cli.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    x, y = [(values[:-1] + values[1:]) / 2 for values in edges[:2]]
    features, families, shapes, near = geometry_features(x, y)
    source = load_source(edges)
    baseline = precise_score(source, np.zeros(source.volume.shape[1:]))
    verify_reference(source, baseline)
    protocol = {"fault_line_status": "LF22/LF48 candidate 2024-04 plan traces. Not qualified from either pre-evaluation cutoff.",
                "scope": "Postdated structural map diagnostic on locked historical D-2 baseline. Unlike a surveyed fault plane.",
                "roof_status": read_json(ROOF_EVIDENCE),
                "regularization": list(CANDIDATE_L2),
                "selection": "Leave one calendar month out on the 2022 36-event period; compare with exact no-correction option; fixed through retrospective 139 and extension 10.",
                "fault_side": "Sign of planar side of nearest finite oriented segment; canonical sign via segment-axis projection.",
                "placebos": "Cyclic translations in the 5 m XY grid. Marginal maps preserve features' range and spatial smoothness away from seam. Descriptive control only.",
                "bands": SPLIT_COUNTS,
                "sources_sha256": {str(path): digest(path) for path in
                                   (CAD, POLYGONS, ROOF, ROOF_EVIDENCE, CACHE / "axes.npz",
                                    CACHE / "mass_cache.npy", CACHE / "cohort.json",
                                    CACHE / "event_scores.csv", CACHE / "inference_receipt.json")}}
    write_json(out / "protocol.json", protocol)
    results, locks, correction_maps = {"baseline": baseline}, {}, {}
    for name, names in tuple(families.items()) + (("fault_goaf_roof", families["fault_goaf"]),):
        values = np.column_stack([features[key] for key in names])
        corr = prepare(source, values, names, near if name.endswith("roof") else None)
        coeff, active, lock = choose(corr, source)
        locks[name] = {**lock, "terms": corr.names, "chosen": coeff.tolist(), "best_active": active.tolist()}
        if not coeff.any():
            results[name] = baseline
            results[name + "_active_diagnostic"] = score_model(corr, source, active)
        else:
            results[name] = score_model(corr, source, coeff)
        correction_maps[name] = np.asarray(corr.features @ coeff).reshape((-1, len(y), len(x)))
        print(name, lock, flush=True)
    write_json(out / "locked_models.json", locks)
    save_table(out / "summary.csv", summarise(source, baseline, results))
    detail = [{"model": name, **{key: event[key] for key in ("event_id", "split", "date", "band")},
               "nll": score[i, 0], "hit_1pct": int(score[i, 1]), "hit_5pct": int(score[i, 2])}
              for name, score in results.items() for i, event in enumerate(source.events)]
    save_table(out / "event_scores.csv", detail)
    is_held_out = np.array([event["split"] == "evaluation" for event in source.events])
    placebo_names = families["fault_goaf"]
    placebo = []
    for index, (shift_y, shift_x) in enumerate(((0, 0),) + SHIFTS_YX):
        shifted = np.column_stack([np.roll(features[key].reshape(len(y), len(x)),
                                           (shift_y, shift_x), axis=(0, 1)).ravel() for key in placebo_names])
        corr = prepare(source, shifted, placebo_names)
        coeff, active, lock = choose(corr, source)
        placebo.append({"map": "actual" if index == 0 else f"shift_{index:02}",
                        "shift_y_cells": shift_y, "shift_x_cells": shift_x, **{key: val for key, val in lock.items()
                                                                              if key != "cv_candidates"},
                        "held_out_delta": float(delta(corr, source, coeff)[is_held_out].mean()),
                        "active_held_out_delta": float(delta(corr, source, active)[is_held_out].mean())})
    save_table(out / "placebos.csv", placebo)
    np.savez_compressed(out / "maps.npz", x_centers_m=x, y_centers_m=y, **features, **correction_maps, **shapes)
    print(f"Finished structural postdated diagnostics in {out}", flush=True)


if __name__ == "__main__":
    main()

