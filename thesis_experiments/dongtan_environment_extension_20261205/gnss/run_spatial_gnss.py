"""Score a D−2 GNSS spatial tilt on frozen, event-paired 6306 three-view fields."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / "chazhi_6306_new6/experiments"))
from gnss_increment_6306 import DEFAULT_ARCHIVE, STATIONS, archive_workbook, read_gnss, robust_slope


FIRST_FIT = "2022-07-24"
LAST_FIT = "2022-12-31"
LAST_SCORE = "2023-10-23"
MAP_SAVED_LOCAL = "2023-09-15"
EVAL_MAP_CUTOFF = "2023-09-17"
RADII = (250., 100., 400.)
WEIGHTS = (0., -.125, .125, -.25, .25, -.5, .5, -1., 1.)
MIN_STATIONS = 4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def robust_station_slopes(panel, calendar):
    lagged = panel.reindex(calendar).shift(2)
    return lagged.rolling(7, min_periods=3).apply(robust_slope, raw=True)


def standardize_history(slopes):
    training = slopes.loc[FIRST_FIT:LAST_FIT]
    location = training.median()
    centered = training - location
    robust_scale = 1.4826 * centered.abs().median()
    scales = robust_scale.clip(lower=training.std(ddof=0) * 0.20).clip(lower=1e-6)
    return ((slopes - location) / scales).clip(-4., 4.), location, scales


def build_fields(stations, x, y):
    x, y = np.meshgrid(x, y)
    d2 = (x[None] - stations.local_x.to_numpy()[:, None, None]) ** 2
    d2 += (y[None] - stations.local_y.to_numpy()[:, None, None]) ** 2
    return {radius: np.exp(-d2 / (2 * radius * radius)) for radius in RADII}


def components(kernels, slopes, n):
    valid = np.isfinite(slopes)
    assert valid.sum() >= MIN_STATIONS and len(slopes) == n
    support = kernels.max(axis=0)
    local_weights = kernels[valid] / kernels[valid].sum(axis=0)
    availability = support * (kernels[valid].sum(axis=0) / kernels.sum(axis=0) - 1.)
    region = float(np.median(slopes[valid]))
    local_anomalies = slopes[valid] - region
    station_aware_support = kernels[valid].max(axis=0)
    variation = station_aware_support * np.einsum("n,nij->ij", local_anomalies, local_weights)
    shuffled = station_aware_support * np.einsum("n,nij->ij", np.roll(local_anomalies, 1), local_weights)
    return {"geometry": support, "availability": availability,
            "regional": station_aware_support * region, "spatial": variation, "station_id_placebo": shuffled}


def mass_correction(log_p_xy, field, event_y, event_x):
    log_normalizer = logsumexp(log_p_xy + field)
    return log_normalizer - field[event_y, event_x]


def choose(cases, kernels, weights, steps, fit_data):
    rows, fitted = [], {}
    for radius, data in kernels.items():
        for index, (case, z) in enumerate(fit_data):
            log_xy, yi, xi = case
            fields = components(data, z, len(STATIONS))
            fitted[radius, index] = fields
    active = {field: 0.0 for field in steps}
    selected_radius = 250.
    locked = {"reference": {"bandwidth_m": selected_radius, **active}}
    for stage, component in enumerate(steps):
        candidates = []
        for radius in (kernels if stage == 0 else [selected_radius]):
            for trial_weight in weights:
                parts = {**active, component: trial_weight}
                differences = []
                for index, (case, _) in enumerate(fit_data):
                    log_xy, yi, xi = case
                    fields = fitted[radius, index]
                    revision = sum(value * fields[field] for field, value in parts.items())
                    differences.extend(mass_correction(log_xy, revision, yi, xi))
                assert len(differences) == cases
                nll = float(np.mean(differences))
                rows.append({"stage": component, "bandwidth_m": radius, "coefficient": trial_weight,
                             "delta_nll_vs_frozen": nll, "validation_events": cases})
                candidates.append((nll, abs(trial_weight), abs(radius - 250.), trial_weight, radius))
        _, _, _, value, selected_radius = min(candidates)
        active[component] = value
        locked[component] = {"bandwidth_m": selected_radius, **active}
    return locked, rows


def fixed_volume_hit(density, event, increments_z, total_volume):
    zi, yi, xi = event
    column = density[zi, yi, xi]
    rank_volume = float(np.count_nonzero(density > column, axis=(1, 2)) @ increments_z)
    # The reference sorts equal densities by the original flattened grid order.
    ties = density == column
    rank_volume += float(np.count_nonzero(ties[:zi], axis=(1, 2)) @ increments_z[:zi])
    rank_volume += (int(ties[zi, :yi].sum()) + int(ties[zi, yi, :xi + 1].sum())) * increments_z[zi]
    return (bool(rank_volume <= total_volume * 0.01), bool(rank_volume <= total_volume * 0.05))


def score_cases(dates, cache, slopes, kernels, locks, vol_z):
    trials = []
    max_conditional_error = 0.
    for index, row in dates:
        z = slopes.loc[row["date"]].to_numpy()
        model_density = cache[index].astype(np.float64)
        model_density /= vol_z[:, None, None] * model_density.sum()
        mass_xy = np.einsum("zxy,z->xy", model_density, vol_z)
        log_xy = np.log(mass_xy)
        shape = model_density.shape
        total_volume = float(np.sum(vol_z) * shape[-1] * shape[-2])
        precomputed = {}
        for name, setup in locks.items():
            radius = setup["bandwidth_m"]
            if radius not in precomputed:
                precomputed[radius] = components(kernels[radius], z, len(STATIONS))
            fields = precomputed[radius]
            revision = sum(setup[field] * fields[field] for field in fields if field in setup)
            multiplier = np.exp(revision - logsumexp(log_xy + revision))
            density = model_density * multiplier[None]
            for event in row["events"]:
                zi, yi, xi = event["cell"]
                hit1, hit5 = fixed_volume_hit(density, (zi, yi, xi), vol_z, total_volume)
                trials.append({"split": row["split"], "date": row["date"], "id": event["event_id"],
                               "band": event["band"], "model": name, "hit_1pct": int(hit1), "hit_5pct": int(hit5),
                               "xyz_density_nll": float(-np.log(density[zi, yi, xi]))})
            if not max_conditional_error and name == "spatial":
                xy = mass_xy * multiplier
                max_conditional_error = float(np.max(np.abs(model_density / mass_xy - density / xy)))
    assert max_conditional_error < 1e-12
    return pd.DataFrame(trials), max_conditional_error


def summarize(records):
    subsets = {name: records.loc[flag].copy() for name, flag in {
        "validation_C+D": records.split.eq("validation"),
        "evaluation_C+D": records.split.eq("evaluation"),
        "evaluation_D": records.split.eq("evaluation") & records.band.eq(3),
        "evaluation_drawing_already_saved_C+D": records.split.eq("evaluation") & records.date.ge(EVAL_MAP_CUTOFF),
    }.items()}
    rng = np.random.default_rng(20261205)
    result, intervals = [], []
    for cohort, selected in subsets.items():
        for model, data in selected.groupby("model", sort=False):
            result.append({"cohort": cohort, "model": model, "event_n": len(data), "days": data.date.nunique(),
                           "density_nll": data.xyz_density_nll.mean(), "hits_1pct": data.hit_1pct.sum(), "hits_5pct": data.hit_5pct.sum()})
        for a, b in (("geometry", "reference"), ("availability", "geometry"), ("regional", "availability"),
                     ("spatial", "reference"), ("spatial", "availability"), ("spatial", "regional"),
                     ("station_id_placebo", "regional"), ("spatial", "station_id_placebo")):
            left = selected.loc[selected.model.eq(a)].set_index("id")
            right = selected.loc[selected.model.eq(b)].set_index("id")
            pd.testing.assert_index_equal(left.index, right.index)
            delta = left.xyz_density_nll - right.xyz_density_nll
            grouped = delta.groupby(left.date.str[:7]).agg(["sum", "size"]).to_numpy()
            if len(grouped) > 1:
                simulated = grouped[rng.integers(len(grouped), size=(5000, len(grouped)))].sum(axis=1)
                low, high = np.quantile(simulated[:, 0] / simulated[:, 1], (0.025, 0.975))
            else:
                low = high = np.nan
            intervals.append({"cohort": cohort, "candidate": a, "baseline": b, "event_n": len(left),
                              "months": len(grouped), "delta_nll": delta.mean(), "q025": low, "q975": high,
                              "delta_hit_1pct": (left.hit_1pct - right.hit_1pct).sum(),
                              "delta_hit_5pct": (left.hit_5pct - right.hit_5pct).sum()})
    return pd.DataFrame(result), pd.DataFrame(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("convgru", "selected"), default="convgru")
    options = parser.parse_args()
    source = WORKSPACE / "dongtan_multilevel_coupling_20261205/coupling" / f"results_{options.encoder}"
    output = ROOT / f"results_{options.encoder}"
    output.mkdir(exist_ok=True)
    cache = np.load(source / "mass_cache.npy", mmap_mode="r")
    cohort = json.loads((source / "cohort.json").read_text(encoding="utf-8"))
    axes = np.load(source / "axes.npz")
    reference = pd.read_csv(source / "event_scores.csv", dtype={"event_id": str})
    station_positions = pd.read_csv(ROOT / "stations_registered.csv")
    assert list(station_positions.station) == list(STATIONS)
    payload = archive_workbook(DEFAULT_ARCHIVE)
    panel, _ = read_gnss(payload)
    calendar = pd.date_range(panel.index.min(), LAST_SCORE)
    raw = robust_station_slopes(panel, calendar)
    slopes, medians, scales = standardize_history(raw)
    # Perturb records after the issue lag to exercise the actual slope pipeline.
    for target in (pd.Timestamp(FIRST_FIT), pd.Timestamp("2023-02-15"), pd.Timestamp(LAST_SCORE)):
        changed = panel.copy()
        changed.loc[changed.index > target - pd.Timedelta(days=2)] += 1e6
        pd.testing.assert_series_equal(robust_station_slopes(changed, calendar).loc[target], raw.loc[target])
    x, y, z = [axes[f"{axis}_edges"] for axis in "xyz"]
    assert np.all(np.diff(x) == np.diff(x)[0]) and np.all(np.diff(y) == np.diff(y)[0])
    area_xy = float(np.diff(x)[0] * np.diff(y)[0])
    scenes = [(i, c) for i, c in enumerate(cohort) if FIRST_FIT <= c["date"] <= LAST_SCORE and
              c["split"] in ("validation", "evaluation") and slopes.loc[c["date"]].count() >= MIN_STATIONS]
    assert len(scenes) == 121
    kernels = build_fields(station_positions, (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
    fit_data, val_n = [], 0
    for index, row in scenes:
        if row["split"] != "validation":
            continue
        assert row["date"] <= LAST_FIT
        yi, xi = np.array([event["cell"][1:] for event in row["events"]]).T
        grouped = cache[index].sum(axis=0, dtype=np.float64)
        fit_data.append(((np.log(grouped / grouped.sum()), yi, xi), slopes.loc[row["date"]].to_numpy()))
        val_n += len(yi)
    assert val_n == 33
    locks, candidates = choose(val_n, kernels, WEIGHTS, ["geometry", "availability", "regional", "spatial"], fit_data)
    placebo, placebo_candidates = choose(val_n, kernels, WEIGHTS,
                                         ["geometry", "availability", "regional", "station_id_placebo"], fit_data)
    locks["station_id_placebo"] = placebo["station_id_placebo"]
    protocol = {"model": options.encoder, "radius_candidates_m": RADII, "weight_candidates": WEIGHTS, "launch_lag_days": 2,
                "fit_start": FIRST_FIT, "fit_stop": LAST_FIT, "holdout_end": LAST_SCORE,
                "map_saved_local": MAP_SAVED_LOCAL, "first_target_after_d_minus_2_on_drawing_date": EVAL_MAP_CUTOFF,
                "minimum_station_count": MIN_STATIONS, "station_medians": medians.to_dict(), "station_scales": scales.to_dict(),
                "cutoff_mutation_check": True, "locks_fitted_on_validation_events": val_n, "locked": locks,
                "gnss_workbook_sha256": sha256(payload).hexdigest(), "ordered_reference_cohort_sha256": digest(source / "cohort.json"),
                "station_registration_sha256": digest(ROOT / "stations_registered.csv"), "source_receipt_sha256": digest(source / "inference_receipt.json")}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(candidates + [i for i in placebo_candidates if i["stage"] == "station_id_placebo"]).to_csv(
        output / "validation_candidates.csv", index=False, encoding="utf-8-sig")
    raw.to_csv(output / "lagged_station_slopes.csv", encoding="utf-8-sig")
    records, invariance = score_cases(scenes, cache, slopes, kernels, locks, np.diff(z) * area_xy)
    original = reference.loc[reference.group.eq("C+D") & reference.model.eq("baseline")].set_index("event_id")
    recalculated = records.loc[records.model.eq("reference")].set_index("id")
    match = original.loc[recalculated.index]
    score_error = float((match.xyz_density_nll - recalculated.xyz_density_nll).abs().max())
    assert score_error < 1e-10
    pd.testing.assert_frame_equal(match[["hit_1pct", "hit_5pct"]], recalculated[["hit_1pct", "hit_5pct"]], check_names=False)
    assert len(recalculated) == 158
    summary, pairs = summarize(records)
    records.to_csv(output / "event_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(output / "paired_month_blocks.csv", index=False, encoding="utf-8-sig")
    (output / "verification.json").write_text(json.dumps({"frozen_baseline_events_checked": len(match),
        "frozen_baseline_max_density_nll_error": score_error, "frozen_budget_hits_identical": True,
        "max_change_in_conditional_z": invariance,
        "result_sha256": {name: digest(output / name) for name in ("protocol.json", "event_scores.csv", "summary.csv", "paired_month_blocks.csv")}},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
