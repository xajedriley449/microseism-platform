"""Run the frozen 1208 space heads and replay daily expected-count fields on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import run_kde_coordinate_1208 as coordinate

original = coordinate.original
OUT = original.ROOT / "results/statistical_forecast_v4"
CASES = OUT / "cases"
ARCHIVE_SCORES = coordinate.OUT / "1208_event_metrics.csv"
ARCHIVE_AUDIT = coordinate.OUT / "1208_input_audit.json"
BUDGETS = coordinate.BUDGETS
KERNEL = coordinate.KERNEL
WEIGHT = original.WEIGHT_LONG
METHODS = ("matched_kde", "recent_shift", "long_fixed", "long_shift",
           "mix_ff", "mix_fs", "mix_sf", "mix_ss")
ARCHIVE_METHODS = {
    coordinate.RECENT: "matched_kde", coordinate.FIXED: "long_fixed",
    coordinate.RELATIVE: "long_shift", coordinate.MIX_FIXED: "mix_ff",
    coordinate.MIX_RELATIVE: "mix_fs",
}
NEW_METHODS = ("recent_shift", "mix_sf", "mix_ss")
EVENT_FIELDS = ("split", "date", "source_row", "event_id", "x_m", "y_m", "z_m", "ix", "iy", "iz", "energy_band",
                "method", "budget", "realized_budget", "density_nll", "hit", "distance_m", "cell_volume_m3")


def snapshot():
    sources = coordinate.snapshot()
    paths = (ARCHIVE_SCORES, ARCHIVE_AUDIT, OUT / "实验方案.md", Path(__file__).resolve())
    return {**sources, **{path.relative_to(original.ROOT.parent).as_posix(): original.sha256(path)
                          for path in paths}}


def mix(recent, long):
    field = recent * (1 - WEIGHT)
    field += WEIGHT * long
    return field


def read_inputs():
    data = original.load_spatial_pilot(original.PILOT)
    original.verify_frozen_rules(data)
    audit = original.read_json(ARCHIVE_AUDIT)
    if audit["source_sha256"] != coordinate.snapshot() or audit["output_sha256"] != original.sha256(ARCHIVE_SCORES):
        raise ValueError("The frozen v3 source and output hashes no longer match.")
    catalog = {r["event_id"]: r for r in original.read_csv(original.PILOT / "data/source/events_local.csv")}
    calendar = {r["date"]: r for r in original.read_csv(original.PILOT / "data/source/daily_catalog.csv")}
    reports = {day: report for day, report in original.direct_reports(calendar).items()
               if math.isfinite(report[0]) and report[0] >= 0}
    training, chainage, trace = original.choose_training(data, reports, catalog)
    coordinate.validate_training(trace, len(training))
    return data, catalog, reports, training, chainage


def prepare(data, catalog, reports, training, chainage, split, day):
    target = data.days[day]
    target_report_day = original.lagged(day)
    latest = reports.get(target_report_day)
    fixed_parts, shifted_parts = [], []
    status = Counter()
    expected_history = tuple(original.lagged(day, lag) for lag in range(original.LOOKBACK, 0, -1))
    if target.history_days != expected_history:
        raise ValueError(f"A recent A+B history window differs from D−9…D−1 for {day}.")
    for history_day in target.history_days:
        old = data.catalog_days[history_day]
        points = old.xyz_m[old.bands < 2, ::-1]
        shifted = points.copy()
        early = reports.get(original.lagged(history_day))
        if latest is None or early is None:
            category = "missing"
        else:
            delta = latest[0] - early[0]
            if delta < 0:
                category = "negative"
            elif delta == 0:
                category = "zero"
            else:
                shifted[:, 2] += delta
                category = "shifted"
        status[category] += len(points)
        fixed_parts.append(points)
        shifted_parts.append(shifted)
    recent_fixed = np.concatenate(fixed_parts)
    recent_shift = np.concatenate(shifted_parts)
    long_shift = training.copy()
    if latest is not None:
        long_shift[:, 2] += latest[0] - chainage
    baseline = reports.get(original.lagged(day, original.LOOKBACK))
    net = latest[0] - baseline[0] if latest is not None and baseline is not None else None
    if net is None or net < 0:
        regime = "unknown"
    elif net == 0:
        regime = "zero"
    elif net <= 7:
        regime = "low"
    else:
        regime = "active"
    events = original.event_records(data, day, split, catalog)
    day_row = dict(split=split, date=day, n_cd=len(events), regime=regime, advance_7day_m=net,
                   report_day_dminus2=target_report_day, report_cumulative_dminus2_m=latest[0] if latest else None,
                   report_source_dminus2=latest[1] if latest else "",
                   report_day_dminus9=original.lagged(day, original.LOOKBACK),
                   report_cumulative_dminus9_m=baseline[0] if baseline else None,
                   report_source_dminus9=baseline[1] if baseline else "",
                   recent_history_ab=len(recent_fixed), recent_shifted_ab=status["shifted"],
                   recent_no_move_zero_advance_ab=status["zero"], recent_fallback_missing_ab=status["missing"],
                   recent_fallback_negative_ab=status["negative"], recent_uniform_fallback=not len(recent_fixed),
                   long_fixed_fallback=latest is None)
    if sum(status.values()) != len(recent_fixed):
        raise ValueError(f"Recent movement and fallback counts do not reconcile on {day}.")
    return (recent_fixed, recent_shift, training, long_shift), events, day_row


def score_row(row, method, cell_m):
    return {
        **{k: row[k] for k in EVENT_FIELDS if k not in {"method", "cell_volume_m3"}},
        "method": method,
        "cell_volume_m3": cell_m ** 3,
    }


def archive_rows(events, cells, cell_m):
    expected = {coordinate.canonical_key(r): r for r in events}
    result = {}
    for r in original.read_csv(ARCHIVE_SCORES):
        method = ARCHIVE_METHODS[r["method"]]
        event = coordinate.canonical_key(r)
        coordinate.validate_event(r, expected[event])
        budget = float(r["budget"])
        count = math.floor(cells * budget)
        if (r["view"] != "XYZ" or budget not in BUDGETS or
                float(r["realized_budget"]) != count / cells or float(r["selected_m3"]) != count * cell_m ** 3):
            raise ValueError(f"The physical budget differs from the local frozen convention for {event}.")
        key = event, method, budget
        if key in result:
            raise ValueError(f"Duplicate archived event/budget arm {key}.")
        result[key] = score_row(r, method, cell_m)
    if len(result) != len(expected) * len(ARCHIVE_METHODS) * len(BUDGETS):
        raise ValueError("The archived support differs from the 161 target events.")
    return result


def sparse_probabilities(points, edges, indices, cells):
    a, b, c, d = [original.sparse_mass(q, edges, KERNEL, indices, cells) for q in points]
    return {
        "matched_kde": a, "recent_shift": b, "long_fixed": c, "long_shift": d,
        "mix_ff": (1 - WEIGHT) * a + WEIGHT * c, "mix_fs": (1 - WEIGHT) * a + WEIGHT * d,
        "mix_sf": (1 - WEIGHT) * b + WEIGHT * c, "mix_ss": (1 - WEIGHT) * b + WEIGHT * d,
    }


def lookup(archive, events, method, budget):
    return [archive[coordinate.canonical_key(e), method, budget] for e in events]


def check_archived_density(archive, events, expected_nll):
    for method in ARCHIVE_METHODS.values():
        for budget in BUDGETS:
            nll = [float(r["density_nll"]) for r in lookup(archive, events, method, budget)]
            coordinate.assert_nll(nll, expected_nll[method])


def check_archived_spatial(method, field, archive, events, indices, points, edges, cell):
    masks = coordinate.score_masks(field, field.shape)
    rows = coordinate.score_events(field, masks, events, method, indices, points, edges, cell)
    for r in rows:
        archived = archive[coordinate.canonical_key(r), method, r["budget"]]
        if int(archived["hit"]) != r["hit"]:
            raise ValueError(f"Archived hit mismatch on {r['date']}, {method}, {r['budget']}.")
        np.testing.assert_allclose(r["distance_m"], float(archived["distance_m"]), atol=1e-9, rtol=0)


def combined_rows(data, prepared, archive):
    edges = tuple(data.edges[axis] for axis in "ZYX")
    cell = data.config["grid"]["cell_m"]
    cells = math.prod(data.shape)
    fixed_long = coordinate.field_for(prepared[0][0][2], edges, data.shape)
    output = []
    sampled_dates = []
    checked_count = 0
    for kernels, events, day in prepared:
        if not events:
            continue
        indices = np.asarray([[r[k] for k in coordinate.INDICES] for r in events], dtype=np.intp)
        points = np.asarray([[r[k] for k in coordinate.COORDINATES] for r in events])
        expected_nll = {name: -np.log(p / cell ** 3)
                        for name, p in sparse_probabilities(kernels, edges, indices, cells).items()}
        check_archived_density(archive, events, expected_nll)
        shifted_short = coordinate.field_for(kernels[1], edges, data.shape)
        shifted_long = (fixed_long if day["long_fixed_fallback"] else
                        coordinate.field_for(kernels[3], edges, data.shape))
        if day["date"] in coordinate.CASE_DATES[:2]:
            fixed_recent = coordinate.field_for(kernels[0], edges, data.shape)
            for method, field in (("matched_kde", fixed_recent), ("long_fixed", fixed_long),
                                  ("long_shift", shifted_long), ("mix_ff", mix(fixed_recent, fixed_long)),
                                  ("mix_fs", mix(fixed_recent, shifted_long))):
                check_archived_spatial(method, field, archive, events, indices, points, edges, cell)
            del fixed_recent, field
            sampled_dates.append(day["date"])
        for method, long in zip(NEW_METHODS, (None, fixed_long, shifted_long), strict=True):
            field = shifted_short if long is None else mix(shifted_short, long)
            coordinate.assert_nll(-np.log(field[tuple(indices.T)] / cell ** 3), expected_nll[method])
            masks = coordinate.score_masks(field, data.shape)
            scores = coordinate.score_events(field, masks, events, method, indices, points, edges, cell)
            output.extend(score_row(r, method, cell) for r in scores)
            del masks, field
        checked_count += 1
        if checked_count % 10 == 0:
            print(f"Scored {checked_count} 1208 event dates on CPU through {day['date']}", flush=True)
    if sampled_dates != list(coordinate.CASE_DATES[:2]):
        raise ValueError("The prespecified validation and evaluation grid checks did not run.")
    key_rows = dict(archive)
    for r in output:
        key = coordinate.canonical_key(r), r["method"], float(r["budget"])
        if key in key_rows:
            raise ValueError(f"Duplicate new space-head event {key}.")
        key_rows[key] = r
    distinct = sorted({coordinate.canonical_key(r) for r in output})
    if len(key_rows) != len(distinct) * len(METHODS) * len(BUDGETS):
        raise ValueError("The eight arms are not fully paired.")
    result = []
    for event in distinct:
        for method in METHODS:
            rows = [key_rows[event, method, budget] for budget in BUDGETS]
            hit = [int(r["hit"]) for r in rows]
            gap = [float(r["distance_m"]) for r in rows]
            if hit != sorted(hit) or gap != sorted(gap, reverse=True):
                raise ValueError("Expected nested hits and distances across true volume budgets.")
            result.extend({k: r[k] for k in EVENT_FIELDS} for r in rows)
    return result, sampled_dates


def save_case(args, data, catalog, reports, training, chainage, hashes):
    day = date.fromisoformat(args.case_date).isoformat()
    if day not in data.days or data.days[day].split not in original.SPLITS:
        raise ValueError("Select a date from the scored 1208 validation or evaluation cohort.")
    method, mu = args.case_method, args.case_mu
    if not math.isfinite(mu) or mu < 0:
        raise ValueError("The supplied daily expected count must be finite and nonnegative.")
    kernels, events, daily = prepare(data, catalog, reports, training, chainage, data.days[day].split, day)
    edges = tuple(data.edges[axis] for axis in "ZYX")
    endpoints = dict(zip(METHODS[:4], kernels, strict=True))
    if method in endpoints:
        p = coordinate.field_for(endpoints[method], edges, data.shape)
    else:
        recent = kernels[1 if method[4] == "s" else 0]
        long = kernels[3 if method[5] == "s" else 2]
        p = mix(coordinate.field_for(recent, edges, data.shape), coordinate.field_for(long, edges, data.shape))
    p_sum = float(p.sum())
    expected = p * mu
    lambda_sum = float(expected.sum())
    np.testing.assert_allclose(p_sum, 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(lambda_sum, mu, rtol=1e-10, atol=1e-12)
    score_path = OUT / "spatial_1208_events.csv"
    nll_checks = 0
    if events and score_path.is_file():
        budget = BUDGETS[0]
        saved = {coordinate.canonical_key(row): float(row["density_nll"]) for row in original.read_csv(score_path)
                 if row["method"] == method and row["date"] == day and float(row["budget"]) == budget}
        index = np.asarray([[r[k] for k in coordinate.INDICES] for r in events], dtype=np.intp)
        nll = -np.log(p[tuple(index.T)] / data.config["grid"]["cell_m"] ** 3)
        coordinate.assert_nll(nll, [saved[coordinate.canonical_key(r)] for r in events])
        nll_checks = len(events)
    if snapshot() != hashes:
        raise ValueError("An input changed during the requested case replay.")
    CASES.mkdir(exist_ok=True, parents=True)
    path = CASES / f"1208_{day}_{method}_mu_{repr(mu)}.npz"
    np.savez_compressed(path, p=p, **{"lambda": expected}, x_edges_m=edges[2], y_edges_m=edges[1],
                        z_edges_m=edges[0], mu=mu, date=day, method=method, axis_order="ZYX")
    original.write_json(path.with_suffix(".json"), dict(date=day, split=daily["split"], method=method,
                                                        n_cd=daily["n_cd"], mu=mu, p_sum=p_sum, lambda_sum=lambda_sum,
                                                        array_shape_zyx=list(data.shape), matched_case_event_nll=nll_checks,
                                                        device="CPU", array_file=path.name, sha256=original.sha256(path)))
    print(f"Saved {path.name} with sum(p)={p_sum:.12g}, sum(lambda)={lambda_sum:.12g}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-date")
    parser.add_argument("--case-method", choices=METHODS)
    parser.add_argument("--case-mu", type=float)
    args = parser.parse_args()
    options = (args.case_date, args.case_method, args.case_mu)
    if any(v is not None for v in options) and not all(v is not None for v in options):
        parser.error("--case-date, --case-method and --case-mu must be supplied together.")
    hashes = snapshot()
    data, catalog, reports, train, train_chainage = read_inputs()
    if args.case_date:
        save_case(args, data, catalog, reports, train, train_chainage, hashes)
        return
    prepared = [prepare(data, catalog, reports, train, train_chainage, split, day)
                for split in original.SPLITS for day in data.splits[split]]
    daily = [row for _, _, row in prepared]
    target_events = [event for _, rows, _ in prepared for event in rows]
    expected = {"validation": {"days": 31, "events": 56}, "evaluation": {"days": 120, "events": 105}}
    for split, counts in expected.items():
        actual = {"days": sum(r["split"] == split for r in daily),
                  "events": sum(r["split"] == split for r in target_events)}
        if actual != counts:
            raise ValueError(f"The frozen target cohort for {split} differs: {actual}.")
    archive = archive_rows(target_events, math.prod(data.shape), data.config["grid"]["cell_m"])
    coordinate.verify_stable_ties()
    scored, sample_dates = combined_rows(data, prepared, archive)
    if snapshot() != hashes:
        raise ValueError("An input changed during the CPU replay.")
    output = OUT / "spatial_1208_events.csv"
    calendar = OUT / "spatial_1208_days.csv"
    original.write_csv(output, scored)
    original.write_csv(calendar, daily)
    splits = {}
    for split in original.SPLITS:
        group = [r for r in daily if r["split"] == split]
        splits[split] = {
            **expected[split],
            "event_days": sum(r["n_cd"] > 0 for r in group),
            "recent_window_occurrences": sum(r["recent_history_ab"] for r in group),
            "recent_shifted_occurrences": sum(r["recent_shifted_ab"] for r in group),
            "recent_zero_advance_occurrences": sum(r["recent_no_move_zero_advance_ab"] for r in group),
            "recent_fallback_missing_occurrences": sum(r["recent_fallback_missing_ab"] for r in group),
            "recent_fallback_negative_occurrences": sum(r["recent_fallback_negative_ab"] for r in group),
            "recent_fallback_negative_days": sum(r["recent_fallback_negative_ab"] > 0 for r in group),
            "recent_uniform_fallback_days": sum(r["recent_uniform_fallback"] for r in group),
            "long_fixed_fallback_days": sum(r["long_fixed_fallback"] for r in group),
            "long_fixed_fallback_events": sum(r["n_cd"] for r in group if r["long_fixed_fallback"]),
            "advance_regime_days": Counter(r["regime"] for r in group),
        }
    original.write_json(OUT / "spatial_1208_audit.json", dict(
        device="CPU NumPy float64", methods=METHODS, source_sha256=hashes, source_sha256_rechecked=True,
        output_sha256={path.name: original.sha256(path) for path in (output, calendar)},
        same_bandwidth_xy_z_m=[KERNEL.sigma_xy_m, KERNEL.sigma_z_m],
        long_weight=WEIGHT, long_training_events=len(train), cell_volume_m3=data.config["grid"]["cell_m"] ** 3,
        budgets=BUDGETS, budget_rule="whole 125 m³ cells, floor by count, descending log mass then flat ZYX index",
        split_coverage=splits, reused_rows=len(archive), computed_rows=len(scored)-len(archive),
        total_rows=len(scored), sparse_nll_checked_all_arms=True, archive_full_grid_checked_dates=sample_dates,
        axis_order="ZYX", formal_xyz_grid=False, lagged_report_historical_availability_verified=False))
    print(f"Completed {len(scored)} 1208 event/budget/arm rows and {len(daily)} day rows.", flush=True)


if __name__ == "__main__":
    main()

