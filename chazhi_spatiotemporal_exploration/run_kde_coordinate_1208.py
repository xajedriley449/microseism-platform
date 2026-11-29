"""Complete the 1208 within-bandwidth coordinate ablation on CPU."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import run_kde_external_1208 as original

OUT = original.ROOT / "results/kde_coordinate_ablation_v3"
ARCHIVE = original.OUT
RECENT = original.LOCAL_AB
RELATIVE = original.LOCAL_LONG
MIX_RELATIVE = original.LOCAL_MIX
FIXED = "long_fixed_40_5"
MIX_FIXED = "mix_fixed_25_40_5"
REUSED = (RECENT, RELATIVE, MIX_RELATIVE)
METHODS = (RECENT, FIXED, RELATIVE, MIX_FIXED, MIX_RELATIVE)
BUDGETS = original.BUDGETS
KERNEL = original.Candidate("AB", 40, 5)
INDICES = ("iz", "iy", "ix")
COORDINATES = ("z_m", "y_m", "x_m")
CASE_DATES = ("2023-03-01", "2023-04-01", "2023-05-11", "2023-06-03", "2023-07-31")
EVENT_KEY = ("split", "date", "source_row", "event_id", *COORDINATES)


def paths_to_hash():
    paths = [OUT / "实验方案.md", Path(__file__).resolve(), original.ROOT / "run_kde_external_1208.py"]
    paths.extend(ARCHIVE / name for name in ("protocol.json", "completion.json", "event_metrics.csv",
                                             "training_events.csv", "daily_trace.csv"))
    return paths


def snapshot():
    hashes = original.source_hashes()
    current = {p.relative_to(original.ROOT.parent).as_posix(): original.sha256(p) for p in paths_to_hash()}
    return {**hashes, **current}


def canonical_key(row):
    return tuple(float(row[k]) if k in COORDINATES else str(row[k]) for k in EVENT_KEY)


def validate_event(raw, expected):
    for name, value in expected.items():
        text = raw[name]
        if value is None:
            agrees = text == ""
        elif isinstance(value, bool):
            agrees = text == str(value)
        else:
            agrees = type(value)(text) == value
        if not agrees:
            raise ValueError(f"Archive disagrees with canonical {name} for {raw['event_id']}.")


def read_archive(events, cells, cell_m):
    canonical = {canonical_key(e): e for e in events}
    archived = {model: {} for model in REUSED}
    for row in original.read_csv(ARCHIVE / "event_metrics.csv"):
        if row["method"] not in archived:
            continue
        key = canonical_key(row)
        validate_event(row, canonical[key])
        budget = float(row["budget"])
        count = math.floor(cells * budget)
        if (row["view"] != "XYZ" or budget not in BUDGETS or float(row["realized_budget"]) != count / cells
                or float(row["selected_m3"]) != count * cell_m ** 3 or row["hit"] not in ("0", "1")
                or float(row["density_nll"]) <= 0 or float(row["distance_m"]) < 0
                or (row["hit"] == "1" and float(row["distance_m"]) != 0)):
            raise ValueError(f"Archive XYZ score or physical budget invalid for {key}, {budget}.")
        arm = archived[row["method"]]
        if (key, budget) in arm:
            raise ValueError(f"Duplicate archive key {key}, {budget}.")
        arm[key, budget] = row
    expected = {(key, budget) for key in canonical for budget in BUDGETS}
    for arm in archived.values():
        if arm.keys() != expected:
            raise ValueError("Reused arms must pair on the full continuous-coordinate event budget key set.")
    return archived


def validate_training(trace, count):
    saved = original.read_csv(ARCHIVE / "training_events.csv")
    if len(trace) != len(saved) or count != 83:
        raise ValueError("The frozen 83-event training pool changed.")
    for current, archived in zip(trace, saved, strict=True):
        validate_event(archived, current)


def score_masks(field, shape):
    if field.shape != shape or abs(field.sum() - 1) > 1e-10:
        raise ValueError("Expected a normalized mass over the frozen pilot grid.")
    return original._top_budget_masks(np.log(field), BUDGETS)


def score_events(field, masks, events, method, indices, points, edges, cell):
    cells = field.size
    density = field[tuple(indices.T)] / cell ** 3
    output = []
    origin = [axis[0] for axis in edges]
    for budget, mask in masks.items():
        count = math.floor(cells * budget)
        if np.count_nonzero(mask) != count:
            raise ValueError("Incorrect number of cells selected for the true volume budget.")
        hits, distance = original._distance_to_mask(points, indices, mask, origin, cell)
        for row, nll, hit, gap in zip(events, -np.log(density), hits, distance, strict=True):
            output.append(dict(**row, method=method, view="XYZ", budget=budget,
                               realized_budget=count / cells, selected_m3=count * cell ** 3,
                               density_nll=float(nll), hit=int(hit), distance_m=float(gap)))
    return output


def field_for(points, edges, shape):
    cells = math.prod(shape)
    if not len(points):
        return np.full(shape, 1 / cells)
    z, y, x = original.kernel_axes(points, edges, KERNEL)
    norm = np.prod([axis.sum(axis=1) for axis in (z, y, x)], axis=0).sum()
    zy = (z[:, :, None] * y[:, None, :]).reshape(len(points), -1)
    field = (zy.T @ x).reshape(shape)
    field *= (1 - original.BACKGROUND) / norm
    field += original.BACKGROUND / cells
    return field


def assert_nll(got, expected):
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)


def validate_paired_scores(events, indices, recent, relative, edges, shape, cell, archived):
    cells = math.prod(shape)
    a = original.sparse_mass(recent, edges, KERNEL, indices, cells)
    b = original.sparse_mass(relative, edges, KERNEL, indices, cells)
    c = (1 - original.WEIGHT_LONG) * a + original.WEIGHT_LONG * b
    for arm, mass in zip(REUSED, (a, b, c), strict=True):
        want = -np.log(mass / cell ** 3)
        for budget in BUDGETS:
            got = [float(archived[arm][canonical_key(e), budget]["density_nll"]) for e in events]
            assert_nll(got, want)
    return a


def validate_full_grid_dates(recent_field, relative, inputs, shape, archived):
    events, indices, points, edges, cell = inputs
    relative_field = field_for(relative, edges, shape)
    mix_relative = ((1 - original.WEIGHT_LONG) * recent_field + original.WEIGHT_LONG * relative_field)
    for arm, field in zip(REUSED, (recent_field, relative_field, mix_relative), strict=True):
        masks = score_masks(field, shape)
        for row in score_events(field, masks, events, arm, indices, points, edges, cell):
            old = archived[arm][canonical_key(row), row["budget"]]
            assert_nll(row["density_nll"], float(old["density_nll"]))
            if (row["hit"] != int(old["hit"]) or
                    not math.isclose(row["distance_m"], float(old["distance_m"]), abs_tol=1e-9)):
                raise ValueError(f"CPU score disagrees with archive on {row['event_id']}, {arm}, {row['budget']} "
                                 f"for hit and distance: {row['hit']}/{old['hit']} and "
                                 f"{row['distance_m']}/{old['distance_m']}.")


def verify_stable_ties():
    field = np.resize(np.array([0.17, 0.13, 0.17, 0.09]), (5, 5, 5))
    field /= field.sum()
    masks = score_masks(field, field.shape)
    expected_order = np.argsort(-np.log(field.ravel()), kind="stable")
    for budget, mask in masks.items():
        count = math.floor(budget * field.size)
        np.testing.assert_array_equal(np.flatnonzero(mask.ravel()), np.sort(expected_order[:count]))


def calculate(data, prepared, train, historical_chainage, archive):
    edges = tuple(data.edges[axis] for axis in "ZYX")
    cell = data.config["grid"]["cell_m"]
    shape = data.shape
    cells = math.prod(shape)
    fixed = field_for(train, edges, shape)
    fixed_masks = score_masks(fixed, shape)
    output, cases = [], {}
    checked = 0
    for (recent, _), events, daily in prepared:
        if not events:
            continue
        indices = np.asarray([[r[k] for k in INDICES] for r in events], dtype=np.intp)
        points = np.asarray([[r[k] for k in COORDINATES] for r in events])
        history = train.copy()
        history[:, 2] += daily["cumulative_m"] - historical_chainage
        inputs = events, indices, points, edges, cell
        sparse_recent = validate_paired_scores(events, indices, recent, history, edges, shape, cell, archive)
        sparse_fixed = original.sparse_mass(train, edges, KERNEL, indices, cells)
        recent_field = field_for(recent, edges, shape)
        key = tuple(indices.T)
        assert_nll(-np.log(recent_field[key] / cell ** 3), -np.log(sparse_recent / cell ** 3))
        assert_nll(-np.log(fixed[key] / cell ** 3), -np.log(sparse_fixed / cell ** 3))
        if daily["date"] in CASE_DATES:
            validate_full_grid_dates(recent_field, history, inputs, shape, archive)
            cases[daily["date"]] = len(events)
        mix_field = recent_field
        mix_field *= 1 - original.WEIGHT_LONG
        mix_field += original.WEIGHT_LONG * fixed
        sparse_mix = (1 - original.WEIGHT_LONG) * sparse_recent + original.WEIGHT_LONG * sparse_fixed
        assert_nll(-np.log(mix_field[key] / cell ** 3), -np.log(sparse_mix / cell ** 3))
        output.extend(score_events(fixed, fixed_masks, events, FIXED, indices, points, edges, cell))
        output.extend(score_events(mix_field, score_masks(mix_field, shape), events, MIX_FIXED,
                                   indices, points, edges, cell))
        checked += 1
        if checked % 10 == 0:
            print(f"Scored {checked} event-bearing days through {daily['date']}", flush=True)
    if len(cases) < 4 or not {"2023-03-01", "2023-05-11"}.issubset(cases):
        raise ValueError(f"Too few sampled archived scoring dates underwent a complete CPU replay: {cases}.")
    return output, cases


def checked_join(archived, computed):
    union = {arm: dict(rows) for arm, rows in archived.items()} | {FIXED: {}, MIX_FIXED: {}}
    for row in computed:
        key = canonical_key(row), row["budget"]
        arm = union[row["method"]]
        if key in arm:
            raise ValueError(f"Duplicated computed key {key}.")
        arm[key] = row
    keys = union[RECENT].keys()
    if any(arm.keys() != keys for arm in union.values()):
        raise ValueError("All five methods must share the same continuous-coordinate event and budget keys.")
    scores = [union[model][key] for key in sorted(keys) for model in METHODS]
    per_event = defaultdict(list)
    for row in scores:
        per_event[(canonical_key(row), row["method"])].append(row)
    for rows in per_event.values():
        hits = [int(r["hit"]) for r in rows]
        gaps = [float(r["distance_m"]) for r in rows]
        if hits != sorted(hits) or gaps != sorted(gaps, reverse=True):
            raise ValueError("Nested physical volume masks must give monotone hits and distances.")
    return scores


def main():
    hashes = snapshot()
    data = original.load_spatial_pilot(original.PILOT)
    original.verify_frozen_rules(data)
    previous = original.read_json(ARCHIVE / "protocol.json")
    completion = original.read_json(ARCHIVE / "completion.json")
    if (previous["source_sha256"] != original.source_hashes() or
            completion["script_sha256"] != original.sha256(original.ROOT / "run_kde_external_1208.py")):
        raise ValueError("Archived score provenance no longer agrees with current read-only inputs.")
    csv_rows = original.read_csv
    calendar = {r["date"]: r for r in csv_rows(original.PILOT / "data/source/daily_catalog.csv")}
    catalog = {r["event_id"]: r for r in csv_rows(original.PILOT / "data/source/events_local.csv")}
    reports = original.direct_reports(calendar)
    train, chainage, trace = original.choose_training(data, reports, catalog)
    validate_training(trace, len(train))
    prepared = [original.prepare_day(data, s, day, reports, catalog)
                for s in original.SPLITS for day in data.splits[s]]
    target_events = [e for _, events, _ in prepared for e in events]
    expected = {"validation": 56, "evaluation": 105}
    if any(sum(e["split"] == s for e in target_events) != n for s, n in expected.items()):
        raise ValueError("Target event counts differ from the frozen pilot subset.")
    archived = read_archive(target_events, math.prod(data.shape), data.config["grid"]["cell_m"])
    verify_stable_ties()
    computed, cases = calculate(data, prepared, train, chainage, archived)
    scores = checked_join(archived, computed)
    if snapshot() != hashes:
        raise ValueError("A read-only input changed during the CPU replay.")
    scores_path = OUT / "1208_event_metrics.csv"
    original.write_csv(scores_path, scores)
    negative = {}
    for split in original.SPLITS:
        days = [r for _, _, r in prepared if r["split"] == split]
        affected = [r for r in days if r["clock_fallback_negative_advance"] > 0]
        negative[split] = dict(target_days=len(days), affected_target_days=len(affected),
                               affected_cd_events=sum(r["n_cd"] for r in affected))
    original.write_json(
        OUT / "1208_input_audit.json",
        dict(device="CPU NumPy float64", source_sha256=hashes, output_sha256=original.sha256(scores_path),
             matched_events=expected, training_events=len(train), bands_sigma_xy_z_m=[40, 5],
             mixtures_recent_long=[0.75, 0.25], methods=METHODS,
             budgets=BUDGETS, budget_rule="floor(fraction * cells) of the full 125 m³ cell grid",
             tiebreak="descending log mass, ascending flat ZYX index", replayed_archive_dates=cases,
             archive_events_times_budgets_times_arms=sum(map(len, archived.values())),
             source_sha256_rechecked=True, toy_cutoff_ties_passed=True,
             reused_event_nll_sparse_checked=True, computed_event_nll_sparse_checked=True,
             normalization_and_mix_event_mass_checked=True, nested_masks_checked=True,
             relative_training_missing_direct_reports=len(trace) - len(train),
             relative_target_fallback_days=0, relative_target_fallback_events=0,
             historical_report_availability_verified=False,
             negative_advance_diagnostic=negative, output_rows=len(scores)),
    )
    print(f"Completed {len(scores)} rows on CPU. Full-grid archive checks: {cases}", flush=True)


if __name__ == "__main__":
    main()

