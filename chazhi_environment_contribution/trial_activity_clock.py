"""Sensitivity of disjoint 72 h catalogue spatial forecasts to issue-clock phase."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_mixed_strengths import THRESHOLDS
from site_data import HERE, as_days, load_site
from spatial_attribution import intervals
from trial_geometry_activity import (
    ANCHOR, BUDGETS, COLUMNS, HISTORY, HORIZON, OUTPUT as ACTIVITY,
    PHASES, ActivityField, contrasts, evaluate, fit_weights, issue_schedule,
    select_weights, training_records,
)


OUTPUT = HERE / "results_activity_planes" / "clock"
SITES = ("1208", "7304")
FLOOR_J = 1_000.0
COMPARISONS = (("kde_surface", "kde"), ("context_surface", "context"))
MODEL_NAMES = tuple(dict.fromkeys(name for pair in COMPARISONS for name in pair))
METRICS = ("nll",) + tuple(f"hit_{budget:g}" for budget in BUDGETS)


def shifted_schedule(site, offset):
    rows = site.days.sort_values("day").reset_index(drop=True)
    phases = dict(zip(rows.day, rows.split, strict=True))
    anchor = int(as_days([ANCHOR])[0]) + offset
    selected = rows.loc[(rows.day - anchor) % HORIZON == 0, ["date", "day", "split"]].copy()
    selected["eligible"] = [all(phases.get(day + i) == phase for i in range(HORIZON))
                            for day, phase in zip(selected.day, selected.split, strict=True)]
    target_end = selected.day + HORIZON
    p0, p1 = np.searchsorted(site.events.time, np.stack([selected.day, target_end]))
    count = pd.Series(p1 - p0, index=selected.index)
    selected["target_end_exclusive"] = pd.to_datetime(target_end, unit="D").dt.strftime("%Y-%m-%d")
    selected["catalogue_events"] = count.where(selected.eligible).astype("Int64")
    selected["score_conditional"] = selected.eligible & count.gt(0)
    presence = set(site.events.day)
    selected["history_record_days"] = [sum(day - i in presence for i in range(1, HISTORY + 1))
                                       for day in selected.day]
    return selected


def original_weights(name):
    selection = pd.read_csv(ACTIVITY / f"{name}_selection.csv")
    selection = selection.loc[selection.selected].set_index("arm")
    return {arm: selection.loc[arm, list(COLUMNS)].to_numpy(dtype=float) for arm in MODEL_NAMES}


def frozen_origin(field):
    name = field.site.name
    schedule = shifted_schedule(field.site, 0)
    expected = issue_schedule(field.site)
    keys = ["day", "split", "eligible", "catalogue_events", "score_conditional"]
    pd.testing.assert_frame_equal(schedule[keys], expected[keys])
    events = pd.read_csv(ACTIVITY / f"{name}_events.csv", dtype={"site": str})
    verified = field.site.events.iloc[events.catalogue_index]
    assert events.catalogue_index.is_unique
    assert np.array_equal(events.target_day, verified.day)
    np.testing.assert_allclose(events.energy_j, verified.energy_j)
    assert np.array_equal(events.voxel, field.voxels[events.catalogue_index])
    assert events.day.isin(schedule.loc[schedule.split.eq("evaluation") & schedule.score_conditional, "day"]).all()
    extras = [f"{kind}_{arm}" for arm in MODEL_NAMES
              for kind in ("loss", *(f"hit_{x:g}" for x in BUDGETS))]
    columns = ["site", "date", "day", "target_day", "target_time", "catalogue_index", "voxel", "energy_j"]
    return schedule, events[columns + extras]


def score_shifted(field, schedule, frozen):
    parts = [schedule.loc[schedule.split.eq(phase) & schedule.score_conditional] for phase in PHASES]
    train, validation, holdout = parts
    assert all(len(frame) > 0 for frame in parts)
    assert train.day.max() + HORIZON <= validation.day.min()
    assert validation.day.max() + HORIZON <= holdout.day.min()
    candidates = fit_weights(list(training_records(field, train)))
    local, selected = select_weights(field, validation, {arm: candidates[arm] for arm in MODEL_NAMES})
    # Evaluate repeated coefficient vectors once even when the two calibrations selected equal weights.
    by_coefficients, unique_weights, arm_keys = {}, {}, {}
    for regime, weights in (("epoch0_frozen", frozen), ("clock_refit", local)):
        for arm, beta in weights.items():
            key = tuple(beta)
            if key not in by_coefficients:
                identifier = f"weights{len(by_coefficients)}"
                by_coefficients[key] = identifier
                unique_weights[identifier] = beta
            arm_keys[regime, arm] = by_coefficients[key]
    events_raw = evaluate(field, holdout, unique_weights)
    base_columns = ["site", "date", "day", "target_day", "target_time", "catalogue_index", "voxel", "energy_j"]
    events = {}
    for regime in ("epoch0_frozen", "clock_refit"):
        result = events_raw[base_columns].copy()
        for arm in MODEL_NAMES:
            suffix = arm_keys[regime, arm]
            result[f"loss_{arm}"] = events_raw[f"loss_{suffix}"]
            for metric in METRICS[1:]:
                result[f"{metric}_{arm}"] = events_raw[f"{metric}_{suffix}"]
        events[regime] = result
    return events, selected


def attach_schedule(events, calendar, clock, regime):
    history = calendar.set_index("day").history_record_days
    events = events.assign(clock_offset=clock, calibration=regime,
                           history_record_days=events.day.map(history))
    assert events.history_record_days.between(0, HISTORY).all()
    assert np.equal((events.day - (as_days([ANCHOR])[0] + clock)) % HORIZON, 0).all()
    return events


def subsets(events, shared, *, full):
    matched = events.catalogue_index.isin(shared)
    result = {"all": events, "matched_all_clocks": events[matched]}
    if full:
        energy = events.energy_j.ge(FLOOR_J)
        coverage = events.history_record_days.eq(HISTORY)
        result.update({"energy_at_least_1000J": events[energy],
                       "matched_all_clocks_at_least_1000J": events[matched & energy],
                       "all_nine_history_days_have_records": events[coverage],
                       "at_least_one_history_day_without_records": events[~coverage]})
    return result


def event_deltas(frame, arm, reference):
    differences = [frame[f"loss_{reference}"].to_numpy() - frame[f"loss_{arm}"].to_numpy()]
    differences.extend(frame[f"{metric}_{arm}"].to_numpy() - frame[f"{metric}_{reference}"].to_numpy()
                       for metric in METRICS[1:])
    return np.column_stack(differences)


def paired_clock_deltas(events, original, clock, regime):
    left = events.set_index("catalogue_index").sort_index()
    right = original.set_index("catalogue_index").sort_index()
    shared = left.index.intersection(right.index)
    left, right = left.loc[shared], right.loc[shared]
    for column in ("target_day", "target_time", "voxel", "energy_j"):
        pd.testing.assert_series_equal(left[column], right[column], check_names=False, check_dtype=False)
    rows = []
    for arm, reference in COMPARISONS:
        delta = event_deltas(left, arm, reference) - event_deltas(right, arm, reference)
        low, high = intervals(delta, left.target_day.to_numpy())
        rows.append({"site": left.site.iloc[0], "clock_offset": clock, "calibration": regime, "arm": arm,
                     "reference": reference, "shared_catalogue_events": len(left),
                     "epoch0_gain": event_deltas(right, arm, reference)[:, 0].mean(),
                     "shift_gain": event_deltas(left, arm, reference)[:, 0].mean(),
                     **flatten_interval(delta, low, high, prefix="change_")})
    return rows


def flatten_interval(delta, low, high, *, prefix=""):
    means = delta.mean(axis=0)
    row = {}
    for i, metric in enumerate(METRICS):
        row |= {f"{prefix}{metric}_gain": means[i], f"{prefix}{metric}_gain_low_14d": low[i],
                f"{prefix}{metric}_gain_high_14d": high[i]}
    return row


def site_data(name, output):
    field = ActivityField(load_site(name, THRESHOLDS[name], zhaolou_local=True))
    frozen = original_weights(name)
    calendar0, original = frozen_origin(field)
    history = {(0, "epoch0_frozen"): attach_schedule(original, calendar0, 0, "epoch0_frozen")}
    calendars = [calendar0.assign(site=name, clock_offset=0)]
    for offset in (1, 2):
        schedule = shifted_schedule(field.site, offset)
        result, validation = score_shifted(field, schedule, frozen)
        calendars.append(schedule.assign(site=name, clock_offset=offset))
        validation.assign(site=name, clock_offset=offset).to_csv(
            output / f"{name}_shift{offset}_selection.csv", index=False, encoding="utf-8-sig")
        for regime, data in result.items():
            history[offset, regime] = attach_schedule(data, schedule, offset, regime)
        print(name, "shift", offset, "matched event groups", len(result["clock_refit"]), flush=True)
    all_issues = pd.concat(calendars, ignore_index=True)
    all_issues.to_csv(output / f"{name}_issues.csv", index=False, encoding="utf-8-sig")
    pd.concat(history.values(), ignore_index=True).to_csv(output / f"{name}_events.csv",
                                                         index=False, encoding="utf-8-sig")
    return history, all_issues


def pool_intervals(frames, arm, reference):
    totals = np.zeros((1200, len(METRICS)))
    count = np.zeros(1200)
    all_deltas = []
    rng = np.random.default_rng(812)
    for frame in frames:
        deltas = event_deltas(frame, arm, reference)
        all_deltas.append(deltas)
        targets = frame.target_day.to_numpy()
        _, block = np.unique((targets - targets.min()) // 14, return_inverse=True)
        sizes = np.bincount(block)
        sums = np.column_stack([np.bincount(block, weights=values) for values in deltas.T])
        draws = rng.integers(0, len(sizes), (len(count), len(sizes)))
        totals += sums[draws].sum(axis=1)
        count += sizes[draws].sum(axis=1)
    raw = np.concatenate(all_deltas, axis=0)
    low, high = np.quantile(totals / count[:, None], [.025, .975], axis=0)
    return raw, low, high


def evaluate_outputs(histories, calendars, output):
    summaries, deltas, pooled_inputs = [], [], {}
    for name, history in histories.items():
        matched_all = set.intersection(*(set(history[offset, "epoch0_frozen"].catalogue_index)
                                        for offset in range(HORIZON)))
        original = history[0, "epoch0_frozen"].loc[lambda table: table.catalogue_index.isin(matched_all)]
        for (offset, regime), events in history.items():
            for scope, subset in subsets(events, matched_all, full=regime == "epoch0_frozen").items():
                if subset.empty:
                    continue
                eligible = calendars[name].query("clock_offset==@offset and split=='evaluation'").eligible.sum()
                summaries.append(contrasts(subset, COMPARISONS, scope).assign(
                    clock_offset=offset, calibration=regime, eligible_windows=eligible))
                if scope in ("all", "matched_all_clocks", "matched_all_clocks_at_least_1000J"):
                    pooled_inputs.setdefault((offset, regime, scope), []).append(subset)
            if offset:
                deltas.extend(paired_clock_deltas(events, original, offset, regime))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deltas).to_csv(output / "matched_clock_changes.csv", index=False, encoding="utf-8-sig")
    pooled = []
    for (offset, regime, scope), frames in pooled_inputs.items():
        for arm, reference in COMPARISONS:
            differences, low, high = pool_intervals(frames, arm, reference)
            pooled.append({"clock_offset": offset, "calibration": regime, "scope": scope, "arm": arm,
                           "reference": reference, "sites": len(frames), "events": len(differences),
                           **flatten_interval(differences, low, high)})
    pd.DataFrame(pooled).to_csv(output / "pooled_by_clock.csv", index=False, encoding="utf-8-sig")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS, default=list(SITES))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reuse-site-exports", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    histories, schedules = {}, {}
    with threadpool_limits(limits=1):
        for name in args.only:
            if args.reuse_site_exports:
                events = pd.read_csv(args.output / f"{name}_events.csv", dtype={"site": str})
                history = {(offset, regime): frame for (offset, regime), frame in
                           events.groupby(["clock_offset", "calibration"])}
                schedule = pd.read_csv(args.output / f"{name}_issues.csv")
            else:
                history, schedule = site_data(name, args.output)
            histories[name] = history
            schedules[name] = schedule
    if len(histories) == 1 and not args.reuse_site_exports:
        return
    summary = evaluate_outputs(histories, schedules, args.output)
    print(summary.query("scope=='matched_all_clocks'")[
        ["site", "clock_offset", "calibration", "arm", "events", "nll_gain", "low_14d", "high_14d", "hits_0.01",
         "reference_hits_0.01"]].round(5).to_string(index=False), flush=True)
    details = {"task": "conditional voxel probability for catalogue events, 72 hours",
               "clock": "three disjoint 72-hour schedules; anchor " + ANCHOR + " plus 0, 1, or 2 natural days",
               "model": "original ActivityField mirrored schedule, legacy plane against same KDE or broader-context control",
               "schedule": "all three target dates eligible and in the same existing split",
               "epoch0_frozen": "earlier clock 0 fit and validation; beta transferred unchanged to each schedule",
               "clock_refit": "each new clock uses only its own earlier train plus validation dates",
               "matched_all_clocks": "same catalogue events scored by all three schedules; not independent evidence",
               "floor_sensitivity_j": FLOOR_J,
               "floor_note": "fixed held-out subset scored with unchanged all-catalogue maps; not a completeness claim",
               "coverage_proxy": "positive count of retained catalogue records per day, not an online instrument log",
               "interval": "95% event-weighted paired 14-day bootstrap; pooled analysis stratified by site",
               "pooled_separation": "among the two workfaces within a single clock/calibration only; the three clocks never pooled"}
    (args.output / "metadata.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
