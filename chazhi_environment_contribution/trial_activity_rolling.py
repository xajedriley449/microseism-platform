"""Replicate the frozen 72-hour all-energy location task in three earlier periods."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_mixed_strengths import THRESHOLDS
from site_data import HERE, as_days, load_site
from trial_geometry_activity import (
    ANCHOR, ARMS, BUDGETS, HORIZON, OUTPUT as FROZEN_ACTIVITY, ActivityField, contrasts,
    evaluate, fit_weights, issue_schedule, select_weights, selected_pairs, training_records,
)


OUTPUT = HERE / "results_activity_planes" / "rolling"
CUT_FRACTIONS = (0.40, 0.55, 0.70, 0.85)
PHASES = ("train", "validation", "evaluation")
REFERENCES = {name: "context" if name.startswith("context_") else "kde" for name in ARMS}


def build_folds(eligible):
    boundary = [int(len(eligible) * fraction) for fraction in CUT_FRACTIONS] + [len(eligible)]
    for index in range(3):
        train_end, validation_end, test_end = boundary[index:index + 3]
        partitions = [eligible.iloc[:train_end], eligible.iloc[train_end:validation_end],
                      eligible.iloc[validation_end:test_end]]
        candidate = pd.concat([table.assign(inner_phase=phase) for phase, table in zip(PHASES, partitions, strict=True)])
        assert candidate.day.is_unique
        for earlier, later in zip(partitions[:-1], partitions[1:], strict=True):
            assert earlier.day.max() + HORIZON <= later.day.min()
        yield f"early_{index + 1}", candidate


def audit_labels(field, origins, events):
    days = origins.day.to_numpy()
    anchor = int(as_days([ANCHOR])[0])
    assert ((days - anchor) % HORIZON == 0).all()
    assert (np.diff(days) >= HORIZON).all()
    left = np.searchsorted(field.time, days)
    right = np.searchsorted(field.time, days + HORIZON)
    expected_keys = np.concatenate([np.arange(start, stop) for start, stop in zip(left, right, strict=True)])
    np.testing.assert_array_equal(events.catalogue_index.to_numpy(), expected_keys)
    np.testing.assert_array_equal(events.day.to_numpy(), np.repeat(days, right - left))
    np.testing.assert_array_equal(events.voxel.to_numpy(), field.voxels[expected_keys])
    np.testing.assert_array_equal(events.target_day.to_numpy(), field.day[expected_keys])
    np.testing.assert_allclose(events.target_time.to_numpy(), field.time[expected_keys], rtol=0, atol=1e-9)
    np.testing.assert_allclose(events.energy_j.to_numpy(), field.site.events.energy_j.to_numpy()[expected_keys])
    np.testing.assert_array_equal(origins.catalogue_events.to_numpy(dtype=int), right - left)
    assert events.catalogue_index.is_unique
    assert (events.target_day >= events.day).all() and (events.target_day < events.day + HORIZON).all()


def audit_causality(field, days):
    for day in days:
        observation = field.observation(day)
        changed = field.site.events.copy()
        future = changed.day.ge(day)
        xmin, xmax = field.site.bounds[0]
        changed.loc[future, "x"] = 0.40 * xmin + 0.60 * xmax
        updated = ActivityField(replace(field.site, events=changed)).observation(day)
        np.testing.assert_array_equal(observation.mass, updated.mass)
        np.testing.assert_array_equal(observation.features, updated.features)


def annotate_choice(events, selection):
    arm, reference = selected_pairs(selection)
    result = events.assign(selected_arm=arm, selected_reference=reference)
    for variable in ("loss", *(f"hit_{budget:g}" for budget in BUDGETS)):
        result[f"{variable}_selected"] = result[f"{variable}_{arm}"]
        result[f"{variable}_selected_reference"] = result[f"{variable}_{reference}"]
    return result


def summarize(events, partition):
    comparisons = [*REFERENCES.items(), ("selected", "selected_reference")]
    stats = contrasts(events, comparisons)
    return stats.assign(period=partition,
                        test_first_origin=events.date.min(), test_last_origin=events.date.max(),
                        chosen_pair=", ".join(f"{row.selected_arm} vs {row.selected_reference}" for row in
                                              events[["selected_arm", "selected_reference"]].drop_duplicates().itertuples(index=False)))


def run_site(name):
    field = ActivityField(load_site(name, THRESHOLDS[name], zhaolou_local=True))
    calendar = issue_schedule(field.site)
    early = calendar[calendar.eligible & calendar.split.isin(["train", "validation"])].sort_values("day")
    schedule = list(build_folds(early))
    samples = {}
    summaries, predictions, selections, windows = [], [], [], []
    for fold, dated in schedule:
        event_bearing = dated[dated.score_conditional]
        train, validation, test = (event_bearing[event_bearing.inner_phase.eq(phase)] for phase in PHASES)
        has_sample = all(len(data) for data in (train, validation, test))
        windows.append(dated.assign(site=name, period=fold, status="scored" if has_sample else "empty_phase"))
        if not has_sample:
            print(name, fold, "skipped empty event-bearing phase", [len(data) for data in (train, validation, test)], flush=True)
            continue
        needed = train[~train.day.isin(samples)]
        samples.update(zip(needed.day, training_records(field, needed), strict=True))
        candidates = fit_weights([samples[day] for day in train.day])
        coefficients, selection = select_weights(field, validation, candidates)
        events = evaluate(field, test, coefficients)
        audit_labels(field, test, events)
        events = annotate_choice(events, selection).assign(period=fold)
        summaries.append(summarize(events, fold))
        predictions.append(events)
        selections.append(selection.assign(site=name, period=fold))
        print(f"{name} {fold}: {len(train)}/{len(validation)}/{len(test)} windows; {len(events)} test events", flush=True)

    early_events = pd.concat(predictions, ignore_index=True)
    assert early_events.catalogue_index.is_unique
    summaries.append(summarize(early_events, "pooled_early"))
    frozen = pd.read_csv(FROZEN_ACTIVITY / f"{name}_events.csv", dtype={"site": str})
    frozen_selection = pd.read_csv(FROZEN_ACTIVITY / f"{name}_selection.csv")
    frozen_origins = calendar[calendar.split.eq("evaluation") & calendar.score_conditional]
    audit_labels(field, frozen_origins, frozen)
    assert early_events.target_day.max() < frozen.day.min()
    assert not set(early_events.catalogue_index).intersection(frozen.catalogue_index)
    audit_causality(field, [early_events.day.min(), frozen.day.min()])
    frozen = annotate_choice(frozen, frozen_selection).assign(period="frozen_archive")
    summaries.append(summarize(frozen, "frozen_archive"))
    return (pd.concat(summaries, ignore_index=True), pd.concat([early_events, frozen], ignore_index=True),
            pd.concat(selections, ignore_index=True), pd.concat(windows, ignore_index=True))


def run(output, sites):
    output.mkdir(parents=True, exist_ok=True)
    all_results = []
    with threadpool_limits(limits=1):
        for name in sites:
            result = run_site(name)
            for table, title in zip(result, ("summary", "events", "validation", "windows"), strict=True):
                table.to_csv(output / f"{name}_{title}.csv", index=False, encoding="utf-8-sig")
            all_results.append(result[0])
            view = result[0][result[0].arm.isin(["kde_surface", "context_surface", "selected"])]
            print(view[["site", "period", "arm", "events", "blocks_14d", "nll_gain", "low_14d", "high_14d"]]
                  .round(5).to_string(index=False), flush=True)
    pd.concat(all_results, ignore_index=True).to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "reference_run": str(FROZEN_ACTIVITY.relative_to(HERE)),
        "sites": sites,
        "task": "All-energy in-domain catalogue location conditional on an event in next 72 h",
        "coverage": "Fixed 3-day Beijing-midnight clock; original same-phase coverage for D..D+2",
        "prefinal_origins": "All qualified issue windows in archived train and validation; event-bearing filter only after partition",
        "cut_fractions": CUT_FRACTIONS,
        "rolls": ["0:40% train; 40:55% val; 55:70% test", "0:55% train; 55:70% val; 70:85% test",
                  "0:70% train; 70:85% val; 85:100% test"],
        "geometry": "Original 9-day center proximity and local surface patch fields; no geometry tuning",
        "evaluation": "Predictions for same observed events, selected arms use preceding validation only; 14-day paired block intervals",
        "qa": "Checked exact event days, ordinals, catalogue IDs, voxels and energy, strict phase chronology, disjoint outcomes, and invariance to modified target/future XYZ",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS, default=list(THRESHOLDS))
    args = parser.parse_args()
    run(args.output, args.only)
