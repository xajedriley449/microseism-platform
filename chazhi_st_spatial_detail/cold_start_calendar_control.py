"""Check a donor calendar-day pace with the frozen cold-start spatial coefficients."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cold_start_plan import build_calendar_plan, make_target_spec
from run_cold_start import CountFit, ForecastGrid, NOMINAL, OUTPUT, masks_for, rows_for, score_packet
from combination_design import face_segments
from engineering_scenarios import scenario_table
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator, compare
from fixed_protocol import primary_event_mask
from faces import load_all
from scenario_rate import observed_counts


ARM = "calendar_duty"


def matched_changes(original, output):
    changes = []
    fields = {"daily_scores.csv": (("date",), ("count_nll", "count_brier")),
              "event_scores.csv": (("date", "event_id", "ix", "iy"), ("mass_nll", "hit_5"))}
    for filename, (keys, metrics) in fields.items():
        first = pd.read_csv(original / filename)
        second = pd.read_csv(output / filename)
        first = first[first.model.eq(NOMINAL) & first.cohort.eq("all_eligible")].set_index(list(keys)).sort_index()
        second = second[second.model.eq(ARM) & second.cohort.eq("all_eligible")].set_index(list(keys)).sort_index()
        pd.testing.assert_index_equal(first.index, second.index)
        dates = first.index if len(keys) == 1 else first.index.get_level_values("date")
        dates = pd.to_datetime(dates)
        blocks = (dates - dates.min()).days.to_numpy() // BLOCK_LENGTH
        n = int(blocks.max()) + 1
        draw = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))
        for metric in metrics:
            changes.append(compare(NOMINAL, ARM, metric, first[metric], second[metric], blocks, draw,
                                   min_blocks=4, min_records=10 if len(keys) > 1 else 1))
    return pd.DataFrame(changes)


def run(root, protocol, site, all_sites, tables):
    original = root / protocol / site.name
    spec = make_target_spec(site)
    masks = {name: values for name, values in masks_for(all_sites, spec, protocol).items() if values.any()}
    donors = [all_sites[name] for name in masks]
    plan = build_calendar_plan(spec, donors, source_masks=masks if protocol == "strict_forward" else None)
    count = CountFit(donors, masks, tables)
    rates = count.predict(plan.table)
    grid = ForecastGrid(plan.site, plan.ends, plan.geometry)
    with np.load(original / "frozen_forecast.npz", allow_pickle=False) as archived:
        beta = archived["beta"]
        for axis, key in enumerate(("x_edges", "y_edges")):
            np.testing.assert_array_equal(spec.edges[axis], archived[key])
    prediction = rows_for(grid, plan.table, rates, ARM, spec.launch_date)
    output = root / "calendar_control" / protocol / site.name
    output.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(output / "frozen_plan_daily.csv", index=False)
    plan.schedule.to_csv(output / "kinematic_schedule.csv", index=False)
    (output / "fit.json").write_text(json.dumps({"site": site.name, "protocol": protocol, "pace_m_day": plan.rate_m_day,
        "model_finish": plan.finish_date, "donor_inputs": plan.rate_support, "shape_checkpoint": str(original / "frozen_forecast.npz"),
        "scope": "Constant calendar-mean speed including recorded donor zero-advance days, no target progress or events in schedule."},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    target, outside = score_packet(site, spec.edges)
    indices = pd.Index(grid.dates).get_indexer(site.dates)
    assert (indices[target.eligible] >= 0).all()
    cases = output / "cases"
    cases.mkdir(exist_ok=True)
    eligible_days = np.flatnonzero(target.eligible)
    chosen = set(eligible_days[np.rint(np.linspace(0, 1, 5) * (len(eligible_days) - 1)).astype(int)])
    evaluator = Evaluator(output, spec.threshold_j)
    for day in eligible_days:
        idx = indices[day]
        mu = rates["mean"][idx]
        mass = grid.mass(beta, idx)
        evaluator.score(target, day, ARM, mass, mu, cohort="all_eligible")
        if day in chosen:
            actual = (target.event_day == day) & primary_event_mask(target)
            np.savez_compressed(cases / f"{site.dates[day]}.npz", date=np.asarray(site.dates[day]), site=np.asarray(site.name),
                                threshold_j=np.asarray(spec.threshold_j), x_edges=spec.edges[0], y_edges=spec.edges[1],
                                front_segments=plan.ends[idx:idx + 1], observed_xy=target.event_xy[actual],
                                **plan.geometry.overlays, calendar_duty_xy=mass, calendar_duty_expected_count=mu)
    front = face_segments(site)[:, :, 0].mean(axis=1)
    pairs = pd.DataFrame({"date": site.dates[eligible_days], "actual_front_x_m": front[eligible_days],
                          "observed_count": observed_counts(target)[eligible_days]})
    evaluated = prediction.merge(pairs, on="date", how="inner", validate="one_to_one")
    evaluated["front_abs_error_m"] = (evaluated.planned_front_x_m - evaluated.actual_front_x_m).abs()
    evaluated.to_csv(output / "scored_plan_daily.csv", index=False)
    summary = evaluator.finish(reference=ARM).assign(protocol=protocol, pace_m_day=plan.rate_m_day,
                    front_mae_m=evaluated.front_abs_error_m.mean(), excluded_by_engineering_grid=outside)
    contrasts = matched_changes(original, output).assign(site=site.name, protocol=protocol)
    contrasts.to_csv(output / "against_nominal_14d.csv", index=False)
    return summary, contrasts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--target", nargs="+")
    args = parser.parse_args()
    sites = load_all()
    tables = {name: scenario_table(site) for name, site in sites.items()}
    summaries, contrasts = [], []
    for protocol in ("whole_face", "strict_forward"):
        for site in sites.values():
            if args.target and site.name not in args.target:
                continue
            if not (args.root / protocol / site.name / "summary.csv").is_file():
                continue
            print(f"Calendar-day control {protocol} {site.name}", flush=True)
            summary, paired = run(args.root, protocol, site, sites, tables)
            summaries.append(summary)
            contrasts.append(paired)
    output = args.root / "calendar_control"
    if not summaries:
        raise ValueError("No completed cold-start folds found for calendar control")
    pd.concat(summaries, ignore_index=True).to_csv(output / "all_summary.csv", index=False)
    pd.concat(contrasts, ignore_index=True).to_csv(output / "against_nominal_14d.csv", index=False)


if __name__ == "__main__":
    main()
