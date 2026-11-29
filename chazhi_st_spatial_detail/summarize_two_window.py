"""Verify comparable observations and summarize seed sensitivity on the withheld cell."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import threshold_for
from two_window_design import HELD_STATE


ROOT = Path(__file__).resolve().parent / "next_experiments"
METRICS = ("mass_nll", "hit_5_pp", "hit_10_pp", "area_for_80pct_events_pct")
EVENT_ID = ("date", "event_id", "ix", "iy")
KEYS = ["site", *EVENT_ID]
MODES = ("seen", "withheld")
SITES = ("7304", "1208")


def table(folder, name):
    return pd.read_csv(folder / f"{name}.csv", dtype={"site": str, "event_id": str})


def keys(events, name):
    return events.loc[events.model.eq(name), KEYS].sort_values(KEYS).reset_index(drop=True)


def validate(run, reference):
    for site in SITES:
        actual = table(run / site / HELD_STATE, "event_scores")
        if not actual.threshold_j.eq(threshold_for(site)).all():
            raise AssertionError(f"Incorrect event threshold in {run / site}")
        for arm in actual.model.unique():
            pd.testing.assert_frame_equal(keys(actual, arm), reference[site])


def metrics(rows, area):
    ranks = np.sort(rows.area_through_m2.to_numpy())
    return [rows.mass_nll.mean(), 100 * rows.hit_5.mean(), 100 * rows.hit_10.mean(),
            100 * ranks[int(np.ceil(.8 * len(ranks))) - 1] / area]


def effects(run, support):
    seed = json.loads((run / "protocol.json").read_text(encoding="utf8"))["seed"]
    rows = []
    for site in SITES:
        directory = run / site / HELD_STATE
        summary = table(directory, "summary")
        area = summary.area_m2.iloc[0]
        events = table(directory, "event_scores")
        supported = events.date.isin(support[site])
        for scope, selected in (("all_target", events), ("seen_joint_support", events.loc[supported])):
            for mode in MODES:
                first = selected.loc[selected.model.eq(f"{mode}_additive")]
                second = selected.loc[selected.model.eq(f"{mode}_fusion")]
                if not len(first):
                    continue
                for name, baseline, candidate in zip(METRICS, metrics(first, area), metrics(second, area), strict=True):
                    rows.append({"site": site, "threshold_j": threshold_for(site), "seed": seed,
                                 "mode": mode, "scope": scope, "events": len(first), "metric": name,
                                 "additive": baseline, "fusion": candidate, "delta_fusion_minus_additive": candidate - baseline})
    return pd.DataFrame(rows)


def main(primary, repeats, baseline, design):
    reference = {site: keys(table(primary / site / HELD_STATE, "event_scores"), "seen_additive") for site in SITES}
    for run in (primary, *repeats, baseline):
        validate(run, reference)
    joint = pd.read_csv(design / "target_issue_joint_support.csv", dtype={"site": str})
    supported = joint.loc[joint.seen_same_state_joint_support & joint.state.eq(HELD_STATE)]
    support = {site: set(supported.loc[supported.site.eq(site), "date"]) for site in SITES}
    pair = pd.concat([effects(run, support) for run in (primary, *repeats)], ignore_index=True)
    if pair.duplicated(["site", "mode", "scope", "metric", "seed"]).any():
        raise ValueError("Seed paths must contain distinct fitting seeds")
    pair.to_csv(primary / "seed_sensitivity.csv", index=False)
    pair["fusion_improved"] = pair.delta_fusion_minus_additive.lt(0)
    ranks = pair.metric.isin(["hit_5_pp", "hit_10_pp"])
    pair.loc[ranks, "fusion_improved"] = pair.loc[ranks, "delta_fusion_minus_additive"].gt(0)
    summary = pair.groupby(["site", "threshold_j", "mode", "scope", "events", "metric"], as_index=False).agg(
        seeds=("seed", "size"), fusion_improved=("fusion_improved", "sum"),
        median_delta=("delta_fusion_minus_additive", "median"), min_delta=("delta_fusion_minus_additive", "min"),
        max_delta=("delta_fusion_minus_additive", "max"))
    summary.to_csv(primary / "seed_sensitivity_summary.csv", index=False)
    all_fields = []
    for name, folder in (("neural", primary), ("loglinear", baseline)):
        scored = [table(folder / site / HELD_STATE, "summary").assign(family=name) for site in SITES]
        all_fields.extend(scored)
    pd.concat(all_fields, ignore_index=True).to_csv(primary / "matched_held_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", default=ROOT / "two_window_neural", type=Path)
    parser.add_argument("--repeats", nargs="+", type=Path,
                        default=[ROOT / "two_window_repeats" / str(seed) for seed in (63077305, 63077306)])
    parser.add_argument("--baseline", default=ROOT / "two_window_baseline", type=Path)
    parser.add_argument("--design", default=ROOT / "two_window_design", type=Path)
    args = parser.parse_args()
    main(args.primary, args.repeats, args.baseline, args.design)
