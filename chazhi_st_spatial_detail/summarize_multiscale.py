"""Audit the matched folds and summarize loss sensitivity across training seeds."""

import argparse
import json
from pathlib import Path

import pandas as pd

from fixed_protocol import THRESHOLD_J


ROOT = Path(__file__).resolve().parent / "next_experiments"
NAMES = ("single_scale", "multi_scale")
METRICS = ("mass_nll", "hit_5_pct", "hit_10_pct", "area_for_80pct_events_pct", "hdr_gap_80_pp")
IDENTITY = ["date", "event_id", "ix", "iy"]


def read(folder, name):
    return pd.read_csv(folder / name, dtype={"site": str, "event_id": str})


def observations(run, site):
    events = read(run / site, "event_scores.csv")
    expected = THRESHOLD_J[site]
    if not events.threshold_j.eq(expected).all():
        raise ValueError(f"Inconsistent observation threshold in {run / site}")
    primary = events.loc[events.model == NAMES[0], IDENTITY].sort_values(IDENTITY).reset_index(drop=True)
    for model in ("gaussian", NAMES[1]):
        actual = events.loc[events.model == model, IDENTITY].sort_values(IDENTITY).reset_index(drop=True)
        pd.testing.assert_frame_equal(primary, actual)
    return primary


def score_run(run):
    seed = int(json.loads((run / "protocol.json").read_text(encoding="utf8"))["seed"])
    table = read(run, "summary.csv").set_index(["site", "model"])
    for fraction in (5, 10):
        table[f"hit_{fraction}_pct"] = 100 * table[f"hit_{fraction}"] / table.events
    calibration = read(run, "calibration.csv")
    hdr = calibration.loc[calibration.nominal_pct.eq(80)].set_index(["site", "model"])
    table["hdr_gap_80_pp"] = (hdr.observed_pct - 80).abs()
    records = []
    for site, threshold in THRESHOLD_J.items():
        single, multi = [table.loc[(site, model)] for model in NAMES]
        if not all(row.threshold_j == threshold for row in (single, multi)) or single.events != multi.events:
            raise ValueError(f"Unmatched summary rows for {site} in seed {seed}")
        for metric in METRICS:
            records.append({"site": site, "threshold_j": threshold, "seed": seed, "events": int(single.events),
                            "metric": metric, "single_scale": single[metric], "multi_scale": multi[metric],
                            "delta_multi_minus_single": multi[metric] - single[metric]})
    return pd.DataFrame(records)


def summarize(primary, repetitions):
    primary_events = {site: observations(primary, site) for site in THRESHOLD_J}
    for run in repetitions:
        for site, baseline in primary_events.items():
            pd.testing.assert_frame_equal(baseline, observations(run, site))
    scores = pd.concat([score_run(run) for run in (primary, *repetitions)], ignore_index=True)
    if scores.duplicated(["seed", "site", "metric"]).any():
        raise ValueError("Training seeds must be distinct")
    scores.to_csv(primary / "seed_sensitivity.csv", index=False)
    scores["multi_improved"] = scores.delta_multi_minus_single.lt(0)
    hits = scores.metric.isin(["hit_5_pct", "hit_10_pct"])
    scores.loc[hits, "multi_improved"] = scores.loc[hits, "delta_multi_minus_single"].gt(0)
    summary = scores.groupby(["site", "threshold_j", "events", "metric"], as_index=False).agg(
        seeds=("seed", "size"), multiscale_improved=("multi_improved", "sum"),
        median_delta=("delta_multi_minus_single", "median"),
        minimum_delta=("delta_multi_minus_single", "min"), maximum_delta=("delta_multi_minus_single", "max"))
    summary.to_csv(primary / "seed_sensitivity_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=ROOT / "multiscale")
    parser.add_argument("--repeats", nargs="+", type=Path,
                        default=[ROOT / "multiscale_repeats" / str(seed) for seed in (63077305, 63077306)])
    args = parser.parse_args()
    summarize(args.primary, args.repeats)
