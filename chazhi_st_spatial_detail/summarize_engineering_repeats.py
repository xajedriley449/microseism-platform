"""Verify the repeated neural folds and summarize matched engineering-layer ablations."""

import argparse
from pathlib import Path

import pandas as pd

from fixed_protocol import THRESHOLD_J


ROOT = Path(__file__).resolve().parent / "next_experiments" / "engineering_scenarios"
ARMS = ("unet_core", "unet_engineering")
KEYS = ["date", "event_id", "ix", "iy"]
METRICS = ("mass_nll", "hit_5", "hit_10", "area_for_80pct_events_pct")


def identities(path, site):
    rows = pd.read_csv(path / site / "event_scores.csv", dtype={"site": str, "event_id": str})
    if not rows.threshold_j.eq(THRESHOLD_J[site]).all():
        raise ValueError(f"Unexpected threshold on {site} at {path}")
    keys = [rows.loc[rows.model.eq(arm), KEYS].sort_values(KEYS).reset_index(drop=True) for arm in ARMS]
    pd.testing.assert_frame_equal(*keys)
    return keys[0]


def run(primary, repeats, output):
    main_ids = {site: identities(primary, site) for site in THRESHOLD_J}
    records = []
    for path in (primary, *repeats):
        seed = 63077304 if path == primary else int(path.name)
        scores = pd.read_csv(path / "all_summary.csv", dtype={"site": str}).set_index(["site", "model"])
        for site, threshold in THRESHOLD_J.items():
            pd.testing.assert_frame_equal(main_ids[site], identities(path, site))
            a, b = (scores.loc[(site, arm)] for arm in ARMS)
            if a.events != b.events or len(main_ids[site]) != a.events:
                raise ValueError(f"Matched event counts required for {site}")
            for key in METRICS:
                records.append({"site": site, "threshold_j": threshold, "seed": seed, "events": int(a.events),
                                "metric": key, "core": a[key], "engineering": b[key], "delta": b[key] - a[key]})
    table = pd.DataFrame(records)
    if table.duplicated(["site", "seed", "metric"]).any():
        raise ValueError("Repeat seeds must be distinct")
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "seed_sensitivity.csv", index=False)
    improve = table.metric.isin(["hit_5", "hit_10"])
    table["improved"] = table.delta.lt(0)
    table.loc[improve, "improved"] = table.loc[improve, "delta"].gt(0)
    table.groupby(["site", "threshold_j", "metric"], as_index=False).agg(
        seeds=("seed", "size"), engineering_improved=("improved", "sum"), median_delta=("delta", "median"),
        min_delta=("delta", "min"), max_delta=("delta", "max")).to_csv(output / "seed_sensitivity_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", default=ROOT / "neural", type=Path)
    parser.add_argument("--repeats", nargs="+", type=Path,
                        default=[ROOT / "neural_repeats" / str(seed) for seed in (63077305, 63077306)])
    parser.add_argument("--output", default=ROOT / "evaluation", type=Path)
    args = parser.parse_args()
    run(args.primary, args.repeats, args.output)
