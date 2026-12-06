"""Summarize paired location-score differences on common days and months."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "results"


def paired_interval(day, difference):
    block = day.dt.to_period("M")
    table = pd.DataFrame({"block":block, "delta":difference}).groupby("block")["delta"].agg(["sum", "size"])
    if len(table) < 2:
        return np.nan, np.nan
    sample = np.random.default_rng(6031).integers(len(table), size=(4000, len(table)))
    estimates = table["sum"].to_numpy()[sample].sum(1) / table["size"].to_numpy()[sample].sum(1)
    return np.quantile(estimates, [0.025, 0.975])


def compare(scores, contrasts):
    rows = []
    for split, events in scores.groupby("split"):
        for label, scope in (("C+D", events), ("D", events.loc[events["band"].eq(3)])):
            for candidate, reference in contrasts:
                base = scope.loc[scope["arm"].eq(reference)].set_index("event_id").sort_index()
                pred = scope.loc[scope["arm"].eq(candidate)].set_index("event_id").sort_index()
                assert pred.index.equals(base.index)
                for metric in ["xyz_nll", "xy_nll", "z_given_xy_nll", "xz_nll", "yz_nll"]:
                    if metric not in pred:
                        continue
                    delta = pred[metric] - base[metric]
                    low, high = paired_interval(base["day"], delta)
                    rows.append({"split":split, "group":label, "comparison":candidate, "reference":reference,
                                 "metric":metric, "events":len(pred), "delta":delta.mean(), "ci_low":low, "ci_high":high})
    return pd.DataFrame(rows)


def main():
    scores = pd.read_csv(ROOT / "event_scores.csv", parse_dates=["day"])
    contrasts = [(arm, "baseline") for arm in scores["arm"].unique() if arm != "baseline"]
    contrasts += [("all_views_rate_gated", "all_views"), ("all_views", "joint_kde"),
                  ("all_views_front_shift", "all_views"), ("all_views_multienergy", "all_views")]
    compare(scores, contrasts).to_csv(ROOT / "paired_month_blocks.csv", index=False)


if __name__ == "__main__":
    main()
