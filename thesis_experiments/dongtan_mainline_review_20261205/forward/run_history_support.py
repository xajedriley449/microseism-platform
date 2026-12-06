"""Compare high-energy-only and multi-energy views across causal history support."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_forward_calibration import FIXED, intervals, load


LOW_SUPPORT = "all_views_multienergy"
THRESHOLDS = (-1, 0, 1, 2, 4, 8, 16, 1_000_000)


def support_for_days(days, events):
    rows = []
    for day in days:
        ages = (day - events["day"]).dt.days
        any_high = events.loc[ages.ge(2) & events["energy_j"].ge(10_000), "day"]
        recent_high = ages.between(2, 60) & events["energy_j"].ge(10_000)
        recent_low = ages.between(2, 60) & events["energy_j"].lt(10_000)
        last = any_high.max()
        assert pd.isna(last) or last <= day - pd.Timedelta(days=2)
        rows.append({"day":day, "known_since_cutoff":"D−2", "last_high_day":last,
                     "days_since_high":(day - last).days if not pd.isna(last) else np.inf,
                     "n_high_60d":int(recent_high.sum()), "n_lower_60d":int(recent_low.sum())})
    return pd.DataFrame(rows)


def run(out, validation, results):
    out.mkdir(parents=True, exist_ok=False)
    events, _ = load()
    scored = pd.concat([pd.read_csv(validation, parse_dates=["day"]),
                        pd.read_csv(results, parse_dates=["day"])], ignore_index=True)
    scored = scored.loc[scored["arm"].isin([FIXED, LOW_SUPPORT, "baseline"])]
    features = support_for_days(sorted(scored["day"].unique()), events)
    for index in range(0, len(features), 9):
        current = features.iloc[index]
        selected = events.loc[events["day"].le(current["day"] - pd.Timedelta(days=2))]
        cached = support_for_days([current["day"]], selected).iloc[0]
        assert cached["n_high_60d"] == current["n_high_60d"] and cached["n_lower_60d"] == current["n_lower_60d"]
    score = scored.merge(features, on="day", validate="many_to_one")
    expectations = score.set_index(["split", "day", "event_id", "arm"])
    assert expectations.index.is_unique
    joined = expectations["xyz_nll"].unstack("arm").reset_index().merge(features, on="day", validate="many_to_one")
    develop = joined.loc[joined["split"].eq("validation")]
    risks = []
    for cutoff in THRESHOLDS:
        choose = develop["n_high_60d"].le(cutoff)
        losses = np.where(choose, develop[LOW_SUPPORT], develop[FIXED])
        group = develop.assign(nll=losses).groupby("day").agg(nll=("nll", "mean"))
        risks.append({"cutoff":cutoff,"active_day_nll":group["nll"].mean(),"event_nll":losses.mean(),"n_low_support":int(choose.sum())})
    grid = pd.DataFrame(risks).sort_values(["active_day_nll","cutoff"])
    cutoff = int(grid.iloc[0]["cutoff"])
    grid.to_csv(out / "threshold_grid_2022.csv", index=False)
    (out / "threshold_frozen.json").write_text(json.dumps({"threshold":cutoff,"chooses_low_support_when":"archived 10kJ event count D−60 through D−2 <= threshold"}, indent=2), encoding="utf-8")
    choose = joined["n_high_60d"].le(cutoff)
    joined["locked_switch"] = np.where(choose, joined[LOW_SUPPORT], joined[FIXED])
    joined["history_band"] = np.select([joined["n_high_60d"].eq(0), joined["n_high_60d"].le(4)], ["none", "1_to_4"], "5_plus")
    joined.to_csv(out / "paired_event_support.csv", index=False)
    summary = []
    for (split, label), group in pd.concat([joined, joined.assign(history_band="all")]).groupby(["split", "history_band"]):
        for arm in (FIXED, LOW_SUPPORT, "locked_switch"):
            difference = group[arm] - group[FIXED]
            low, high = intervals(group, difference)
            summary.append({"split":split,"history_band":label,"arm":arm,"events":len(group),"n_days":group["day"].nunique(),
                            "xyz_nll":group[arm].mean(),"mean_high_60d":group["n_high_60d"].mean(),
                            "delta_fixed":difference.mean(),"ci_low":low,"ci_high":high,
                            "delta_base":(group[arm]-group["baseline"]).mean()})
    result = pd.DataFrame(summary)
    result.to_csv(out / "summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve(), args.validation.resolve(), args.results.resolve())
