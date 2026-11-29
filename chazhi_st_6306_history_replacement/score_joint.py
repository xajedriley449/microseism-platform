"""Pair count and conditional spatial forecasts on common archived targets."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]


def main():
    spatial = pd.read_csv(HERE / "replay/events.csv", dtype={"event_id": str, "seed": str})
    controls = pd.read_csv(HERE / "controls/event_scores.csv", dtype={"event_id": str})
    counts = pd.read_csv(HERE / "counts/daily.csv")
    factual = spatial.query("method == 'observed' and seed == 'archive'")
    empty = spatial.query("method == 'empty' and seed == 'none'")
    direct = controls.query("arm == 'direct_train_front_gaussian'")
    cells = factual.groupby(["date", "ix", "iy", "iz"], sort=False).size()
    factorial = pd.Series(gammaln(cells + 1), index=cells.index).groupby("date").sum()
    combinations = (
        ("real_history", "real_history", factual),
        ("empty_history", "zero_history", empty),
        ("direct_engineering", "engineering_direct", direct),
        ("direct_fixed_rate", "training_rate_direct", direct),
    )
    rows = []
    for arm, count_method, events in combinations:
        pd.testing.assert_frame_equal(events[KEYS].sort_values(KEYS, ignore_index=True),
                                      factual[KEYS].sort_values(KEYS, ignore_index=True))
        per_day = events.groupby("date").agg(spatial_mass_nll=("mass_nll", "sum"), target_events=("event_id", "size"))
        daily = counts.loc[counts.method.eq(count_method)].merge(per_day, on="date", how="left", validate="one_to_one")
        daily[["spatial_mass_nll", "target_events"]] = daily[["spatial_mass_nll", "target_events"]].fillna(0)
        np.testing.assert_array_equal(daily.observed_cd, daily.target_events)
        daily["factorial_correction"] = daily.date.map(factorial).fillna(0) - gammaln(daily.observed_cd + 1)
        daily["joint_nll"] = daily.count_nll + daily.spatial_mass_nll + daily.factorial_correction
        rows.append(daily.assign(arm=arm))
    daily = pd.concat(rows, ignore_index=True)
    output = HERE / "joint"
    output.mkdir(exist_ok=True)
    daily.to_csv(output / "daily.csv", index=False)
    summary = daily.groupby("arm", sort=False).agg(days=("date", "size"), events=("observed_cd", "sum"),
                                                    joint_nll=("joint_nll", "mean")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
