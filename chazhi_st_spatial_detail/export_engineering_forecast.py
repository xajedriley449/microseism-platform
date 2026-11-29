"""Retrieve a closed-out engineering forecast by date or an audited scenario."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engineering_scenarios import SCENARIO_STATES
from evaluate_engineering_scenarios import ROOT
from fixed_protocol import THRESHOLD_J, threshold_for
from scenario_occurrence import hurdle_cell_probability


FAMILIES = {"gaussian": "neural", "unet_core": "neural", "unet_engineering": "neural",
            "loglinear_additive": "additive", "engineering_blend": "blend"}


def export(site, arm, output, *, day=None, family=None, state=None):
    folder = ROOT / FAMILIES[arm] / site
    with np.load(folder / "daily_index.npz", allow_pickle=False) as index:
        dates, x, y = (index[key] for key in ("dates", "x_edges", "y_edges"))
        threshold, means = int(index["threshold_j"]), index["expected_count"]
    if threshold != threshold_for(site):
        raise ValueError("Archive does not meet the fixed threshold for this face")
    table = pd.read_csv(ROOT / "design" / "daily_engineering_scenarios.csv", dtype={"site": str})
    table = table[table.site.eq(site) & table.date.isin(dates)]
    if family is not None:
        if state not in SCENARIO_STATES[family]:
            raise ValueError(f"Unknown state {family}/{state}")
        selected = table.loc[table[family].eq(state), "date"]
        if selected.empty:
            raise ValueError(f"No held-out issue in {site} for {family}/{state}")
        day = selected.iloc[len(selected) // 2]
    rows = np.flatnonzero(dates == day)
    if len(rows) != 1:
        raise ValueError(f"{site} has no archived evaluable issue on {day}")
    position = rows.item()
    mass = np.load(folder / f"daily_{arm}.npy", mmap_mode="r", allow_pickle=False)[position].astype(float)
    mass /= mass.sum()
    mu = means[position]
    density = mass / np.multiply.outer(np.diff(x), np.diff(y))
    hurdle = pd.read_csv(ROOT / "occurrence" / "daily.csv", dtype={"site": str})
    companion = hurdle[hurdle.site.eq(site) & hurdle.date.eq(day) & hurdle.method.eq("hurdle")].iloc[0]
    region_probability = hurdle_cell_probability(companion.prob_any, companion.positive_extra_expected_count, mass)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, site=site, date=day, threshold_j=threshold, model=arm, x_edges=x, y_edges=y,
                        conditional_mass_xy=mass, conditional_density_per_m2_xy=density, poisson_expected_count=mu,
                        poisson_expected_count_xy=mu * mass, poisson_prob_at_least_one_xy=-np.expm1(-mu * mass),
                        hurdle_expected_count=companion.expected_count, hurdle_expected_count_xy=companion.expected_count * mass,
                        hurdle_prob_at_least_one_xy=region_probability, hurdle_prob_at_least_one_whole_domain=companion.prob_any,
                        scenario_family=family or "dated_issue", scenario_state=state or "",
                        occurrence_scope="Exploratory probability conditional on historical catalogue eligibility and count model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=THRESHOLD_J)
    parser.add_argument("--arm", default="loglinear_additive", choices=FAMILIES)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--date")
    selector.add_argument("--family", choices=SCENARIO_STATES)
    parser.add_argument("--state")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.family) != bool(args.state):
        parser.error("--family and --state must be supplied together")
    export(args.site, args.arm, args.output, day=args.date, family=args.family, state=args.state)
