"""Pair the frozen D count forecast with the existing 6306 D location replay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from data import REPO, _hash, _read_json, load_data
from joint import _paired_daily_interval
from run import write_json


DEFAULT_ROOT = REPO / "results" / "dongtan_d_mark_transfer_v1"
ROLLING = REPO / "results" / "dongtan_rolling_prior_ablation_v1"
SCOPE = "100000_all_energy_history"
COUNT_ARMS = ("selected_mark", "direct_d_recent_rate")
LOCATION_REFERENCE = "local_history_and_engineering"
LOCATION_COLUMNS = {
    "local_history_only": ("threshold_figure", "history_only_nll"),
    LOCATION_REFERENCE: ("threshold_figure", "baseline_nll"),
    "historical_threshold_figure": ("threshold_figure", "donor_adjusted_nll"),
    "historical_verified_threshold": ("verified_threshold", "donor_adjusted_nll"),
}


def daily_count_forecasts(temporal, data):
    path = temporal / "daily_forecasts.csv"
    selection = _read_json(temporal / "experiment.json")["selection"]["selected_mark_model"]
    rows = pd.read_csv(path, parse_dates=["date", "asof_date"])
    rows = rows.loc[rows["split"].eq("evaluation")].copy()
    cols = ["date", "observed_cd", "observed_D", "mu_cd", "q_d", "mu", "p_any", "poisson_nll"]
    selected = rows.loc[rows["model"].eq("selected_mark"), cols].sort_values("date")
    chosen = rows.loc[rows["model"].eq(selection), cols].sort_values("date")
    pd.testing.assert_frame_equal(selected.reset_index(drop=True), chosen.reset_index(drop=True))

    splits = data.domain["splits"]
    dates = data.days.loc[splits["evaluation_start"]:].index
    assert len(dates) == 383
    events = data.events.loc[data.events["day"].isin(dates)]
    observed_d = events[events["energy_j"].ge(100_000)]
    observed_cd = events[events["energy_j"].ge(10_000)]
    count_d = observed_d.groupby("day").size().reindex(dates, fill_value=0)
    count_cd = observed_cd.groupby("day").size().reindex(dates, fill_value=0)
    count_rows = {}
    for model in COUNT_ARMS:
        arm = rows.loc[rows["model"].eq(model)].set_index("date").sort_index()
        pd.testing.assert_index_equal(arm.index, dates, check_names=False)
        assert arm["asof_date"].le(arm.index - pd.Timedelta(days=2)).all()
        np.testing.assert_array_equal(arm["observed_D"], count_d)
        np.testing.assert_array_equal(arm["observed_cd"], count_cd)
        mu = arm["mu"]
        assert np.isfinite(mu).all() and mu.gt(0).all()
        nll = mu - count_d * np.log(mu) + gammaln(count_d + 1)
        np.testing.assert_allclose(arm["poisson_nll"], nll, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(arm["p_any"], -np.expm1(-mu), atol=1e-12, rtol=1e-10)
        count_rows[model] = (mu, nll)
    assert selected["q_d"].between(0, 1).all()
    np.testing.assert_allclose(selected["mu"], selected["mu_cd"] * selected["q_d"], atol=1e-12, rtol=1e-10)
    return count_rows, dates, count_d, observed_d, selection


def daily_location_losses(archive, dates, observed):
    archived_receipt = _read_json(archive / "实验记录.json")
    assert all(_hash(Path(path)) == digest for path, digest in archived_receipt["sha256"].items())
    rows = pd.read_csv(archive / "逐震配对评分.csv", parse_dates=["day"], dtype={"event_id": str})
    rows = rows.loc[rows["scope"].eq(SCOPE) & rows["split"].eq("evaluation")]
    identity = observed.set_index("event_id")["day"].sort_index().rename("day")
    losses = {}
    for label, (selection, column) in LOCATION_COLUMNS.items():
        cases = rows.loc[rows["donor_selection"].eq(selection)].set_index("event_id").sort_index()
        pd.testing.assert_series_equal(cases["day"], identity, check_index_type=False)
        assert cases.index.is_unique and np.isfinite(cases[column]).all() and cases[column].gt(0).all()
        losses[label] = cases.groupby("day")[column].sum().reindex(dates, fill_value=0.0)
    return losses


def run(temporal, archive, output):
    data = load_data()
    counts, dates, observed_counts, observed, selected_mark = daily_count_forecasts(temporal, data)
    locations = daily_location_losses(archive, dates, observed)
    baseline = ("selected_mark", LOCATION_REFERENCE)
    pairs = [baseline]
    pairs.extend(("selected_mark", location) for location in locations if location != LOCATION_REFERENCE)
    pairs.append(("direct_d_recent_rate", LOCATION_REFERENCE))
    daily, metrics = [], []
    for temporal_arm, location_arm in pairs:
        mu, count_nll = counts[temporal_arm]
        mark_nll = locations[location_arm]
        joint = count_nll + mark_nll
        delta = joint - (counts[baseline[0]][1] + locations[baseline[1]])
        daily.append(pd.DataFrame({
            "day": dates, "count_model": temporal_arm, "location_model": location_arm,
            "observed_D": observed_counts, "mu_D": mu, "count_nll": count_nll,
            "location_nll_sum": mark_nll, "joint_nll": joint, "delta_vs_reference": delta,
        }))
        metrics.append({
            "count_model": temporal_arm, "location_model": location_arm,
            "days": len(dates), "events": len(observed),
            "count_nll_per_day": float(count_nll.mean()),
            "location_nll_per_event": float(mark_nll.sum() / len(observed)),
            "joint_nll_per_day": float(joint.mean()), "delta_vs_reference": float(delta.mean()),
            "paired_14day_95_interval": _paired_daily_interval(delta, seed=6306),
        })
    output.mkdir(parents=True, exist_ok=False)
    pd.concat(daily, ignore_index=True).to_csv(output / "daily_joint_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics).to_csv(output / "joint_metrics.csv", index=False, encoding="utf-8-sig")
    inputs = [
        temporal / "experiment.json", temporal / "daily_forecasts.csv",
        archive / "实验记录.json", archive / "逐震配对评分.csv",
        Path(__file__), Path(__file__).with_name("joint.py"),
    ]
    write_json(output / "experiment.json", {
        "definition": "Daily Poisson count NLL plus summed native XYZ location NLL of the day's D events.",
        "count_selection_2022": selected_mark,
        "evaluation": {"start": str(dates.min().date()), "end": str(dates.max().date()),
                       "days": len(dates), "events": len(observed)},
        "reference": list(baseline),
        "interpretation": "Late retrospective joined event/day scores. The location-only contrasts hold the "
                          "expected counts and occurrence probabilities fixed. No dense all-day voxel field was materialized.",
        "input_sha256": {str(path): _hash(path) for path in inputs},
        "metrics": metrics,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal", type=Path, default=DEFAULT_ROOT / "temporal")
    parser.add_argument("--rolling", type=Path, default=ROLLING)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "joint")
    args = parser.parse_args()
    run(args.temporal, args.rolling, args.out)
