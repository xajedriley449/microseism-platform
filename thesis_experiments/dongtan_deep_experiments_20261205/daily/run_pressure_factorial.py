"""Separate D−2 stress and drill-cutting values with common availability controls."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "chazhi_st_mining_pressure"
sys.path.insert(0, str(SOURCE))
from evaluation import metrics, paired_bootstrap
from run_experiment import PRESSURE
from v2_d2_occurrence import run as prior


BASE = prior.PRIMARY[0]
BOTH = prior.PRIMARY[1]
STRESS = "add_stress_values"
DRILL = "add_drill_cutting_values"
CONTRASTS = ((BASE, STRESS), (BASE, DRILL), (BASE, BOTH),
             (STRESS, BOTH), (DRILL, BOTH))


def experiment_columns(frame):
    x, original, availability, values = prior.inputs(frame)
    stress = [col for col in values if col.startswith(tuple(PRESSURE[:2]))]
    drill = [col for col in values if col.startswith(tuple(PRESSURE[2:]))]
    assert len(stress) == 4 and len(drill) == 6
    assert stress + drill == values
    assert all(col in original[BASE] for col in availability)
    return x, {BASE: original[BASE], STRESS: original[BASE] + stress,
               DRILL: original[BASE] + drill, BOTH: original[BOTH]}


def verify_reference(predictions):
    reference = pd.read_csv(prior.VERSION / "results" / "daily_predictions.csv", parse_dates=["date"])
    selected = ["period", "model", "date", "y_any", "p_any"]
    key = selected[:3]
    left = predictions.loc[predictions["model"].isin((BASE, BOTH)), selected].sort_values(key).reset_index(drop=True)
    right = reference.loc[reference["model"].isin((BASE, BOTH)), selected].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[selected[:-1]], right[selected[:-1]], check_dtype=False)
    maximum_error = float((left["p_any"] - right["p_any"]).abs().max())
    assert maximum_error < 1e-11
    return maximum_error


def interaction(predictions):
    """Estimate the nonadditive difference in Brier scores under matched days."""
    result = []
    for period, frame in predictions.groupby("period"):
        tiled = frame.assign(brier=(frame["p_any"] - frame["y_any"]) ** 2)
        losses = tiled.pivot(index="date", columns="model", values="brier")
        value = losses[BOTH] - losses[STRESS] - losses[DRILL] + losses[BASE]
        result.append({"period": period, "n_days": len(value), "brier_nonadditivity": value.mean()})
    return pd.DataFrame(result)


def measurement_support(forecasts, features):
    rows = []
    for (model, period), prediction in forecasts.groupby(["model", "period"]):
        matrix = features.reindex(prediction["date"])
        for group, feature in (("stress", "stress_max_mpa"), ("drill", "drill_max_kg_per_m")):
            on_date = matrix[f"{feature}_on_change_recent"].notna().to_numpy()
            weekly = matrix[f"{feature}_on_change_mean7"].notna().to_numpy()
            assert not (on_date & ~weekly).any()
            losses = (prediction["y_any"].to_numpy() - prediction["p_any"].to_numpy()) ** 2
            for name, subset in (("dminus2_measurement", on_date), ("weekly_but_stale", weekly & ~on_date),
                                 ("no_weekly_measurement", ~weekly)):
                count = int(subset.sum())
                rows.append({"model": model, "period": period, "measurement": group, "availability": name,
                             "days": count, "exceedance_days": int(prediction["y_any"].to_numpy()[subset].sum()),
                             "brier": losses[subset].mean() if count else np.nan,
                             "whole_period_brier_contribution": losses[subset].sum() / len(prediction)})
    return pd.DataFrame(rows)


def run():
    output = HERE / "pressure"
    output.mkdir(exist_ok=True)
    source_choice = prior.VERSION / "results" / "selection.json"
    lock = json.loads(source_choice.read_text(encoding="utf-8"))
    verified_sources = prior.source_fingerprints()
    assert lock["frozen_inputs"] == verified_sources
    frame = prior.report_frame(prior.FINAL_END)
    features, models = experiment_columns(frame)
    original_matrices = prior.inputs(frame)[1]
    prior.verify_timing(frame, features, {**models, BOTH: original_matrices[BOTH]})
    with threadpool_limits(limits=1):
        forecasts = prior.build_predictions(frame, features, models, lock["common_C"])
        maximum_error = verify_reference(forecasts)
        scores = metrics(forecasts).query("period != 'all'")
        pairs = pd.concat([paired_bootstrap(forecasts, base, candidate, block_days=width)
                           for base, candidate in CONTRASTS for width in (7, 14)], ignore_index=True)
    assert np.all(scores.query("period == 'report_93' and stratum == 'all'")["n_active"].to_numpy() == 8)
    assert np.all(scores.query("period == 'overlap_exploration' and stratum == 'all'")["n_days"].to_numpy() == 383)
    forecasts.to_csv(output / "daily_predictions.csv", index=False)
    scores.to_csv(output / "metrics.csv", index=False)
    pairs.query("period != 'all'").to_csv(output / "paired_intervals.csv", index=False)
    interaction(forecasts).to_csv(output / "factorial_interaction.csv", index=False)
    measurement_support(forecasts, features).to_csv(output / "measurement_support.csv", index=False)
    prior.save_json(output / "protocol_and_checks.json", {
        "verified_source_hashes": verified_sources,
        "selection_file_sha256": prior.sha256(source_choice),
        "script_sha256": prior.sha256(Path(__file__)),
        "common_regularity_C": lock["common_C"],
        "threshold_j": prior.THRESHOLD_J,
        "daily_information_lag": prior.LAG,
        "input_columns": models,
        "frozen_reference_max_abs_probability_error": maximum_error,
        "future_input_mutation_assertion": "passed",
        "four_columns_stress_including_reading_position": True,
        "six_columns_drill_including_depth_and_position": True,
        "interpretation": "Compare values given the original common observation-availability indicators. The already studied 93 days are a retrospective comparison, without new external confirmation.",
    })
    print(scores.query("stratum == 'all'")[["model", "period", "n_days", "n_active", "brier", "log_loss"]].to_string(index=False))


if __name__ == "__main__":
    run()
