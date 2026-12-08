"""Additional count controls and fixed-region coupling for the frozen Qwen rates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_qwen_trials import HERE, SEED, forecast_scores, load_forecast_cohort, validation_before_holdout, write_json


REGIONS = HERE.parents[1] / "dongtan_validation_optimization_20261205/risk/results_exact/regional_forecasts.csv"
REGULARIZATION = (0.01, 0.03, 0.10, 0.30, 1.00)


def engineer_counts(counts):
    history = counts.shift(2)
    columns = {f"lag{offset + 2}": np.log1p(history.shift(offset)) for offset in range(14)}
    columns.update({f"mean{window}": np.log1p(history.rolling(window).mean()) for window in (7, 14, 28, 60)})
    return pd.DataFrame(columns)


def fit_controls(counts, daily):
    features = engineer_counts(counts)
    training_cutoff = daily.loc[daily["split"].eq("validation"), "asof_day"].min()
    known = features.notna().all(axis=1) & features.index.to_series().le(training_cutoff)
    training = features.loc[known]
    labels = counts.loc[training.index]
    validation = validation_before_holdout(daily).set_index("day")
    regressors, nll = {}, {}
    for strength in REGULARIZATION:
        model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=strength, max_iter=1000))
        model.fit(training, labels)
        pred = model.predict(features.loc[validation.index])
        nll[strength] = forecast_scores(validation["observed"], pred).poisson_nll.mean()
        regressors[strength] = model
    ridge = min(nll, key=lambda strength: (nll[strength], -strength))
    scale = validation["observed"].sum() / validation["recent_rate"].sum()
    daily["same_input_regression"] = regressors[ridge].predict(features.loc[daily["day"]])
    daily["scaled_recent_rate"] = daily["recent_rate"] * scale
    return {"count_regression_alpha": ridge, "calibration_nll_by_alpha": nll, "recent_rate_scale": scale,
            "training_last_day": str(training.index.max().date()), "calibration_last_day": str(validation.index.max().date()),
            "count_regression_training_calendar_days": len(training), "features": features.columns.tolist()}


def block_ci(delta):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, len(delta), size=(4000, (len(delta) + 13) // 14))
    blocks = (starts[:, :, None] + np.arange(14)).reshape(4000, -1)[:, :len(delta)] % len(delta)
    return np.quantile(delta[blocks].mean(axis=1), (0.025, 0.975))


MODELS = ("recent_rate", "qwen_rate", "frozen_blend", "same_input_regression", "scaled_recent_rate")


def compare_counts(daily):
    rows = []
    for split, part in daily.groupby("split", sort=False):
        scores = {method: forecast_scores(part["observed"], part[method]) for method in MODELS}
        for method, score in scores.items():
            for metric in ("poisson_nll", "brier", "logloss"):
                values = np.asarray(getattr(score, metric))
                delta = values - np.asarray(getattr(scores["recent_rate"], metric))
                low, high = block_ci(delta)
                rows.append({"split": split, "model": method, "days": len(part), "metric": metric,
                             "score": values.mean(), "delta_vs_recent": delta.mean(), "lo14": low, "hi14": high})
    return pd.DataFrame(rows)


def compare_regions(daily):
    columns = ["day", "split", "region", "budget", "model", "calibration", "observed", "conditional_mass", "risk"]
    archive = pd.read_csv(REGIONS, usecols=columns, parse_dates=["day"])
    archive = archive.loc[archive["region"].eq("corrected") & archive["model"].eq("corrected") &
                          archive["split"].isin(("evaluation", "extension"))]
    keys = ["day", "split", "budget"]
    original = archive.loc[archive["calibration"].eq("raw_poisson")].set_index(keys, verify_integrity=True)
    gammap = archive.loc[archive["calibration"].eq("online_gamma_operations")].set_index(keys, verify_integrity=True)
    pd.testing.assert_index_equal(original.index, gammap.index)
    mass = original[["observed", "conditional_mass", "risk"]].rename(columns={"risk": "archived_recent"})
    mass["gamma_operations"] = gammap["risk"]
    paired = mass.reset_index().merge(daily.drop(columns="observed"), on=["day", "split"], validate="many_to_one")
    assert len(paired) == (383 + 93) * 2
    for method in MODELS:
        paired[method] = -np.expm1(-paired[method] * paired["conditional_mass"])
    np.testing.assert_allclose(paired["archived_recent"], paired["recent_rate"], atol=1e-13, rtol=0)
    rows = []
    for (split, budget), part in paired.sort_values("day").groupby(["split", "budget"]):
        truth = part["observed"].astype(int).to_numpy()
        prob = np.clip(part[list(MODELS) + ["gamma_operations"]].to_numpy(), 1e-9, 1 - 1e-9)
        losses = {"logloss": -np.where(truth[:, None], np.log(prob), np.log1p(-prob)),
                  "brier": (prob - truth[:, None]) ** 2}
        for metric, values in losses.items():
            for j, method in enumerate([*MODELS, "gamma_operations"]):
                delta_recent = values[:, j] - values[:, 0]
                delta_gamma = values[:, j] - values[:, -1]
                recent_lo, recent_hi = block_ci(delta_recent)
                gamma_lo, gamma_hi = block_ci(delta_gamma)
                rows.append({"split": split, "budget": budget, "model": method, "metric": metric, "days": len(part),
                             "positive_days": truth.sum(), "score": values[:, j].mean(),
                             "delta_vs_recent": delta_recent.mean(), "recent_lo14": recent_lo, "recent_hi14": recent_hi,
                             "delta_vs_gamma": delta_gamma.mean(), "gamma_lo14": gamma_lo, "gamma_hi14": gamma_hi})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    daily = pd.read_csv(out / "forecast_daily.csv", parse_dates=["day", "asof_day"])
    counts, archive, _ = load_forecast_cohort()
    pd.testing.assert_frame_equal(daily[archive.columns], archive.reset_index(drop=True), check_dtype=False)
    selection = fit_controls(counts, daily)
    compare_counts(daily).to_csv(out / "count_control_comparison.csv", index=False, encoding="utf-8-sig")
    compare_regions(daily).to_csv(out / "fixed_region_comparison.csv", index=False, encoding="utf-8-sig")
    selection["zero_estimates_by_split"] = {split: {"days": int(group["qwen_rate"].eq(0).sum()),
                                                  "positive_days": int((group["qwen_rate"].eq(0) & group["observed"].gt(0)).sum())}
                                             for split, group in daily.groupby("split")}
    write_json(out / "count_control_receipt.json", selection)


if __name__ == "__main__":
    main()
