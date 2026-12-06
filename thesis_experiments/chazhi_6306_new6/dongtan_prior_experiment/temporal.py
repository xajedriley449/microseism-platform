"""Chronological Dongtan 6306 forecasts from engineering and catalogue history."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


THRESHOLDS_J = (10_000, 100_000)
FIRST_DAY = pd.Timestamp("2020-02-14")
VALIDATION_START = pd.Timestamp("2022-01-01")
EVALUATION_START = pd.Timestamp("2023-01-01")
LAST_DAY = pd.Timestamp("2024-01-18")
HISTORY_WINDOWS_DAYS = (7, 28)
RECENT_WINDOWS_DAYS = (7, 14, 28, 60)
RIDGE_ALPHAS = (0.03, 0.10, 0.30, 1.00)
BLOCK_LENGTHS_DAYS = (14, 28)
ISSUE_LAG_DAYS = 2
MIN_RATE = 1e-9

COMPARISONS = (
    ("recent_rate", "constant_rate"),
    ("engineering_only", "constant_rate"),
    ("history_above_only", "recent_rate"),
    ("history_all", "recent_rate"),
    ("combined_all", "history_all"),
    ("combined_all", "engineering_only"),
    ("history_all", "history_above_only"),
    ("combined_all", "combined_above_only"),
    ("combined_all", "combined_all_no_400m"),
)


def _poisson_losses(observed, mean):
    return mean - observed * np.log(mean) + gammaln(observed + 1)


def _forecast_scores(observed, mean):
    occurrence = observed > 0
    probability = -np.expm1(-mean)
    safe_probability = np.clip(probability, MIN_RATE, 1.0 - MIN_RATE)
    return probability, {
        "poisson_nll": _poisson_losses(observed, mean),
        "brier": (probability - occurrence) ** 2,
        "occurrence_log_loss": -np.where(
            occurrence, np.log(safe_probability), np.log1p(-safe_probability)
        ),
        "count_mae": np.abs(mean - observed),
    }


def _counts_by_date(events, dates):
    event_dates = pd.to_datetime(events["day"]).dt.tz_localize(None).dt.normalize()
    if not event_dates.isin(dates).all():
        raise ValueError("The temporal input contains events outside the archived date range.")
    all_event_count = event_dates.value_counts().reindex(dates, fill_value=0)
    counts = pd.DataFrame({"catalog_count": all_event_count}, index=dates)
    for threshold in THRESHOLDS_J:
        target_dates = event_dates.loc[events["energy_j"] >= threshold]
        counts[threshold] = target_dates.value_counts().reindex(dates, fill_value=0)
    return counts


def _engineering_features(days, dates):
    days = days.copy()
    days.index = pd.DatetimeIndex(days.index).tz_localize(None).normalize()
    if dates.difference(days.index).size:
        raise ValueError("The engineering calendar does not cover every temporal target day.")
    prior_days = days.reindex(dates)
    advance = prior_days["advance_m"].where(prior_days["advance_valid"].eq(1))
    chainage = prior_days["cumulative_m"].where(prior_days["chainage_valid"].eq(1))
    advance = advance.where(advance.ge(0)).shift(ISSUE_LAG_DAYS)
    chainage = chainage.where(chainage.ge(0)).shift(ISSUE_LAG_DAYS)
    return pd.DataFrame(
        {
            "advance_d2_m": advance,
            "advance_d2_to_d8_mean_m": advance.rolling(7, min_periods=1).mean(),
            "advance_d2_to_d29_mean_m": advance.rolling(28, min_periods=1).mean(),
            "chainage_d2_m": chainage,
            "no_advance_d2": advance.eq(0).where(advance.notna()).astype(float),
            "phase_0_to_400m_d2": chainage.le(400).where(chainage.notna()).astype(float),
        },
        index=dates,
    )


def _historical_features(counts, threshold):
    target = counts[threshold].shift(ISSUE_LAG_DAYS)
    lower_energy = (counts["catalog_count"] - counts[threshold]).shift(ISSUE_LAG_DAYS)
    above = {}
    below = {}
    for window in HISTORY_WINDOWS_DAYS:
        above[f"above_threshold_count_mean_{window}d"] = np.log1p(
            target.rolling(window, min_periods=1).mean()
        )
        below[f"below_threshold_count_mean_{window}d"] = np.log1p(
            lower_energy.rolling(window, min_periods=1).mean()
        )
    return pd.DataFrame(above), pd.DataFrame({**above, **below})


def _recent_rate(series, window, train_mean):
    history = series.shift(ISSUE_LAG_DAYS).rolling(window, min_periods=1)
    # Seven days of equivalent exposure at the training rate keep a dry window positive.
    return ((history.sum() + 7 * train_mean) / (history.count() + 7)).fillna(train_mean)


def _verify_issue_cutoff(counts, days, engineering):
    checked_dates = []
    for day in pd.to_datetime(("2020-03-17", "2022-09-01", "2023-10-01")):
        last_available = day - pd.Timedelta(days=ISSUE_LAG_DAYS)
        changed_reports = days.copy()
        changed_reports.index = pd.DatetimeIndex(changed_reports.index).tz_localize(None).normalize()
        future_reports = changed_reports.index > last_available
        changed_reports.loc[future_reports, "advance_m"] = 96.0
        changed_reports.loc[future_reports, "cumulative_m"] = 14_000.0
        changed_reports.loc[future_reports, "advance_valid"] = 1
        changed_reports.loc[future_reports, "chainage_valid"] = 1
        mutated_engineering = _engineering_features(changed_reports, counts.index)
        np.testing.assert_array_equal(mutated_engineering.loc[day], engineering.loc[day])

        changed_catalogue = counts.copy()
        future_catalogue = changed_catalogue.index > last_available
        changed_catalogue.loc[future_catalogue, "catalog_count"] += 170
        changed_catalogue.loc[future_catalogue, 10_000] += 100
        changed_catalogue.loc[future_catalogue, 100_000] += 50
        for threshold in THRESHOLDS_J:
            for original, mutated in zip(
                _historical_features(counts, threshold),
                _historical_features(changed_catalogue, threshold),
                strict=True,
            ):
                np.testing.assert_array_equal(mutated.loc[day], original.loc[day])
            for window in RECENT_WINDOWS_DAYS:
                original = _recent_rate(counts[threshold], window, train_mean=0.1)
                mutated = _recent_rate(changed_catalogue[threshold], window, train_mean=0.1)
                np.testing.assert_equal(mutated.loc[day], original.loc[day])
        checked_dates.append(str(day.date()))
    return {
        "changed": "event counts, advance, chainage and validity on D-1 and all later dates",
        "unchanged_at_checked_dates": checked_dates,
    }


def _fit_model(features, observed, train, alpha):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        PoissonRegressor(alpha=alpha, max_iter=1000),
    )
    model.fit(features.loc[train], observed[train])
    return model


def _model_forecasts(counts, engineering, train, validation, threshold):
    observed = counts[threshold].to_numpy()
    above, all_energies = _historical_features(counts, threshold)
    model_features = {
        "engineering_only": engineering,
        "history_above_only": above,
        "history_all": all_energies,
        "combined_above_only": pd.concat([engineering, above], axis=1),
        "combined_all": pd.concat([engineering, all_energies], axis=1),
        "combined_all_no_400m": pd.concat(
            [engineering.drop(columns="phase_0_to_400m_d2"), all_energies], axis=1
        ),
    }
    train_mean = max(float(observed[train].mean()), MIN_RATE)
    forecasts = {"constant_rate": np.full(len(observed), train_mean)}
    selected = {"constant_rate": {"train_daily_rate": train_mean}}
    validation_rows = []

    recent = []
    for window in RECENT_WINDOWS_DAYS:
        mean = _recent_rate(counts[threshold], window, train_mean)
        score = _poisson_losses(observed[validation], mean.to_numpy()[validation]).mean()
        recent.append((float(score), window, mean.to_numpy()))
    _, window, forecasts["recent_rate"] = min(recent, key=lambda row: (row[0], row[1]))
    selected["recent_rate"] = {"window_days": window, "prior_exposure_days": 7}
    for score, candidate_window, _ in recent:
        validation_rows.append(
            {
                "threshold_j": threshold,
                "model": "recent_rate",
                "parameter": "recent_window_days",
                "value": candidate_window,
                "validation_poisson_nll": score,
                "selected": candidate_window == window,
            }
        )

    for name, features in model_features.items():
        candidates = []
        for alpha in RIDGE_ALPHAS:
            model = _fit_model(features, observed, train, alpha)
            mean = np.maximum(np.asarray(model.predict(features)), MIN_RATE)
            score = float(_poisson_losses(observed[validation], mean[validation]).mean())
            candidates.append((score, alpha, mean))
        _, alpha, forecasts[name] = min(candidates, key=lambda row: (row[0], -row[1]))
        selected[name] = {"ridge_alpha": alpha, "features": list(features.columns)}
        for score, candidate_alpha, _ in candidates:
            validation_rows.append(
                {
                    "threshold_j": threshold,
                    "model": name,
                    "parameter": "ridge_alpha",
                    "value": candidate_alpha,
                    "validation_poisson_nll": score,
                    "selected": candidate_alpha == alpha,
                }
            )

    for name, mean in forecasts.items():
        if not np.isfinite(mean).all() or not (mean > 0).all():
            raise RuntimeError(f"Invalid temporal mean for {threshold} J, model {name}.")
    return forecasts, selected, validation_rows


def _circular_block_samples(size, length, repetitions, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(size, size=(repetitions, (size + length - 1) // length))
    sampled = (starts[:, :, None] + np.arange(length)[None, None, :]) % size
    return sampled.reshape(repetitions, -1)[:, :size]


def _metric_rows(forecasts, quick):
    metric_rows = []
    paired_rows = []
    repetitions = 500 if quick else 4000
    for (threshold, split), segment in forecasts.groupby(["threshold_j", "split"]):
        models = segment.pivot(index="day", columns="model", values="mu")
        common = segment.loc[segment["model"].eq("constant_rate")].set_index("day")
        common = common.reindex(models.index)
        observed = common["n_obs"].to_numpy()
        has_catalogue_record = common["catalog_count"].to_numpy() > 0
        subsets = {
            "all_calendar_days": np.ones(len(observed), dtype=bool),
            "has_any_catalogue_record": has_catalogue_record,
        }
        scored = {}
        probabilities = {}
        for model in models:
            probabilities[model], scored[model] = _forecast_scores(
                observed, models[model].to_numpy()
            )
        for subset, mask in subsets.items():
            if not mask.any():
                continue
            comparison_base = scored["constant_rate"]
            for model in models:
                losses = {k: float(v[mask].mean()) for k, v in scored[model].items()}
                base_brier = float(comparison_base["brier"][mask].mean())
                metric_rows.append(
                    {
                        "threshold_j": int(threshold),
                        "split": split,
                        "cohort": subset,
                        "model": model,
                        "days": int(mask.sum()),
                        "positive_days": int((observed[mask] > 0).sum()),
                        "observed_events": int(observed[mask].sum()),
                        "expected_events": float(models.loc[mask, model].sum()),
                        "mean_p_any": float(probabilities[model][mask].mean()),
                        "observed_positive_fraction": float((observed[mask] > 0).mean()),
                        "brier_skill_vs_constant_rate": (
                            1 - losses["brier"] / base_brier if base_brier else None
                        ),
                        "count_nll_gain_vs_constant_rate": float(
                            comparison_base["poisson_nll"][mask].mean() - losses["poisson_nll"]
                        ),
                        **losses,
                    }
                )

        if split != "evaluation":
            continue
        for block_length in BLOCK_LENGTHS_DAYS:
            indices = _circular_block_samples(
                len(observed), block_length, repetitions, seed=20261204 + block_length
            )
            for subset, mask in subsets.items():
                sampled_mask = mask[indices]
                denominators = sampled_mask.sum(axis=1)
                available_replicates = denominators > 0
                for model, reference in COMPARISONS:
                    for metric in ("poisson_nll", "brier", "occurrence_log_loss", "count_mae"):
                        delta = scored[model][metric] - scored[reference][metric]
                        sampled_sum = (delta[indices] * sampled_mask).sum(axis=1)
                        samples = sampled_sum[available_replicates] / denominators[available_replicates]
                        lower, upper = np.quantile(samples, (0.025, 0.975))
                        paired_rows.append(
                            {
                                "threshold_j": int(threshold),
                                "split": split,
                                "cohort": subset,
                                "model": model,
                                "reference": reference,
                                "metric": metric,
                                "days": int(mask.sum()),
                                "positive_days": int((observed[mask] > 0).sum()),
                                "block_days": block_length,
                                "bootstrap_repetitions": int(available_replicates.sum()),
                                "model_minus_reference": float(delta[mask].mean()),
                                "ci95_lower": float(lower),
                                "ci95_upper": float(upper),
                            }
                        )
    return metric_rows, paired_rows


def run_temporal(data, output_dir, *, quick=False):
    """Fit on pre-2022 data, tune in 2022, and score the same 383 subsequent days."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(FIRST_DAY, LAST_DAY, name="day")
    counts = _counts_by_date(data.events, dates)
    engineering = _engineering_features(data.days, dates)
    cutoff_checks = _verify_issue_cutoff(counts, data.days, engineering)
    train = (dates < VALIDATION_START) & (np.arange(len(dates)) >= ISSUE_LAG_DAYS)
    validation = (dates >= VALIDATION_START) & (dates < EVALUATION_START)
    evaluation = dates >= EVALUATION_START
    if validation.sum() != 365 or evaluation.sum() != 383:
        raise RuntimeError("The frozen validation or evaluation calendar changed.")
    if (train & validation).any() or (train & evaluation).any():
        raise RuntimeError("The chronological fit and scoring windows overlap.")

    tables = []
    selections = []
    selected = {}
    for threshold in THRESHOLDS_J:
        forecasts, selected[str(threshold)], selection = _model_forecasts(
            counts, engineering, train, validation, threshold
        )
        selections.extend(selection)
        for split, mask in {"validation": validation, "evaluation": evaluation}.items():
            for name, mean in forecasts.items():
                tables.append(
                    pd.DataFrame(
                        {
                            "day": dates[mask],
                            "threshold_j": threshold,
                            "model": name,
                            "split": split,
                            "n_obs": counts.loc[mask, threshold].to_numpy(),
                            "mu": mean[mask],
                            "p_any": -np.expm1(-mean[mask]),
                            "catalog_count": counts.loc[mask, "catalog_count"].to_numpy(),
                            "asof_day": dates[mask] - pd.Timedelta(days=ISSUE_LAG_DAYS),
                            "chainage_d2_m": engineering.loc[mask, "chainage_d2_m"].to_numpy(),
                        }
                    )
                )

    forecast_table = pd.concat(tables, ignore_index=True).sort_values(
        ["threshold_j", "day", "model"], ignore_index=True
    )
    forecast_table["chainage_d2_m"] = forecast_table["chainage_d2_m"].astype("Float64")
    if forecast_table.duplicated(["threshold_j", "day", "model"]).any():
        raise RuntimeError("A temporal model has duplicate predictions on the same date.")
    split_counts = forecast_table.groupby(["threshold_j", "model", "split"]).size()
    if not (split_counts.xs("evaluation", level="split") == 383).all():
        raise RuntimeError("Evaluation predictions are missing for one or more temporal arms.")
    selection_table = pd.DataFrame(selections)
    selected_counts = selection_table.groupby(["threshold_j", "model"])["selected"].sum()
    if not selected_counts.eq(1).all():
        raise RuntimeError("Each tuned temporal arm must have exactly one selected candidate.")
    protocol = {
        "first_catalogue_day": str(FIRST_DAY.date()),
        "first_fit_target_day": str(dates[train][0].date()),
        "last_fit_target_day": str(dates[train][-1].date()),
        "validation_start": str(VALIDATION_START.date()),
        "validation_end": str(dates[validation][-1].date()),
        "evaluation_start": str(EVALUATION_START.date()),
        "evaluation_end": str(LAST_DAY.date()),
        "thresholds_j_inclusive": list(THRESHOLDS_J),
        "latest_feature_day": "D-2 for engineering and all event history",
        "history": (
            "Mean daily counts through D-2 per threshold side, using available days "
            "during the initial partial windows. Zero records count as zero catalogue "
            "events. Actual daily monitoring coverage is unverified."
        ),
        "count_probability": "Poisson mean mu, with p_any = 1 - exp(-mu).",
        "selection_metric": "2022 mean Poisson negative log likelihood. Fit before 2022 only.",
        "ties": "Choose the smaller rolling window or the more regularized Poisson model.",
        "monitoring_proxy": (
            "The sensitivity cohort restricts scoring to target days with at least one "
            "catalogue record. This is a retrospective selection on records, not a "
            "forecast-time input or an independently verified coverage mask."
        ),
        "report_phase_prior": "The 400 m feature only identifies early cumulative advancement.",
        "cutoff_checks": cutoff_checks,
        "intervals": "Pair days with the same outcomes using circular 14/28-calendar-day bootstrap blocks.",
        "selected": selected,
    }
    metric_rows, paired_rows = _metric_rows(forecast_table, quick)
    validation_winners = {}
    for threshold in THRESHOLDS_J:
        candidates = [
            row for row in metric_rows
            if row["threshold_j"] == threshold and row["split"] == "validation"
            and row["cohort"] == "all_calendar_days"
        ]
        best = min(candidates, key=lambda row: (row["poisson_nll"], row["model"]))
        validation_winners[str(threshold)] = {
            "model": best["model"], "validation_poisson_nll": best["poisson_nll"]
        }
    cases = forecast_table.loc[
        forecast_table["split"].eq("evaluation") & forecast_table["n_obs"].gt(0)
    ]
    forecast_table.to_csv(output_dir / "temporal_forecasts.csv", index=False, date_format="%Y-%m-%d")
    selection_table.to_csv(output_dir / "temporal_model_selection.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "temporal_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output_dir / "temporal_paired.csv", index=False)
    cases.to_csv(output_dir / "temporal_positive_cases.csv", index=False, date_format="%Y-%m-%d")
    summary = {
        "protocol": protocol,
        "evaluation_days": int(evaluation.sum()),
        "evaluation_days_with_catalogue_records": int(counts.loc[evaluation, "catalog_count"].gt(0).sum()),
        "evaluation_days_le_400m_by_d2_proxy": int(
            engineering.loc[evaluation, "phase_0_to_400m_d2"].eq(1).sum()
        ),
        "validation_nll_winners_across_arms": validation_winners,
        "metrics": [row for row in metric_rows if row["split"] == "evaluation"],
        "paired_intervals": paired_rows,
    }
    (output_dir / "temporal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
