"""Matched same-sensor pressure errors on the frozen 1208 replay calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd


PERIODS = {
    "validation": ("2023-03-01", "2023-03-31"),
    "holdout": ("2023-04-01", "2023-07-31"),
}
REQUIRED = ("scenario", "period", "date", "channel", "y_mpa", "p_mpa", "model")


def _aligned(predictions):
    missing = set(REQUIRED).difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing pressure columns: {sorted(missing)}")
    data = predictions.loc[:, REQUIRED].copy()
    dates = pd.to_datetime(data["date"], errors="raise")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    data["date"] = dates.dt.normalize()
    keys = ["scenario", "period", "date", "channel", "model"]
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Expect one forecast per scenario, period, date, channel and model")
    for col in ("y_mpa", "p_mpa"):
        data[col] = pd.to_numeric(data[col], errors="raise").astype(float)
        if np.isinf(data[col]).any():
            raise ValueError(f"Nonfinite pressure in {col}")

    groups = data.groupby(["scenario", "period"], sort=True)
    for (scenario, period), group in groups:
        if period not in PERIODS:
            raise ValueError(f"Pressure evaluation period is not frozen: {period}")
        calendar = pd.date_range(*PERIODS[period], name="date")
        if not group["date"].isin(calendar).all():
            raise ValueError(f"Pressure issue date is outside {period}")
        sensor_day = ["date", "channel"]
        targets = group.groupby(sensor_day)["y_mpa"].agg(
            rows="size", distinct=lambda values: values.nunique(dropna=False)
        )
        if not targets["rows"].eq(group["model"].nunique()).all() or not targets["distinct"].eq(1).all():
            raise ValueError(f"Models disagree on common pressure targets in {scenario}/{period}")
        scored = group[group["y_mpa"].notna()].copy()
        if scored["p_mpa"].isna().any():
            raise ValueError(f"Missing forecast for known pressure in {scenario}/{period}")
        scored["error_mpa"] = scored["p_mpa"] - scored["y_mpa"]
        model_order = sorted(group["model"].unique())
        errors = scored.pivot(index=sensor_day, columns="model", values="error_mpa").reindex(
            columns=model_order
        )
        yield scenario, period, calendar, errors


def pressure_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return primary pooled and descriptive per-channel errors in MPa."""
    output = []
    for scenario, period, calendar, errors in _aligned(predictions):
        subsets = [("all", errors), *errors.groupby(level="channel", sort=True)]
        for channel, subset in subsets:
            for model, error in subset.items():
                output.append({
                    "scenario": scenario,
                    "period": period,
                    "model": model,
                    "channel": channel,
                    "calendar_days": len(calendar),
                    "scored_days": error.index.get_level_values("date").nunique(),
                    "sensor_days": len(error),
                    "mae": error.abs().mean(),
                    "rmse": np.sqrt(error.pow(2).mean()),
                    "bias": error.mean(),
                })
    return pd.DataFrame(output)


def pressure_pairs(
    predictions: pd.DataFrame,
    contrasts,
    *,
    block_days=(7, 14),
    n_bootstrap=2000,
    seed=20261121,
) -> pd.DataFrame:
    """Candidate-minus-baseline MAE and MSE with paired calendar-block intervals.

    Each sampled date contributes all its eligible sensor-days. Dates without a
    target remain part of the sampling calendar. The ratio in each draw uses
    that draw's sensor-day count. Intervals condition on the saved predictions.
    """
    contrasts = tuple(contrasts)
    widths = tuple(block_days)
    if not contrasts or any(base == candidate for base, candidate in contrasts):
        raise ValueError("Provide contrasts as distinct (baseline, candidate) model pairs")
    if not widths or any(width < 1 for width in widths) or n_bootstrap < 1:
        raise ValueError("Block lengths and number of draws must be positive")

    output = []
    for scenario, period, calendar, errors in _aligned(predictions):
        n_days = len(calendar)
        n_scored = errors.index.get_level_values("date").nunique()
        counts = errors.groupby(level="date").size().reindex(calendar, fill_value=0).to_numpy()
        rng = np.random.default_rng(seed)
        for width in widths:
            if width > n_days:
                raise ValueError("Block length exceeds the frozen calendar")
            n_blocks = (n_days + width - 1) // width
            starts = rng.integers(n_days - width + 1, size=(n_bootstrap, n_blocks))
            draws = (starts[..., None] + np.arange(width)).reshape(n_bootstrap, -1)[:, :n_days]
            denominators = counts[draws].sum(axis=1)
            usable = denominators > 0
            for baseline, candidate in contrasts:
                if baseline not in errors or candidate not in errors:
                    raise ValueError(f"Pressure contrast missing in {scenario}/{period}: {baseline}, {candidate}")
                test, base = errors[candidate], errors[baseline]
                for metric, sensor_delta in (
                    ("mae", test.abs() - base.abs()),
                    ("mse", test.pow(2) - base.pow(2)),
                ):
                    sums = sensor_delta.groupby(level="date").sum().reindex(calendar, fill_value=0)
                    if usable.any():
                        sampled = sums.to_numpy()[draws[usable]].sum(axis=1) / denominators[usable]
                        low, high = np.quantile(sampled, [0.025, 0.975])
                    else:
                        low = high = np.nan
                    output.append({
                        "scenario": scenario,
                        "period": period,
                        "baseline": baseline,
                        "candidate": candidate,
                        "calendar_days": n_days,
                        "scored_days": n_scored,
                        "sensor_days": len(sensor_delta),
                        "metric": metric,
                        "block_days": width,
                        "delta": sensor_delta.mean(),
                        "ci_low": low,
                        "ci_high": high,
                        "valid_draws": int(usable.sum()),
                        "requested_draws": n_bootstrap,
                        "seed": seed,
                    })
    return pd.DataFrame(output)
