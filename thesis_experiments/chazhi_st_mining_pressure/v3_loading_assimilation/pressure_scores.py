"""Pressure forecast scores on matched observations in the original daily calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd


OBSERVED = "y_pressure_mpa"
PREDICTED = "predicted_pressure_mpa"
SUBSETS = ("clean", "raw")


def _scored_periods(predictions):
    required = {"date", "period", "model", OBSERVED, PREDICTED, "repeated"}
    missing = required.difference(predictions.columns)
    if missing or predictions.empty:
        raise ValueError(f"Expected pressure predictions; missing columns: {sorted(missing)}")

    frame = predictions[sorted(required)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    keys = ["period", "date", "model"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Expected at most one row per model and calendar day within each period")
    for column in (OBSERVED, PREDICTED):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if np.isinf(frame[column]).any():
            raise ValueError(f"{column} must be finite where present")
    observed = frame[OBSERVED].notna()
    if frame.loc[observed, [PREDICTED, "repeated"]].isna().any().any():
        raise ValueError("Every observed pressure requires a forecast and a repeat flag")
    if not frame["repeated"].dropna().isin([True, False]).all():
        raise ValueError("repeated must be a Boolean flag")
    frame["repeated"] = np.where(frame["repeated"].eq(True).fillna(False), 1, 0)

    for period, group in frame.groupby("period", sort=True):
        dates = pd.DatetimeIndex(group["date"].unique()).sort_values()
        models = group["model"].nunique()
        if len(group) != len(dates) * models:
            raise ValueError(f"Model dates differ in {period}")
        if group.groupby("date")[[OBSERVED, "repeated"]].nunique(dropna=False).gt(1).any().any():
            raise ValueError(f"Observation or repeat flag differs among models in {period}")

        calendar = pd.date_range(dates.min(), dates.max(), freq="D")
        labels = group.drop_duplicates("date").set_index("date").reindex(calendar)
        known = labels[OBSERVED].notna().to_numpy()
        repeated = labels["repeated"].eq(True).to_numpy()
        errors = group.pivot(index="date", columns="model", values=PREDICTED).reindex(calendar)
        errors = errors.sub(labels[OBSERVED], axis="index")
        yield period, errors, {"clean": known & ~repeated, "raw": known}


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute pressure MAE, RMSE and signed bias in MPa by period and model.

    The clean subset excludes consecutive identical reported P/Q observations.
    The raw subset includes repeated observations. Unknown pressures are omitted
    from scores, and repeated_days counts known repeats in the whole period.
    """
    rows = []
    for period, errors, masks in _scored_periods(predictions):
        for model in errors.columns:
            for subset in SUBSETS:
                mask = masks[subset]
                values = errors.loc[mask, model]
                rows.append(
                    {
                        "period": period,
                        "model": model,
                        "subset": subset,
                        "calendar_days": len(errors),
                        "observed_days": len(values),
                        "raw_observed_days": int(masks["raw"].sum()),
                        "repeated_days": int(masks["raw"].sum() - masks["clean"].sum()),
                        "mae": values.abs().mean(),
                        "rmse": np.sqrt(values.pow(2).mean()),
                        "bias": values.mean(),
                    }
                )
    return pd.DataFrame(rows)


def _moving_blocks(length, width, n_bootstrap, rng):
    effective_width = min(width, max(1, length // 2))
    n_blocks = (length + effective_width - 1) // effective_width
    starts = rng.integers(length - effective_width + 1, size=(n_bootstrap, n_blocks))
    draws = (starts[..., None] + np.arange(effective_width)).reshape(n_bootstrap, -1)
    return draws[:, :length], effective_width


def paired(
    predictions: pd.DataFrame,
    contrasts,
    *,
    block_days=(7, 14),
    n_bootstrap=2000,
    seed=20261121,
) -> pd.DataFrame:
    """Return candidate-minus-baseline pressure MAE and MSE with 95% intervals.

    Resample consecutive blocks from each complete period calendar. Unknown
    and filtered repeated targets keep their day positions. Each draw divides
    its sum of signed paired loss differences by its own observed-day count.
    Draws with zero admitted observations do not contribute to the interval.
    Intervals are conditional on the fitted forecasts.
    """
    contrasts = tuple(contrasts)
    widths = tuple(block_days)
    if not contrasts or any(baseline == candidate for baseline, candidate in contrasts):
        raise ValueError("Specify paired contrasts between distinct models")
    if not widths or any(width < 1 for width in widths) or n_bootstrap < 1:
        raise ValueError("Block widths and bootstrap draw count must be positive")

    rng = np.random.default_rng(seed)
    rows = []
    for period, errors, masks in _scored_periods(predictions):
        for width in widths:
            draws, effective_width = _moving_blocks(len(errors), width, n_bootstrap, rng)
            for subset in SUBSETS:
                mask = masks[subset]
                denominators = mask[draws].sum(axis=1)
                keep_draw = denominators > 0
                for baseline, candidate in contrasts:
                    if baseline not in errors or candidate not in errors:
                        raise ValueError(f"Missing model for {baseline} vs {candidate} in {period}")
                    base = errors[baseline].to_numpy()
                    test = errors[candidate].to_numpy()
                    for metric, delta in (
                        ("mae", np.abs(test) - np.abs(base)),
                        ("mse", np.square(test) - np.square(base)),
                    ):
                        differences = np.where(mask, delta, 0)
                        if keep_draw.any():
                            totals = differences[draws].sum(axis=1)
                            sampled = totals[keep_draw] / denominators[keep_draw]
                            low, high = np.quantile(sampled, [0.025, 0.975])
                        else:
                            low = high = np.nan
                        rows.append(
                            {
                                "period": period,
                                "baseline": baseline,
                                "candidate": candidate,
                                "subset": subset,
                                "metric": metric,
                                "block_days": width,
                                "effective_block_days": effective_width,
                                "calendar_days": len(errors),
                                "observed_days": int(mask.sum()),
                                "delta": delta[mask].mean() if mask.any() else np.nan,
                                "ci_low": low,
                                "ci_high": high,
                                "valid_draws": int(keep_draw.sum()),
                                "requested_draws": n_bootstrap,
                                "seed": seed,
                            }
                        )
    return pd.DataFrame(rows)
