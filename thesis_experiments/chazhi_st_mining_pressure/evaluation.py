"""Score paired daily predictions for the event catalog and daily report."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.metrics import average_precision_score, roc_auc_score


LOG_FLOOR = 1e-15
PAIRED_LOSSES = (
    "brier",
    "log_loss",
    "count_mae",
    "poisson_nll",
    "native_count_nll",
)


def _checked_losses(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "target", "period", "model", "y_any", "p_any"}
    missing = required.difference(predictions.columns)
    if missing or predictions.empty:
        raise ValueError(f"Expected daily prediction rows; missing columns: {sorted(missing)}")

    frame = predictions.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    key = ["target", "model", "date"]
    if "variant" in frame:
        key.append("variant")
    if frame[[*key, "period"]].isna().any().any() or frame.duplicated(key).any():
        raise ValueError("Expected one row per model/date/target/variant with a valid period")

    for column in ("y_count", "mu", "count_nll"):
        if column not in frame:
            frame[column] = np.nan
    for column in ("y_any", "p_any", "y_count", "mu", "count_nll"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)

    if not frame["y_any"].isin([0, 1]).all() or not frame["p_any"].between(0, 1).all():
        raise ValueError("Expected y_any to be binary and p_any to be in [0, 1]")
    has_counts = frame["y_count"].notna()
    has_native_score = frame["count_nll"].notna()
    mixed_target = has_counts.groupby(frame["target"]).nunique().gt(1).any()
    if mixed_target or not frame["mu"].notna().equals(has_counts) or (has_native_score & ~has_counts).any():
        raise ValueError("Each target must have both observed and predicted counts or be binary-only")
    y_count = frame.loc[has_counts, "y_count"]
    mu = frame.loc[has_counts, "mu"]
    if not np.isfinite(y_count).all() or not np.isfinite(mu).all():
        raise ValueError("Count observations and means must be finite where present")
    if (y_count < 0).any() or (y_count % 1 != 0).any() or (mu < 0).any():
        raise ValueError("Count observations must be nonnegative integers and means nonnegative")
    if not np.array_equal(y_count > 0, frame.loc[has_counts, "y_any"] > 0):
        raise ValueError("Count observations must agree with y_any")
    if (frame["count_nll"] < 0).any():
        raise ValueError("Native count negative log likelihood must be nonnegative")

    p = frame["p_any"].clip(LOG_FLOOR, 1 - LOG_FLOOR)
    frame["brier"] = (frame["p_any"] - frame["y_any"]) ** 2
    frame["log_loss"] = np.where(frame["y_any"] == 1, -np.log(p), -np.log1p(-p))
    frame["count_error"] = frame["mu"] - frame["y_count"]
    frame["count_mae"] = frame["count_error"].abs()
    frame["count_sq_error"] = frame["count_error"] ** 2
    frame["poisson_nll"] = frame["mu"] - frame["y_count"] * np.log(
        frame["mu"].clip(lower=LOG_FLOOR)
    ) + gammaln(frame["y_count"] + 1)
    frame["native_count_nll"] = frame["count_nll"]
    return frame


def _periods(frame: pd.DataFrame):
    yield "all", frame
    for period, group in frame.groupby("period", sort=True):
        if period != "all":
            yield period, group


def _denominators(frame: pd.DataFrame) -> dict:
    n_active = int(frame["y_any"].sum())
    return {"n_days": len(frame), "n_zero": len(frame) - n_active, "n_active": n_active}


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return unweighted calendar-day scores by target, model, period and stratum.

    Input columns are date, target, period, model, y_any, p_any, optional variant,
    y_count and mu for count targets, and optional count_nll for each model's
    native count distribution. The Poisson score uses mu with the factorial term.
    For numeric stability Bernoulli probabilities and the Poisson log-rate are
    clipped before taking logs. AP and ROC AUC require both classes.
    """
    scores = _checked_losses(predictions)
    groups = ["target", "model"]
    if "variant" in scores:
        groups.append("variant")

    rows = []
    for group_key, group in scores.groupby(groups, sort=True):
        labels = dict(zip(groups, group_key))
        count_target = group["y_count"].notna().any()
        for period, dates in _periods(group):
            strata = {"all": dates, "zero": dates[dates["y_any"] == 0], "active": dates[dates["y_any"] == 1]}
            for stratum, frame in strata.items():
                y = frame["y_any"]
                p = frame["p_any"]
                two_classes = y.nunique() == 2
                rows.append({
                    **labels,
                    "period": period,
                    "stratum": stratum,
                    **_denominators(frame),
                    "n_count_days": int(frame["y_count"].count()),
                    "n_native_count_days": int(frame["native_count_nll"].count()),
                    "n_events": int(frame["y_count"].sum()) if count_target else np.nan,
                    "observed_rate": y.mean(),
                    "mean_p": p.mean(),
                    "brier": frame["brier"].mean(),
                    "log_loss": frame["log_loss"].mean(),
                    "average_precision": average_precision_score(y, p) if two_classes else np.nan,
                    "roc_auc": roc_auc_score(y, p) if two_classes else np.nan,
                    "mean_count": frame["y_count"].mean(),
                    "mean_mu": frame["mu"].mean(),
                    "count_bias": frame["count_error"].mean(),
                    "count_mae": frame["count_mae"].mean(),
                    "count_rmse": np.sqrt(frame["count_sq_error"].mean()),
                    "poisson_nll": frame["poisson_nll"].mean(),
                    "native_count_nll": frame["native_count_nll"].mean(),
                })
    return pd.DataFrame(rows)


def _block_indices(dates: pd.Series, block_days: int, n_boot: int, rng: np.random.Generator):
    days = dates.to_numpy(dtype="datetime64[D]")
    gaps = np.flatnonzero(np.diff(days).astype(int) != 1) + 1
    runs = np.split(np.arange(len(days)), gaps)
    longest = max(map(len, runs))
    if longest < 2:
        return None, 0

    sampled_runs = []
    for run in runs:
        # Preserve each contiguous run's weight and never sample across a missing date.
        width = min(block_days, max(1, len(run) // 2))
        n_blocks = (len(run) + width - 1) // width
        starts = rng.integers(len(run) - width + 1, size=(n_boot, n_blocks))
        chosen = (starts[..., None] + np.arange(width)).reshape(n_boot, -1)[:, :len(run)]
        sampled_runs.append(run[chosen])
    return np.concatenate(sampled_runs, axis=1), min(block_days, longest // 2)


def paired_bootstrap(
    predictions: pd.DataFrame,
    baseline: str,
    candidate: str,
    *,
    block_days: int = 7,
    n_boot: int = 2000,
    seed: int = 20261121,
) -> pd.DataFrame:
    """Return candidate-minus-baseline mean loss differences with 95% intervals.

    Matching uses local dates within each target and variant. Every date and
    label must match. Moving blocks are sampled inside contiguous runs;
    their length is capped at half the run length for short series. Stratum
    contributions use the full number of paired days as the denominator.
    Intervals reflect date sampling, conditional on the fitted predictions.
    """
    if baseline == candidate or block_days < 1 or n_boot < 1:
        raise ValueError("Expected two distinct models and positive block_days and n_boot")
    scores = _checked_losses(predictions)
    groups = ["target", "variant"] if "variant" in scores else ["target"]
    chosen = scores.loc[scores["model"].isin([baseline, candidate])]
    paired_columns = ["date", "period", "y_any", "y_count", *PAIRED_LOSSES]
    rng = np.random.default_rng(seed)
    rows = []
    for group_key, group in chosen.groupby(groups, sort=True):
        if group["model"].nunique() < 2:
            continue
        labels = dict(zip(groups, group_key))
        left = group.loc[group["model"] == baseline, paired_columns]
        right = group.loc[group["model"] == candidate, paired_columns]
        paired = left.merge(right, on="date", how="outer", validate="one_to_one", indicator=True,
                            suffixes=("_baseline", "_candidate")).sort_values("date")
        if (paired["_merge"] != "both").any() or not all(
            paired[f"{column}_baseline"].equals(paired[f"{column}_candidate"])
            for column in ("period", "y_any", "y_count")
        ):
            raise ValueError(f"Unmatched dates, periods or observations for {labels}: {baseline} vs {candidate}")

        paired = paired.rename(columns={"period_baseline": "period", "y_any_baseline": "y_any"})
        for period, frame in _periods(paired):
            draws, effective_width = _block_indices(frame["date"], block_days, n_boot, rng)
            is_active = frame["y_any"].to_numpy() == 1
            for name in PAIRED_LOSSES:
                losses = frame[[f"{name}_candidate", f"{name}_baseline"]].to_numpy()
                if not np.isfinite(losses).all():
                    continue
                delta = losses[:, 0] - losses[:, 1]
                low, high = (np.nan, np.nan) if draws is None else np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                rows.append({
                    **labels,
                    "period": period,
                    "baseline": baseline,
                    "candidate": candidate,
                    "metric": name,
                    **_denominators(frame),
                    "delta": delta.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "zero_contribution": delta[~is_active].sum() / len(delta),
                    "active_contribution": delta[is_active].sum() / len(delta),
                    "block_days": block_days,
                    "max_effective_block_days": effective_width,
                    "n_boot": n_boot if draws is not None else 0,
                    "bootstrap_seed": seed,
                })
    if not rows:
        raise ValueError(f"No target and variant contain both {baseline} and {candidate}")
    return pd.DataFrame(rows)
