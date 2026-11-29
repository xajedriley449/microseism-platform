"""Fit daily Poisson counts and attribute held-out NLL gains by feature group."""

from math import comb
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor


ENVIRONMENT_GROUPS = ("route3", "mining", "trajectory", "surface")
PHASES = {"train", "validation", "evaluation"}
LOG_MEAN_LIMITS = (-18.0, 35.0)


def poisson_nll(count: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Return full Poisson negative log likelihood, including the count constant."""
    return mu - count * np.log(mu) + gammaln(count + 1.0)


def _aligned_vector(values, index: pd.Index, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        if not values.index.is_unique or not index.isin(values.index).all():
            raise ValueError(f"{name} does not cover the feature index uniquely")
        return values.reindex(index)
    if len(values) != len(index):
        raise ValueError(f"{name} must have one entry per feature row")
    return pd.Series(values, index=index)


def _feature_matrix(features: pd.DataFrame, train: np.ndarray) -> dict[str, np.ndarray]:
    """Transform each useful predictor with training statistics only."""
    transformed = {}
    for name in features:
        group = next((g for g in ENVIRONMENT_GROUPS if name == g or name.startswith(g + "_")), None)
        if group is None and not name.startswith("hist_"):
            continue
        raw = pd.to_numeric(features[name], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        missing = ~np.isfinite(raw)
        observed_train = raw[train & ~missing]
        if len(observed_train) == 0:
            continue
        values = np.where(missing, np.median(observed_train), raw)
        channels = [values, missing.astype(float)] if np.any(missing[train]) else [values]
        matrix = np.column_stack(channels)
        scale = matrix[train].std(axis=0)
        keep = scale > 1.0e-10
        if np.any(keep):
            center = matrix[train].mean(axis=0)[keep]
            transformed[name] = (matrix[:, keep] - center) / scale[keep]
    return transformed


def _fit_arm(
    matrix: np.ndarray,
    truth: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    ridges: tuple[float, ...],
) -> tuple[np.ndarray, float, float, bool]:
    average = float(truth[train].mean())
    if matrix.shape[1] == 0 or average == 0.0:
        prediction = np.full(len(truth), max(average, np.exp(LOG_MEAN_LIMITS[0])))
        val_score = float(poisson_nll(truth[validation], prediction[validation]).mean()) if validation.any() else np.nan
        return prediction, np.nan, val_score, True

    candidates = ridges if validation.any() else (ridges[len(ridges) // 2],)
    best_key = (np.inf, np.inf)
    best = None
    for ridge in candidates:
        model = PoissonRegressor(alpha=ridge, max_iter=300, tol=1.0e-7)
        with catch_warnings(record=True) as warnings:
            simplefilter("always", ConvergenceWarning)
            model.fit(matrix[train], truth[train])
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in warnings)
        prediction = np.exp(np.clip(model.intercept_ + matrix @ model.coef_, *LOG_MEAN_LIMITS))
        val_score = float(poisson_nll(truth[validation], prediction[validation]).mean()) if validation.any() else np.nan
        key = (val_score if validation.any() else 0.0, -ridge)
        if key < best_key:
            best_key = key
            best = prediction, ridge, val_score, converged
    return best


def _blocks(
    days: np.ndarray,
    block_days: int,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(days) == 0:
        return np.empty(0, dtype=int), np.empty((0, 0), dtype=int)
    _, block_ids = np.unique((days - days.min()) // block_days, return_inverse=True)
    n_blocks = int(block_ids.max()) + 1
    if bootstrap_replicates == 0 or n_blocks < 2:
        return block_ids, np.empty((0, n_blocks), dtype=int)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_blocks, np.repeat(1.0 / n_blocks, n_blocks), size=bootstrap_replicates)
    return block_ids, draws


def _mean_and_interval(values: np.ndarray, blocks: np.ndarray, draws: np.ndarray) -> tuple[float, float, float]:
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    if len(draws) == 0:
        return mean, np.nan, np.nan
    numerator = np.bincount(blocks, weights=values, minlength=draws.shape[1])
    denominator = np.bincount(blocks, minlength=draws.shape[1])
    replicates = (draws @ numerator) / (draws @ denominator)
    low, high = np.quantile(replicates, [0.025, 0.975])
    return mean, float(low), float(high)


def _group_shapley(losses: np.ndarray) -> np.ndarray:
    """Attribute each day's improvement from the history baseline to the full model."""
    groups = len(ENVIRONMENT_GROUPS)
    estimates = np.zeros((len(losses), groups))
    for group in range(groups):
        flag = 1 << group
        for mask in range(1 << groups):
            if mask & flag:
                continue
            weight = 1.0 / (groups * comb(groups - 1, mask.bit_count()))
            estimates[:, group] += weight * (losses[:, mask] - losses[:, mask | flag])
    return estimates


def _arm(mask: int) -> str:
    if mask == 0:
        return "baseline"
    if mask == (1 << len(ENVIRONMENT_GROUPS)) - 1:
        return "full"
    return "+".join(g for i, g in enumerate(ENVIRONMENT_GROUPS) if mask & (1 << i))


def count_forecasts(
    features: pd.DataFrame,
    counts,
    phase,
    *,
    dates=None,
    ridges: tuple[float, ...] = (0.03, 0.3, 3.0),
    block_days: int = 14,
    bootstrap_replicates: int = 1000,
    seed: int = 42,
) -> dict:
    """Compare all count-model subsets on the same observed evaluation days.

    History predictors start with ``hist_``. Each environmental group accepts its
    exact name and columns beginning with the name followed by an underscore.
    ``phase`` contains train, validation, or evaluation. Counts may be missing;
    available training rows fit each model, and validation chooses its penalty.
    For dated rows, intervals resample paired nonoverlapping calendar blocks.
    The caller is responsible for constructing predictors available at forecast time.
    """
    if not features.index.is_unique or not features.columns.is_unique:
        raise ValueError("Features require a unique index and unique column names")
    if any(not isinstance(name, str) for name in features):
        raise ValueError("Feature column names must be strings")
    ridges = tuple(sorted(set(ridges)))
    if not ridges or not np.isfinite(ridges).all() or min(ridges) <= 0:
        raise ValueError("Ridges must be finite and positive")
    if block_days < 1 or bootstrap_replicates < 0:
        raise ValueError("Block length must be positive, and replicate count cannot be negative")

    index = features.index
    counts = pd.to_numeric(_aligned_vector(counts, index, "counts"), errors="raise")
    truth = counts.to_numpy(dtype=float, na_value=np.nan)
    known = ~np.isnan(truth)
    if not np.isfinite(truth[known]).all() or np.any(truth[known] < 0) or np.any(truth[known] % 1):
        raise ValueError("Observed counts must be finite nonnegative integers")
    phase = _aligned_vector(phase, index, "phase").to_numpy()
    if not set(phase).issubset(PHASES):
        raise ValueError("Phase labels must be train, validation, or evaluation")
    train, validation, evaluation = ((phase == name) & known for name in ("train", "validation", "evaluation"))
    if not train.any():
        raise ValueError("At least one observed training count is required")

    if dates is None and isinstance(index, pd.DatetimeIndex):
        dates = index
    if dates is None:
        days = np.arange(len(index))
    else:
        date_index = pd.DatetimeIndex(pd.to_datetime(_aligned_vector(dates, index, "dates"), errors="raise"))
        if date_index.hasnans:
            raise ValueError("Forecast dates must be known")
        days = date_index.tz_localize(None).normalize().to_numpy(dtype="datetime64[D]").astype(np.int64)
        dated_phases = [days[phase == name] for name in ("train", "validation", "evaluation")]
        dated_phases = [part for part in dated_phases if len(part)]
        if any(first.max() >= second.min() for first, second in zip(dated_phases, dated_phases[1:])):
            raise ValueError("Forecast dates must place train before validation before evaluation")

    transformed = _feature_matrix(features, train)
    baseline = tuple(name for name in transformed if name.startswith("hist_"))
    group_columns = {
        group: tuple(name for name in transformed if name == group or name.startswith(group + "_"))
        for group in ENVIRONMENT_GROUPS
    }
    masks = range(1 << len(ENVIRONMENT_GROUPS))
    arms = [_arm(mask) for mask in masks]
    fitted = {}
    forecasts = []
    ridge_notes = []
    for mask in masks:
        included = tuple(group for i, group in enumerate(ENVIRONMENT_GROUPS) if mask & (1 << i))
        names = baseline + tuple(name for group in included for name in group_columns[group])
        if names not in fitted:
            matrix = np.column_stack([transformed[name] for name in names]) if names else np.empty((len(index), 0))
            fitted[names] = _fit_arm(matrix, truth, train, validation, ridges)
        prediction, ridge, val_nll, converged = fitted[names]
        forecasts.append(prediction)
        ridge_notes.append((ridge, val_nll, converged, len(names)))

    mu = np.column_stack(forecasts)
    actual = truth[evaluation, None]
    losses = poisson_nll(actual, mu[evaluation])
    paired_blocks, draws = _blocks(days[evaluation], block_days, bootstrap_replicates, seed)
    n_blocks = len(np.unique(paired_blocks))
    daily_shapley = _group_shapley(losses)
    metrics = []
    for mask, arm in enumerate(arms):
        gain, low, high = _mean_and_interval(losses[:, 0] - losses[:, mask], paired_blocks, draws)
        residual = mu[evaluation, mask] - actual[:, 0]
        ridge, val_nll, converged, n_predictors = ridge_notes[mask]
        metrics.append({
            "arm": arm,
            "mask": mask,
            "n_train": int(train.sum()),
            "n_validation": int(validation.sum()),
            "n_evaluation": int(evaluation.sum()),
            "n_blocks": n_blocks,
            "n_predictors": n_predictors,
            "ridge": ridge,
            "converged": converged,
            "validation_nll": val_nll,
            "evaluation_nll": float(losses[:, mask].mean()) if evaluation.any() else np.nan,
            "evaluation_mse": float(np.mean(residual ** 2)) if evaluation.any() else np.nan,
            "evaluation_mae": float(np.mean(np.abs(residual))) if evaluation.any() else np.nan,
            "evaluation_bias": float(np.mean(residual)) if evaluation.any() else np.nan,
            "nll_gain_vs_baseline": gain,
            "gain_ci_low": low,
            "gain_ci_high": high,
        })

    shapley = []
    for i, group in enumerate(ENVIRONMENT_GROUPS):
        gain, low, high = _mean_and_interval(daily_shapley[:, i], paired_blocks, draws)
        shapley.append({
            "group": group,
            "available_predictors": len(group_columns[group]),
            "n_evaluation": int(evaluation.sum()),
            "n_blocks": n_blocks,
            "shapley_nll_gain": gain,
            "gain_ci_low": low,
            "gain_ci_high": high,
        })

    forecast_frame = pd.DataFrame(mu, index=index, columns=arms)
    return {
        "mu": forecast_frame,
        "baseline_mu": forecast_frame["baseline"],
        "evaluation_mask": pd.Series(evaluation, index=index),
        "metrics": pd.DataFrame(metrics),
        "shapley": pd.DataFrame(shapley),
        "evaluation_losses": pd.DataFrame(losses, index=index[evaluation], columns=arms),
        "daily_shapley": pd.DataFrame(daily_shapley, index=index[evaluation], columns=ENVIRONMENT_GROUPS),
    }
