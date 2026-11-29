"""CPU count controls for the locked low-energy label-budget protocol."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


PENALTIES = (0.02, 0.10, 0.50)
MEAN_FLOOR = 0.05
FEATURES = ("intercept", *(f"log1p_{band}_{interval}"
                           for interval in ("D1", "D2_D3", "D4_D9")
                           for band in ("A", "B")))


def _counts(values):
    counts = np.asarray(values, dtype=np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("Expected finite nonnegative integer catalogue counts")
    return counts


def _design(histories):
    hist = _counts(histories)
    if hist.ndim != 3 or hist.shape[1:] != (9, 2):
        raise ValueError("AB history must have shape [days, 9, 2], ordered D-9 through D-1")
    mean_by_lag_group = np.column_stack((hist[:, -1, :], hist[:, -3:-1, :].mean(axis=1),
                                         hist[:, :6, :].mean(axis=1)))
    return np.column_stack((np.ones(len(hist)), np.log1p(mean_by_lag_group)))


def _fit_ridge(design, y, l2):
    # Profiling the unpenalized intercept keeps the slope objective stable and
    # guarantees that the fitted intensity matches the training total.
    features = design[:, 1:]
    mean_y = y.mean()
    target_mean = (y @ features) / len(y)

    def objective(slopes):
        logits = features @ slopes
        norm = logsumexp(logits)
        probs = np.exp(logits - norm)
        loss = mean_y * norm - target_mean @ slopes + 0.5 * l2 * (slopes @ slopes)
        gradient = mean_y * (probs @ features) - target_mean + l2 * slopes
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-9})
    slope_gradient = float(np.max(np.abs(result.jac)))
    if not np.isfinite(result.x).all() or not np.isfinite(slope_gradient) or slope_gradient > 1e-6:
        raise RuntimeError(f"Poisson ridge did not converge at L2={l2:g}: {result.message}")
    intercept = float(np.log(y.sum()) - logsumexp(features @ result.x))
    return np.r_[intercept, result.x], slope_gradient


def _mean_nll(mu, y):
    return float(np.mean(mu - y * np.log(mu) + gammaln(y + 1)))


def fit_baselines(train_histories, train_n_cd, validation_histories, validation_n_cd):
    """Fit only on the supplied budget and choose ridge L2 by validation NLL."""
    train, val = _design(train_histories), _design(validation_histories)
    y, y_val = _counts(train_n_cd), _counts(validation_n_cd)
    if y.shape != (len(train),) or y_val.shape != (len(val),) or not len(y) or not len(y_val):
        raise ValueError("Each split needs one count per history and at least one target day")
    if not y.any():
        raise ValueError("The budget has no C+D counts; Poisson ridge has no finite unpenalized intercept")

    candidates = []
    for l2 in PENALTIES:
        beta, gradient = _fit_ridge(train, y, l2)
        candidates.append({
            "penalty": l2,
            "coefficients": beta.tolist(),
            "validation_nll": _mean_nll(np.exp(val @ beta), y_val),
            "max_abs_profile_gradient": gradient,
        })
    selected = min(candidates, key=lambda item: (item["validation_nll"], -item["penalty"]))
    mean = max(float(y.mean()), MEAN_FLOOR)
    return {
        "matched_ridge": {**selected, "features": list(FEATURES), "candidates": candidates},
        "training_mean": {"mu": mean, "floor": MEAN_FLOOR,
                          "validation_nll": _mean_nll(np.full(len(y_val), mean), y_val)},
    }


def predict_baselines(archive, histories):
    """Apply saved coefficients and constant rate to low-energy histories."""
    design = _design(histories)
    info = archive["matched_ridge"]
    if tuple(info["features"]) != FEATURES:
        raise ValueError("Archived ridge feature order changed")
    ridge = np.exp(design @ np.asarray(info["coefficients"], dtype=np.float64))
    mean = np.full(len(design), float(archive["training_mean"]["mu"]))
    if not np.isfinite(ridge).all() or (ridge <= 0).any() or not np.isfinite(mean).all() or (mean <= 0).any():
        raise ValueError("Saved baseline returned a non-finite or nonpositive rate")
    return {"matched_ridge": ridge, "training_mean": mean}


def history9(cd_histories):
    """Operational control only: mean of nine already-observed C+D counts."""
    histories = _counts(cd_histories)
    if histories.ndim != 2 or histories.shape[1] != 9:
        raise ValueError("C+D history must have shape [days, 9]")
    return np.maximum(histories.mean(axis=1), MEAN_FLOOR)
