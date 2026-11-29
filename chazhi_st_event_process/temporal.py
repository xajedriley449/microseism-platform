"""Daily C+D count forecasts from catalog history available at local midnight."""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln


ENERGY_THRESHOLD_J = 10_000
HALF_LIVES = np.array([1 / 24, 1 / 6, 0.5, 1, 2, 4, 9, 18, 36])
MIN_RATE = 1e-8
MAX_BRANCHING = 0.95
MINING_RIDGE = 4.0


def _catalog_counts(site):
    times = np.asarray(site.times, dtype=float)
    energy = np.asarray(site.energy_j, dtype=float)
    n_days = len(site.dates)
    keep = (
        np.isfinite(times) & (times >= 0) & (times < n_days)
        & np.isfinite(energy) & (energy >= ENERGY_THRESHOLD_J)
    )
    times = np.sort(times[keep])
    days = np.floor(times).astype(int)
    return times, days, np.bincount(days, minlength=n_days)


def _mining_design(mining, train):
    features = np.asarray(mining, dtype=float).reshape(len(train), -1)
    design = [np.ones(len(train))]
    scalers = []
    for index, feature in enumerate(features.T):
        known = np.isfinite(feature)
        sample = feature[train & known]
        if not len(sample):
            continue
        center = float(np.median(sample))
        scale = float(np.std(sample))
        if scale > 1e-10:
            standardized = np.where(known, (feature - center) / scale, 0.0)
            design.append(np.clip(standardized, -8, 8))
        missing_indicator = bool(np.any(train & ~known))
        if missing_indicator:
            design.append((~known).astype(float))
        scalers.append({
            "column": index, "train_median": center, "train_sd": scale,
            "train_known": int(len(sample)), "missing_indicator": missing_indicator,
        })
    return np.column_stack(design), scalers


def _history9(counts, observed, baseline):
    end = np.arange(len(counts))
    start = np.maximum(end - 9, 0)
    total = np.r_[0, np.cumsum(counts)]
    observed = np.r_[0, np.cumsum(observed)]
    recent_counts = total[end] - total[start]
    frozen = recent_counts / 9 + 1e-6
    adjusted = np.maximum(
        (recent_counts + baseline)
        / (observed[end] - observed[start] + 1),
        MIN_RATE,
    )
    return frozen, adjusted


def _exponential_history(times, days, n_days, beta):
    """Sum exp(-beta * age) immediately before each midnight."""
    to_midnight = 1 - (times - days)
    contributions = np.bincount(
        days, weights=np.exp(-beta * to_midnight), minlength=n_days
    )
    after_day = lfilter([1.0], [1.0, -np.exp(-beta)], contributions)
    return np.r_[0, after_day[:-1]]


def _point_history(times, beta):
    """Predictable history at each distinct timestamp, including tie multiplicity."""
    unique, multiplicity = np.unique(times, return_counts=True)
    decay = np.exp(-beta * np.diff(unique))
    before = np.zeros(len(unique))
    for index, factor in enumerate(decay, start=1):
        before[index] = factor * (before[index - 1] + multiplicity[index - 1])
    return np.floor(unique).astype(int), before, multiplicity


def _expected_hawkes(base, history, beta, branching):
    """Integrate the conditional mean intensity over one day.

    H'(u) = base - beta * (1 - branching) * H(u).  The resulting count
    includes the mean contribution from every generation born in the window.
    """
    gamma = beta * (1 - branching)
    integral_decay = -np.expm1(-gamma) / gamma
    # Evaluate gamma - 1 + exp(-gamma) stably at long decay time scales.
    if gamma < 1e-3:
        integral_immigration = 0.5 - gamma / 6 + gamma**2 / 24 - gamma**3 / 120
    else:
        integral_immigration = (1 - integral_decay) / gamma
    return (
        base * (1 + branching * beta * integral_immigration)
        + history * branching * beta * integral_decay
    )


def _poisson_nll(rate, counts, mask):
    mean = np.maximum(rate[mask], MIN_RATE)
    truth = counts[mask]
    return float(np.mean(mean - truth * np.log(mean) + gammaln(truth + 1)))


def _fit_daily(design, counts, train, baseline, history=None, beta=None):
    """Fit daily counts with log-linear background and optional recent excitation."""
    design_fit = design[train]
    target = counts[train]
    parameters = np.zeros(design.shape[1] + (history is not None))
    parameters[0] = np.log(baseline)
    bounds = [(-18.5, 12.0)] + [(-6.0, 6.0)] * (design.shape[1] - 1)
    if history is not None:
        history_scale = max(float(history[train].mean()), 0.01)
        if beta is not None:
            bounds.append((0, MAX_BRANCHING))
        else:
            bounds.append((0, 100 * max(baseline, 1.0)))
        history_fit = history[train]

    def loss(vector):
        coeffs = vector[:design.shape[1]]
        raw_base = design_fit @ coeffs
        base = np.exp(np.clip(raw_base, -24, 24))
        base_gradient = base * (np.abs(raw_base) <= 24)
        if history is None:
            rate = base
            extra_gradient = None
        elif beta is None:
            rate = base + vector[-1] * history_fit / history_scale
            extra_gradient = history_fit / history_scale
        else:
            branching = vector[-1]
            base_gradient *= _expected_hawkes(1, 0, beta, branching)
            rate = _expected_hawkes(base, history_fit, beta, branching)
            # Differentiate only the branching coordinate of the exact integral.
            step = 1e-5
            extra_gradient = (
                _expected_hawkes(base, history_fit, beta, branching + step)
                - _expected_hawkes(base, history_fit, beta, branching - step)
            ) / (2 * step)
        loss_weight = 1 - target / rate
        residual_gradient = design_fit.T @ (loss_weight * base_gradient)
        residual_gradient[1:] += MINING_RIDGE * coeffs[1:]
        if extra_gradient is not None:
            residual_gradient = np.r_[residual_gradient, loss_weight @ extra_gradient]
        objective = np.sum(rate - target * np.log(rate))
        objective += 0.5 * MINING_RIDGE * (coeffs[1:] @ coeffs[1:])
        return objective / len(target), residual_gradient / len(target)

    fitted = minimize(loss, parameters, jac=True, bounds=bounds, method="L-BFGS-B")
    vector = np.asarray(fitted.x)
    coeffs = vector[:design.shape[1]]
    base = np.exp(np.clip(design @ coeffs, -24, 24))
    info = {"background_coefficients": coeffs.tolist(), "converged": bool(fitted.success)}
    if not fitted.success:
        info["optimizer_message"] = str(fitted.message)
    if history is None:
        return base, info
    if beta is None:
        info["recent_scale_per_history_mass"] = float(vector[-1] / history_scale)
        return base + vector[-1] * history / history_scale, info
    info["branching"] = float(vector[-1])
    return _expected_hawkes(base, history, beta, vector[-1]), info


def _fit_hawkes(design, times, days, train, history, beta, baseline):
    """Fit the predictable intensity using the masked event-time log likelihood."""
    point_days, point_history, multiplicity = _point_history(times, beta)
    points_fit = train[point_days]
    point_days = point_days[points_fit]
    point_history = point_history[points_fit]
    multiplicity = multiplicity[points_fit]
    design_fit = design[train]
    design_points = design[point_days]
    within_day = np.bincount(
        days, weights=-np.expm1(-beta * (1 - (times - days))), minlength=len(train)
    )
    integrated_history = (history[train] * -np.expm1(-beta) + within_day[train]).sum()
    point_trigger = beta * point_history

    def loss(vector):
        coeffs, branching = vector[:-1], vector[-1]
        raw_day = design_fit @ coeffs
        raw_point = design_points @ coeffs
        base_day = np.exp(np.clip(raw_day, -24, 24))
        base_point = np.exp(np.clip(raw_point, -24, 24))
        intensity = base_point + branching * point_trigger
        inverse_intensity = multiplicity / intensity
        log_likelihood = multiplicity @ np.log(intensity)
        compensator = base_day.sum() + branching * integrated_history
        coeff_grad = design_fit.T @ (base_day * (np.abs(raw_day) <= 24))
        coeff_grad -= design_points.T @ (inverse_intensity * base_point * (np.abs(raw_point) <= 24))
        coeff_grad[1:] += MINING_RIDGE * coeffs[1:]
        branching_grad = integrated_history - inverse_intensity @ point_trigger
        objective = compensator - log_likelihood
        objective += 0.5 * MINING_RIDGE * (coeffs[1:] @ coeffs[1:])
        return objective / train.sum(), np.r_[coeff_grad, branching_grad] / train.sum()

    initial = np.zeros(design.shape[1] + 1)
    initial[0] = np.log(baseline)
    bounds = [(-18.5, 12.0)] + [(-6.0, 6.0)] * (design.shape[1] - 1)
    bounds.append((0, MAX_BRANCHING))
    fitted = minimize(loss, initial, jac=True, bounds=bounds, method="L-BFGS-B")
    coeffs, branching = fitted.x[:-1], float(fitted.x[-1])
    base = np.exp(np.clip(design @ coeffs, -24, 24))
    no_future_events = base + branching * history * -np.expm1(-beta)
    rate = _expected_hawkes(base, history, beta, branching)
    info = {
        "background_coefficients": coeffs.tolist(), "branching": branching,
        "converged": bool(fitted.success), "negative_log_likelihood_penalized": float(fitted.fun),
        "distinct_train_event_times": int(len(point_days)),
        "train_events_at_tied_times": int(multiplicity[multiplicity > 1].sum()),
        "integral_at_least_no_future_events": bool(np.all(rate + 1e-10 >= no_future_events)),
    }
    if not fitted.success:
        info["optimizer_message"] = str(fitted.message)
    return rate, info


def fit_counts(site):
    """Fit on primary train releases; select half-lives on primary validation."""
    times, days, counts = _catalog_counts(site)
    primary = np.asarray(site.primary, dtype=bool)
    split = np.asarray(site.split)
    train = primary & (split == "train")
    validation = primary & (split == "validation")
    if not train.any() or not validation.any():
        raise ValueError("Temporal fitting requires primary train and validation days")

    baseline = max(float(counts[train].mean()), MIN_RATE)
    design, scalers = _mining_design(site.mining, train)
    intercept_only = design[:, :1]
    frozen_history9, adjusted_history9 = _history9(counts, site.observed, baseline)
    rates = {
        "constant": np.full(len(counts), baseline),
        "history9": frozen_history9,
        "history9_adjusted": adjusted_history9,
    }
    mining_rate, mining_info = _fit_daily(design, counts, train, baseline)
    rates["mining"] = mining_rate
    models = {"mining": mining_info}

    candidates = {
        "recent_day": [], "recent_exact": [],
        "mining_recent_day": [], "mining_recent_exact": [],
        "hawkes_day": [], "hawkes_exact_dailyfit": [], "hawkes": [],
    }
    for half_life in HALF_LIVES:
        beta = np.log(2) / half_life
        projected = _exponential_history(days + 0.5, days, len(counts), beta)
        exact = _exponential_history(times, days, len(counts), beta)
        for suffix, history in (("day", projected), ("exact", exact)):
            candidates[f"recent_{suffix}"].append(
                _fit_daily(intercept_only, counts, train, baseline, history)
            )
            candidates[f"mining_recent_{suffix}"].append(
                _fit_daily(design, counts, train, baseline, history)
            )
        candidates["hawkes_day"].append(
            _fit_daily(design, counts, train, baseline, projected, beta)
        )
        candidates["hawkes_exact_dailyfit"].append(
            _fit_daily(design, counts, train, baseline, exact, beta)
        )
        candidates["hawkes"].append(
            _fit_hawkes(design, times, days, train, exact, beta, baseline)
        )

    for key, fitted_models in candidates.items():
        losses = [_poisson_nll(rate, counts, validation) for rate, _ in fitted_models]
        # The longest half-life wins an exact tie among inactive kernels.
        chosen = min(range(len(losses)), key=lambda index: (losses[index], -index))
        rate, info = fitted_models[chosen]
        rates[key] = rate
        models[key] = {
            **info, "half_life_days": float(HALF_LIVES[chosen]),
            "validation_candidates_poisson_nll": [
                {"half_life_days": float(half_life), "poisson_nll": loss,
                 "converged": candidate_info["converged"]}
                for half_life, loss, (_, candidate_info) in zip(HALF_LIVES, losses, fitted_models)
            ],
        }

    for key, rate in rates.items():
        if not np.all(np.isfinite(rate)) or np.any(rate <= 0):
            raise FloatingPointError(f"Invalid count rates for {key}")
        model = models.setdefault(key, {})
        model["train_poisson_nll"] = _poisson_nll(rate, counts, train)
        model["validation_poisson_nll"] = _poisson_nll(rate, counts, validation)

    return rates, {
        "cd_energy_threshold_j": ENERGY_THRESHOLD_J,
        "train_days": int(train.sum()), "validation_days": int(validation.sum()),
        "train_cd_events": int(counts[train].sum()),
        "validation_cd_events": int(counts[validation].sum()),
        "release_history": "strictly before local midnight; recorded catalog only",
        "day_projection": "collapse events to noon on their catalog calendar day",
        "primary_blank_days": "training and validation follow the supplied primary exposure mask",
        "history9": "recorded C+D count over past 9 calendar days divided by 9 plus 1e-6",
        "history9_adjusted": "past 9 calendar days with observed-day denominator plus one training-mean day",
        "rate_unit": "expected C+D events in the following 24 hours",
        "mining": "already release-aligned, D−2 and earlier; medians/scales fitted on train",
        "mining_scalers": scalers, "mining_ridge": MINING_RIDGE,
        "hawkes_dailyfit": "integrated conditional mean fitted by daily Poisson working loss",
        "hawkes": "exact-time predictable-intensity likelihood with piecewise daily mining background",
        "maximum_branching": MAX_BRANCHING, "models": models,
    }
