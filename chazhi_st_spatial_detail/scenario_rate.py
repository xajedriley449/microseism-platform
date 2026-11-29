"""Source-validated, missing-aware rate shared by the spatial scenario models."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from engineering_scenarios import scenario_table
from fixed_protocol import primary_event_mask, threshold_for


RATE_NAMES = ("constant", "half_engineering", "engineering")
PENALTY = 0.15
CONTEXT_CLIP = 2.5


@dataclass(frozen=True)
class Rates:
    expected: np.ndarray
    alternatives: dict
    manifest: dict


def scenario_columns(table):
    """Engineering values only, with NaN retaining the unavailable state."""
    values = table[["day_rate_m_day", "early_rate_m_day", "late_rate_m_day", "week_rate_m_day",
                    "shift_rate_m_day", "panel_progress", "front_age_days", "fault_distance_m", "goaf_distance_m"]].to_numpy(dtype=float)
    values[:, :4] = np.log1p(values[:, :4])
    values[:, 4] = np.arcsinh(values[:, 4])
    values[:, 6] = np.log1p(values[:, 6] / 2)
    values[:, 7:9] = np.log1p(values[:, 7:9] / 150)
    day, week = (table[key].to_numpy(dtype=float) for key in ("day_rate_m_day", "week_rate_m_day"))
    operation = table.operations_state.to_numpy()
    return np.column_stack((values, np.where(np.isfinite(day), day == 0, np.nan),
                            np.where(np.isfinite(week), week == 0, np.nan),
                            np.where(np.isin(operation, ["logged_stop", "logged_active"]), operation == "logged_stop", np.nan)))


def scale_for(values):
    known = np.isfinite(values)
    count = known.sum(axis=0).clip(min=1)
    loc = np.where(known, values, 0).sum(axis=0) / count
    scale = np.sqrt(np.where(known, values - loc, 0).__pow__(2).sum(axis=0) / count)
    scale = np.where(scale < 1e-8, 1., scale)
    return loc, scale, known.any(axis=0)


def encoded(values, loc, scale, has_source, clipping=CONTEXT_CLIP):
    known = np.isfinite(values)
    scaled = np.where(known, (values - loc) / scale, 0).clip(-clipping, clipping)
    return np.column_stack((scaled * has_source, (~known) * has_source))


def observed_counts(site):
    return np.bincount(site.event_day[primary_event_mask(site)], minlength=len(site.dates))


def train_rates(values, counts):
    loc, scale, support = scale_for(values)
    x = np.column_stack((np.ones(len(values)), encoded(values, loc, scale, support)))
    pooled = max(counts.mean(), .01)
    start = np.r_[np.log(pooled), np.zeros(x.shape[1] - 1)]

    def loss(beta):
        eta = x @ beta
        mean = np.exp(eta)
        penalized = np.r_[0, beta[1:]]
        return (mean - counts * eta).mean() + .5 * PENALTY * (penalized @ penalized), x.T @ (mean - counts) / len(x) + PENALTY * penalized

    fit = minimize(loss, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-11})
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Engineering count fit failed: {fit.message}")
    return float(pooled), fit.x, loc, scale, support


def rate_options(fit, values):
    intercept, beta, loc, scale, support = fit
    engineering = np.exp(beta[0] + encoded(values, loc, scale, support) @ beta[1:])
    return {"constant": np.full(len(values), intercept), "half_engineering": .5 * (intercept + engineering),
            "engineering": engineering}


def poisson_nll(mu, observed):
    return mu - observed * np.log(mu) + gammaln(observed + 1)


def forecast_rates(target, donors, tables=None):
    """Select a rate using only inner donor-face predictions, then refit all donors."""
    if tables is None:
        tables = {site.name: scenario_table(site) for site in (*donors, target)}
    values = [scenario_columns(tables[site.name])[site.eligible] for site in donors]
    labels = [observed_counts(site)[site.eligible] for site in donors]
    validation = []
    for held, site in enumerate(donors):
        fit = train_rates(np.concatenate([x for index, x in enumerate(values) if index != held]),
                         np.concatenate([y for index, y in enumerate(labels) if index != held]))
        choices = rate_options(fit, values[held])
        validation.append({"held_donor": site.name, **{name: float(poisson_nll(mu, labels[held]).mean()) for name, mu in choices.items()}})
    scores = {name: float(np.mean([row[name] for row in validation])) for name in RATE_NAMES}
    selected = min(RATE_NAMES, key=lambda name: scores[name])
    fit = train_rates(np.concatenate(values), np.concatenate(labels))
    choices = rate_options(fit, scenario_columns(tables[target.name]))
    pooled, beta, loc, scale, supported = fit
    audit = {"chosen_variant": selected, "mean_inner_nll_by_variant": scores, "inner_validation": validation,
             "source_faces": {site.name: threshold_for(site) for site in donors}, "penalty": PENALTY,
             "standardized_predictor_clip": CONTEXT_CLIP, "source_rate": pooled,
             "coefficients": beta.tolist(), "location": loc.tolist(), "scale": scale.tolist(),
             "source_supported_columns": supported.tolist(),
             "scope": "Conditional estimate for archived evaluable days. Verified full online exposure differs by site."
    }
    return Rates(choices[selected], choices, audit)
