"""Midnight activity rates and a low-dimensional conditional energy mark."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from temporal import HALF_LIVES, _fit_daily, _mining_design, _poisson_nll


def fit_activity(site, face, train, validation):
    n_days = len(site.dates)
    targets = np.arange(n_days)
    use_cd = site.energy_j >= 1e4
    design, scaling = _mining_design(np.column_stack([site.mining, face]), train)
    metadata = {"covariate_scalers": scaling, "models": {}}
    rates, observed = {}, {}
    for key, times in (("cd", site.times[use_cd]), ("all", site.times)):
        days = times.astype(int)
        counts = np.bincount(days, minlength=n_days)
        past = np.searchsorted(times, targets - 9, side="left")
        present = np.searchsorted(times, targets, side="left")
        baseline = counts[train].mean()
        fits = []
        audit = []
        for half_life in HALF_LIVES:
            beta = np.log(2) / half_life
            history = np.array([np.exp(-beta * (day - times[a:b])).sum()
                                for day, a, b in zip(targets, past, present)])
            mu, info = _fit_daily(design, counts, train, baseline, history)
            loss = _poisson_nll(mu, counts, validation)
            audit.append({"half_life_days": float(half_life), "validation_nll": loss, **info})
            fits.append(mu)
        best = min(range(len(audit)), key=lambda index: (audit[index]["validation_nll"], -index))
        if not audit[best]["converged"]:
            raise RuntimeError(f"Selected {site.name} {key} count fit did not converge")
        rates[key] = fits[best]
        observed[key] = counts
        metadata["models"][key] = {"fit": audit[best], "candidates": audit, "train_mean": float(baseline)}
    summed = np.r_[0, np.cumsum(observed["cd"])]
    rates["history9"] = (summed[targets] - summed[np.maximum(targets - 9, 0)]) / 9 + 1e-6
    return rates, observed, metadata


def standardizer(values):
    if not len(values):
        return 0.0, 1.0
    return float(np.median(values)), max(1e-8, float(np.std(values)))


def standardize(values, scale):
    center, spread = scale
    return np.clip(np.where(np.isfinite(values), (values - center) / spread, 0.0), -3.0, 3.0)


def face_distance(x, face):
    return np.log1p(np.minimum(1000.0, np.abs(x - face)) / 100.0)


def fit_binary(design, labels, penalty, fixed):
    def objective(coefficients):
        linear = design @ coefficients
        nll = np.sum(np.logaddexp(0.0, linear) - labels * linear)
        regularized = np.r_[0.0, coefficients[1:]]
        resid = expit(linear) - labels
        return nll + 0.5 * penalty * (regularized @ regularized), design.T @ resid + penalty * regularized

    start = np.array([logit(fixed), 0.0, 0.0, 0.0])
    result = minimize(objective, start, method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"Mark fit failed: {result.message}")
    return result.x


class MarkModel:
    def __init__(self, site, face, observed, train, validation):
        self.face = face
        self.x, _, self.z = [(edge[1:] + edge[:-1]) / 2 for edge in site.edges]
        days = site.times.astype(int)
        train_events = train[days]
        valid_events = validation[days]
        labels = site.energy_j >= 10000
        self.fixed = float(np.mean(labels[train_events]))
        if not 0.0 < self.fixed < 1.0:
            raise ValueError("The training mask must contain both energy classes")
        cd, all_count = [np.r_[0, np.cumsum(observed[key])] for key in ("cd", "all")]
        day = np.arange(len(site.dates))
        lag = np.maximum(day - 9, 0)
        past_fraction = (cd[day] - cd[lag] + 20.0 * self.fixed) / (all_count[day] - all_count[lag] + 20.0)
        self.past = np.clip(logit(past_fraction) - logit(self.fixed), -2.0, 2.0)
        dist = face_distance(self.x[site.voxels[:, 0]], face[days])
        z = self.z[site.voxels[:, 2]]
        self.x_enabled = bool(np.any(train_events & np.isfinite(dist)))
        self.x_scale = standardizer(dist[train_events & np.isfinite(dist)])
        self.z_scale = standardizer(z[train_events])
        self.z_norm = standardize(self.z, self.z_scale)
        x_feature = standardize(dist, self.x_scale) if self.x_enabled else np.zeros(len(dist))
        design = np.column_stack([np.ones(len(days)), x_feature, standardize(z, self.z_scale), self.past[days]])
        candidates = []
        for strength in (10.0, 40.0, 160.0):
            coefficient = fit_binary(design[train_events], labels[train_events], strength, self.fixed)
            val = design[valid_events] @ coefficient
            loss = np.mean(np.logaddexp(0.0, val) - labels[valid_events] * val)
            candidates.append((float(loss), strength, coefficient))
        loss, strength, self.coeff = min(candidates, key=lambda row: (row[0], -row[1]))
        self.info = {"fixed_train_fraction": self.fixed,
                     "features": ["intercept", "log_face_distance", "z_center", "lagged_mark_log_odds"],
                     "coefficient": self.coeff.tolist(), "ridge": strength, "val_binary_nll": loss,
                     "val_candidates": [{"ridge": lam, "binary_nll": score} for score, lam, _ in candidates],
                     "distance_active": self.x_enabled, "distance_scaler": self.x_scale, "z_scaler": self.z_scale,
                     "train_marks": int(train_events.sum()), "val_marks": int(valid_events.sum())}
        self.energy_by_mark = (site.energy_j[train_events & ~labels], site.energy_j[train_events & labels])

    def grid(self, day):
        dist = face_distance(self.x, self.face[day])
        x = standardize(dist, self.x_scale) if self.x_enabled else np.zeros(len(self.x))
        intercept, face_term, z_term, history = self.coeff
        return expit(intercept + history * self.past[day] + face_term * x[:, None] + z_term * self.z_norm[None, :])
