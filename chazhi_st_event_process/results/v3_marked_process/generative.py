"""Grid-consistent marked Poisson and gamma-mixed Cox catalog forecasts."""

from collections.abc import Mapping

import numpy as np
from scipy.special import betainc, gammainc, gammaln, xlogy


C_D_THRESHOLD_J = 10_000.0
SHAPE_GRID = (None, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
CATALOG_DTYPE = np.dtype([
    ("offset_day", "f8"), ("x_m", "f8"), ("y_m", "f8"), ("z_m", "f8"),
    ("ix", "i4"), ("iy", "i4"), ("iz", "i4"), ("high", "?"), ("energy_j", "f8"),
])


def _shape(shape):
    if shape is None:
        return None
    shape = float(shape)
    if not np.isfinite(shape) or shape <= 0:
        raise ValueError("Gamma shape must be finite and strictly positive")
    return shape


def _mean(mu):
    mu = np.asarray(mu, dtype=float)
    if not np.isfinite(mu).all() or np.any(mu < 0):
        raise ValueError("Expected count must be finite and nonnegative")
    return mu


def count_distribution(mu, n=None, shape=None):
    """Exact count probabilities, optionally with day-level scoring arrays.

    The Cox forecast multiplies the full marked intensity of one issue window
    by G ~ Gamma(shape, rate=shape). Independent thinning of that conditional
    process leaves the same shape for the C+D marginal with mean mu_CD.
    """
    mu = _mean(mu)
    shape = _shape(shape)
    if shape is None:
        log_p0 = -mu
        log_p1 = log_p0 + xlogy(1, mu)
        p_ge2 = gammainc(2, mu)
    else:
        log_p0 = -shape * np.log1p(mu / shape)
        q = mu / (mu + shape)
        log_p1 = log_p0 + xlogy(1, shape * q)
        p_ge2 = betainc(2, shape, q)
    p0 = np.exp(log_p0)
    p1 = np.exp(log_p1)
    p_any = -np.expm1(log_p0)
    scores = {"p0": p0, "p1": p1, "p_ge2": p_ge2, "p_any": p_any}
    if n is None:
        return scores

    n = np.asarray(n, dtype=float)
    if not np.isfinite(n).all() or np.any(n < 0) or np.any(n != np.floor(n)):
        raise ValueError("Observed counts must be nonnegative integers")
    if shape is None:
        count_nll = -log_p0 - xlogy(n, mu) + gammaln(n + 1)
    else:
        count_nll = (-log_p0 - xlogy(n, q) - gammaln(n + shape)
                     + gammaln(shape) + gammaln(n + 1))
    with np.errstate(divide="ignore"):
        three_class_nll = -np.where(n == 0, log_p0, np.where(n == 1, log_p1, np.log(p_ge2)))
    brier_zero = (p0 - (n == 0)) ** 2
    brier_one = (p1 - (n == 1)) ** 2
    brier_multi = (p_ge2 - (n >= 2)) ** 2
    return {
        **scores, "count_nll": count_nll, "three_class_nll": three_class_nll,
        "brier_any": (p_any - (n >= 1)) ** 2, "brier_zero": brier_zero,
        "brier_one": brier_one, "brier_multi": brier_multi,
        "brier_three_class": brier_zero + brier_one + brier_multi,
    }


def select_shape(mu, n, validation_mask):
    """Select both a finite Cox shape and an optional Poisson limit on validation."""
    mu, n = np.asarray(mu), np.asarray(n)
    mask = np.asarray(validation_mask, dtype=bool)
    if mu.ndim != 1 or mu.shape != n.shape or mu.shape != mask.shape or not mask.any():
        raise ValueError("Shape validation needs aligned daily counts and a nonempty mask")
    validation_mu, validation_n = mu[mask], n[mask]
    scores = [
        (shape, float(count_distribution(validation_mu, validation_n, shape)["count_nll"].mean()))
        for shape in SHAPE_GRID
    ]
    if not all(np.isfinite(score) for _, score in scores):
        raise ValueError("Nonfinite validation score for dispersion selection")

    def selection_key(candidate):
        shape, score = candidate
        return (round(score, 12), float("-inf") if shape is None else -shape)

    selected = min(scores, key=selection_key)[0]
    finite = min(scores[1:], key=selection_key)[0]
    return selected, {
        "selected_shape_including_poisson": selected,
        "selected_finite_shape": finite,
        "validation_days": int(mask.sum()),
        "validation_count_nll": [{"shape": shape, "nll_per_day": score} for shape, score in scores],
        "selection_rule": "Validation count NLL, use larger shape on a tie at 1e-12 precision",
    }


def _component(components, key):
    if isinstance(components, Mapping):
        return components[key]
    return getattr(components, key)


def _normalized(p, axis, label):
    p = np.asarray(p, dtype=float)
    total = p.sum(axis=axis, keepdims=True)
    if (p.size == 0 or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(total, 1.0, rtol=0, atol=3e-6)):
        raise ValueError(f"Invalid normalized mass for {label}")
    return p / total


def _spatial_components(components, h_xz):
    weights = _normalized(_component(components, "weight"), 0, "components")
    if weights.ndim != 1:
        raise ValueError("Component weights must be a vector")
    axes = tuple(_normalized(_component(components, key), 1, key) for key in "xyz")
    if any(axis.ndim != 2 or len(axis) != len(weights) for axis in axes):
        raise ValueError("XYZ mass must have one row per component")
    mark_probability = np.asarray(h_xz, dtype=float)
    if (mark_probability.shape != (axes[0].shape[1], axes[2].shape[1])
            or not np.isfinite(mark_probability).all()
            or np.any((mark_probability < 0) | (mark_probability > 1))):
        raise ValueError("High-energy mark probabilities must be aligned to the XZ grid")
    return weights, axes, mark_probability


def high_mean(mu_all, components, h_xz):
    """Return the integrated C+D intensity implied by the sampled catalog model."""
    weights, (x_mass, _, z_mass), mark_probability = _spatial_components(components, h_xz)
    by_component = np.einsum("ki,ij,kj->k", x_mass, mark_probability, z_mass, optimize=True)
    return float(_mean(mu_all)) * float(weights @ by_component)


def sample_catalog(rng, mu_all, components, h_xz, edges, energy_by_mark, shape=None):
    """Sample one issue window, with offset in days since Beijing midnight.

    Component weights refer to the full 24 h integral. Component 0 is uniform
    in time. The others use a normalized within-window exponential. The optional
    day multiplier creates shared count variation across energy marks and voxels.
    Sampled events never update the issue-time conditional field.
    """
    weights, axes, mark_probability = _spatial_components(components, h_xz)
    mu_all, shape = float(_mean(mu_all)), _shape(shape)
    tau = float(_component(components, "tau"))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Recent component time decay must be positive in days")
    edges = tuple(np.asarray(values, dtype=float) for values in edges)
    if len(edges) != 3 or any(
        boundary.shape != (axis.shape[1] + 1,) or not np.isfinite(boundary).all()
        or np.any(np.diff(boundary) <= 0)
        for boundary, axis in zip(edges, axes, strict=True)
    ):
        raise ValueError("Edge arrays must match the three component grid axes")
    low, high = (np.asarray(values, dtype=float) for values in energy_by_mark)
    if (low.ndim != 1 or high.ndim != 1 or low.size == 0 or high.size == 0
            or not np.isfinite(low).all() or not np.isfinite(high).all()
            or np.any((low < 0) | (low >= C_D_THRESHOLD_J))
            or np.any(high < C_D_THRESHOLD_J)):
        raise ValueError("Empirical energy pools must match raw-J low and high marks")

    multiplier = 1 if shape is None else rng.gamma(shape=shape, scale=1 / shape)
    size = rng.poisson(mu_all * multiplier)
    simulated = np.empty(size, dtype=CATALOG_DTYPE)
    if size == 0:
        return simulated
    mixture_ids = rng.choice(len(weights), size=size, p=weights)
    for index in np.unique(mixture_ids):
        selected = mixture_ids == index
        for axis, boundaries, field in zip(axes, edges, "xyz", strict=True):
            cells = rng.choice(axis.shape[1], size=int(selected.sum()), p=axis[index])
            simulated[f"i{field}"][selected] = cells
            simulated[f"{field}_m"][selected] = rng.uniform(boundaries[cells], boundaries[cells + 1])
    u = rng.random(size)
    recent = mixture_ids != 0
    u[recent] = -tau * np.log1p(u[recent] * np.expm1(-1 / tau))
    simulated["offset_day"] = np.minimum(u, np.nextafter(1.0, 0.0))
    high_energy = rng.random(size) < mark_probability[simulated["ix"], simulated["iz"]]
    simulated["high"] = high_energy
    for mark, pool in ((False, low), (True, high)):
        selected = high_energy == mark
        simulated["energy_j"][selected] = rng.choice(pool, size=int(selected.sum()))
    return simulated[np.argsort(simulated["offset_day"], kind="stable")]
