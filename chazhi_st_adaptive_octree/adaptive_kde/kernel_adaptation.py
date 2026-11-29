"""Study-local bandwidth controls for the frozen Gaussian mixture."""

from dataclasses import replace

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


MIN_SCALE = 2.0 / 3.0
MAX_SCALE = 1.5


def _bandwidths(bandwidth_xyz):
    widths = np.asarray(bandwidth_xyz, dtype=float)
    if widths.shape != (3,) or not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError("Expected three finite positive bandwidths")
    return widths


def scales_from_history(xyz, weights, bandwidth_xyz, alpha):
    """Return one clipped sample-point bandwidth multiplier per historical event.

    Use a Gaussian pilot at each observed location, excluding the event itself
    and renormalizing the remaining weights. The pilot's global Gaussian
    constant cancels from the weighted geometric-mean density ratio. Only the
    resulting forecast components, not the relative pilot, are truncated and
    normalized over the mine domain.
    """
    points = np.asarray(xyz, dtype=float)
    weights = np.asarray(weights, dtype=float)
    widths = _bandwidths(bandwidth_xyz)
    if weights.ndim != 1 or points.shape != (len(weights), 3):
        raise ValueError("Expected XYZ locations and one weight per historical event")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Expected finite historical locations and nonnegative weights")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("The adaptation exponent must be finite and nonnegative")

    scales = np.ones(len(weights), dtype=float)
    positive = weights > 0
    if alpha == 0 or np.count_nonzero(positive) < 2:
        return scales

    normalized_points = (points - points[0]) / widths
    log_terms = cdist(normalized_points, normalized_points[positive], metric="sqeuclidean")
    log_terms *= -0.5
    normalized_weights = weights[positive] / weights[positive].max()
    log_weights = np.log(weights[positive])
    log_terms += log_weights
    weighted_indices = np.flatnonzero(positive)
    columns = np.arange(len(weighted_indices))
    log_terms[weighted_indices, columns] = -np.inf

    # Keep denominators in log space even if the excluded event carries most
    # of the weight. A common weight factor cancels only after normalization.
    log_pilot = logsumexp(log_terms, axis=1)
    prefix = np.logaddexp.accumulate(log_weights)
    suffix = np.logaddexp.accumulate(log_weights[::-1])[::-1]
    log_denominator = np.full(len(weights), logsumexp(log_weights))
    log_denominator[weighted_indices] = np.logaddexp(np.r_[-np.inf, prefix[:-1]], np.r_[suffix[1:], -np.inf])
    log_pilot -= log_denominator
    if not np.all(np.isfinite(log_pilot)):
        return scales

    log_geomean = np.average(log_pilot[positive], weights=normalized_weights)
    log_scale = alpha * (log_geomean - log_pilot)
    return np.exp(np.clip(log_scale, np.log(MIN_SCALE), np.log(MAX_SCALE)))


def rescale_frozen(forecast, site, bandwidth_xyz, scales):
    """Adapt recent spatial kernels, leaving their mass, prior and mark fixed."""
    widths = _bandwidths(bandwidth_xyz)
    base = forecast.base
    source_indices = base.source_indices[1:]
    scales = np.asarray(scales, dtype=float)
    if scales.ndim == 0:
        scales = np.full(len(source_indices), scales.item())
    if scales.shape != (len(source_indices),) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("Expected one finite positive scalar per history kernel")
    if np.all(scales == 1):
        return forecast

    # Use the original v4/v3 bin-integrated Gaussian, including physical edge
    # cells and per-axis domain normalization. The saved prior stays in row 0.
    from spatial import axis_mass

    centers = site.xyz[source_indices]
    axes = []
    for k, (grid, original_mass) in enumerate(zip(site.edges, (base.x, base.y, base.z), strict=True)):
        shaped_width = (widths[k] * scales)[:, None]
        adjusted_mass = axis_mass(grid, centers[:, k], shaped_width)
        axes.append(np.vstack((original_mass[0], adjusted_mass)))

    scaled = replace(base, x=axes[0], y=axes[1], z=axes[2])
    if forecast.h_xz is None:
        return replace(forecast, base=scaled)
    normalizer = scaled.integrate_xz(forecast.h_xz)
    if not 0 < normalizer < 1:
        raise ValueError("Expected a nondegenerate dynamic high-energy probability")
    return replace(forecast, base=scaled, normalizer=normalizer)
