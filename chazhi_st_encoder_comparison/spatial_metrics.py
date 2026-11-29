"""Physical-volume XYZ scoring and historical KDE on nested ZYX grids."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


DEFAULT_BUDGETS = (0.05, 0.10)
FUSION_WEIGHTS = tuple(i / 20 for i in range(21))


class Grid:
    """A physical grid whose probability arrays and coordinates use Z, Y, X order."""

    def __init__(self, edges_zyx):
        self.edges = tuple(np.array(edge, dtype=np.float64, copy=True) for edge in edges_zyx)
        if len(self.edges) != 3 or any(
            edge.ndim != 1 or len(edge) < 2 or not np.isfinite(edge).all()
            or np.any(np.diff(edge) <= 0) for edge in self.edges
        ):
            raise ValueError("Grid requires three finite, increasing edge arrays in ZYX order")
        dz, dy, dx = (np.diff(edge) for edge in self.edges)
        self.shape = (len(dz), len(dy), len(dx))
        self.volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
        self.total_volume = float(self.volume.sum())
        for edge in self.edges:
            edge.flags.writeable = False
        self.volume.flags.writeable = False

    def indices(self, points_zyx):
        """Map each point to a cell, including the maximum edge in the last cell."""
        points = _points(points_zyx)
        indices = np.empty(points.shape, dtype=np.intp)
        for axis, edge in enumerate(self.edges):
            values = points[:, axis]
            if np.any((values < edge[0]) | (values > edge[-1])):
                raise ValueError(f"Point lies outside grid axis {axis}")
            indices[:, axis] = np.minimum(
                np.searchsorted(edge, values, side="right") - 1, len(edge) - 2
            )
        return indices

    def coarsen_mass(self, fine_mass, fine_grid):
        """Sum fine cell probabilities into a common, exactly nested grid."""
        coarse = np.asarray(fine_mass, dtype=np.float64)
        if coarse.shape != fine_grid.shape:
            raise ValueError(f"Probability shape {coarse.shape} does not match fine grid {fine_grid.shape}")
        for axis, (edge, fine_edge) in enumerate(zip(self.edges, fine_grid.edges, strict=True)):
            cuts = np.searchsorted(fine_edge, edge)
            if (edge[0] != fine_edge[0] or edge[-1] != fine_edge[-1]
                    or np.any(cuts == len(fine_edge)) or not np.array_equal(fine_edge[cuts], edge)):
                raise ValueError(f"Coarse and fine grids do not share nested edges on grid axis {axis}")
            coarse = np.add.reduceat(coarse, cuts[:-1], axis=axis)
        return coarse

    def score(self, mass, points_zyx, budgets=DEFAULT_BUDGETS):
        """Return per-event scores using the largest density-ranked prefix within each budget."""
        p = np.asarray(mass, dtype=np.float64)
        if (p.shape != self.shape or not np.isfinite(p).all() or np.any(p < 0)
                or not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-6)):
            raise ValueError(f"Expected normalized nonnegative mass on grid {self.shape}")
        points = _points(points_zyx)
        indices = self.indices(points)
        event_cells = tuple(indices.T)
        result = {"density_nll": density_nll(p[event_cells], self.volume[event_cells])}
        budgets = tuple(budgets)
        if not budgets:
            return result
        order = np.argsort(-(p / self.volume).ravel(), kind="stable")
        cumulative_volume = np.cumsum(self.volume.ravel()[order])
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        event_ranks = rank[np.ravel_multi_index(event_cells, self.shape)]
        for fraction in budgets:
            if not 0 < fraction <= 1:
                raise ValueError("Volume budgets must be in (0, 1]")
            selected = np.searchsorted(cumulative_volume, fraction * self.total_volume, side="right")
            if fraction == 1:
                selected = order.size
            hit = event_ranks < selected
            distance = np.zeros(len(points), dtype=np.float64)
            if selected == 0:
                distance.fill(np.nan)
            elif not hit.all():
                cells = np.unravel_index(order[:selected], self.shape)
                lo = np.stack([edge[cell] for edge, cell in zip(self.edges, cells, strict=True)], axis=1)
                hi = np.stack([edge[cell + 1] for edge, cell in zip(self.edges, cells, strict=True)], axis=1)
                for event in np.flatnonzero(~hit):
                    separation = np.maximum(np.maximum(lo - points[event], points[event] - hi), 0)
                    distance[event] = np.sqrt(np.square(separation).sum(axis=1).min())
            label = f"{fraction * 100:g}"
            result[f"hit_{label}"] = hit
            result[f"distance_{label}_m"] = distance
        return result


def _points(points_zyx):
    points = np.asarray(points_zyx, dtype=np.float64)
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Points must be a finite (events, 3) array in ZYX order")
    return points


def density_nll(cell_mass, cell_volume):
    """Negative log probability density expressed per cubic metre."""
    return -np.log(np.maximum(np.asarray(cell_mass, dtype=np.float64) / cell_volume, 1e-300))


def _kernel_axes(grid, points, sigma_xy, sigma_z, background):
    sigmas = (sigma_z, sigma_xy, sigma_xy)
    if not np.isfinite(sigmas).all() or min(sigmas) <= 0:
        raise ValueError("KDE bandwidths must be finite and positive")
    if not 0 <= background <= 1:
        raise ValueError("Uniform background weight must be in [0, 1]")
    masses = []
    for axis, (edge, sigma) in enumerate(zip(grid.edges, sigmas, strict=True)):
        delta = (edge[None, :] - points[:, axis, None]) / sigma
        lo, hi = delta[:, :-1], delta[:, 1:]
        # Evaluate intervals on the positive side using the Gaussian survival function.
        masses.append(np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo)))
    return tuple(masses)


def _kernel_total(masses):
    return float(np.prod([axis.sum(axis=1) for axis in masses], axis=0).sum())


def kde_mass(grid, history_zyx, sigma_xy=40.0, sigma_z=80.0, background=1e-4):
    """Equal-event Gaussian mixture, integrated over cells and normalized on the domain."""
    points = _points(history_zyx)
    grid.indices(points)
    z, y, x = axes = _kernel_axes(grid, points, sigma_xy, sigma_z, background)
    uniform = grid.volume / grid.total_volume
    if not len(points):
        return uniform
    by_z = np.zeros((grid.shape[0], grid.shape[1] * grid.shape[2]), dtype=np.float64)
    for begin in range(0, len(points), 64):
        chunk = slice(begin, begin + 64)
        xy = (y[chunk, :, None] * x[chunk, None, :]).reshape(len(z[chunk]), -1)
        by_z += z[chunk].T @ xy
    return (1.0 - background) * by_z.reshape(grid.shape) / _kernel_total(axes) + background * uniform


def kde_event_mass(grid, history_zyx, target_indices_zyx, sigma_xy=40.0, sigma_z=80.0,
                   background=1e-4):
    """Compute integrated KDE mass for target cells without materializing the whole grid."""
    points = _points(history_zyx)
    grid.indices(points)
    indices = np.asarray(target_indices_zyx)
    if (indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= grid.shape)):
        raise ValueError("Target indices must be an in-grid (events, 3) integer array in ZYX order")
    axes = _kernel_axes(grid, points, sigma_xy, sigma_z, background)
    uniform = grid.volume[tuple(indices.T)] / grid.total_volume
    if not len(points):
        return uniform
    events = np.prod([axis[:, indices[:, d]] for d, axis in enumerate(axes)], axis=0)
    return (1.0 - background) * events.sum(axis=0) / _kernel_total(axes) + background * uniform


def mix_mass(kde, xyz, xyz_weight):
    """Linearly mix KDE and XYZ neural-field probability masses cell by cell."""
    if not 0 <= xyz_weight <= 1 or np.shape(kde) != np.shape(xyz):
        raise ValueError("Fusion requires matched fields and a neural-field weight in [0, 1]")
    return (1 - xyz_weight) * np.asarray(kde) + xyz_weight * np.asarray(xyz)


def select_fusion_weight(kde_nll, xyz_nll, weights=FUSION_WEIGHTS):
    """Select the neural-field weight by paired, event-weighted validation density NLL."""
    kde = np.asarray(kde_nll, dtype=np.float64)
    xyz = np.asarray(xyz_nll, dtype=np.float64)
    if kde.shape != xyz.shape or not kde.size or not np.isfinite(kde).all() or not np.isfinite(xyz).all():
        raise ValueError("Fusion selection requires aligned, nonempty, finite validation event scores")
    scores = {}
    for weight in weights:
        if weight == 0:
            scores[weight] = float(kde.mean())
        elif weight == 1:
            scores[weight] = float(xyz.mean())
        elif 0 < weight < 1:
            mixed = np.logaddexp(np.log1p(-weight) - kde, np.log(weight) - xyz)
            scores[weight] = -float(mixed.mean())
        else:
            raise ValueError("Fusion weights must be in [0, 1]")
    return min(scores, key=lambda weight: (scores[weight], weight)), scores


def paired_monthly_interval(dates, deltas, calendar_months, n_resamples=5000, seed=20261121):
    """Return a 95% percentile interval for event-weighted paired differences.

    Each draw resamples the complete calendar window with replacement in month blocks.
    Months without events are eligible. Draws containing only empty months have no mean.
    """
    event_months = np.asarray(dates, dtype="datetime64[M]")
    differences = np.asarray(deltas, dtype=np.float64)
    window = np.asarray(calendar_months, dtype="datetime64[M]")
    if (event_months.ndim != 1 or event_months.shape != differences.shape or not differences.size
            or np.isnat(event_months).any() or not np.isfinite(differences).all()):
        raise ValueError("The paired bootstrap requires one finite difference per dated event")
    if (window.ndim != 1 or not window.size or np.isnat(window).any()
            or np.any(np.diff(window) != np.timedelta64(1, "M"))):
        raise ValueError("Provide all calendar months of the evaluation window in order")
    if (event_months.min() < window[0] or event_months.max() > window[-1]
            or n_resamples <= 0):
        raise ValueError("All events must lie in the supplied calendar and resamples must be positive")
    month_index = np.searchsorted(window, event_months)
    counts = np.bincount(month_index, minlength=len(window))
    sums = np.bincount(month_index, weights=differences, minlength=len(window))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(window), size=(n_resamples, len(window)))
    sizes = counts[draws].sum(axis=1)
    valid = sizes > 0
    if not valid.any():
        raise ValueError("No resampled window contained a paired event")
    means = sums[draws[valid]].sum(axis=1) / sizes[valid]
    return tuple(float(value) for value in np.quantile(means, (0.025, 0.975)))
