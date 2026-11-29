"""Piecewise constant densities on a rectilinear voxel domain."""

from __future__ import annotations

from itertools import product
from math import prod

import numpy as np


def partition(
    shape_xyz: tuple[int, int, int],
    event_indices: np.ndarray,
    event_weights: np.ndarray,
    scheme: str,
    value: int,
    min_child_cells: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint half-open XYZ boxes and their historical weight sums."""
    shape = np.asarray(shape_xyz, dtype=np.int64)
    points = np.asarray(event_indices, dtype=np.int64)
    weights = np.asarray(event_weights, dtype=np.float64)
    if shape.shape != (3,) or np.any(shape <= 0) or value <= 0 or min_child_cells <= 0:
        raise ValueError("domain and partition parameters must be positive")
    if points.ndim != 2 or points.shape[1] != 3 or weights.shape != (len(points),):
        raise ValueError("expected XYZ cell indices and one weight per event")
    if np.any(points < 0) or np.any(points >= shape):
        raise ValueError("historical event outside domain")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("historical weights must be finite and nonnegative")
    if scheme == "regular":
        starts = [np.arange(0, size, value) for size in shape]
        low = np.stack(np.meshgrid(*starts, indexing="ij"), axis=-1).reshape(-1, 3)
        high = np.minimum(low + value, shape)
        keys = np.ravel_multi_index((points // value).T, tuple(map(len, starts)))
        sums = np.bincount(keys, weights=weights, minlength=len(low))
        return np.concatenate((low, high), axis=1), sums
    if scheme != "octree":
        raise ValueError(f"unknown partition scheme {scheme!r}")

    leaf_bounds = []
    leaf_weights = []
    pending = [(np.zeros(3, dtype=np.int64), shape, np.arange(len(points)))]

    while pending:
        low, high, members = pending.pop()
        split_axes = np.flatnonzero(high - low >= 2 * min_child_cells)
        if len(members) <= value or not len(split_axes):
            leaf_bounds.append(np.concatenate((low, high)))
            leaf_weights.append(weights[members].sum())
            continue

        middle = (low + high) // 2
        upper_bits = points[members[:, None], split_axes] >= middle[split_axes]
        child_keys = upper_bits @ (1 << np.arange(len(split_axes)))
        for sides in product((0, 1), repeat=len(split_axes)):
            child_low = low.copy()
            child_high = high.copy()
            side_mask = np.asarray(sides, dtype=bool)
            child_low[split_axes[side_mask]] = middle[split_axes[side_mask]]
            child_high[split_axes[~side_mask]] = middle[split_axes[~side_mask]]
            key = sum(side << bit for bit, side in enumerate(sides))
            pending.append((child_low, child_high, members[child_keys == key]))

    return np.asarray(leaf_bounds), np.asarray(leaf_weights)


def _prefix_volume(
    boundary: int,
    low: np.ndarray,
    high: np.ndarray,
    widths: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    shape: tuple[int, int, int],
) -> float:
    """Volume of tied boxes before a flat ZYX boundary in the original grid."""
    nx, ny, nz = shape
    z, yz_remainder = divmod(boundary, nx * ny)
    y, x = divmod(yz_remainder, nx)

    full_z = edges[2][np.clip(z, low[:, 2], high[:, 2])] - edges[2][low[:, 2]]
    volume = np.dot(widths[:, 0] * widths[:, 1], full_z)
    if z == nz:
        return float(volume)

    active = (low[:, 2] <= z) & (z < high[:, 2])
    remaining_low = low[active]
    remaining_high = high[active]
    full_y = edges[1][np.clip(y, remaining_low[:, 1], remaining_high[:, 1])]
    full_y -= edges[1][remaining_low[:, 1]]
    dz = edges[2][z + 1] - edges[2][z]
    volume += dz * np.dot(widths[active, 0], full_y)

    active_y = (remaining_low[:, 1] <= y) & (y < remaining_high[:, 1])
    next_low = remaining_low[active_y, 0]
    next_high = remaining_high[active_y, 0]
    partial_x = edges[0][np.clip(x, next_low, next_high)] - edges[0][next_low]
    dy = edges[1][y + 1] - edges[1][y]
    return float(volume + dz * dy * partial_x.sum())


def _select_in_tie(
    target_volume: float,
    low: np.ndarray,
    high: np.ndarray,
    widths: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    shape: tuple[int, int, int],
    ceil: bool,
    tolerance: float,
) -> tuple[int, float]:
    """Find the common tie cutoff by binary search over native voxel order."""
    left, right = 0, prod(shape)
    while left < right:
        middle = (left + right + (not ceil)) // 2
        volume = _prefix_volume(middle, low, high, widths, edges, shape)
        if ceil:
            if volume + tolerance >= target_volume:
                right = middle
            else:
                left = middle + 1
        elif volume <= target_volume + tolerance:
            left = middle
        else:
            right = middle - 1
    return left, _prefix_volume(left, low, high, widths, edges, shape)


def score(
    boxes: np.ndarray,
    weights: np.ndarray,
    edges_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
    target_indices: np.ndarray,
    budgets: tuple[float, ...] = (0.01, 0.025, 0.05, 0.1),
    uniform_fraction: float = 0.05,
    ceil: bool = True,
) -> dict[str, np.ndarray]:
    """Score density and the common physical-volume budgets without a dense sort."""
    bounds = np.asarray(boxes, dtype=np.int64)
    targets = np.asarray(target_indices, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    edges = tuple(np.asarray(axis, dtype=np.float64) for axis in edges_xyz)
    shape = tuple(len(axis) - 1 for axis in edges)
    if len(edges) != 3 or any(not np.all(np.diff(axis) > 0) or len(axis) < 2 for axis in edges):
        raise ValueError("three increasing voxel edge arrays are required")
    if bounds.ndim != 2 or bounds.shape[1] != 6 or weights.shape != (len(bounds),):
        raise ValueError("expected box boundaries and one weight per box")
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("expected XYZ target indices")
    if np.any(targets < 0) or np.any(targets >= shape):
        raise ValueError("target outside domain")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("box weights must be finite and nonnegative")
    if not 0 <= uniform_fraction <= 1:
        raise ValueError("uniform background fraction must be in [0, 1]")

    low, high = bounds[:, :3], bounds[:, 3:]
    if not len(bounds) or np.any(low < 0) or np.any(high > shape) or np.any(low >= high):
        raise ValueError("invalid box partition bounds")
    widths = np.column_stack([edge[high[:, k]] - edge[low[:, k]] for k, edge in enumerate(edges)])
    volumes = np.prod(widths, axis=1)
    domain_volume = prod(edge[-1] - edge[0] for edge in edges)
    if not np.isclose(volumes.sum(), domain_volume, rtol=1e-12, atol=0.0):
        raise ValueError("boxes must cover the scoring domain")
    tolerance = 16 * np.finfo(np.float64).eps * domain_volume

    weight_sum = weights.sum()
    if weight_sum:
        density = (1.0 - uniform_fraction) * (weights / weight_sum) / volumes
        density += uniform_fraction / domain_volume
    else:
        density = np.full(len(bounds), 1.0 / domain_volume)

    owners = np.empty(len(targets), dtype=np.int64)
    for i, target in enumerate(targets):
        matching = np.flatnonzero(np.all((low <= target) & (target < high), axis=1))
        if len(matching) != 1:
            raise ValueError("target must have exactly one owning box")
        owners[i] = matching[0]

    nx, ny, _ = shape
    target_flat = (targets[:, 2] * ny + targets[:, 1]) * nx + targets[:, 0]
    order = np.argsort(-density, kind="stable")
    sorted_density = density[order]
    starts = np.r_[0, np.flatnonzero(sorted_density[1:] != sorted_density[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    cumulative = np.r_[0.0, np.cumsum(np.add.reduceat(volumes[order], starts))]
    cumulative[-1] = domain_volume

    hits = np.zeros((len(targets), len(budgets)), dtype=bool)
    realized = np.empty(len(budgets), dtype=np.float64)
    for j, fraction in enumerate(budgets):
        if not 0 <= fraction <= 1:
            raise ValueError("budgets must be in [0, 1]")
        if fraction in (0, 1):
            hits[:, j] = fraction == 1
            realized[j] = fraction
            continue
        target_volume = domain_volume * fraction
        group = np.searchsorted(cumulative[1:], target_volume - tolerance, side="left")
        group = min(group, len(starts) - 1)
        first = starts[group]
        tied = order[first:ends[group]]
        cutoff, volume = _select_in_tie(
            target_volume - cumulative[group], low[tied], high[tied], widths[tied],
            edges, shape, ceil, tolerance,
        )
        boundary_density = sorted_density[first]
        higher = density[owners] > boundary_density
        tied_hits = (density[owners] == boundary_density) & (target_flat < cutoff)
        hits[:, j] = higher | tied_hits
        realized[j] = (cumulative[group] + volume) / domain_volume

    with np.errstate(divide="ignore"):
        density_nll = -np.log(density[owners])
    return {"density_nll": density_nll, "hits": hits, "realized_budgets": realized}
