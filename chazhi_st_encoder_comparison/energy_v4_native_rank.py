"""Exact event ranks and physical-budget scores for the native uniform XYZ grid."""

from __future__ import annotations

import numpy as np

from spatial_metrics import density_nll


BUDGETS = (0.01, 0.025, 0.05, 0.10)
TIE_BLOCK = 1 << 20
DISTANCE_BLOCK = 1 << 16


def _event_ranks(flat, indices):
    ranks = {}
    for i in np.unique(indices):
        value = flat[i]
        ranks[i] = 1 + np.count_nonzero(flat > value) + np.count_nonzero(flat[:i] == value)
    return np.array([ranks[i] for i in indices], dtype=np.int64)


def _top_prefix(flat, size):
    """Select the exact density prefix, preferring smaller flat indices at ties."""
    cut = len(flat) - size
    threshold = np.partition(flat, cut)[cut]
    higher = np.flatnonzero(flat > threshold)
    selected = np.empty(size, dtype=np.intp)
    used = len(higher)
    selected[:used] = higher
    for start in range(0, len(flat), TIE_BLOCK):
        if used == size:
            break
        tied = np.flatnonzero(flat[start:start + TIE_BLOCK] == threshold)[:size - used]
        selected[used:used + len(tied)] = start + tied
        used += len(tied)
    if used != size:
        raise ValueError("Partition did not find the full physical-budget prefix")
    return selected[np.lexsort((selected, -flat[selected]))]


def _extend_distances(grid, points, missing, selected, nearest_sq):
    for start in range(0, len(selected), DISTANCE_BLOCK):
        indices = np.unravel_index(selected[start:start + DISTANCE_BLOCK], grid.shape)
        lower = [edge[index] for edge, index in zip(grid.edges, indices, strict=True)]
        upper = [edge[index + 1] for edge, index in zip(grid.edges, indices, strict=True)]
        for event in missing:
            squared = np.zeros(len(indices[0]), dtype=np.float64)
            for coordinate, lo, hi in zip(points[event], lower, upper, strict=True):
                gap = np.maximum(np.maximum(lo - coordinate, coordinate - hi), 0.0)
                squared += gap * gap
            nearest_sq[event] = min(nearest_sq[event], float(squared.min()))


def score_uniform_mass(mass, points_zyx, grid):
    """Score one date and return one-based global `density_rank` for each event.

    Uniform integer cell volume keeps exact cumulative volume and strict
    budget floors equivalent to Grid.score. The field is never sorted in full.
    """
    measure = float(grid.volume.flat[0])
    if (not measure.is_integer() or measure < 1 or grid.total_volume != measure * np.prod(grid.shape)
            or grid.total_volume > 2**53
            or any(not np.all(np.diff(edge) == edge[1] - edge[0]) for edge in grid.edges)):
        raise ValueError("Expected a grid with uniform integer physical voxel volumes")
    mass = np.asarray(mass)
    if (mass.shape != grid.shape or np.min(mass) < 0
            or not np.isclose(mass.sum(dtype=np.float64), 1., rtol=0, atol=1e-6)):
        raise ValueError(f"Expected normalized nonnegative mass on grid {grid.shape}")
    flat = mass.ravel()
    points = np.asarray(points_zyx, dtype=np.float64)
    if points.shape == (0,):
        points = points.reshape(0, 3)
    cells = grid.indices(points)
    event_indices = np.ravel_multi_index(cells.T, grid.shape)
    # FP32 ordering is preserved by the float64 density division. For FP64
    # inputs divide first, since adjacent mass values can round to a tie.
    ordering_values = flat if flat.dtype.itemsize <= 4 else flat.astype(np.float64, copy=False) / measure
    ranks = _event_ranks(ordering_values, event_indices)
    result = {"density_nll": density_nll(flat[event_indices], measure), "density_rank": ranks}

    counts = [int(fraction * grid.total_volume // measure) for fraction in BUDGETS]
    needed = max((count for count in counts if np.any(ranks > count)), default=0)
    order = _top_prefix(ordering_values, needed) if needed else np.empty(0, dtype=np.intp)
    nearest_sq = np.full(len(points), np.inf, dtype=np.float64)
    previous = 0
    for budget, count in zip(BUDGETS, counts, strict=True):
        hit = ranks <= count
        if count > previous and not hit.all():
            _extend_distances(grid, points, np.flatnonzero(~hit), order[previous:count], nearest_sq)
        suffix = f"{100 * budget:g}"
        result[f"hit_{suffix}"] = hit
        result[f"distance_{suffix}_m"] = np.where(hit, 0.0, np.sqrt(nearest_sq)) if count else np.full(len(points), np.nan)
        previous = count
    return result
