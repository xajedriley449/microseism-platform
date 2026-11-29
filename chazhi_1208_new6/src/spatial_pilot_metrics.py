"""Conditional location scores on the equal-cell 1208 pilot grid."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


VIEW_AXES = {
    "XYZ": (0, 1, 2),
    "XY": (1, 2),
    "XZ": (0, 2),
    "YZ": (0, 1),
}
DEFAULT_BUDGETS = (0.05, 0.10)
HISTORY_UNIFORM_FLOOR = 1e-4


def _indices_zyx(indices, shape_zyx):
    indices = np.asarray(indices)
    if indices.size == 0:
        return np.empty((0, 3), dtype=np.intp)
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("indices must be an [N, 3] array in ZYX order")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("voxel indices must be integers")
    if np.any(indices < 0) or np.any(indices >= shape_zyx):
        raise ValueError("voxel indices are outside the scoring grid")
    return indices.astype(np.intp, copy=False)


def raw_history_log_mass(history_zyx, *, shape_zyx, floor=HISTORY_UNIFORM_FLOOR):
    """Log mass for raw AB or CD events from the previous nine days.

    Supply the chosen energy group only. The selected group's empirical
    histogram carries mass 1-floor, and a uniform volume prior carries floor.
    An empty history gives a uniform field. Repeated voxels retain all events.
    """
    shape = tuple(shape_zyx)
    if len(shape) != 3 or any(
        not isinstance(n, (int, np.integer)) or n <= 0 for n in shape
    ):
        raise ValueError("shape_zyx must contain three positive integer sizes")
    if not np.isfinite(floor) or not 0 <= floor <= 1:
        raise ValueError("floor must be between zero and one")
    indices = _indices_zyx(history_zyx, shape)
    cells = math.prod(shape)
    if not len(indices):
        return np.full(shape, -math.log(cells), dtype=np.float32)
    mass = np.full(cells, floor / cells, dtype=np.float32)
    keys = np.ravel_multi_index(indices.T, shape)
    keys, counts = np.unique(keys, return_counts=True)
    mass[keys] += (1.0 - floor) * counts / len(indices)
    with np.errstate(divide="ignore"):
        np.log(mass, out=mass)
    return mass.reshape(shape)


def _add_first_ties(selected, scores, threshold, needed):
    # A uniform field can have millions of ties. Work in flat-index order
    # without materializing the complete list of tied indices.
    chunk_size = 262_144
    for start in range(0, scores.size, chunk_size):
        chunk = scores[start : start + chunk_size]
        ties = np.flatnonzero(chunk == threshold)[:needed]
        selected[start + ties] = True
        needed -= len(ties)
        if not needed:
            return
    raise RuntimeError("could not fill the selected physical-measure budget")


def _top_budget_masks(scores, budgets):
    flat = np.ravel(scores)
    counts = {budget: math.floor(flat.size * budget) for budget in budgets}
    split_at = sorted({flat.size - n for n in counts.values() if 0 < n < flat.size})
    cutoff = {}
    if split_at:
        partitioned = np.partition(flat, split_at)
        cutoff = {i: partitioned[i] for i in split_at}
        del partitioned

    masks = {}
    for budget, count in counts.items():
        if count == flat.size:
            selected = np.ones(flat.size, dtype=bool)
        elif count == 0:
            selected = np.zeros(flat.size, dtype=bool)
        else:
            threshold = cutoff[flat.size - count]
            selected = flat > threshold
            needed = count - np.count_nonzero(selected)
            _add_first_ties(selected, flat, threshold, needed)
        masks[budget] = selected.reshape(scores.shape)
    return masks


def _view_scores(log_mass, log_normalized):
    peak = float(np.max(log_mass))
    if not np.isfinite(peak):
        raise ValueError("log mass contains NaN, +inf, or no finite values")
    relative = np.subtract(log_mass, peak, dtype=np.float64)
    np.exp(relative, out=relative)
    total = float(relative.sum(dtype=np.float64))
    log_total = peak + math.log(total)
    if log_normalized and abs(log_total) > 1e-4:
        raise ValueError(f"log mass must have unit total probability, got log total {log_total}")

    # XYZ can use the original scores for both ranking and event lookup.
    yield "XYZ", log_mass, log_total
    for view, collapsed_axis in (("XY", 0), ("XZ", 1), ("YZ", 2)):
        mass = relative.sum(axis=collapsed_axis, dtype=np.float64)
        if np.any(mass < np.finfo(np.float64).tiny):
            # A projected cell can be very small relative to the global peak.
            # Retain its log probability in that case, including genuine -inf.
            with np.errstate(under="ignore"):
                scores = np.logaddexp.reduce(log_mass, axis=collapsed_axis, dtype=np.float64)
            yield view, scores, log_total
        else:
            np.log(mass, out=mass)
            yield view, mass, math.log(total)


def _distance_to_mask(points, indices, mask, origin, cell_m):
    """Exact point-to-union distance using the closed boxes of selected cells."""
    hits = mask[tuple(indices.T)]
    distances = np.zeros(len(points), dtype=np.float64)
    if np.all(hits):
        return hits, distances
    chosen = np.nonzero(mask)
    if not chosen[0].size:
        distances.fill(np.nan)
        return hits, distances

    half_cell = cell_m / 2
    centers = [o + (i + 0.5) * cell_m for o, i in zip(origin, chosen)]
    squared = np.empty(chosen[0].size, dtype=np.float64)
    gap = np.empty_like(squared)
    for row in np.flatnonzero(~hits):
        squared.fill(0)
        for center, point in zip(centers, points[row]):
            np.subtract(center, point, out=gap)
            np.abs(gap, out=gap)
            np.subtract(gap, half_cell, out=gap)
            np.maximum(gap, 0.0, out=gap)
            np.square(gap, out=gap)
            squared += gap
        distances[row] = math.sqrt(float(squared.min()))
    return hits, distances


def _budget_columns(budget):
    percent = format(budget * 100, ".12g").replace(".", "_")
    return f"hit_{percent}", f"distance_{percent}_m"


def evaluate_log_mass(
    log_mass_zyx,
    target_xyz,
    target_zyx,
    event_ids,
    *,
    origin_xyz,
    cell_m=5.0,
    budgets=DEFAULT_BUDGETS,
    log_normalized=True,
    return_masks=False,
):
    """Score one conditional field in XYZ and its XY, XZ and YZ marginals.

    The origin is the lower grid corner in XYZ order, in metres. Target
    coordinates are continuous XYZ values and target indices are integer ZYX.
    Hit means the event voxel is selected. Distance is to the closed selected
    boxes, so hits have distance zero and an unselected event on a shared
    boundary can also have distance zero. NLL uses density per m² or m³.

    Returns event/view dictionaries. With return_masks, also returns a
    dictionary of boolean masks indexed by view and budget. Adding split,
    seed, date and arm to row dictionaries enables paired reporting.
    """
    field = np.asarray(log_mass_zyx)
    if field.ndim != 3 or not field.size or not np.issubdtype(field.dtype, np.floating):
        raise ValueError("log mass must be a nonempty floating-point ZYX array")
    origin = np.asarray(origin_xyz, dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("origin_xyz must be three finite coordinates")
    if not np.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive and finite")
    budgets = tuple(float(b) for b in budgets)
    if not budgets or len(set(budgets)) != len(budgets) or any(
        not 0 < b <= 1 for b in budgets
    ):
        raise ValueError("budgets must be distinct fractions in (0, 1]")

    points_xyz = np.asarray(target_xyz, dtype=np.float64)
    if not points_xyz.size:
        points_xyz = points_xyz.reshape(0, 3)
    indices = _indices_zyx(target_zyx, field.shape)
    ids = list(event_ids)
    if points_xyz.shape != (len(indices), 3) or len(ids) != len(indices):
        raise ValueError("coordinates, indices and event IDs must match")
    if len(set(ids)) != len(ids) or not np.all(np.isfinite(points_xyz)):
        raise ValueError("event IDs must be unique and coordinates must be finite")
    grid_shape = np.asarray(field.shape)
    points = points_xyz[:, ::-1]
    relative = (points - origin[::-1]) / cell_m
    if np.any(relative < 0) or np.any(relative > grid_shape):
        raise ValueError("target coordinates are outside the scoring grid")
    expected = np.minimum(np.floor(relative).astype(np.intp), grid_shape - 1)
    if not np.array_equal(indices, expected):
        raise ValueError("target indices disagree with continuous coordinates")
    if not ids and not return_masks:
        return []

    rows = []
    all_masks = {}
    for view, scores, log_total in _view_scores(field, log_normalized):
        axes = VIEW_AXES[view]
        view_indices = indices[:, axes]
        view_points = points[:, axes]
        view_origin = origin[::-1][list(axes)]
        log_measure = len(axes) * math.log(cell_m)
        nll = log_total - scores[tuple(view_indices.T)].astype(np.float64) + log_measure
        subrows = [
            dict(event_id=id_, view=view, density_nll=float(value))
            for id_, value in zip(ids, nll)
        ]
        masks = _top_budget_masks(scores, budgets)
        for budget, mask in masks.items():
            hits, distances = _distance_to_mask(
                view_points, view_indices, mask, view_origin, cell_m
            )
            hit_key, distance_key = _budget_columns(budget)
            for row, hit, distance in zip(subrows, hits, distances):
                row[hit_key] = bool(hit)
                row[distance_key] = float(distance)
        rows.extend(subrows)
        if return_masks:
            all_masks[view] = masks
    return (rows, all_masks) if return_masks else rows


def _metric_columns(row):
    return [
        name
        for name in row
        if name == "density_nll" or name.startswith(("hit_", "distance_"))
    ]


def summarize_metrics(rows, *, group_by=("split", "arm", "seed", "view")):
    """Average event metrics within the requested grouping."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_by)].append(row)
    output = []
    for key, group in groups.items():
        metrics = {m: float(np.mean([r[m] for r in group])) for m in _metric_columns(group[0])}
        output.append({**dict(zip(group_by, key)), "events": len(group), **metrics})
    return output


def paired_deltas(
    rows,
    left_arm,
    right_arm,
    *,
    group_by=("split", "view"),
    pair_keys=("event_id", "seed"),
    bootstrap_reps=0,
    bootstrap_seed=42,
):
    """Report left-minus-right differences for matching events and seeds.

    With bootstrap_reps, resample months of paired events using their date
    column. Seeds for the same event are averaged before the month resampling.
    """
    groups = defaultdict(lambda: (dict(), dict()))
    arms = {left_arm: 0, right_arm: 1}
    if left_arm == right_arm or bootstrap_reps < 0 or "event_id" not in pair_keys:
        raise ValueError("arms must differ and pair_keys must include event_id")
    for row in rows:
        if row["arm"] not in arms:
            continue
        group = groups[tuple(row[k] for k in group_by)][arms[row["arm"]]]
        key = tuple(row[k] for k in pair_keys)
        if key in group:
            raise ValueError(f"duplicate event pairing key {key}")
        group[key] = row

    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for label, (left, right) in groups.items():
        if left.keys() != right.keys():
            raise ValueError(f"unmatched event or seed between arms in {label}")
        metrics = _metric_columns(next(iter(left.values())))
        by_event = defaultdict(list)
        for key, row in left.items():
            other = right[key]
            if bootstrap_reps and row["date"] != other["date"]:
                raise ValueError(f"paired event dates differ for {key}")
            event = (row["event_id"], str(row["date"])[:7] if bootstrap_reps else "")
            by_event[event].append([float(row[m]) - float(other[m]) for m in metrics])
        differences = np.asarray([np.mean(values, axis=0) for values in by_event.values()])
        result = {
            **dict(zip(group_by, label)),
            "left_arm": left_arm,
            "right_arm": right_arm,
            "events": len(by_event),
            "pairs": len(left),
            **{f"delta_{m}": float(d) for m, d in zip(metrics, differences.mean(axis=0))},
        }
        if bootstrap_reps:
            months = sorted({month for _, month in by_event})
            month_indices = np.asarray([months.index(month) for _, month in by_event])
            counts = np.bincount(month_indices)
            sums = np.zeros((len(months), len(metrics)), dtype=np.float64)
            np.add.at(sums, month_indices, differences)
            draws = rng.integers(len(months), size=(bootstrap_reps, len(months)))
            samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
            bounds = np.quantile(samples, (0.025, 0.975), axis=0)
            result["months"] = len(months)
            for index, metric in enumerate(metrics):
                result[f"delta_{metric}_ci95_low"] = float(bounds[0, index])
                result[f"delta_{metric}_ci95_high"] = float(bounds[1, index])
        output.append(result)
    return output
