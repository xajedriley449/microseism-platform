"""Split and refit local plane patches whose historical support crosses a vertical gap."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from geometry_features import PlanePatch, _coordinates, _pca, _plane_patches


GAP_M = 20.
MIN_GROUP = 5
MIN_SHARE = .15


@dataclass(frozen=True)
class LocalPatch:
    patch: PlanePatch
    z_min: float = -np.inf
    z_max: float = np.inf


def split_elevation(z):
    """Return the two observed edges of the widest well-supported elevation gap."""
    min_group = max(MIN_GROUP, ceil(MIN_SHARE * len(z)))
    if len(z) < 2 * min_group:
        return None
    sorted_z = np.sort(z)
    gaps = np.diff(sorted_z)[min_group - 1:len(z) - min_group]
    local = int(np.argmax(gaps))
    if gaps[local] < GAP_M:
        return None
    edge = local + min_group - 1
    return sorted_z[edge], sorted_z[edge + 1]


def enough_support(points, ages):
    return len(points) >= 8 and len(np.unique(ages)) >= 3


def refit_side(points, ages, bandwidth):
    """Apply the archive's local PCA acceptance criteria to one gap-separated group."""
    if not enough_support(points, ages):
        return None
    center, values, basis = _pca(points)
    residual = (points - center) @ basis[:, 0]
    residual -= np.median(residual)
    keep = np.abs(residual) <= max(1.0, 3.5 * np.median(np.abs(residual)))
    if not keep.all() and enough_support(points[keep], ages[keep]):
        points, ages = points[keep], ages[keep]
        center, values, basis = _pca(points)

    normal, short, long = values
    if short < (.10 * bandwidth) ** 2 or normal > .25 * short or short < .20 * long:
        return None
    strength = ((short - normal) / long) * min(1., len(points) / 20.) * np.exp(-ages.min() / 90.)
    scales = np.clip(2. * np.sqrt(values), .20 * bandwidth, bandwidth)
    scales[0] = np.clip(2. * np.sqrt(normal), .07 * bandwidth, .27 * bandwidth)
    return PlanePatch(center, basis, scales, float(strength))


def fit_refined_patches(points, ages, bandwidth, mode, diagnostics=None):
    supporters = []
    originals = _plane_patches(points, ages, bandwidth, support_audit=supporters)
    patches = []
    flagged, refitted = 0, 0
    for patch, support in zip(originals, supporters, strict=True):
        members = points[support]
        gap = split_elevation(members[:, 2])
        if gap is None:
            patches.append(LocalPatch(patch))
            continue

        flagged += 1
        if mode == "drop":
            continue
        low, high = gap
        below, above = members[:, 2] <= low, members[:, 2] >= high
        lower = refit_side(members[below], ages[support[below]], bandwidth)
        upper = refit_side(members[above], ages[support[above]], bandwidth)
        # Leave the central half of the unsupported vertical interval untouched.
        quarter_gap = .25 * (high - low)
        if lower is not None:
            patches.append(LocalPatch(lower, z_max=low + min(quarter_gap, lower.scales[0])))
            refitted += 1
        if upper is not None:
            patches.append(LocalPatch(upper, z_min=high - min(quarter_gap, upper.scales[0])))
            refitted += 1
    if diagnostics is not None:
        diagnostics.update(original_patches=len(originals), split_patches=flagged,
                           intact_patches=len(originals) - flagged, refitted_patches=refitted)
    return patches


def refined_planes(points, ages, query, *, bandwidth_m=60., mode="refit", query_tree=None, diagnostics=None):
    """Score one historical window on query XYZ coordinates with bounded patch kernels.

    All ages are positive whole days relative to issue time. Use ``mode='drop'``
    to remove the same flagged patches while retaining only their intact peers.
    """
    points = _coordinates(points, "points")
    query = _coordinates(query, "query")
    ages = np.asarray(ages, dtype=float)
    if (ages.shape != (len(points),) or not np.isfinite(ages).all()
            or np.any(ages < 1) or np.any(ages != np.floor(ages))):
        raise ValueError("ages must be positive whole days, one per historical row")
    if not np.isfinite(bandwidth_m) or bandwidth_m <= 0:
        raise ValueError("bandwidth_m must be finite and positive")
    if mode not in ("refit", "drop"):
        raise ValueError("mode must be 'refit' or 'drop'")
    if query_tree is not None and (query_tree.m != 3 or query_tree.n != len(query)):
        raise ValueError("query_tree must index the XYZ query array")

    patches = fit_refined_patches(points, ages, bandwidth_m, mode, diagnostics)
    field = np.zeros(len(query), dtype=np.float32)
    if not patches or not len(query):
        return field
    tree = cKDTree(query) if query_tree is None else query_tree
    for local in patches:
        patch = local.patch
        indices = np.asarray(tree.query_ball_point(patch.center, 3. * patch.scales.max()), dtype=np.intp)
        z = query[indices, 2]
        indices = indices[(z >= local.z_min) & (z <= local.z_max)]
        delta = ((query[indices] - patch.center) @ patch.basis) / patch.scales
        squared = np.sum(delta ** 2, axis=1)
        score = patch.strength * np.exp(-.5 * squared)
        score[squared > 9.] = 0.
        field[indices] = np.maximum(field[indices], score)
    return field
