"""Exact Euclidean proximity to the bounded elliptical face of a fitted PCA patch."""

import numpy as np
from scipy.spatial import cKDTree

from geometry_features import _coordinates
from refined_geometry_planes import fit_refined_patches


def _rim_distance_squared(u, v, a, b):
    """Closest point on an ellipse for exterior points (u, v), in squared metres."""
    scale = max(a, b)
    u, v, a, b = u / scale, v / scale, a / scale, b / scale
    aa, bb = a * a, b * b
    au, bv = (a * u) ** 2, (b * v) ** 2
    lower = np.maximum(0., np.maximum(np.abs(a * u) - aa, np.abs(b * v) - bb))
    lagrange = lower.copy()
    # The constraint equation is decreasing and convex, so Newton started at
    # a lower bound stays below the root until float64 roundoff.
    for _ in range(10):
        da, db = aa + lagrange, bb + lagrange
        term_a, term_b = au / da**2, bv / db**2
        correction = (term_a + term_b - 1.) / (2. * (term_a / da + term_b / db))
        lagrange = np.maximum(lagrange + correction, 0.)

    residual = au / (aa + lagrange)**2 + bv / (bb + lagrange)**2 - 1.
    slow = np.abs(residual) > 1.e-12
    if slow.any():
        p, q = au[slow], bv[slow]
        lo = lower[slow]
        hi = np.sqrt(p + q) - min(aa, bb)
        for _ in range(45):
            mid = .5 * (lo + hi)
            too_low = p / (aa + mid)**2 + q / (bb + mid)**2 > 1.
            lo = np.where(too_low, mid, lo)
            hi = np.where(too_low, hi, mid)
        lagrange[slow] = .5 * (lo + hi)

    # x_rim = a²u / (a² + lambda); use the equivalent difference to avoid
    # near cancellation at the edge of the ellipse.
    du = u * lagrange / (aa + lagrange)
    dv = v * lagrange / (bb + lagrange)
    return (du**2 + dv**2) * scale**2


def patch_distance_squared(local_xyz, semiaxes, *, cutoff_squared=np.inf):
    """Return squared distance to a filled ellipse in normal/short/long coordinates.

    Outside points provably beyond the optional cutoff may return infinity.
    """
    normal, u, v = local_xyz.T
    a, b = semiaxes
    squared = normal**2
    radial = np.hypot(u / a, v / b)
    outside = np.flatnonzero(radial > 1.)
    if outside.size:
        projected = radial[outside]
        # The tangent at the radial boundary is a supporting line to the
        # ellipse. Its signed distance is a lower bound to the rim distance.
        tangent_norm = np.hypot(u[outside] / a**2, v[outside] / b**2)
        lower = (projected - 1.) * (projected / tangent_norm)
        trial = squared[outside] + lower**2
        close = trial <= cutoff_squared
        squared[outside[~close]] = np.inf
        indices = outside[close]
        if indices.size:
            squared[indices] += _rim_distance_squared(u[indices], v[indices], a, b)
    return squared


def metric_plane_from_patches(patches, query, query_tree=None):
    """Score the unchanged repaired patches by actual point-to-patch distance."""
    query = _coordinates(query, "query")
    if query_tree is not None and (query_tree.m != 3 or query_tree.n != len(query)):
        raise ValueError("query_tree must index the XYZ query array")
    field = np.zeros(len(query), dtype=np.float32)
    if not patches or not len(query):
        return field

    tree = cKDTree(query) if query_tree is None else query_tree
    for local in patches:
        patch = local.patch
        sigma, *semiaxes = patch.scales
        cutoff = 3. * sigma
        radius = max(semiaxes) + cutoff
        candidates = np.asarray(tree.query_ball_point(patch.center, radius), dtype=np.intp)
        elevation = query[candidates, 2]
        valid = (elevation >= local.z_min) & (elevation <= local.z_max) & (field[candidates] < patch.strength)
        candidates = candidates[valid]
        if not candidates.size:
            continue
        coordinate = (query[candidates] - patch.center) @ patch.basis
        distance = patch_distance_squared(coordinate, semiaxes, cutoff_squared=cutoff**2)
        score = patch.strength * np.exp(-.5 * distance / sigma**2)
        score[distance > cutoff**2] = 0.
        field[candidates] = np.maximum(field[candidates], score)
    return field


def metric_plane(points, ages, query, *, bandwidth_m=60., query_tree=None, diagnostics=None):
    """Fit history-only repaired patches and apply literal Euclidean proximity."""
    points = _coordinates(points, "points")
    ages = np.asarray(ages, dtype=float)
    if (ages.shape != (len(points),) or not np.isfinite(ages).all()
            or np.any(ages < 1) or np.any(ages != np.floor(ages))):
        raise ValueError("ages must be positive whole days, one per historical row")
    if not np.isfinite(bandwidth_m) or bandwidth_m <= 0:
        raise ValueError("bandwidth_m must be finite and positive")
    patches = fit_refined_patches(points, ages, bandwidth_m, "refit", diagnostics)
    return metric_plane_from_patches(patches, query, query_tree)
