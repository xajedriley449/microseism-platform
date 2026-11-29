"""Score exact Euclidean distance to recent, supported 3-D line segments."""

import numpy as np
from scipy.spatial import cKDTree

from geometry_features import _coordinates
from refined_geometry_tracks import motion_segments


def segment_distance_squared(points, start, end):
    """Return the squared Euclidean distance from each point to a closed segment."""
    delta = points - start
    direction = end - start
    squared_length = direction @ direction
    if squared_length > 0.:
        fraction = np.clip(np.einsum("ij,j->i", delta, direction) / squared_length, 0., 1.)
        delta -= fraction[:, None] * direction
    return np.einsum("ij,ij->i", delta, delta)


def metric_line_from_segments(segments, query, *, bandwidth_m=60., query_tree=None):
    """Use the strongest radial Gaussian of exact segment distances at each point."""
    query = _coordinates(query, "query")
    if not np.isfinite(bandwidth_m) or bandwidth_m <= 0.:
        raise ValueError("bandwidth_m must be finite and positive")

    score = np.zeros(len(query), dtype=np.float32)
    if not len(query) or not segments:
        return score

    tree = cKDTree(query) if query_tree is None else query_tree
    sigma = .45 * bandwidth_m
    cutoff = 3. * sigma
    for segment in segments:
        half = .5 * (segment.end - segment.start)
        candidates = tree.query_ball_point(segment.start + half, cutoff + np.linalg.norm(half))
        ids = np.asarray(candidates, dtype=np.intp)
        distance_sq = segment_distance_squared(query[ids], segment.start, segment.end)
        values = segment.strength * np.exp(-.5 * distance_sq / sigma ** 2)
        values[distance_sq > cutoff ** 2] = 0.
        score[ids] = np.maximum(score[ids], values)
    return score


def metric_line(points, ages, query, *, bandwidth_m=60., query_tree=None, diagnostics=None):
    """Fit the latest causal motion episodes and score their exact Euclidean proximity."""
    segments = motion_segments(points, ages, bandwidth_m, audit=diagnostics)
    return metric_line_from_segments(segments, query, bandwidth_m=bandwidth_m, query_tree=query_tree)
