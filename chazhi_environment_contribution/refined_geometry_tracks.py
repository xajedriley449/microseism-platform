"""Build a causal field from finite, supported recent motion segments."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from geometry_features import _coordinates, _trajectories


Z_JUMP_M = 20.


@dataclass(frozen=True)
class MotionSegment:
    start: np.ndarray
    end: np.ndarray
    strength: float
    days: int
    events: int
    speed_m_per_day: float


def _fit_episode(ages, centres, n_events, bandwidth_m):
    left, right = np.triu_indices(len(ages), 1)
    rates = (centres[right] - centres[left]) / (ages[right] - ages[left])[:, None]
    rate = np.median(rates, axis=0)
    intercept = np.median(centres - ages[:, None] * rate, axis=0)
    fitted = intercept + ages[:, None] * rate

    speed = float(np.linalg.norm(rate))
    displacement = speed * (ages[-1] - ages[0])
    motion_error = float(np.median(np.linalg.norm(centres - fitted, axis=1)))
    static_error = float(np.median(np.linalg.norm(centres - np.median(centres, axis=0), axis=1)))
    if displacement < .15 * bandwidth_m or speed > .25 * bandwidth_m or motion_error > .75 * static_error:
        return None

    forecast_age = max(0., ages[0] - 5.)
    support = min(1., len(ages) / 6.) * min(1., n_events / 20.)
    strength = support * np.exp(-ages[0] / 30.) / (1. + motion_error / bandwidth_m)
    return MotionSegment(fitted[0], intercept + forecast_age * rate, float(strength),
                         len(ages), n_events, speed)


def motion_segments(points, ages, bandwidth_m=60., *, audit=None):
    """Keep the latest supported motion episode within each historical DBSCAN cluster."""
    points = _coordinates(points, "points")
    ages = np.asarray(ages, dtype=float)
    if ages.shape != (len(points),) or not np.isfinite(ages).all() or (ages < 1).any() or (ages % 1).any():
        raise ValueError("ages must be positive whole days before issue")
    if not np.isfinite(bandwidth_m) or bandwidth_m <= 0:
        raise ValueError("bandwidth_m must be finite and positive")

    tracks = []
    _trajectories(points, ages, bandwidth_m, audit=tracks)
    segments, jumps = [], 0
    for track in tracks:
        discontinuities = np.flatnonzero(np.abs(np.diff(track.observed[:, 2])) >= Z_JUMP_M)
        jumps += len(discontinuities)
        stop = discontinuities[0] + 1 if len(discontinuities) else len(track.ages)
        if stop < 3:
            continue
        episode_ages = track.ages[:stop]
        episode_n = int(np.count_nonzero(ages[track.support_indices] <= episode_ages[-1]))
        if episode_n < 6:
            continue
        segment = _fit_episode(episode_ages, track.observed[:stop], episode_n, bandwidth_m)
        if segment is not None:
            segments.append(segment)
    if audit is not None:
        audit.update(original_clusters=len(tracks), original_moving=sum(fit.moving for fit in tracks),
                     elevation_breaks=jumps, moving_segments=tuple(segments))
    return segments


def refined_tracks(points, ages, query, *, bandwidth_m=60., query_tree=None, audit=None):
    """Return the largest anisotropic proximity to a finite motion segment per query."""
    query = _coordinates(query, "query")
    score = np.zeros(len(query), dtype=np.float32)
    segments = motion_segments(points, ages, bandwidth_m, audit=audit)
    if not segments or not len(query):
        return score

    tree = cKDTree(query) if query_tree is None else query_tree
    scale = bandwidth_m * np.array([.45, .45, .135])
    for segment in segments:
        vector_m = segment.end - segment.start
        radius = 3. * scale.max() + .5 * np.linalg.norm(vector_m)
        ids = np.asarray(tree.query_ball_point(segment.start + .5 * vector_m, radius), dtype=int)
        offset = (query[ids] - segment.start) / scale
        vector = vector_m / scale
        norm_sq = vector @ vector
        if norm_sq > 0:
            proportion = np.clip(np.sum(offset * vector, axis=1) / norm_sq, 0., 1.)
            offset -= proportion[:, None] * vector
        distance_sq = np.sum(offset**2, axis=1)
        values = segment.strength * np.exp(-.5 * distance_sq)
        values[distance_sq > 9.] = 0.
        score[ids] = np.maximum(score[ids], values)
    return score
