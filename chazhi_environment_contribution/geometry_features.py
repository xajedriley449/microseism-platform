"""Build geometry covariates for one forecast date from earlier events."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


@dataclass(frozen=True)
class Trajectory:
    center: np.ndarray
    strength: float


@dataclass(frozen=True)
class TrajectoryFit:
    ages: np.ndarray
    observed: np.ndarray
    fitted: np.ndarray
    forecast_age: float
    moving: bool
    speed_m_per_day: float
    support_indices: np.ndarray


@dataclass(frozen=True)
class PlanePatch:
    center: np.ndarray
    basis: np.ndarray
    scales: np.ndarray
    strength: float


def _coordinates(values: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if points.shape == (0,):
        points = points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite [x, y, z] rows in metres")
    return points


def _trajectories(points: np.ndarray, ages: np.ndarray, bandwidth: float, *, audit=None) -> list[Trajectory]:
    if len(points) < 6:
        return []

    scaled = np.column_stack(((points - points[0]) / (0.8 * bandwidth), ages / 10.0))
    labels = DBSCAN(eps=1.0, min_samples=5, n_jobs=1).fit_predict(scaled)
    trajectories = []
    for label in np.unique(labels[labels >= 0]):
        cluster = labels == label
        dates = np.unique(ages[cluster])
        if len(dates) < 3 or np.count_nonzero(cluster) < 6:
            continue

        centers = np.array([np.median(points[cluster & (ages == day)], axis=0) for day in dates])
        static_center = np.median(centers, axis=0)
        static_error = float(np.median(np.linalg.norm(centers - static_center, axis=1)))
        a, b = np.triu_indices(len(dates), 1)
        rate = np.median((centers[b] - centers[a]) / (dates[b] - dates[a])[:, None], axis=0)
        intercept = np.median(centers - dates[:, None] * rate, axis=0)
        fitted = intercept + dates[:, None] * rate
        motion_error = float(np.median(np.linalg.norm(centers - fitted, axis=1)))
        speed = float(np.linalg.norm(rate))
        displacement = speed * (dates[-1] - dates[0])
        center, error = static_center, static_error
        moving = (
            displacement >= 0.15 * bandwidth
            and speed <= 0.25 * bandwidth
            and motion_error <= 0.75 * static_error
        )
        forecast_age = dates[0]
        if moving:
            # A fitted track may extend by at most five daily steps beyond its last support.
            forecast_age = max(0.0, dates[0] - 5.0)
            center, error = intercept + forecast_age * rate, motion_error

        support = min(1.0, len(dates) / 6.0) * min(1.0, cluster.sum() / 20.0)
        recency = np.exp(-dates[0] / 30.0)
        strength = support * recency / (1.0 + error / bandwidth)
        trajectories.append(Trajectory(center, float(strength)))
        if audit is not None:
            audit.append(TrajectoryFit(dates, centers, fitted, float(forecast_age), bool(moving), speed,
                                       np.flatnonzero(cluster)))
    return trajectories


def _pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    values, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    return center, np.maximum(values, 0.0), vectors


def _plane_patches(points: np.ndarray, ages: np.ndarray, bandwidth: float, *, support_audit=None) -> list[PlanePatch]:
    if len(points) < 8:
        return []

    # Seed distinct metric cells so repeated detections at one location do not duplicate patches.
    cells = np.floor((points - points.min(axis=0)) / (0.45 * bandwidth)).astype(np.int64)
    _, seeds, counts = np.unique(cells, axis=0, return_index=True, return_counts=True)
    ranked = np.argsort(-counts, kind="stable")[:256]
    point_tree = cKDTree(points)
    _, nearest = point_tree.query(
        points[seeds[ranked]], k=min(32, len(points)), distance_upper_bound=1.35 * bandwidth
    )

    patches = []
    for neighbors in nearest:
        support = neighbors[neighbors < len(points)]
        if len(support) < 8 or len(np.unique(ages[support])) < 3:
            continue

        patch_points = points[support]
        center, values, vectors = _pca(patch_points)
        residual = (patch_points - center) @ vectors[:, 0]
        residual -= np.median(residual)
        mad = np.median(np.abs(residual))
        keep = np.abs(residual) <= max(1.0, 3.5 * mad)
        if not keep.all() and keep.sum() >= 8 and len(np.unique(ages[support][keep])) >= 3:
            support = support[keep]
            center, values, vectors = _pca(points[support])

        thin, short, long = values
        if short < (0.10 * bandwidth) ** 2 or thin > 0.25 * short or short < 0.20 * long:
            continue

        planarity = (short - thin) / long
        strength = planarity * min(1.0, len(support) / 20.0) * np.exp(-ages[support].min() / 90.0)
        scales = np.clip(2.0 * np.sqrt(values), 0.20 * bandwidth, bandwidth)
        scales[0] = np.clip(2.0 * np.sqrt(thin), 0.07 * bandwidth, 0.27 * bandwidth)
        patches.append(PlanePatch(center, vectors, scales, float(strength)))
        if support_audit is not None:
            support_audit.append(support.copy())
    return patches


def geometry_features(
    history_xyz: np.ndarray,
    history_age_days: np.ndarray,
    query_xyz: np.ndarray,
    *,
    bandwidth_m: float = 60.0,
    trajectory_days: int = 90,
    surface_days: int = 180,
    audit: dict | None = None,
) -> dict[str, np.ndarray]:
    """Return bounded trajectory and finite plane-patch scores at metric query points.

    Ages are calendar-day differences from the forecast date. The caller must use
    only available historical rows. Target-day and future ages are rejected. A day
    with insufficient past support gives zeros for the corresponding channel.
    Pass ``audit`` to retain the fitted objects and selected motion branch.
    """
    points = _coordinates(history_xyz, "history_xyz")
    query = _coordinates(query_xyz, "query_xyz")
    ages = np.asarray(history_age_days, dtype=np.float64)
    if (
        ages.shape != (len(points),)
        or not np.isfinite(ages).all()
        or np.any(ages < 1)
        or np.any(ages != np.floor(ages))
    ):
        raise ValueError("history_age_days must be positive whole days, one per history row")
    if not np.isfinite(bandwidth_m) or bandwidth_m <= 0:
        raise ValueError("bandwidth_m must be finite and positive")
    if not np.isfinite([trajectory_days, surface_days]).all() or min(trajectory_days, surface_days) < 1:
        raise ValueError("lookback windows must be finite and positive")

    trajectory = np.zeros(len(query), dtype=np.float32)
    surface = np.zeros(len(query), dtype=np.float32)
    result = {"trajectory": trajectory, "surface": surface}
    trace = [] if audit is not None else None
    if audit is not None:
        audit.update(tracks=[], track_fits=trace, patches=[])
    if len(query) == 0 or len(points) < 6:
        return result

    trajectory_mask = ages <= trajectory_days
    surface_mask = ages <= surface_days
    tracks = _trajectories(points[trajectory_mask], ages[trajectory_mask], bandwidth_m, audit=trace)
    patches = _plane_patches(points[surface_mask], ages[surface_mask], bandwidth_m)
    if audit is not None:
        audit.update(tracks=tracks, patches=patches)
    if not tracks and not patches:
        return result

    query_tree = cKDTree(query)
    track_scale = 0.45 * bandwidth_m
    for track in tracks:
        ids = query_tree.query_ball_point(track.center, 3.0 * track_scale)
        delta = query[ids] - track.center
        score = track.strength * np.exp(-0.5 * np.sum((delta / track_scale) ** 2, axis=1))
        trajectory[ids] = np.maximum(trajectory[ids], score)

    for patch in patches:
        ids = query_tree.query_ball_point(patch.center, 3.0 * patch.scales.max())
        delta = ((query[ids] - patch.center) @ patch.basis) / patch.scales
        squared_distance = np.sum(delta ** 2, axis=1)
        score = patch.strength * np.exp(-0.5 * squared_distance)
        score[squared_distance > 9.0] = 0.0
        surface[ids] = np.maximum(surface[ids], score)

    return result
