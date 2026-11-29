"""Fixed catalogue features available at each Beijing midnight in the replay."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


ENERGY_THRESHOLD_J = 10_000.0
ENERGY_SCALE_J = 1_000.0
LOCAL_RADIUS_M = 50.0
HISTORY_DAYS = 9


def _indices(event_times, boundaries):
    return np.searchsorted(event_times, boundaries, side="left")


def _past_age(issue, event_times, stop, cap_days):
    age = np.full(issue.shape, cap_days, dtype=float)
    available = stop > 0
    age[available] = np.minimum(cap_days, issue[available] - event_times[stop[available] - 1])
    return age


def _spatial_anomalies(low_xyz, low_energy, history_begin, recent_begin, stop):
    count_scores = np.zeros(len(stop))
    energy_scores = np.zeros(len(stop))
    for day in np.flatnonzero(stop > recent_begin):
        first, recent, end = history_begin[day], recent_begin[day], stop[day]
        recent_centers = low_xyz[recent:end]
        neighborhoods = cKDTree(low_xyz[first:end]).query_ball_point(recent_centers, LOCAL_RADIUS_M)
        count_scores[day] = -np.inf
        energy_scores[day] = -np.inf
        for neighbors in neighborhoods:
            indices = np.asarray(neighbors, dtype=int) + first
            is_recent = indices >= recent
            recent_count = is_recent.sum()
            previous_count = len(indices) - recent_count
            recent_energy = low_energy[indices[is_recent]].sum() / ENERGY_SCALE_J
            previous_energy = low_energy[indices[~is_recent]].sum() / ENERGY_SCALE_J
            count_score = np.log1p(recent_count) - np.log1p(previous_count / (HISTORY_DAYS - 1))
            energy_score = np.log1p(recent_energy) - np.log1p(previous_energy / (HISTORY_DAYS - 1))
            count_scores[day] = max(count_scores[day], count_score)
            energy_scores[day] = max(energy_scores[day], energy_score)
    return count_scores, energy_scores


def build_features(site) -> dict[str, np.ndarray]:
    """Return fixed predictors aligned to the Site calendar without using outcomes.

    Intervals include their start and exclude their end. The high-activity scores
    treat the fixed 10,000 J value as a strict lower bound. The low-activity
    scores use positive energy below 10,000 J. Marked blasts are omitted.
    """
    issue = np.arange(len(site.dates), dtype=float)
    energy = np.asarray(site.energy_j)
    times = np.asarray(site.times)
    keep = ~np.asarray(site.explicit_blast, dtype=bool)
    if np.any(np.diff(times) < 0):
        raise ValueError("Event times must be sorted")
    low = keep & (energy > 0.0) & (energy < ENERGY_THRESHOLD_J)
    high = keep & (energy > ENERGY_THRESHOLD_J)
    low_times = times[low]
    high_times = times[high]
    low_energy = energy[low]
    high_stop = _indices(high_times, issue)
    low_stop = _indices(low_times, issue)
    low_yesterday = _indices(low_times, issue - 1)
    low_history = _indices(low_times, issue - HISTORY_DAYS)

    features = {}
    for days in (1, 3, HISTORY_DAYS):
        features[f"high_count_{days}d"] = high_stop - _indices(high_times, issue - days)
        features[f"low_count_{days}d"] = low_stop - _indices(low_times, issue - days)
    high_begin = _indices(high_times, issue - HISTORY_DAYS)
    features["high_exp_2d"] = np.array([
        np.exp2((high_times[first:end] - day) / 2.0).sum()
        for day, first, end in zip(issue, high_begin, high_stop, strict=True)
    ])
    features["high_age_days"] = _past_age(issue, high_times, high_stop, cap_days=30.0)

    energy_prefix = np.r_[0.0, np.cumsum(low_energy, dtype=float)]
    previous_day_energy = energy_prefix[low_stop] - energy_prefix[low_yesterday]
    background_energy = energy_prefix[low_yesterday] - energy_prefix[low_history]
    features["low_energy_1d"] = previous_day_energy
    features["low_energy_max_1d"] = np.array([
        low_energy[first:end].max(initial=0.0)
        for first, end in zip(low_yesterday, low_stop, strict=True)
    ])

    low_recent_6h = _indices(low_times, issue - 0.25)
    last_6h_count = low_stop - low_recent_6h
    previous_18h_count = low_recent_6h - low_yesterday
    features["candidate_low_burst_6h"] = np.log1p(last_6h_count) - np.log1p(previous_18h_count / 3)
    features["candidate_low_silence_hours"] = 24.0 * _past_age(issue, low_times, low_stop, cap_days=1.0)

    recent_count = low_stop - low_yesterday
    background_count = low_yesterday - low_history
    supported = (recent_count > 0) & (background_count > 0)
    energy_shift = np.zeros(len(issue))
    energy_shift[supported] = (
        np.log1p(previous_day_energy[supported] / (ENERGY_SCALE_J * recent_count[supported]))
        - np.log1p(background_energy[supported] / (ENERGY_SCALE_J * background_count[supported]))
    )
    features["candidate_low_energy_mean_shift"] = energy_shift

    spatial_count, spatial_energy = _spatial_anomalies(
        np.asarray(site.xyz)[low], low_energy, low_history, low_yesterday, low_stop
    )
    features["candidate_spatial_count_anomaly"] = spatial_count
    features["candidate_spatial_energy_anomaly"] = spatial_energy
    return features
