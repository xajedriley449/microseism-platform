"""Causal normalized height references, in the 6306 study grid."""

from datetime import date
import math

import numpy as np
from scipy.special import ndtr


HALFLIVES = (21, 42, 84)
FRONT_BUFFER_M = 80.0
MAX_LOOKBACK_DAYS = 336
HEIGHT_KERNEL_M = 15.0
SHRINK_EVENTS = 4.0
UNIFORM_MASS = 0.01


def ordinal(day):
    return date.fromisoformat(day).toordinal()


def sector(distance):
    return np.searchsorted([-FRONT_BUFFER_M, FRONT_BUFFER_M], distance, side='right')


class HeightHistory:
    def __init__(self, rows, production, edges, offset):
        self.front = {
            ordinal(row['source_day']): float(row['cumulative_m']) + offset
            for row in production if row['chainage_valid'] == '1'
        }
        train_end = ordinal('2021-12-31')
        records = []
        for row in rows:
            if float(row['energy_j']) < 100.0:
                continue
            timestamp = ordinal(row['timestamp'][:10])
            point = tuple(float(row[key]) for key in ('local_x_m', 'local_y_m', 'z_m'))
            if not all(bounds[0] <= value <= bounds[-1] for value, bounds in zip(point, edges, strict=True)):
                continue
            front = self.front.get(timestamp - 2)
            zone = -1 if front is None else sector(point[0] - front)
            records.append((timestamp, int(row['energy_band']), zone, point[2], row['event_id']))
        assert len({row[-1] for row in records}) == len(records)
        ordered = sorted(records)
        self.days, self.bands, self.sectors, z = (np.asarray(col) for col in zip(*(row[:4] for row in ordered), strict=True))
        self.uniform = np.diff(edges[2]) / (edges[2][-1] - edges[2][0])
        boundary_cdf = ndtr((edges[2][None, :] - z[:, None]) / HEIGHT_KERNEL_M)
        self.kernel = np.diff(boundary_cdf, axis=1)
        self.kernel /= self.kernel.sum(axis=1, keepdims=True)
        self.kernel = (1.0 - UNIFORM_MASS) * self.kernel + UNIFORM_MASS * self.uniform
        self.train = (self.days <= train_end)
        self.x_center = (edges[0][1:] + edges[0][:-1]) / 2

    def reference(self, target, band_min, half_life):
        day = ordinal(target)
        train = self.train & (self.bands >= band_min)
        select = (self.days <= day - 2) & (self.days > day - 2 - MAX_LOOKBACK_DAYS) & (self.bands >= band_min)
        historical = self.kernel[train].mean(axis=0)
        ages = day - 2 - self.days[select]
        weights = np.exp2(-ages / half_life)
        recent = (weights @ self.kernel[select] + SHRINK_EVENTS * historical) / (weights.sum() + SHRINK_EVENTS)
        recent_local, historical_local = [], []
        zones = self.sectors[select]
        for region in range(3):
            archived = self.kernel[train & (self.sectors == region)]
            static = (archived.sum(axis=0) + SHRINK_EVENTS * historical) / (len(archived) + SHRINK_EVENTS)
            nearby = zones == region
            dynamic = (weights[nearby] @ self.kernel[select][nearby] + SHRINK_EVENTS * recent) / (weights[nearby].sum() + SHRINK_EVENTS)
            recent_local.append(dynamic)
            historical_local.append(static)
        front = self.front.get(day - 2)
        sectors = None if front is None else sector(self.x_center - front)
        return historical, recent, np.stack(historical_local), np.stack(recent_local), sectors


def correction(p, alpha, method, reference, beta=0.):
    """Only redistribute existing mass vertically within each XY column."""
    if alpha == 0 and beta == 0:
        return p
    static, recent, local_static, local_recent, sectors = reference
    marginal = p.sum(axis=0)
    if method == 'blend':
        changed = (1 - alpha) * p + alpha * recent[:, None, None] * marginal
    elif method == 'tilt':
        ratio = np.clip(np.log(recent / static), -math.log(10), math.log(10))
        changed = np.exp(alpha * ratio[:, None, None]) * p
        changed *= marginal / changed.sum(axis=0)
    else:
        raise ValueError(method)
    if beta and sectors is not None:
        extra = np.log(local_recent / local_static) - np.log(recent / static)[None]
        extra = np.clip(extra, -math.log(10), math.log(10))
        changed *= np.exp(beta * extra[sectors].T[:, None, :])
        changed *= marginal / changed.sum(axis=0)
    return changed
