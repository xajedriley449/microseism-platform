"""Conditional XYZ mass on the frozen per-site grid."""

from itertools import product

import numpy as np
from scipy.special import ndtr


ARMS = {
    "day_grid": (False, False, "none"),
    "exact_time": (True, False, "none"),
    "exact_position": (False, True, "none"),
    "exact_xyz": (True, True, "none"),
    "band_xyz": (True, True, "band"),
    "marked_xyz": (True, True, "exact"),
}


def normal_interval(low, high):
    """Avoid subtracting two numbers near one in the right tail."""
    return np.where(low > 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))


def axis_mass(edges, centers, width):
    bounds = (edges[None, :] - centers[:, None]) / width
    return normal_interval(bounds[:, :-1], bounds[:, 1:]) / normal_interval(
        bounds[:, :1], bounds[:, -1:]
    )


class SpatialForecast:
    def __init__(self, site):
        self.site = site
        self.days = site.times.astype(int)
        self.cd = site.energy_j >= 1e4
        self.cd_indices = np.flatnonzero(self.cd)
        self.cd_days = self.days[self.cd]
        self.cells = site.voxels[self.cd]
        self.centers = np.column_stack([
            (edge[:-1] + edge[1:])[site.voxels[:, axis]] / 2
            for axis, edge in enumerate(site.edges)
        ])
        self.by_day = np.searchsorted(site.times, np.arange(len(site.dates) + 1))
        self.cd_by_day = np.searchsorted(self.cd_days, np.arange(len(site.dates) + 1))
        train_events = (site.split[self.days] == "train") & site.primary[self.days]
        train_cd = train_events & self.cd
        if not train_cd.any():
            raise ValueError(f"{site.name} has no training CD")
        self.axes = []
        for axis, edge in enumerate(site.edges):
            width = (100.0, 100.0, 45.0)[axis]
            learned = axis_mass(edge, site.xyz[train_cd, axis], width).mean(axis=0)
            self.axes.append(0.95 * learned + 0.05 * np.diff(edge) / np.ptp(edge))
        self.prior_scores = np.prod([
            values[self.cells[:, axis]] for axis, values in enumerate(self.axes)
        ], axis=0)
        self.band = np.searchsorted([1e3, 1e4, 1e5], site.energy_j, side="right")
        self.mark = 1 + np.log1p(site.energy_j / 1e4)
        train_marks = [self.mark[train_events & (self.band == i)] for i in range(4)]
        self.band_medians = np.array([
            np.median(values) if len(values) else 1 + np.log1p(rep / 1e4)
            for values, rep in zip(train_marks, [316.2, 3162.3, 31622.8, 316227.8])
        ])

    def recent(self, day):
        return slice(self.by_day[max(0, day - 9)], self.by_day[day])

    def weights(self, day, arm, tau):
        history = self.recent(day)
        exact_time, _, mark = ARMS[arm]
        times = self.site.times[history] if exact_time else self.days[history] + 0.5
        weights = np.exp(-(day - times) / tau)
        if mark == "band":
            weights *= self.band_medians[self.band[history]]
        if mark == "exact":
            weights *= self.mark[history]
        return weights / weights.sum() if len(weights) else weights

    def kernel_axes(self, day, arm, width):
        history = self.recent(day)
        centers = self.site.xyz[history] if ARMS[arm][1] else self.centers[history]
        return [axis_mass(edge, centers[:, axis], width * scale)
                for axis, (edge, scale) in enumerate(zip(self.site.edges, (1, 1, 0.5)))]

    def target_kernel(self, day, arm, width):
        cells = self.cells[self.cd_by_day[day]:self.cd_by_day[day + 1]]
        axes = self.kernel_axes(day, arm, width)
        return np.prod([mass[:, cells[:, axis]] for axis, mass in enumerate(axes)], axis=0)

    def choose(self):
        valid = self.site.primary & (self.site.split == "validation")
        days = [day for day in np.flatnonzero(valid) if self.cd_by_day[day + 1] > self.cd_by_day[day]]
        if not days:
            raise ValueError(f"{self.site.name} has no spatial validation events")
        scores = []
        for width in (20.0, 40.0, 80.0, 160.0):
            kernels = [self.target_kernel(day, "day_grid", width) for day in days]
            for tau in (0.5, 2.0, 7.0):
                priors, local = [], []
                for day, kernel in zip(days, kernels):
                    prior = self.prior_scores[self.cd_by_day[day]:self.cd_by_day[day + 1]]
                    weights = self.weights(day, "day_grid", tau)
                    priors.extend(prior)
                    local.extend(weights @ kernel if len(weights) else prior)
                for mix in (0.03, 0.15, 0.40, 0.75):
                    nll = -np.log(mix * np.asarray(priors) + (1 - mix) * np.asarray(local)).mean()
                    scores.append((float(nll), width, tau, mix))
        loss, width, tau, mix = min(scores)
        self.settings = (width, tau, mix)
        return {"bandwidth_xy_m": width, "bandwidth_z_m": width / 2,
                "decay_days": tau, "static_fraction": mix, "validation_nll_per_event": loss,
                "validation_events": int(np.count_nonzero(valid[self.cd_days])),
                "band_weight_medians_from_training": self.band_medians.tolist(),
                "candidates": [dict(nll=row[0], sigma_xy_m=row[1], tau_days=row[2], static_fraction=row[3])
                               for row in sorted(scores)]}

    def observed_mass(self, arm, days):
        result = self.prior_scores.copy()
        if arm == "static":
            return result
        width, tau, mix = self.settings
        for day in days:
            target = slice(self.cd_by_day[day], self.cd_by_day[day + 1])
            if target.start == target.stop:
                continue
            weights = self.weights(day, arm, tau)
            if len(weights):
                result[target] = mix * result[target] + (1 - mix) * (weights @ self.target_kernel(day, arm, width))
        return result

    def field(self, day, arm):
        """Materialize normalized XYZ probability mass on demand."""
        x, y, z = self.axes
        field = x[:, None, None] * y[None, :, None] * z[None, None, :]
        if arm == "static":
            return field
        width, tau, mix = self.settings
        weights = self.weights(day, arm, tau)
        if not len(weights):
            return field
        field *= mix
        x_k, y_k, z_k = self.kernel_axes(day, arm, width)
        for weight, x, y, z in zip(weights, x_k, y_k, z_k):
            # Stop at numerical tails. Each discarded axis mass is below 1e-14.
            coord = [np.flatnonzero(axis > 1e-15) for axis in (x, y, z)]
            ranges = tuple(slice(ids[0], ids[-1] + 1) for ids in coord)
            x, y, z = [axis[part] for axis, part in zip((x, y, z), ranges)]
            field[ranges] += (1 - mix) * weight * x[:, None, None] * y[None, :, None] * z[None, None, :]
        return field
