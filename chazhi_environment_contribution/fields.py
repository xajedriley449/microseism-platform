"""Forecast-day-only environmental fields on a common metric working grid."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from geometry_features import geometry_features
from site_data import ROCK_NAMES, Site, rock_channel

# Keep the continuous energy transform comparable across target thresholds.
ENERGY_REFERENCE_J = 10_000.0

GROUPS = ("mining", "geology", "route3", "trajectory", "surface")
COLUMNS = {
    "mining": ("near_front", "ahead_focus", "behind_focus"),
    "geology": tuple("rock_"+str(i) for i in range(len(ROCK_NAMES))),
    "route3": ("weighted_recent_ratio", "recent_high_fraction", "elevation"),
    "trajectory": ("track_proximity",),
    "surface": ("surface_proximity",),
}


@dataclass
class Day:
    features: np.ndarray
    mass: np.ndarray
    targets: np.ndarray
    diagnostics: dict


class Grid:
    def __init__(self, bounds, steps=(25., 25., 10.)):
        self.edges = [np.linspace(lo, hi, 1+int(np.ceil((hi-lo)/dx)))
                      for (lo, hi), dx in zip(bounds, steps, strict=True)]
        axes = [(e[:-1]+e[1:])*0.5 for e in self.edges]
        self.steps = np.array([e[1]-e[0] for e in self.edges])
        self.shape = tuple(len(x) for x in axes)
        self.size = int(np.prod(self.shape))
        self.volume = float(np.prod(self.steps))
        self.query = np.column_stack([p.ravel() for p in np.meshgrid(*axes, indexing="ij")])

    def locate(self, xyz):
        indices = tuple(np.minimum(np.searchsorted(axis, values, side="right") - 1, len(axis) - 2)
                        for axis, values in zip(self.edges, xyz.T, strict=True))
        return np.ravel_multi_index(indices, self.shape)

    def blur(self, ids, weights, width):
        counts = np.bincount(ids, weights, minlength=self.size).astype(np.float32)
        smoothed = gaussian_filter(counts.reshape(self.shape), np.asarray(width)/self.steps,
                                   mode="constant", truncate=3.5)
        return smoothed.ravel()


class Fields:
    def __init__(self, site: Site):
        self.site = site
        self.grid = Grid(site.bounds)
        self.points = site.events[["x", "y", "z"]].to_numpy(dtype=float)
        self.voxels = self.grid.locate(self.points)
        self.time = site.events["time"].to_numpy()
        self.day = site.events["day"].to_numpy()
        self.energy = site.events["energy_j"].to_numpy()
        self.is_high = self.energy >= site.threshold_j
        self.rock = rock_channel(site.name, self.grid.query)
        self.level = ((self.grid.query[:, 2]-self.grid.query[:, 2].mean())
                       / np.ptp(self.grid.query[:, 2])).astype(np.float32)
        self.mining = site.mining.dropna(subset=["cumulative"]).sort_values("day")
        self.midpoint = self.mining[["day", "cumulative"]].set_index("day").cumulative
        self.fronts = self.mining.dropna(subset=["track_x", "track_y", "transport_x", "transport_y"])
        self.ordinal = self.fronts.day.to_numpy()
        self.endpoint = self.fronts[["track_x", "track_y", "transport_x", "transport_y"]].to_numpy()
        self.col_groups = {g: np.arange(sum(len(COLUMNS[x]) for x in GROUPS[:i]),
                                        sum(len(COLUMNS[x]) for x in GROUPS[:i+1]))
                           for i,g in enumerate(GROUPS)}

    def rows(self, day):
        start, after = np.searchsorted(self.time, (day-9, day+1))
        cutoff = np.searchsorted(self.time, day)
        return slice(start, cutoff), slice(0, cutoff), slice(cutoff, after)

    def front(self, day):
        k = np.searchsorted(self.ordinal, day-2, side="right") - 1
        if k < 0 or day - self.ordinal[k] > (55 if self.site.name == "7303" else 7):
            return None, None
        return self.endpoint[k], int(self.ordinal[k])

    def mining_field(self, day):
        end, source_day = self.front(day)
        if end is None:
            return np.zeros((self.grid.size, 3), dtype=np.float32), source_day
        a, b = end.reshape(2, 2)
        vector = b - a
        relative = self.grid.query[:, :2] - a
        s = np.clip((relative[:, 0]*vector[0]+relative[:, 1]*vector[1]) / np.dot(vector, vector), 0, 1)
        distance = np.linalg.norm(relative - s[:, None]*vector, axis=1)
        toward_right = np.array([-vector[1], vector[0]])
        toward_right *= np.sign(toward_right[0])
        if self.site.name == "7303":
            toward_right *= -1
        signed = (relative[:, 0]*toward_right[0]+relative[:, 1]*toward_right[1]) / np.linalg.norm(vector)
        feature = np.column_stack([np.exp(-distance / 85.0),
                                   np.exp(-0.5*((signed-60)/85)**2-distance/240),
                                   np.exp(-0.5*((signed+60)/85)**2-distance/240)])
        return feature.astype(np.float32), source_day

    def count_features(self, day):
        recent, all_past, _ = self.rows(day)
        t, high, energy, ages = self.time[recent], self.is_high[recent], self.energy[recent], day-self.day[recent]
        angles = self.points[recent]
        reference = angles[np.linspace(0, len(angles)-1, min(len(angles), 60), dtype=int)]
        g = geometry_features(angles, ages, reference, trajectory_days=9, surface_days=9)
        latest = self.midpoint.get(day-2, np.nan)
        earlier = self.midpoint.get(day-9, np.nan)
        advance = (latest-earlier)/7
        valid = day-2 in self.midpoint.index and np.isfinite(advance) and advance >= 0
        return {
            "hist_total": np.log1p(len(t)/9),
            "hist_cd": np.log1p(high.sum()/9),
            "hist_recent_cd": np.log1p(high[t >= day-3].sum()/3),
            "route3_weighted": np.log1p((np.exp(-(day-t)/self.site.tau)
                                        * np.log1p(np.maximum(energy,0)/ENERGY_REFERENCE_J)).sum()),
            "mining_advance": np.log1p(advance) if valid else np.nan,
            "mining_geometry_known": float(self.front(day)[0] is not None),
            "trajectory_support": g["trajectory"].mean() if len(reference) else 0.0,
            "surface_support": g["surface"].mean() if len(reference) else 0.0,
        }

    def build(self, day):
        recent, past, target = self.rows(day)
        ids = self.voxels[recent]
        age = day-self.time[recent]
        weights = np.exp(-age/self.site.tau)
        recent_density = self.grid.blur(ids, weights, (40,40,5))
        rate = self.grid.blur(self.voxels[past][self.is_high[past]], None_weights(self.is_high[past]),
                              (100,100,25))
        uniform = np.float32(1.0/self.grid.size)
        p_background = mix_identity(rate, uniform)
        base = (0.93*mix_identity(recent_density, uniform) + 0.05*p_background + 0.02*uniform)
        base /= base.sum(dtype=np.float64)
        recent_energy = self.energy[recent]
        j_weight = 1.0 + np.log1p(np.maximum(recent_energy, 0)/ENERGY_REFERENCE_J)
        raw = self.grid.blur(ids, weights*j_weight, (40,40,5))
        weighted = (0.93*mix_identity(raw, uniform) + 0.05*p_background + 0.02*uniform)
        route_ratio = np.clip(np.log(weighted/base), -3, 3)/3
        smooth_high = self.grid.blur(ids[self.is_high[recent]], weights[self.is_high[recent]], (80,80,20))
        smooth_all = self.grid.blur(ids, weights, (80,80,20))
        site_high_prob = (0.5+self.is_high[past].sum()) / (10.0+past.stop)
        context = np.float32(0.001)
        high_probability = (smooth_high+context*site_high_prob)/(smooth_all+context)
        relative = np.clip(np.log(high_probability/site_high_prob), -3, 3)/3
        motion, source_day = self.mining_field(day)
        geo = geometry_features(self.points[recent], day-self.day[recent], self.grid.query,
                                trajectory_days=9, surface_days=9)
        features = np.column_stack([motion, self.rock, route_ratio, relative, self.level,
                                    geo["trajectory"], geo["surface"]]).astype(np.float32)
        targets = self.voxels[target][self.is_high[target]]
        info = {"front_source_day": source_day,
                "max_history_day": int(self.day[recent][-1]) if len(ids) else None,
                "geology_at_targets": float(self.rock[targets].sum(axis=1).mean()) if len(targets) else np.nan,
                "has_trajectory": bool(geo["trajectory"].any()),
                "has_surface": bool(geo["surface"].any())}
        if source_day is not None and source_day > day-2 or np.any(age <= 0):
            raise AssertionError("A forecast field contains future input")
        return Day(features, base, targets, info)


def None_weights(mask):
    return np.ones(mask.sum(), dtype=np.float32)


def mix_identity(density, uniform):
    total = float(density.sum(dtype=np.float64))
    return density/total if total else np.full(density.shape, uniform, dtype=np.float32)
