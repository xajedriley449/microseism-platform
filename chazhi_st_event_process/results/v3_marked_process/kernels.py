"""Release-only separable kernels and fixed-volume XYZ scoring."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from spatial import axis_mass


GROUPS = ("AB", "CD", "all", "energy")
BANDWIDTHS = ((20, 5), (20, 20), (40, 5), (40, 20), (40, 80), (80, 15),
              (80, 40), (160, 40), (160, 80))
DECAYS = (0.5, 2.0, 7.0)
STATIC_FRACTIONS = (0.05, 0.25)
LOOKBACK = 9
THRESHOLD_J = 10_000.0
TAIL_MASS = 1e-15


@dataclass(frozen=True)
class KernelSetting:
    sigma_xy: float
    sigma_z: float
    tau: float
    prior_fraction: float


SETTINGS = tuple(KernelSetting(xy, z, tau, prior)
                 for (xy, z), tau, prior in product(BANDWIDTHS, DECAYS, STATIC_FRACTIONS))


@dataclass(frozen=True)
class Components:
    """The first component is static. Remaining components are pre-release events."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    weight: np.ndarray
    tau: float
    source_indices: np.ndarray

    def at_cells(self, voxels, weight=None):
        """Return the integrated conditional XYZ mass for each of the given cells."""
        cells = np.asarray(voxels, dtype=int).reshape(-1, 3)
        w = self.weight if weight is None else weight
        return w @ self.component_mass(cells)

    def component_mass(self, cells):
        return self.x[:, cells[:, 0]] * self.y[:, cells[:, 1]] * self.z[:, cells[:, 2]]

    def integrate_xz(self, multiplier, weight=None):
        """Exactly integrate an XZ cell multiplier under this XYZ mixture."""
        w = self.weight if weight is None else weight
        return float(w @ np.sum((self.x @ multiplier) * self.z, axis=1))

    def density_field(self, weight=None):
        """Materialize XYZ cell probability mass, preserving any supplied weight sum.

        The mixture's dense irreducible prior supplies positive mass to every cell.
        The local-kernel path discards axis tails of at most TAIL_MASS per cell.
        """
        w = np.asarray(self.weight if weight is None else weight, dtype=float)
        x, y, z = self.x, self.y, self.z
        nx, ny, nz = x.shape[1], y.shape[1], z.shape[1]
        spatial_axes = [x, y, z]
        active = [axis[1:] > TAIL_MASS for axis in spatial_axes]
        window_lengths = np.column_stack([a.sum(axis=1) for a in active])
        local_work = np.prod(window_lengths, axis=1).sum()
        if local_work > max(1, len(w) - 1) * nx * ny * nz / 8:
            yz = (y[:, :, None] * z[:, None, :]).reshape(len(w), -1)
            return ((x.T * w) @ yz).reshape(nx, ny, nz).astype(np.float32)

        field = w[0] * x[0, :, None, None] * y[0, None, :, None] * z[0, None, None, :]
        for index, scale in enumerate(w[1:]):
            if not scale:
                continue
            idx = [np.flatnonzero(a[index]) for a in active]
            if not all(len(axis) for axis in idx):
                continue
            region = tuple(slice(axis[0], axis[-1] + 1) for axis in idx)
            ax, ay, az = [axis[index + 1, subset] for axis, subset in zip(spatial_axes, region, strict=True)]
            field[region] += scale * ax[:, None, None] * ay[None, :, None] * az[None, None, :]
        return field.astype(np.float32)


class KernelLibrary:
    """Normalized 3-D mixtures with group-specific, training-only spatial priors."""

    def __init__(self, site, training_mask):
        self.site = site
        self.is_cd = site.energy_j >= THRESHOLD_J
        train = np.asarray(training_mask, dtype=bool)
        if train.shape != (len(site.dates),) or np.any(train & (site.split != "train")):
            raise ValueError("KDE prior requires a daily mask contained in train")
        self.day_offsets = np.searchsorted(site.times, np.arange(len(site.dates) + 1))
        self.prior = {}
        train_events = train[site.times.astype(int)]
        for group in GROUPS[:3]:
            keep = train_events & self._include(group, self.is_cd)
            if not keep.any():
                raise ValueError(f"No training events for {site.name}/{group}")
            self.prior[group] = tuple(
                0.95 * axis_mass(edges, site.xyz[keep, axis], width).mean(axis=0)
                + 0.05 * np.diff(edges) / (edges[-1] - edges[0])
                for axis, (edges, width) in enumerate(zip(site.edges, (100.0, 100.0, 45.0), strict=True))
            )
        self.prior["energy"] = self.prior["all"]
        self._cached_axes = lru_cache(maxsize=72)(self._recent_axes)

    @staticmethod
    def _include(group, is_cd):
        if group == "AB":
            return ~is_cd
        if group == "CD":
            return is_cd
        return np.ones(len(is_cd), dtype=bool)

    def history_indices(self, day):
        """Return a slice of events in the nine complete pre-release calendar days."""
        if not 0 <= day < len(self.site.dates):
            raise IndexError(day)
        return slice(self.day_offsets[max(day - LOOKBACK, 0)], self.day_offsets[day])

    def _recent_axes(self, day, width_xy, width_z):
        centers = self.site.xyz[self.history_indices(day)]
        return tuple(axis_mass(edges, centers[:, index], width)
                     for index, (edges, width) in enumerate(zip(self.site.edges, (width_xy, width_xy, width_z), strict=True)))

    def components(self, day, group, setting):
        if group not in GROUPS:
            raise ValueError(f"Unknown group {group}")
        history = self.history_indices(day)
        keep = self._include(group, self.is_cd[history])
        ids = history.start + np.flatnonzero(keep)
        prior = self.prior[group]
        if not len(ids):
            return Components(*(axis[None, :] for axis in prior), np.ones(1), setting.tau, np.array([-1]))
        axes = self._cached_axes(day, setting.sigma_xy, setting.sigma_z)
        axes = tuple(np.vstack((background, mass[keep])) for background, mass in zip(prior, axes, strict=True))
        return Components(*axes, self._weights(day, group, ids, setting), setting.tau, np.r_[-1, ids])

    def _weights(self, day, group, ids, setting):
        if not len(ids):
            return np.ones(1)
        # The integral of exp(-u/tau) over the 24h forecast is common to all recent components.
        raw = np.exp(-(day - self.site.times[ids]) / setting.tau)
        if group == "energy":
            raw *= 1.0 + np.log1p(self.site.energy_j[ids] / THRESHOLD_J)
        return np.r_[setting.prior_fraction, (1.0 - setting.prior_fraction) * raw / raw.sum()]

    def choose(self, group, validation_mask, target_group):
        """Choose the KDE setting by validation event mass NLL for the stated target."""
        if group not in GROUPS or target_group not in GROUPS[:3]:
            raise ValueError("Invalid history or target group")
        valid = np.asarray(validation_mask, dtype=bool)
        if valid.shape != (len(self.site.dates),) or np.any(valid & (self.site.split != "validation")):
            raise ValueError("KDE selection requires a daily mask contained in validation")
        by_day = []
        for day in np.flatnonzero(valid):
            target = slice(self.day_offsets[day], self.day_offsets[day + 1])
            cells = self.site.voxels[target][self._include(target_group, self.is_cd[target])]
            if len(cells):
                by_day.append((day, cells))
        n = sum(len(cells) for _, cells in by_day)
        if not n:
            raise ValueError(f"No validation {target_group} events for {self.site.name}")

        results = []
        for xy, z in BANDWIDTHS:
            candidates = [s for s in SETTINGS if (s.sigma_xy, s.sigma_z) == (xy, z)]
            losses = np.zeros(len(candidates))
            for day, cells in by_day:
                components = self.components(day, group, candidates[0])
                mass = components.component_mass(cells)
                weights = np.stack([self._weights(day, group, components.source_indices[1:], s) for s in candidates])
                losses -= np.log(weights @ mass).sum(axis=1)
            results.extend(zip(candidates, (losses / n).tolist(), strict=True))
        best, nll = min(results, key=lambda row: row[1])
        return best, {"history_group": group, "target_group": target_group, "validation_events": n,
                      "validation_eligible_days": int(valid.sum()), "validation_positive_days": len(by_day),
                      "selected": asdict(best), "validation_nll_per_event": nll,
                      "candidates": [{**asdict(s), "validation_nll_per_event": loss} for s, loss in results]}


def compact_coverage(p_xyz, voxel_indices, fractions, edges):
    """Return target-cell physical-volume rank and all budget hits, dense grid only.

    Cells are ordered by probability density, descending, with XYZ flat index as
    the tie break. A cell counts only if all of its volume fits into the budget.
    This is a score for the frozen predictive field, not a post-event contour.
    """
    p = np.asarray(p_xyz)
    cells = np.asarray(voxel_indices, dtype=int).reshape(-1, 3)
    widths = [np.diff(axis) for axis in edges]
    if p.shape != tuple(len(axis) for axis in widths):
        raise ValueError("Grid shape does not match physical edges")
    budget = np.asarray(fractions, dtype=float)
    if np.any((budget < 0) | (budget > 1)):
        raise ValueError("Volume fractions must lie in [0, 1]")
    # The archived rectangles have a constant horizontal cell area but may end with a shorter Z layer.
    if not all(np.allclose(axis, axis[0], rtol=0, atol=1e-11) for axis in widths[:2]):
        raise ValueError("Expected equal horizontal cell area")
    vertical = widths[2]
    nxy = p.shape[0] * p.shape[1]
    dens = (p / vertical.astype(p.dtype)).reshape(nxy, p.shape[2])
    rank_volume = []
    for ix, iy, iz in cells:
        xy = ix * p.shape[1] + iy
        level = dens[xy, iz]
        larger = np.count_nonzero(dens > level, axis=0)
        tied_before = np.count_nonzero(dens[:xy] == level, axis=0)
        volume = np.dot(larger + tied_before, vertical)
        volume += np.sum(vertical[:iz + 1][dens[xy, :iz + 1] == level])
        rank_volume.append(volume / (nxy * vertical.sum()))
    rank = np.asarray(rank_volume)
    return rank, rank[:, None] <= budget[None, :]
