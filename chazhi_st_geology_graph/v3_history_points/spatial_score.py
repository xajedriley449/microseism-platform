"""Exact finite-domain Gaussian XYZ fields and event-level physical budget ranks."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from scipy.special import ndtr


BACKGROUND = 1e-4
BUDGETS = (0.05, 0.10)


class Grid:
    """Rectangle with explicit edges. Public coordinates are XYZ; flat order is ZYX."""

    def __init__(self, edges_xyz):
        if isinstance(edges_xyz, Mapping):
            edges_xyz = tuple(edges_xyz[axis] for axis in "XYZ")
        self.edges_xyz = tuple(np.asarray(axis, dtype=np.float64) for axis in edges_xyz)
        if len(self.edges_xyz) != 3 or any(
            edge.ndim != 1 or edge.size < 2 or not np.isfinite(edge).all()
            or np.any(np.diff(edge) <= 0) for edge in self.edges_xyz
        ):
            raise ValueError("XYZ edges must be three finite, strictly increasing vectors")
        self.widths_xyz = tuple(np.diff(axis) for axis in self.edges_xyz)
        self.bounds_xyz = np.asarray([(axis[0], axis[-1]) for axis in self.edges_xyz])
        self.shape_xyz = tuple(len(axis) for axis in self.widths_xyz)
        self.shape_zyx = self.shape_xyz[::-1]
        self.volume = float(np.prod(np.diff(self.bounds_xyz, axis=1)))

    def index_xyz(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("XYZ points must be a finite n by 3 array")
        if np.any((points < self.bounds_xyz[:, 0]) | (points > self.bounds_xyz[:, 1])):
            raise ValueError("XYZ point lies outside the rectangular forecast domain")
        return np.column_stack([
            np.minimum(np.searchsorted(edge, points[:, axis], side="right") - 1, len(edge) - 2)
            for axis, edge in enumerate(self.edges_xyz)
        ])

    def checked_indices(self, indices_xyz):
        indices = np.asarray(indices_xyz)
        if indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("XYZ event indices must be an n by 3 integer array")
        if np.any((indices < 0) | (indices >= self.shape_xyz)):
            raise ValueError("Event index outside XYZ forecast domain")
        return indices

    def event_volume(self, indices_xyz):
        events = self.checked_indices(indices_xyz)
        return np.prod([width[events[:, axis]] for axis, width in enumerate(self.widths_xyz)], axis=0)

    def flat_prefix_volume(self, indices_xyz):
        x, y, z = self.checked_indices(indices_xyz).T
        dx, dy, dz = self.widths_xyz
        px, py, pz = (edge - edge[0] for edge in self.edges_xyz)
        return pz[z] * py[-1] * px[-1] + dz[z] * py[y] * px[-1] + dz[z] * dy[y] * px[x]


def normal_interval(lower, upper):
    """Stable standard-normal interval mass, using the survival side in its right tail."""
    negative_side = lower < 0
    return np.where(negative_side, ndtr(upper) - ndtr(lower), ndtr(-lower) - ndtr(-upper))


class GaussianBasis:
    """Restricted separable components. One optional slot is exactly volume-uniform."""

    def __init__(self, grid, centers_xyz, bands_xyz, uniform_index=None):
        centers = np.array(centers_xyz, dtype=np.float64, copy=True)
        if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
            raise ValueError("Gaussian centers must be a nonempty K by 3 array")
        sigmas = np.broadcast_to(np.asarray(bands_xyz, dtype=np.float64), centers.shape).copy()
        if uniform_index is not None:
            if not 0 <= uniform_index < len(centers):
                raise ValueError("Invalid uniform component slot")
            centers[uniform_index] = grid.bounds_xyz.mean(axis=1)
            sigmas[uniform_index] = 1.0
        if not np.isfinite(centers).all() or not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
            raise ValueError("Gaussian centers and positive component widths must be finite")

        self.grid = grid
        self.uniform_index = uniform_index
        self.axis_masses = []
        in_domain = []
        for axis, edges in enumerate(grid.edges_xyz):
            scaled = (edges[None, :] - centers[:, axis, None]) / sigmas[:, axis, None]
            raw = normal_interval(scaled[:, :-1], scaled[:, 1:])
            total = raw.sum(axis=1)
            if uniform_index is not None:
                raw[uniform_index] = grid.widths_xyz[axis] / (edges[-1] - edges[0])
                total[uniform_index] = 1.0
            if np.any(total <= 0):
                raise ValueError("A Gaussian component has zero mass inside the forecast domain")
            self.axis_masses.append(raw / total[:, None])
            in_domain.append(total)
        self.axis_masses = tuple(self.axis_masses)
        self.domain_masses = np.prod(in_domain, axis=0)

    def event_density(self, indices_xyz):
        events = self.grid.checked_indices(indices_xyz)
        mass = np.prod([values[:, events[:, axis]] for axis, values in enumerate(self.axis_masses)], axis=0)
        density = mass.T / self.grid.event_volume(events)[:, None]
        if self.uniform_index is not None:
            density[:, self.uniform_index] = 1.0 / self.grid.volume
        return density

    def _weights(self, weights, background):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != self.domain_masses.shape or np.any(weights < 0) or not np.isfinite(weights).all():
            raise ValueError("Expected finite nonnegative weights for every component")
        total = weights.sum()
        if total <= 0 or not 0 <= background <= 1:
            raise ValueError("Mixture total must be positive and background must lie in [0,1]")
        return weights / total

    def mixture_event_density(self, weights, indices_xyz, background=BACKGROUND):
        probabilities = self._weights(weights, background)
        return (1 - background) * (self.event_density(indices_xyz) @ probabilities) + background / self.grid.volume

    def _xy_tiles(self):
        nx, ny, nz = self.grid.shape_xyz
        # About one million XYZ cells per slab, but bound the pair-of-axes
        # temporary also for high-component-count KDEs.
        step = max(1, min(1_048_576 // nz, 2_097_152 // len(self.domain_masses)))
        return ((begin, min(begin + step, nx * ny)) for begin in range(0, nx * ny, step))

    def _tile_mass(self, begin, end, ax, ay, weighted_z):
        nx = self.grid.shape_xyz[0]
        iy, ix = np.divmod(np.arange(begin, end), nx)
        xy = np.ascontiguousarray(ax[:, ix] * ay[:, iy])
        return weighted_z.T @ xy

    def dense_mass(self, weights, background=BACKGROUND):
        """Diagnostic full mass array, ZYX. Normal scoring uses tiles without this allocation."""
        probabilities = self._weights(weights, background)
        nx, ny, nz = self.grid.shape_xyz
        result = np.empty((nz, nx * ny), dtype=np.float64)
        ax, ay, az = self.axis_masses
        weighted_z = az * ((1 - background) * probabilities)[:, None]
        dx, dy, dz = self.grid.widths_xyz
        for begin, end in self._xy_tiles():
            iy, ix = np.divmod(np.arange(begin, end), nx)
            volumes = dz[:, None] * (dy[iy] * dx[ix])[None, :]
            result[:, begin:end] = self._tile_mass(begin, end, ax, ay, weighted_z) + volumes * (background / self.grid.volume)
        return result.reshape(self.grid.shape_zyx)

    def budget_hits(self, weights, indices_xyz, budgets=BUDGETS, background=BACKGROUND):
        """Exact physical-rank membership, including the full cell that first crosses budget."""
        budgets = tuple(float(budget) for budget in budgets)
        if not budgets or len(set(budgets)) != len(budgets) or any(not 0 < b <= 1 for b in budgets):
            raise ValueError("Physical budgets must be distinct fractions in (0,1]")
        events = self.grid.checked_indices(indices_xyz)
        probabilities = self._weights(weights, background)
        if not len(events):
            return {budget: np.empty(0, dtype=bool) for budget in budgets}

        # Both floors are spatially constant in density and do not affect ranks.
        active = probabilities > 0
        if self.uniform_index is not None:
            active[self.uniform_index] = False
        if background == 1 or not active.any():
            prior = self.grid.flat_prefix_volume(events)
        else:
            prior = self._rank_volume(events, probabilities, active)
        return {budget: prior < self.grid.volume * budget for budget in budgets}

    def _rank_volume(self, events, probabilities, active):
        nx, _, nz = self.grid.shape_xyz
        cell_xy = events[:, 1] * nx + events[:, 0]
        cell_z = events[:, 2]
        dz_index = np.arange(nz)[:, None]
        dx, dy, dz = self.grid.widths_xyz
        ax, ay, az = (axis[active] for axis in self.axis_masses)
        weighted_z = az * probabilities[active, None]
        tiles = list(self._xy_tiles())

        def slab(begin, end):
            xy_index = np.arange(begin, end)
            iy, ix = np.divmod(xy_index, nx)
            volumes = dz[:, None] * (dy[iy] * dx[ix])[None, :]
            density = self._tile_mass(begin, end, ax, ay, weighted_z)
            density /= volumes
            return xy_index, volumes, density

        # Derive target thresholds using the same GEMM and division as all
        # comparisons. Recompute the few target tiles instead of caching them.
        thresholds = np.empty(len(events), dtype=np.float64)
        for begin, end in tiles:
            occupied = (cell_xy >= begin) & (cell_xy < end)
            if occupied.any():
                _, _, density = slab(begin, end)
                thresholds[occupied] = density[cell_z[occupied], cell_xy[occupied] - begin]

        prior = np.zeros(len(events), dtype=np.float64)
        for begin, end in tiles:
            xy_index, volumes, density = slab(begin, end)
            for j, (level, z, xy) in enumerate(zip(thresholds, cell_z, cell_xy, strict=True)):
                preceding = density > level
                preceding |= (density == level) & ((dz_index < z) | ((dz_index == z) & (xy_index < xy)))
                prior[j] += volumes[preceding].sum()
        return prior


@dataclass(frozen=True, order=True)
class Candidate:
    group: str
    sigma_xy_m: int
    sigma_z_m: int


CANDIDATES = tuple(Candidate(*choice) for choice in product(
    ("AB", "CD", "ALL"), (20, 40, 80, 160), (10, 20, 40, 80)
))


def _source_masks(bands):
    bands = np.asarray(bands)
    return {"AB": bands < 2, "ALL": np.ones(len(bands), dtype=bool), "CD": bands >= 2}


def kde_basis(grid, history_xyz, history_band, candidate):
    """Equal kernel weights before restriction; condition the sum on the whole domain."""
    selected = np.asarray(history_xyz)[_source_masks(history_band)[candidate.group]]
    if not len(selected):
        return GaussianBasis(grid, grid.bounds_xyz.mean(axis=1)[None, :], 1.0, uniform_index=0), np.ones(1)
    basis = GaussianBasis(grid, selected, (candidate.sigma_xy_m, candidate.sigma_xy_m, candidate.sigma_z_m))
    return basis, basis.domain_masses / basis.domain_masses.sum()


def select_kde(grid, validation_days):
    """Choose one bandwidth/history source only by validation event-mean density NLL."""
    n_events = 0
    losses = {candidate: 0.0 for candidate in CANDIDATES}
    fallback_days = {group: 0 for group in ("AB", "ALL", "CD")}
    bandwidths = (tuple(sorted({c.sigma_xy_m for c in CANDIDATES})),) * 2 + (
        tuple(sorted({c.sigma_z_m for c in CANDIDATES})),
    )
    for day in validation_days:
        events = grid.index_xyz(day.target_xyz)
        n_events += len(events)
        if not len(events):
            continue
        history = np.asarray(day.history_xyz)
        masks = _source_masks(day.history_band)
        for group, mask in masks.items():
            fallback_days[group] += not mask.any()
        raw_domain, raw_event = {}, {}
        for axis, (edges, widths) in enumerate(zip(grid.edges_xyz, bandwidths, strict=True)):
            origins = history[:, axis, None]
            for width in widths:
                raw_domain[axis, width] = normal_interval(
                    (edges[0] - origins) / width, (edges[-1] - origins) / width
                )
                raw_event[axis, width] = normal_interval(
                    (edges[events[:, axis]] - origins) / width,
                    (edges[events[:, axis] + 1] - origins) / width,
                )
        cell_volume = grid.event_volume(events)
        for candidate in CANDIDATES:
            source = masks[candidate.group]
            if not source.any():
                losses[candidate] += len(events) * np.log(grid.volume)
                continue
            x = candidate.sigma_xy_m
            z = candidate.sigma_z_m
            domain_mass = (raw_domain[0, x][source] * raw_domain[1, x][source] * raw_domain[2, z][source]).sum()
            target_mass = (raw_event[0, x][source] * raw_event[1, x][source] * raw_event[2, z][source]).sum(axis=0)
            density = ((1 - BACKGROUND) * target_mass / domain_mass / cell_volume + BACKGROUND / grid.volume)
            losses[candidate] -= np.log(density).sum()
    if not n_events:
        raise ValueError("KDE validation set has no target events")
    order = sorted(CANDIDATES, key=losses.__getitem__)
    winner = order[0]
    records = [{**asdict(candidate), "validation_events": n_events, "validated_positive_days_with_no_source": fallback_days[candidate.group],
                "mean_density_nll": float(losses[candidate] / n_events), "selected": candidate == winner}
               for candidate in order]
    return winner, records
