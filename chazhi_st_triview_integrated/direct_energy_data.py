"""Frozen cohorts and sparse raw-joule histories for direct energy forecasting."""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
ENVIRONMENT = WORKSPACE / "chazhi_environment_contribution"
NATIVE_CATALOG = WORKSPACE / "chazhi_st_event_process/catalog.py"
ZHAO_CATALOG = WORKSPACE / "chazhi_st_cross_workface/zhaolou/events_local_m.csv"
EPOCH = date(1970, 1, 1)
HISTORY_DAYS = 9
THRESHOLDS = {"6306": 10_000, "1208": 10_000, "7303": 5_000, "7304": 5_000}
VIEWS = {"XY": (1, 2), "XZ": (0, 2), "YZ": (0, 1)}
SPLITS = ("train", "validation", "evaluation")


def _module(path, name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _ordinal(value):
    """Beijing natural dates represented as days since 1970-01-01."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    return (date.fromisoformat(str(value)) - EPOCH).days


def _receipt(path):
    return {path.relative_to(WORKSPACE).as_posix(): sha256(path.read_bytes()).hexdigest()}


def _native(site):
    source = _module(NATIVE_CATALOG, "_direct_energy_native_catalog").load_site(site)
    cohort_path = ENVIRONMENT / "inputs" / f"release_strict_{site}.csv"
    cohort = pd.read_csv(cohort_path, dtype={"date": str, "split": str})
    dates = np.array([value.isoformat() for value in source.dates])
    strict = np.flatnonzero(source.strict)
    if not cohort.eligible_strict.eq(1).all() or not np.array_equal(cohort.date.to_numpy(), dates[strict]):
        raise ValueError(f"Strict dates do not match the native catalog for {site}")
    np.testing.assert_array_equal(cohort.split.to_numpy(), source.split[strict])
    cohort["day"] = np.array([_ordinal(value) for value in cohort.date], dtype=np.int64)
    event_day = _ordinal(source.dates[0]) + np.floor(source.times).astype(np.int64)
    provenance = {**source.source_hashes, **_receipt(cohort_path), **_receipt(NATIVE_CATALOG)}
    return (cohort, source.edges, event_day, source.voxels[:, ::-1], source.xyz,
            source.energy_j, source.event_ids, provenance)


def _zhaolou(site):
    module_path = ENVIRONMENT / "site_data.py"
    source = _module(module_path, "_direct_energy_zhao_catalog").load_site(
        site, THRESHOLDS[site], zhaolou_local=True,
    )
    # Match the original 25/25/10 m nominal rectangular grid, including its
    # equal subdivision of any axis whose extent is not a multiple of the step.
    edges = tuple(np.linspace(lo, hi, 1 + int(np.ceil((hi - lo) / step)))
                  for (lo, hi), step in zip(source.bounds, (25., 25., 10.), strict=True))
    event_xyz = source.events[["x", "y", "z"]].to_numpy(dtype=np.float64)
    voxels_xyz = np.column_stack([
        np.minimum(np.searchsorted(axis, coordinate, side="right") - 1, len(axis) - 2)
        for coordinate, axis in zip(event_xyz.T, edges, strict=True)
    ])
    # This intake has no event ID field. Preserve the filtered-catalogue order
    # and give repeated times/positions separate IDs for paired scoring.
    event_ids = np.array([f"{site}:catalogue:{index + 1}" for index in range(len(event_xyz))])
    provenance = {**_receipt(ZHAO_CATALOG), **_receipt(module_path)}
    return (source.days.copy(), edges, source.events.day.to_numpy(dtype=np.int64), voxels_xyz[:, ::-1],
            event_xyz, source.events.energy_j.to_numpy(dtype=np.float64), event_ids, provenance)


@dataclass(frozen=True)
class DirectEnergyDay:
    date: str
    day: int
    split: str
    targets_zyx: np.ndarray
    target_xyz_m: np.ndarray
    energy_j: np.ndarray
    event_ids: np.ndarray
    actual_j: float
    recent9_j: float
    shape: tuple[int, int, int]

    @property
    def n_cd(self):
        return len(self.energy_j)

    def target_energy_grid(self, dtype=np.float32):
        """Materialize a raw-J grid only when a caller needs a dense target."""
        values = np.zeros(self.shape, dtype=dtype)
        np.add.at(values, tuple(self.targets_zyx.T), self.energy_j)
        return values


class DirectEnergySite:
    def __init__(self, name, history_scope):
        if name not in THRESHOLDS:
            raise ValueError(f"No direct energy cohort for {name!r}")
        self.name = name
        self.threshold_j = THRESHOLDS[name]
        self.history_scope = self._scope(history_scope)
        sources = _native(name) if name in ("6306", "1208") else _zhaolou(name)
        (self.cohort, self.edges_xyz, self.event_day, self.event_voxels_zyx, self.event_xyz,
         self.event_energy_j, self.event_ids, self.provenance) = sources
        self.shape = tuple(len(axis) - 1 for axis in self.edges_xyz[::-1])
        self.view_shapes = {view: (self.shape[axes[0]], self.shape[axes[1]]) for view, axes in VIEWS.items()}
        if (not self.cohort.day.is_unique or not self.cohort.day.is_monotonic_increasing
                or not np.all(self.event_day[1:] >= self.event_day[:-1])):
            raise ValueError(f"Unsorted or repeated issue dates in {name}")
        if (not np.isfinite(self.event_energy_j).all() or (self.event_energy_j < 0).any()
                or (self.event_voxels_zyx < 0).any() or (self.event_voxels_zyx >= self.shape).any()):
            raise ValueError(f"Event energy or voxel index is outside the frozen range for {name}")
        self.splits = {split: tuple(self.cohort.loc[self.cohort.split.eq(split), "date"]) for split in SPLITS}
        if not all(self.splits.values()) or set(self.cohort.split) != set(SPLITS) or any(
            self.splits[left][-1] >= self.splits[right][0] for left, right in zip(SPLITS[:-1], SPLITS[1:], strict=True)
        ):
            raise ValueError(f"Nonchronological direct energy cohort for {name}")
        self._issue_rows = self.cohort.set_index("day", verify_integrity=True)
        self._target = self.event_energy_j >= self.threshold_j
        start, stop = np.searchsorted(self.event_day, [self.cohort.day, self.cohort.day + 1])
        count = np.r_[0, np.cumsum(self._target, dtype=np.int64)]
        np.testing.assert_array_equal(count[stop] - count[start], self.cohort.n_cd)
        self._projection_cache = {}

    @staticmethod
    def _scope(scope):
        if scope not in ("target", "all"):
            raise ValueError(f"Unknown direct-energy history scope {scope!r}")
        return scope

    def _issue(self, value):
        day = _ordinal(value)
        if day not in self._issue_rows.index:
            raise ValueError(f"Date {value} is outside the frozen {self.name} cohort")
        return day

    def _events(self, first, last, scope):
        start, stop = np.searchsorted(self.event_day, [first, last])
        rows = np.arange(start, stop, dtype=np.intp)
        return rows[self._target[rows]] if scope == "target" else rows

    def history_events(self, day, scope=None):
        """Return pre-issue sparse voxels and original J for [D−9, D)."""
        issue = self._issue(day)
        selected = self._events(issue - HISTORY_DAYS, issue, self._scope(self.history_scope if scope is None else scope))
        return self.event_voxels_zyx[selected], self.event_energy_j[selected]

    def _sparse_planes(self, day, scope):
        key = (day, scope)
        if key not in self._projection_cache:
            selected = self._events(day, day + 1, scope)
            voxels = self.event_voxels_zyx[selected]
            energy = self.event_energy_j[selected]
            planes = {}
            for name, axes in VIEWS.items():
                placement = np.ravel_multi_index(voxels[:, axes].T, self.view_shapes[name])
                occupied, inverse = np.unique(placement, return_inverse=True)
                planes[name] = (occupied, np.bincount(inverse, weights=energy, minlength=len(occupied)))
            self._projection_cache[key] = planes
        return self._projection_cache[key]

    def history_planes(self, day, scope=None, *, dtype=np.float32):
        """Get raw-J planes as [oldest…newest, row, col] on each native projection."""
        issue = self._issue(day)
        scope = self._scope(self.history_scope if scope is None else scope)
        output = {name: np.zeros((HISTORY_DAYS, *shape), dtype=dtype) for name, shape in self.view_shapes.items()}
        for frame, source in enumerate(range(issue - HISTORY_DAYS, issue)):
            for name, (indices, energy) in self._sparse_planes(source, scope).items():
                output[name][frame].ravel()[indices] = energy
        return output

    def day(self, day):
        """Return target events and score totals; history remains separately callable."""
        issue = self._issue(day)
        row = self._issue_rows.loc[issue]
        selected = self._events(issue, issue + 1, "target")
        values = self.event_energy_j[selected]
        history = self._events(issue - HISTORY_DAYS, issue, "target")
        return DirectEnergyDay(row.date, issue, row.split, self.event_voxels_zyx[selected],
                               self.event_xyz[selected], values, self.event_ids[selected],
                               float(values.sum(dtype=np.float64)),
                               float(self.event_energy_j[history].sum(dtype=np.float64) / HISTORY_DAYS), self.shape)


def load_site(site, *, history_scope="target"):
    """Open an original cohort with target-only or optional all-catalogue histories."""
    return DirectEnergySite(str(site), history_scope)
