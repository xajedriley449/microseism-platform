"""Frozen 1208 experimental cohort, sparse catalogue and feature construction."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import pairwise
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from catalog import ROOT, days_between, read_csv, read_json, sha256


AXES = ("X", "Y", "Z")
VIEW_AXES_ZYX = {"XY": (1, 2), "XZ": (0, 2), "YZ": (0, 1)}
HISTORY_CHANNELS = ("AB", "CD")
MINING_CHANNELS = ("a1", "S3", "S7", "L", "R", "a1_valid", "S3_valid", "S7_valid", "L_valid", "R_valid")


@dataclass(frozen=True)
class CatalogDay:
    xyz_m: np.ndarray
    zyx: np.ndarray
    bands: np.ndarray
    event_ids: tuple[str, ...]
    source_rows: np.ndarray


@dataclass(frozen=True)
class PilotDay:
    day: str
    split: str
    n_cd: int
    cd_zyx: np.ndarray
    cd_xyz_m: np.ndarray
    cd_event_ids: tuple[str, ...]
    cd_source_rows: np.ndarray
    history_days: tuple[str, ...]
    advance_days: tuple[str, ...]
    advance_m: np.ndarray
    advance_sources: tuple[str, ...]


@dataclass(frozen=True)
class ProjectionDay:
    flat_index: np.ndarray
    count: np.ndarray


class SpatialPilotData:
    def __init__(self, config, edges, days, splits, catalog_days, geology_z, checks):
        self.config = config
        self.edges = edges
        self.shape = tuple(len(edges[axis]) - 1 for axis in reversed(AXES))
        self.view_shapes = {view: tuple(self.shape[axis] for axis in pair) for view, pair in VIEW_AXES_ZYX.items()}
        self.days = days
        self.splits = splits
        self.catalog_days = catalog_days
        self.geology_z = geology_z
        self.geology_slots = tuple(config["geology"]["slots"])
        self.checks = checks
        train_inputs = sorted({day for target in splits["train"] for day in days[target].history_days})
        history_inputs = sorted({day for target in days.values() for day in target.history_days})
        self.history_fit_days = tuple(train_inputs)
        self._sparse = {
            view: {day: project_day(catalog_days[day], pair, self.view_shapes[view]) for day in history_inputs}
            for view, pair in VIEW_AXES_ZYX.items()
        }
        self.history_normalization = {
            view: fit_history_normalization(self._sparse[view], train_inputs, shape)
            for view, shape in self.view_shapes.items()
        }
        self.mining_q95_m = max(1.0, float(np.quantile([days[day].advance_m[-1] for day in splits["train"]], 0.95)))

    def history(self, day: str, view: str, normalize: bool = False) -> np.ndarray:
        """Return [D−9 to D−1, AB/CD, vertical axis, horizontal axis]."""
        dates = self.days[day].history_days
        height, width = self.view_shapes[view]
        output = np.zeros((len(dates), 2, height, width), dtype=np.float32)
        for frame, source in zip(output, dates, strict=True):
            counts = self._sparse[view][source]
            frame.ravel()[counts.flat_index] = np.log1p(counts.count.astype(np.float32))
        if normalize:
            mean, std = self.history_normalization[view]
            output -= mean[None, :, None, None]
            output /= std[None, :, None, None]
        return output

    def history_zyx(self, day: str, band: str) -> np.ndarray:
        """Return [event, ZYX] from D−9 to D−1, keeping repeated cells."""
        if band not in HISTORY_CHANNELS:
            raise ValueError(f"Expected AB or CD history, got {band!r}")
        result = []
        for source in self.days[day].history_days:
            event = self.catalog_days[source]
            is_cd = event.bands >= 2
            result.append(event.zyx[is_cd if band == "CD" else ~is_cd])
        return np.concatenate(result, axis=0)

    def mining(self, day: str) -> np.ndarray:
        """Five lagged 6306-style daily-advance features and five validity bits."""
        advance = self.days[day].advance_m
        latest, previous = advance[-1], advance[-2]
        moved = np.flatnonzero(advance > 0)
        stopped = len(advance) - 1 - moved[-1] if moved.size else len(advance)
        totals = np.array([latest, advance[-3:].sum(), advance.sum()])
        scales = self.mining_q95_m * np.array([1, 3, 7])
        scaled = np.log1p(totals) / np.log1p(scales)
        return np.array([*scaled, stopped / 7, previous == 0 and latest > 0,
                         1, 1, 1, 1, 1], dtype=np.float32)


def make_edges(grid):
    step = float(grid["cell_m"])
    edges = {}
    for axis, (lower, upper) in zip(AXES, grid["bounds_xyz_m"], strict=True):
        size = round((upper - lower) / step)
        if size <= 0 or not isclose(lower + size * step, upper):
            raise ValueError(f"Invalid {axis} grid bounds for a {step:g} m step")
        edges[axis] = np.linspace(lower, upper, size + 1)
    return edges


def load_events(source, edges, thresholds, calendar):
    grouped = defaultdict(list)
    used_ids = set()
    for row in read_csv(source):
        stamp = datetime.fromisoformat(row["timestamp"])
        day = stamp.date().isoformat()
        event_id = row["event_id"]
        energy = float(row["energy_j"])
        band = int(row["energy_band"])
        if (stamp.utcoffset() != timedelta(hours=8) or day not in calendar or not event_id or event_id in used_ids
                or not isfinite(energy) or energy < 0 or band != bisect_right(thresholds, energy)):
            raise ValueError(f"Invalid event in frozen catalogue: {event_id}")
        used_ids.add(event_id)
        xyz = tuple(float(row[key]) for key in ("local_x_m", "local_y_m", "z_m"))
        grouped[day].append((stamp, int(row["source_row"]), event_id, xyz, band))

    events = {}
    totals = np.zeros(4, dtype=np.int64)
    for day, daily in calendar.items():
        ordered = sorted(grouped[day])
        xyz_m = np.array([item[3] for item in ordered], dtype=np.float64).reshape(-1, 3)
        indices_xyz = []
        for axis, values in zip(AXES, xyz_m.T, strict=True):
            axis_edges = edges[axis]
            valid = np.isfinite(values) & (values >= axis_edges[0]) & (values <= axis_edges[-1])
            if not valid.all():
                bad = ordered[int(np.flatnonzero(~valid)[0])][2]
                raise ValueError(f"{axis} for {bad} is outside the pilot rectangle")
            index = np.searchsorted(axis_edges, values, side="right") - 1
            indices_xyz.append(np.minimum(index, len(axis_edges) - 2))
        zyx = np.column_stack(indices_xyz[::-1]).astype(np.int32)
        bands = np.array([item[4] for item in ordered], dtype=np.uint8)
        abcd = np.bincount(bands, minlength=4)
        totals += abcd
        if len(ordered) != int(daily["n_catalog"]) or (daily["n_cd"] and not np.array_equal(
                abcd, [int(daily[f"n_{level}"]) for level in "abcd"])):
            raise ValueError(f"Frozen catalogue and calendar disagree on {day}")
        if bool(ordered) != (daily["catalog_status"] == "catalog_has_records"):
            raise ValueError(f"Frozen catalogue and calendar status disagree on {day}")
        events[day] = CatalogDay(xyz_m, zyx, bands, tuple(item[2] for item in ordered),
                                 np.array([item[1] for item in ordered], dtype=np.int32))
    return events, totals.tolist()


def reported_advance(row):
    text, label = row["direct_report_daily_advance_m"], "direct_report"
    if not text and row["advance_step_mismatch"] != "1":
        text, label = row["daily_advance_m"], "early_advance_table"
    if not text:
        return None
    value = float(text)
    if not isfinite(value) or value < 0:
        raise ValueError(f"Invalid reported daily advance on {row['date']}: {text}")
    return value, label


def prior_days(day, lags):
    start = date.fromisoformat(day)
    return tuple((start - timedelta(days=lag)).isoformat() for lag in lags)


def choose_cohort(config, calendar, events):
    history_lags = config["cohort"]["history_lags_days"]
    advance_lags = config["cohort"]["advance_lags_days"]
    if history_lags != list(range(9, 0, -1)) or advance_lags != list(range(8, 1, -1)):
        raise ValueError("The pilot requires strict D−9…D−1 history and D−8…D−2 advance")
    known = {day for day, row in calendar.items()
             if row["catalog_status"] in {"catalog_has_records", "report_confirmed_zero"} and row["n_cd"] != ""}
    advance = {day: value for day, row in calendar.items() if (value := reported_advance(row)) is not None}
    targets = {}
    splits = {}
    for split, limits in config["splits"].items():
        selected = []
        for day in days_between(*limits):
            if day in targets:
                raise ValueError(f"Target day {day} occurs in more than one split")
            if day not in known or calendar[day]["sos_matches_cd"] != "True":
                continue
            history_days = prior_days(day, history_lags)
            advance_days = prior_days(day, advance_lags)
            if not known.issuperset(history_days) or not all(prior in advance for prior in advance_days):
                continue
            values, sources = zip(*(advance[prior] for prior in advance_days), strict=True)
            event = events[day]
            cd = event.bands >= 2
            targets[day] = PilotDay(day, split, int(cd.sum()), event.zyx[cd], event.xyz_m[cd],
                                    tuple(event_id for event_id, is_cd in zip(event.event_ids, cd, strict=True) if is_cd),
                                    event.source_rows[cd], history_days, advance_days, np.array(values), sources)
            selected.append(day)
        splits[split] = tuple(selected)
    checks = {
        split: {"days": len(selected), "cd_events": sum(targets[day].n_cd for day in selected),
                "positive_days": sum(targets[day].n_cd > 0 for day in selected)}
        for split, selected in splits.items()
    }
    if checks != config["cohort"]["expected"]:
        raise ValueError(f"Frozen cohort changed: {checks}")
    return targets, splits, checks


def project_day(event, axis_pair, shape):
    v, h = event.zyx[:, axis_pair].T
    index = np.ravel_multi_index((event.bands >= 2, v, h), (2, *shape))
    occupied, count = np.unique(index, return_counts=True)
    return ProjectionDay(occupied.astype(np.int32), count.astype(np.int32))


def fit_history_normalization(sparse, fit_days, shape):
    n_cells = int(np.prod(shape))
    denom = len(fit_days) * n_cells
    total = np.zeros(2, dtype=np.float64)
    squares = np.zeros(2, dtype=np.float64)
    for date_key in fit_days:
        counts = sparse[date_key]
        values = np.log1p(counts.count.astype(np.float64))
        channel = counts.flat_index // n_cells
        total += np.bincount(channel, weights=values, minlength=2)
        squares += np.bincount(channel, weights=values ** 2, minlength=2)
    mean = total / denom
    std = np.sqrt(np.maximum(0.0, squares / denom - mean ** 2))
    if (std <= 0).any():
        raise ValueError("Training history lacks variance in an energy channel")
    return mean.astype(np.float32), std.astype(np.float32)


def geology_fractions(source, z_edges, config):
    slots = config["slots"]
    if len(slots) != 16 or slots[-1] != "unknown" or config["vertical_offset_m"] != 0:
        raise ValueError("Expected sixteen K47 channels with native elevations and unknown in the last slot")
    named = {slot: i for i, slot in enumerate(slots[:-1]) if slot is not None}
    layers = read_csv(source)
    strata = []
    for row in layers:
        label = row["coal_seam"] or row["lithology"]
        if not label:
            continue
        lower, upper = (float(row[key]) for key in ("section_bottom_elevation_m", "section_top_elevation_m"))
        if label not in named or not lower < upper:
            raise ValueError(f"Invalid named K47 interval {row['interval_id']}")
        strata.append((lower, upper, named[label]))
    if len(strata) != 49 or any(older[1] > newer[0] for older, newer in pairwise(sorted(strata))):
        raise ValueError("K47 expected 49 mutually disjoint mapped intervals")
    thickness = np.zeros((len(slots), len(z_edges) - 1), dtype=np.float64)
    for lower, upper, channel in strata:
        thickness[channel] += np.maximum(0.0, np.minimum(upper, z_edges[1:]) - np.maximum(lower, z_edges[:-1]))
    widths = np.diff(z_edges)
    thickness[-1] = np.maximum(0.0, widths - thickness[:-1].sum(axis=0))
    fractions = thickness / widths
    if not np.allclose(fractions.sum(axis=0), 1.0, rtol=0, atol=1e-9):
        raise ValueError("K47 fractions do not conserve true vertical cell thickness")
    return fractions.astype(np.float32)


def load_spatial_pilot(project: Path | None = None) -> SpatialPilotData:
    """Load and verify the pinned experiment without writing files or running models."""
    root = ROOT if project is None else Path(project)
    config_path = root / "config/spatial_pilot.json"
    config = read_json(config_path)
    source = root / "data/source"
    hashes = {name: sha256(source / name) for name in config["sources"]}
    if hashes != config["sources"]:
        raise ValueError("Canonical inputs no longer match the frozen spatial pilot source hashes")
    domain = read_json(root / "config/domain.json")
    calendar_rows = read_csv(source / "daily_catalog.csv")
    calendar = {row["date"]: row for row in calendar_rows}
    if list(calendar) != days_between(*domain["calendar"]) or len(calendar) != len(calendar_rows):
        raise ValueError("The source ledger does not match the frozen calendar")
    edges = make_edges(config["grid"])
    events, totals = load_events(source / "events_local.csv", edges, domain["energy_edges_j"], calendar)
    if totals != config["grid"]["expected_catalog_abcd"]:
        raise ValueError(f"Frozen catalogue totals changed: {totals}")
    days, splits, checks = choose_cohort(config, calendar, events)
    geology_z = geology_fractions(source / "k47_section_layers.csv", edges["Z"], config["geology"])
    audit = {"catalog_abcd": totals, "cohort": checks, "config_sha256": sha256(config_path), "source_sha256": hashes}
    return SpatialPilotData(config, edges, days, splits, events, geology_z, audit)
