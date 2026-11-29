"""Read-only 6306 catalog and shared historical replay inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "chazhi_6306_new6"
SOURCE_SRC = SOURCE / "src"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE_SRC))

from mining_features import build as build_mining_history
from triview_joint_field import GridGeometry
from vertical_mining_ablation import borehole170_proxy
from vertical_projection_baseline import domain_edges


CATALOG = SOURCE / "data/source/events_local.csv"
CANONICAL = SOURCE / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
POSITIONS = SOURCE / "data/reference/mining_positions_calibrated.csv"
VIEWS = ("xy", "xz", "yz")
SEEDS = (42, 43, 44)
EXPECTED = {"train": (164, 515), "validation": (29, 36), "evaluation": (107, 139)}
LOOKBACK = 9
GRID_STRIDE = 3


@dataclass(frozen=True)
class Event:
    source_row: str
    event_id: str
    band: int
    xyz: tuple
    cell: tuple


@dataclass(frozen=True)
class Replay:
    dates: np.ndarray
    geometry: GridGeometry
    events: list
    days: dict
    histories: dict
    mining: dict
    mining_trace: list
    geology: np.ndarray
    sha256: dict


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def nested_axis(edges):
    edges = np.asarray(edges, dtype=np.float64)
    return edges[np.r_[np.arange(0, len(edges) - 1, GRID_STRIDE), len(edges) - 1]]


def cell_index(value, edges):
    return min(len(edges) - 2, int(np.searchsorted(edges, value, side="right") - 1))


def make_mining(dates, train, geometry):
    historical, trace, _ = build_mining_history(dates, train)
    positions = {r["source_day"]: r for r in read_rows(POSITIONS)}
    x = (geometry.x_edges[:-1] + geometry.x_edges[1:]) / 2
    y = (geometry.y_edges[:-1] + geometry.y_edges[1:]) / 2
    xx, yy = np.meshgrid(x, y)
    xy = np.zeros((len(dates), 15, len(y), len(x)), dtype=np.float32)
    xy[:, 5:] = historical[:, :, None, None]
    for day in range(2, len(dates)):
        row = positions.get(dates[day - 2], {})
        valid = row.get("chainage_status") == "reported_valid" and row.get("interpolated", "0") not in ("1", "true")
        trace[day].update(geometry_date=dates[day - 2], geometry_valid=int(valid))
        if valid:
            dx = (xx - float(row["face_u_m"])) / 80
            dy = (yy - (float(row["v_min_m"]) + float(row["v_max_m"])) / 2) / 80
            xy[day, :5] = np.stack((dx, abs(dx), dy, abs(dy), np.ones_like(dx)))
    nz = geometry.shape[0]
    xz = np.broadcast_to(xy.mean(axis=2)[:, :, None], (len(dates), 15, nz, len(x)))
    yz = np.broadcast_to(xy.mean(axis=3)[:, :, None], (len(dates), 15, nz, len(y)))
    return dict(xy=xy, xz=xz, yz=yz), trace


def load_replay():
    config, x, y, z = domain_edges()
    native = (z, y, x)
    geometry = GridGeometry(*map(nested_axis, (x, y, z)))
    dates = np.arange(np.datetime64(config["calendar"][0]), np.datetime64(config["calendar"][1]) + 1).astype(str)
    date_index = {date: i for i, date in enumerate(dates)}
    events = [[] for _ in dates]
    nz, ny, nx = geometry.shape
    histories = {view: np.zeros((len(dates), 2, *shape), dtype=np.float32) for view, shape in
                 zip(VIEWS, ((ny, nx), (nz, nx), (nz, ny)))}
    native_keys = {}
    totals = np.zeros(4, dtype=int)
    for row in read_rows(CATALOG):
        xyz = tuple(float(row[f]) for f in ("local_x_m", "local_y_m", "z_m"))
        if not all(axis[0] <= v <= axis[-1] for axis, v in zip(native, xyz[::-1])):
            continue
        day = date_index[row["timestamp"][:10]]
        band = int(np.searchsorted(config["energy_edges_j"], float(row["energy_j"]), side="right"))
        index = tuple(cell_index(v, axis) for v, axis in zip(xyz[::-1], native))
        iz, iy, ix = coarse = tuple(i // GRID_STRIDE for i in index)
        event = Event(row["source_row"], row["event_id"], band, xyz, coarse)
        events[day].append(event)
        native_keys[event.event_id] = index
        totals[band] += 1
        group = int(band >= 2)
        histories["xy"][day, group, iy, ix] += 1
        histories["xz"][day, group, iz, ix] += 1
        histories["yz"][day, group, iz, iy] += 1

    if tuple(totals) != (6553, 6088, 637, 54):
        raise ValueError(f"Unexpected catalog band counts: {totals}")
    calendar = {
        "train": dates <= config["splits"]["train_end"],
        "validation": np.char.startswith(dates, str(config["splits"]["validation_year"])),
        "evaluation": dates >= config["splits"]["evaluation_start"],
    }
    counts = np.array([sum(e.band >= 2 for e in rows) for rows in events])
    eligible = (np.arange(len(dates)) >= LOOKBACK) & (counts > 0)
    days = {split: np.flatnonzero(mask & eligible) for split, mask in calendar.items()}
    sizes = {split: (len(ids), int(counts[ids].sum())) for split, ids in days.items()}
    if sizes != EXPECTED:
        raise ValueError(f"Unexpected replay denominators: {sizes}")
    keys = {(split, dates[day], e.source_row, e.event_id, e.band, *native_keys[e.event_id])
            for split in ("validation", "evaluation") for day in days[split] for e in events[day] if e.band >= 2}
    reference = {(r["split"], r["date"], r["source_row"], r["event_id"], int(r["energy_band"]),
                  *(int(r[key]) for key in ("iz", "iy", "ix"))) for r in read_rows(CANONICAL)}
    if keys != reference or len(reference) != 175:
        raise ValueError("Validation/evaluation event keys differ from the 6306 canonical queue")

    for raw in histories.values():
        np.log1p(raw, out=raw)
    mining, mining_trace = make_mining(dates, np.flatnonzero(calendar["train"]), geometry)
    geology = borehole170_proxy(geometry.z_edges, np.array([0.0, 1.0]))[:, :, 0]
    tracked = [CATALOG, CANONICAL, POSITIONS, SOURCE / "config/domain.json",
               SOURCE / "data/reference/production_daily.csv", SOURCE / "stratified_count_reconstruction/profile_excerpt.csv"]
    sha256 = {p.relative_to(SOURCE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    return Replay(dates, geometry, events, days, histories, mining, mining_trace, geology, sha256)


def replay_protocol(replay):
    geo = replay.geometry
    return {
        "catalog_range": replay.dates[[0, -1]].tolist(),
        "split": {split: {"first_active_date": replay.dates[ids[0]], "last_active_date": replay.dates[ids[-1]],
                          "active_dates": EXPECTED[split][0], "cd_events": EXPECTED[split][1]}
                  for split, ids in replay.days.items()},
        "energy_threshold_j": 10000,
        "event_history": "D-9 through D-1; separate AB and CD daily log1p count projections",
        "mining_history": "D-8 through D-2 report summaries; D-2 report-derived CAD position proxy",
        "mining_visibility": "historical report delay assumed; no target-day operations; retrospective CAD calibration",
        "geology": "static 170 borehole interval proportions, horizontally broadcast",
        "grid_edges_m": {axis: getattr(geo, f"{axis}_edges").tolist() for axis in "xyz"},
        "grid_stride_over_native": GRID_STRIDE,
        "grid_shape_zyx": list(geo.shape),
        "domain_volume_m3": float(geo.volume.sum(dtype=np.float64)),
        "input_sha256": replay.sha256,
    }


if __name__ == "__main__":
    data = load_replay()
    print(json.dumps(replay_protocol(data), ensure_ascii=False, indent=2))
