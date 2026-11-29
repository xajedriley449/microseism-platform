"""Build ZhaoLou 7303/7304 fold inputs from dated engineering evidence and audited catalogs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "chazhi_st_cross_workface/zhaolou"
ENGINEERING = HERE.parent / "chazhi_environment_contribution/inputs"
FRAME = HERE / "zhaolou_frames.json"
CELL_M = 5.0
BUFFER_M = 300.0


@dataclass(frozen=True)
class Site:
    name: str
    dates: np.ndarray
    edges: tuple[np.ndarray, np.ndarray]
    eligible: np.ndarray
    event_day: np.ndarray
    event_id: np.ndarray
    event_xy: np.ndarray
    event_cells: np.ndarray
    event_energy: np.ndarray
    face_x: np.ndarray
    y_center: np.ndarray
    y_width: np.ndarray
    advance: np.ndarray
    panel_bounds: tuple[float, float, float, float]
    provenance: dict
    front_age: np.ndarray


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge_grid(low, high):
    start = np.floor((low - BUFFER_M) / CELL_M) * CELL_M
    stop = np.ceil((high + BUFFER_M) / CELL_M) * CELL_M
    return np.linspace(start, stop, round((stop - start) / CELL_M) + 1)


def lagged_progress(frame):
    daily = pd.to_numeric(frame.daily_mean_m, errors="raise").astype(float)
    daily = daily.mask(frame.date.eq("2025-03-15"))
    predictions = [daily.shift(2).rolling(window, min_periods=window).sum() for window in (1, 3, 7)]
    return np.column_stack(predictions)


def input_fronts(name, issue, origin, axes, y0, y1):
    if name == "7303":
        source = ENGINEERING / "7303_front_snapshots.csv"
        data = pd.read_csv(source, dtype={"observation_date": str})
        source_date = "observation_date"
        columns = [f"{side}_{axis}_m" for side in ("track", "transport") for axis in "xy"]
        max_age = 55
    else:
        source = ENGINEERING / "7304_front_registration.csv"
        data = pd.read_csv(source, dtype={"date": str})
        data = data.loc[data.date.ne("2025-03-15")]
        source_date = "date"
        columns = [f"{side}_{axis}" for side in ("track", "transport") for axis in "xy"]
        max_age = 7
    dates = data[source_date].to_numpy(dtype="datetime64[D]")
    if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise ValueError(f"{name} source front observation dates must be strictly increasing")
    raw_endpoints = data[columns].to_numpy(dtype=float).reshape(-1, 2, 2)
    front_xy = (raw_endpoints - origin) @ axes
    cutoff = issue - np.timedelta64(2, "D")
    candidate = np.searchsorted(dates, cutoff, side="right") - 1
    safe = np.maximum(candidate, 0)
    age = (issue - dates[safe]) / np.timedelta64(1, "D")
    accepted = (candidate >= 0) & (age >= 2) & (age <= max_age)
    front = np.where(accepted, front_xy[safe, :, 0].mean(axis=1), np.nan)
    center = np.where(accepted, front_xy[safe, :, 1].mean(axis=1), (y0 + y1) / 2)
    width = np.where(accepted, np.ptp(front_xy[safe, :, 1], axis=1), y1 - y0)
    if (width <= 0).any():
        raise ValueError(f"{name} registered front has nonpositive lateral width")
    return front, center, width, np.where(accepted, age, np.nan), source, max_age


def load_zhaolou(name):
    if name not in {"7303", "7304"}:
        raise ValueError(f"Unexpected ZhaoLou workface {name}")
    evidence = json.loads(FRAME.read_text(encoding="utf-8"))[name]
    day_path, event_path = AUDIT / "daily_activity.csv", AUDIT / "events_local_m.csv"
    days = pd.read_csv(day_path, dtype={"face": str, "date": str})
    days = days.loc[days.face.eq(name)].sort_values("date").reset_index(drop=True)
    day_array = days.date.to_numpy(dtype=str)
    calendar = pd.to_datetime(day_array, format="%Y-%m-%d")
    if not np.all(np.diff(calendar.values) == np.timedelta64(1, "D")):
        raise ValueError(f"{name} has an unexpected date gap or duplicate")
    events = pd.read_csv(event_path, dtype={"catalogue": str, "timestamp": str})
    events["event_id"] = name + "_audited_" + events.index.map(str)
    events = events.loc[events.catalogue.eq(name) & events.use_for_daily_counts].copy()
    idx = pd.Index(day_array).get_indexer(events.timestamp.str[:10])
    if (idx < 0).any():
        raise ValueError(f"{name} event falls outside the audit calendar")
    observed = np.bincount(idx, minlength=len(days))
    np.testing.assert_array_equal(observed, days.main_unmarked_total.to_numpy())
    raw_points = events[["raw_x_m", "raw_y_m"]].to_numpy(dtype=float)
    origin = np.asarray(evidence["origin_cad_xy"], dtype=float)
    transform = np.asarray(evidence["local_axes_cad_columns"], dtype=float)
    np.testing.assert_allclose(transform.T @ transform, np.eye(2), atol=1e-10, rtol=0)
    local = (raw_points - origin) @ transform
    x0, x1, y0, y1 = map(float, evidence["panel_bounds"])
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"{name} engineering panel support is empty")
    edges = (edge_grid(x0, x1), edge_grid(y0, y1))
    valid = np.logical_and.reduce([(value >= edge[0]) & (value <= edge[-1]) for value, edge in zip(local.T, edges, strict=True)])
    cells = np.column_stack([np.clip(np.searchsorted(edge, value[valid], side="right") - 1, 0, len(edge) - 2)
                             for value, edge in zip(local.T, edges, strict=True)])
    eligible = days.catalogue_total.to_numpy() > 0
    eligible[[0, -1]] = False
    advance = lagged_progress(days)
    if name == "7303":
        if np.isfinite(advance).any():
            raise ValueError("A new 7303 engineering series needs its provenance checked before inclusion")
    front, y_center, y_width, front_age, front_path, max_age = input_fronts(
        name, calendar.values.astype("datetime64[D]"), origin, transform, y0, y1)
    energies = pd.to_numeric(events.energy_j, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(energies).all() or (energies < 0).any():
        raise ValueError(f"Invalid {name} energy in the audited catalogue")
    selected = valid & eligible[idx]
    evidence.update({
        "catalogue": "Audited main-panel prefix, explicit blast wording excluded, unknown blast status retained",
        "energy_units": "J", "grid_step_m": CELL_M, "plan_buffer_m_each_direction": BUFFER_M,
        "front_assumed_reporting_cutoff_days": 2,
        "max_front_age_days": max_age,
        "front_inputs": ("Latest engineering survey or CAD+daily chainage front dated no later than D−2. "
                         "7304 excludes the nonmonotone 2025-03-15 registration. 7303 uses dated snapshots "
                         "without future interpolation. Actual delivery timestamps are unavailable."),
        "advance_columns": ["D-2", "D-4..D-2", "D-8..D-2"],
        "missing_advances": "NaN retained, never silently replaced by zero",
        "scoring_day_rule": "Require some raw catalog entry on the day and exclude boundary dates; independent online coverage is unavailable.",
        "scoring_diagnostics": {
            "days": int(eligible.sum()), "days_with_d2_chainage_proxy": int((eligible & np.isfinite(front)).sum()),
            "days_with_all_lagged_advance": int((eligible & np.isfinite(advance).all(axis=1)).sum()),
            "events_kept": int(selected.sum()), "events_outside_fixed_engineering_grid": int((~valid).sum()),
            "ge1000j_kept": int(np.count_nonzero(selected & (energies >= 1000))),
            "ge10000j_kept": int(np.count_nonzero(selected & (energies >= 10000))),
        },
        "input_sha256": {p.name: sha(p) for p in (day_path, event_path, FRAME, front_path)},
    })
    return Site(name, day_array, edges, eligible, idx[valid], events.event_id.to_numpy(dtype=str)[valid], local[valid],
                cells, energies[valid], front, y_center, y_width, advance, (x0, x1, y0, y1), evidence, front_age)


if __name__ == "__main__":
    for face in ("7303", "7304"):
        site = load_zhaolou(face)
        print(json.dumps({"site": site.name, "panel_bounds": site.panel_bounds, **site.provenance["scoring_diagnostics"]},
                         ensure_ascii=False))
