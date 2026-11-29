"""Cohorts and causal features for the matched C+D transfer experiment."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = date(2023, 2, 28)
CAL_END = date(2023, 3, 31)
TEST_END = date(2023, 7, 31)
CELL_M = 5
LOOKBACK = 9
LAG = timedelta(days=2)


@dataclass
class Cohort:
    name: str
    bounds: tuple
    axes: tuple
    events: dict
    days: dict
    history_features: dict
    front: dict
    target_ledger: list
    source_files: list

    def cd(self, day):
        return self.events[day][1]


@dataclass
class Events:
    xy: np.ndarray
    ids: np.ndarray
    band: np.ndarray
    blast: np.ndarray

    def __len__(self):
        return len(self.ids)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def date_range(start, end):
    return (start + timedelta(days=i) for i in range((end - start).days + 1))


def tabulate_events(path, name, bounds, z_bounds):
    groups = defaultdict(lambda: ([], []))
    assert len(bounds) == 4
    x0, x1, y0, y1 = bounds
    ids = set()
    for row in read_csv(path):
        day = date.fromisoformat(row["timestamp"][:10])
        xy = [float(row["local_x_m"]), float(row["local_y_m"])]
        inside_xy = x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1
        if z_bounds is not None and not (inside_xy and z_bounds[0] <= float(row["z_m"]) <= z_bounds[1]):
            continue
        assert inside_xy, (name, row)
        band = int(np.searchsorted([1000, 10000, 100000], float(row["energy_j"]), side="right"))
        assert band == int(row["energy_band"]), row
        key = row["event_id"]
        assert key not in ids, key
        ids.add(key)
        blast = row.get("event_type_hint") == "explicit_blast_or_presplit"
        groups[day][int(band >= 2)].append((xy, key, band, blast))
    return groups


def event_table(rows):
    return Events(
        np.asarray([x[0] for x in rows], dtype=float).reshape(-1, 2),
        np.asarray([x[1] for x in rows], dtype=str),
        np.asarray([x[2] for x in rows], dtype=int),
        np.asarray([x[3] for x in rows], dtype=bool),
    )


def front_6306(path):
    return {
        date.fromisoformat(r["source_day"]): (
            float(r["face_u_m"]), (float(r["v_min_m"]) + float(r["v_max_m"])) / 2
        )
        for r in read_csv(path) if r["chainage_status"] == "reported_valid"
    }


def front_1208(registration, anchor_config, daily):
    reg = read_json(registration)
    east_shift, north_shift = reg["catalog_to_cad"]["translation_xy_m"]
    origin_e, origin_n = reg["cad_to_workface"]["origin_xy_m"]
    assert reg["cad_to_workface"]["column_vector_matrix"] == [[0, 1], [-1, 0]]
    anchors = {}
    for row in read_json(anchor_config)["anchors"]:
        date_key = date.fromisoformat(row["date"])
        a_e, b_e = row["sos_x_from_u"]
        a_n, b_n = row["sos_y_from_v"]
        xy = [
            (a_n * v + b_n + north_shift - origin_n, origin_e - (a_e * u + b_e + east_shift))
            for u, v in row["front_pixels"]
        ]
        anchors[date_key] = (row["cumulative_m"], np.mean(xy, axis=0))
    current_anchor = None
    positions = {}
    for day, row in sorted(daily.items()):
        if day in anchors:
            current_anchor = anchors[day]
        if current_anchor is None:
            continue
        chainage0, xy0 = current_anchor
        cumulative = row["direct_report_cumulative_m"]
        if not cumulative and row["advance_step_mismatch"] != "1":
            cumulative = row["cumulative_advance_m"]
        if cumulative and float(cumulative) >= chainage0 - 1e-6:
            positions[day] = (float(xy0[0] + float(cumulative) - chainage0), float(xy0[1]))
    return positions


def advance_1208(row):
    value = row["direct_report_daily_advance_m"]
    if not value and row["advance_step_mismatch"] != "1":
        value = row["daily_advance_m"]
    if not value:
        return False
    assert np.isfinite(float(value)) and float(value) >= 0
    return True


def load_cohort(name):
    project = ROOT.parent / f"chazhi_{name}_new6"
    evt = project / "data/source/events_local.csv"
    domain_file = project / "config/domain.json"
    domain = read_json(domain_file)
    assert domain["energy_edges_j"] == [1000.0, 10000.0, 100000.0]
    start, end = map(date.fromisoformat, domain["calendar"])
    files = [evt, domain_file]
    z_bounds = None
    if name == "1208":
        bounds = tuple(domain["catalog_preview_xy"]["bounds_xy_m"])
        ledger = project / "data/source/daily_catalog.csv"
        registration = project / "data/source/cad_registration.json"
        anchor_config = project / "config/sixviews_face_anchors.json"
        frozen = project / "results/new6_spatial_pilot_v1/cohort.csv"
        files += [ledger, registration, anchor_config, frozen]
        daily = {date.fromisoformat(r["date"]): r for r in read_csv(ledger)}
        front_source = front_1208(registration, anchor_config, daily)
    else:
        bounds = tuple(domain[f"{axis}_{limit}_m"] for axis in "xy" for limit in ("min", "max"))
        z_bounds = domain["z_min_m"], domain["z_max_m"]
        position_file = project / "data/reference/mining_positions_calibrated.csv"
        frozen = project / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
        files += [position_file, frozen]
        front_source = front_6306(position_file)
        daily = {}

    raw_events = tabulate_events(evt, name, bounds, z_bounds)
    events = {day: tuple(map(event_table, raw_events[day])) for day in date_range(start, end)}
    assert set(raw_events) <= set(events)
    assert sum(len(group) for pair in events.values() for group in pair) == {"6306": 13332, "1208": 7437}[name]
    days = {"train": [], "calibration": [], "test": []}
    usable_history = (
        {day for day, row in daily.items() if row["n_cd"] and row["catalog_status"] in (
            "catalog_has_records", "report_confirmed_zero"
        )}
        if daily else set(events)
    )
    usable_advance = {day for day, row in daily.items() if advance_1208(row)}
    features, positions, records = {}, {}, []
    for day in date_range(start, TEST_END):
        counts = len(events[day][1])
        history = [day - timedelta(days=lag) for lag in range(1, LOOKBACK + 1)]
        history_ok = all(d in usable_history for d in history)
        target_ok = not daily or (day in usable_history and daily[day]["sos_matches_cd"] == "True")
        matched_advance = not daily or all(d in usable_advance for d in history[1:8])
        if daily and target_ok:
            assert counts == int(daily[day]["n_cd"]) == int(daily[day]["sos_report_cd_events"])
        split = "train" if day <= TRAIN_END else "calibration" if day <= CAL_END else "test"
        record = {
            "face": name, "date": day, "split": split, "used": target_ok and history_ok and matched_advance,
            "cd_events": counts, "d_events": int(np.sum(events[day][1].band == 3)),
            "explicit_blast_cd": int(np.sum(events[day][1].blast)) if daily else "",
            "target_status": (daily[day]["sos_report_status"] if daily else "catalog_monitoring_pending"),
            "target_usable": target_ok, "history_usable": history_ok, "pilot_advance_cohort_ok": matched_advance,
            "history_all_nonempty": all(d in events and any(map(len, events[d])) for d in history),
            "front_dminus2_usable": day - LAG in front_source,
        }
        records.append(record)
        if record["used"]:
            days[split].append(day)
            vectors = np.asarray([[len(group) for group in events[d]] for d in history])
            features[day] = np.log1p(np.concatenate([vectors[a:b].mean(axis=0) for a, b in [(0, 1), (1, 3), (3, 9)]]))
            if day - LAG in front_source:
                positions[day] = np.array(front_source[day - LAG])

    if name == "1208":
        assert [len(part) for part in days.values()] == [241, 31, 120]
        assert [sum(len(events[d][1]) for d in part) for part in days.values()] == [83, 56, 105]
        assert [(str(d), len(events[d][1])) for part in days.values() for d in part] == [
            (r["date"], int(r["n_cd"])) for r in read_csv(frozen)
        ]
    else:
        assert {key for day in days["test"] for key in events[day][1].ids} == {
            r["event_id"] for r in read_csv(frozen) if str(CAL_END) < r["date"] <= str(TEST_END)
        }
    x0, x1, y0, y1 = bounds
    axes = (np.arange(x0, x1, CELL_M) + CELL_M / 2, np.arange(y0, y1, CELL_M) + CELL_M / 2)
    return Cohort(name, bounds, axes, events, days, features, positions, records, files)
