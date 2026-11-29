"""Build the fixed 1208 validation/evaluation cohort without source writes."""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from replay_data import ROOT, nested_axis
from triview_joint_field import GridGeometry


SOURCE_1208 = ROOT.parent / "chazhi_1208_new6"
REVIEW = ROOT / "results/paired_v2_review"
EXTERNAL = REVIEW / "external_1208"
VIEW_AXES = {"xy": (1, 2), "xz": (0, 2), "yz": (0, 1)}
EXPECTED = {"train": (52, 83), "validation": (24, 56), "evaluation": (65, 105)}

sys.path.insert(0, str(SOURCE_1208 / "src"))
from spatial_pilot_data import geology_fractions, load_spatial_pilot


def load_external():
    data = load_spatial_pilot(SOURCE_1208)
    geometry = GridGeometry(*(nested_axis(data.edges[axis]) for axis in "XYZ"))
    if geometry.shape != (50, 50, 231):
        raise ValueError(f"Unexpected nested 1208 grid: {geometry.shape}")
    days = {split: tuple(day for day in data.splits[split] if data.days[day].n_cd) for split in EXPECTED}
    for split, targets in days.items():
        if (len(targets), sum(data.days[day].n_cd for day in targets)) != EXPECTED[split]:
            raise ValueError(f"Unexpected {split} event counts")
        for day in data.splits[split]:
            target = data.days[day]
            target_day = np.datetime64(day)
            history_lag = (target_day - np.array(target.history_days, dtype="datetime64[D]")).astype(int)
            advance_lag = (target_day - np.array(target.advance_days, dtype="datetime64[D]")).astype(int)
            if not np.array_equal(history_lag, np.arange(9, 0, -1)):
                raise ValueError(f"Event inputs have incorrect cutoff for {day}")
            if not np.array_equal(advance_lag, np.arange(8, 1, -1)):
                raise ValueError(f"Mining inputs have incorrect cutoff for {day}")
    return data, geometry, days


def input_audit(data, geometry, days):
    roles = {
        "catalog": ("data/source/events_local.csv", "data/source/daily_catalog.csv"),
        "geometry": ("config/domain.json", "config/spatial_pilot.json", "data/source/k47_section_layers.csv"),
        "source_implementation": ("src/spatial_pilot_data.py", "src/catalog.py"),
        "kde_candidate_reference": ("scripts/run_kde_matched_ablation.py",),
    }
    return {
        "frozen_1208_checks": data.checks,
        "inputs_sha256": {role: {name: hashlib.sha256((SOURCE_1208 / name).read_bytes()).hexdigest()
                                 for name in names} for role, names in roles.items()},
        "study_history": "1208 calendar has previously been used in historical research; logging of input arrivals is absent",
        "forecast_origin": "day D 00:00 Asia/Shanghai",
        "grid_edges_xyz_m": {a: getattr(geometry, f"{a}_edges").tolist() for a in "xyz"},
        "grid_shape_zyx": list(geometry.shape),
        "grid_volume_m3": float(geometry.volume.sum(dtype=np.float64)),
        "cohort": {s: {"calendar_bounds": data.config["splits"][s], "positive_days": len(dates),
                       "cd_events": sum(data.days[d].n_cd for d in dates), "positive_dates": dates}
                   for s, dates in days.items()},
        "mining_q95_m": data.mining_q95_m,
        "historical_input_assumption": "D-9 through D-1 verified event/zero windows; D-8 through D-2 advance",
        "geology": "K47 diagram interval proportions on SOS Z with zero offset as a common descriptive proxy",
    }


def visibility_rows(data):
    return [dict(split=target.split, date=day, cd_events=target.n_cd,
                 event_first=target.history_days[0], event_last=target.history_days[-1],
                 mining_first=target.advance_days[0], mining_last=target.advance_days[-1],
                 mining_sources="|".join(target.advance_sources)) for day, target in data.days.items()]


def projection_frames(data, geometry, source_days):
    result = {}
    for view, (vertical, horizontal) in VIEW_AXES.items():
        height, width = geometry.shape[vertical], geometry.shape[horizontal]
        frames = np.zeros((len(source_days), 2, height, width), dtype=np.float16)
        for i, day in enumerate(source_days):
            events = data.catalog_days[day]
            v, h = (events.zyx[:, (vertical, horizontal)] // 3).T
            flat = np.ravel_multi_index((events.bands >= 2, v, h), (2, height, width))
            occupied, count = np.unique(flat, return_counts=True)
            frames[i].ravel()[occupied] = np.log1p(count.astype(np.float32))
        result[view] = frames
    return result


def coarse_geology(data, geometry):
    return geology_fractions(SOURCE_1208 / "data/source/k47_section_layers.csv",
                             geometry.z_edges, data.config["geology"])
