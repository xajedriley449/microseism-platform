"""Assemble 6306 engineering-only predictors and canonical C+D target labels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
PROCESS = WORKSPACE / "chazhi_st_event_process"
PROJECT = WORKSPACE / "chazhi_6306_new6"
PRODUCTION = PROJECT / "data/reference/production_daily.csv"
POSITION = PROJECT / "data/reference/mining_positions_calibrated.csv"
EVENTS = PROJECT / "data/source/events_local.csv"
PROFILE = PROJECT / "stratified_count_reconstruction/profile_excerpt.csv"
PROFILE_RUNTIME = PROJECT / "src/vertical_mining_ablation.py"
FACE_AUDIT = PROCESS / "results/v3_marked_process/6306/run_audit.json"
FROZEN_EVENTS = WORKSPACE / "chazhi_st_etas_challenge/trained_optimization/6306/extended/evaluation_events.csv"
LAGS = tuple(range(8, 1, -1))

sys.path.insert(0, str(PROCESS))
from catalog import C_D_MIN_J, Site, load_site, read_csv


@dataclass(frozen=True)
class Data:
    days: np.ndarray
    split: np.ndarray
    strict: np.ndarray
    face: np.ndarray
    mining: np.ndarray
    mining_names: tuple[str, ...]
    sequence: np.ndarray
    sequence_names: tuple[str, ...]
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    site: Site
    layer_features: np.ndarray
    z_feature_names: tuple[str, ...]
    event_day: np.ndarray
    event_ids: np.ndarray
    source_row: np.ndarray
    event_split: np.ndarray
    voxel: np.ndarray
    xyz: np.ndarray
    source_info: dict

    @property
    def z_features(self):
        return self.layer_features

    @property
    def event_id(self):
        return self.event_ids


def unique_rows(path, key):
    rows = read_csv(path)
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key}: {path}")
    return index


def production_active(row):
    if row.get("opinion_valid") != "1":
        return np.nan
    opinion = row["production_opinion"]
    if opinion == "正常生产":
        return 1.0
    if opinion in {"停止生产", "未生产", "停产检修", "矿井检修", "放假停产", "停采"}:
        return 0.0
    raise ValueError(f"Unexpected reported production opinion: {opinion}")


def record_features(production, position):
    width = (float(position["v_max_m"]) - float(position["v_min_m"])
             if position.get("chainage_status") == "reported_valid" else np.nan)
    advance = float(production["advance_m"]) if production.get("advance_valid") == "1" else np.nan
    return advance, width, production_active(production)


def center_scale(rows, training, names):
    """A missing value has a zero standardized value and a distinct mask."""
    fit = rows[training]
    if not np.isfinite(fit).any(axis=0).all():
        raise ValueError(f"Missing the entire training support for a feature in {names}")
    mean = np.nanmean(fit, axis=0)
    scale = np.nanstd(fit, axis=0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    missing = ~np.isfinite(rows)
    scaled = np.where(missing, 0.0, (rows - mean) / scale)
    transformed = np.concatenate((scaled, missing), axis=-1).astype(np.float32)
    output_names = names + tuple(name + "_missing" for name in names)
    audit = {"names": output_names, "means": mean.tolist(), "stds": scale.tolist(),
             "training_observed": np.isfinite(fit).sum(axis=0).tolist()}
    return transformed, output_names, audit


def engineering(site):
    production = unique_rows(PRODUCTION, "source_day")
    positions = unique_rows(POSITION, "source_day")
    archived = json.loads(FACE_AUDIT.read_text(encoding="utf-8-sig"))["face"]
    for source, expected in archived["sources_sha256"].items():
        if hashlib.sha256((WORKSPACE / source).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived CAD position provenance no longer matches {source}")
    dates = archived["dates"]
    if archived["lag_days"] != 2 or [row["date"] for row in dates] != [day.isoformat() for day in site.dates]:
        raise ValueError("Archived position clock is not aligned to this replay")
    if any(row["anchor_date"] is not None and row["anchor_date"] > row["Dminus2"] for row in dates):
        raise ValueError("The archived front uses an anchor later than its source day")
    archived_face = np.asarray([np.nan if row["face_x_m"] is None else row["face_x_m"] for row in dates])
    annotated_front = dict(zip((row["Dminus2"] for row in dates), archived_face, strict=True))
    raw = {}
    for day in sorted(production.keys() | positions.keys()):
        advance, width, active = record_features(production.get(day, {}), positions.get(day, {}))
        front = annotated_front.get(day, np.nan)
        raw[day] = front, advance, width if np.isfinite(front) else np.nan, active
    sequence_names = ("face_x_m", "advance_m", "face_width_proxy_m", "reported_active")
    sequence_raw = np.asarray([[raw.get((day - timedelta(days=lag)).isoformat(), (np.nan,) * len(sequence_names))
                                for lag in LAGS] for day in site.dates])
    sequence_scaling_rows = sorted({(day - timedelta(days=lag)).isoformat()
                                    for day, split in zip(site.dates, site.split, strict=True)
                                    if split == "train" for lag in LAGS})
    sequence_scaling = np.asarray([raw.get(day, (np.nan,) * len(sequence_names))
                                   for day in sequence_scaling_rows])
    # Scale unique raw source dates, so a source date appearing in seven windows counts once.
    joined = np.concatenate((sequence_raw.reshape(-1, len(sequence_names)), sequence_scaling))
    fit = slice(-len(sequence_scaling), None)
    values, sequence_names, sequence_audit = center_scale(joined, fit, sequence_names)
    sequence = values[:len(site.dates) * len(LAGS)].reshape(len(site.dates), len(LAGS), -1)
    face, daily_advance, width, active = sequence_raw[:, -1].T
    advances = sequence_raw[:, :, 1]
    mining_names = ("d2_face_x_m", "d2_advance_m", "d4_d2_advance_m", "d8_d2_advance_m",
                    "d2_face_width_proxy_m", "d2_reported_active", "d8_d2_active_fraction")
    mining_raw = np.column_stack((face, daily_advance, advances[:, -3:].sum(axis=1), advances.sum(axis=1),
                                  width, active, sequence_raw[:, :, 3].mean(axis=1)))
    np.testing.assert_allclose(mining_raw[:, 1:4], site.mining, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(face, archived_face)
    overlap = np.isfinite(face) & np.isfinite(site.face_x_m)
    if not np.array_equal(overlap, np.isfinite(face)):
        raise ValueError("Archived front unexpectedly lacks corresponding canonical position records")
    np.testing.assert_allclose(face[overlap], site.face_x_m[overlap], atol=1e-3, rtol=0)
    mining, mining_names, mining_audit = center_scale(mining_raw, site.split == "train", mining_names)
    return face, mining, mining_names, sequence, sequence_names, {
        "sequence_lags_oldest_to_newest": list(LAGS),
        "sequence_scaling_source_range": [sequence_scaling_rows[0], sequence_scaling_rows[-1]],
        "sequence_scaling": sequence_audit, "day_scaling": mining_audit,
        "availability": "Archived retrospective D-2 cutoff; exact daily report dates, no forward fill,"
                        " no contemporaneous actual mining or seismic inputs. Publication timestamps unverified.",
        "missing_policy": "Include a missingness flag for each raw feature; fill its standardized value with zero.",
        "face_parity": "Exact archived v3 center. The canonical D-2 centers agree within 1 mm wherever v3 has a"
                       " position. Preserve v3's missing pre-anchor dates.",
        "face_overlap_max_difference_m": float(np.max(np.abs(face[overlap] - site.face_x_m[overlap]))),
        "canonical_position_only_days": int(np.count_nonzero(np.isfinite(site.face_x_m) & ~np.isfinite(face))),
        "archived_face_source_sha256": archived["sources_sha256"],
    }


def reference_layers(z_edges):
    spec = importlib.util.spec_from_file_location("conditional_gaussian_6306_borehole_proxy", PROFILE_RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    layers = runtime.load_borehole170_layers(PROFILE)
    features = runtime.borehole170_proxy(z_edges, np.asarray([0.0, 1.0]), layers)[:, :, 0].T.copy()
    np.testing.assert_allclose(features.sum(axis=1), 1.0, rtol=0, atol=2e-6)
    return features, tuple(layer["layer"] for layer in layers) + ("unknown",)


def labels(site, day_codes):
    all_event_days = np.floor(site.times).astype(int)
    keep = site.strict[all_event_days] & (site.energy_j >= C_D_MIN_J)
    event_day = all_event_days[keep]
    ids = site.event_ids[keep]
    voxel = site.voxels[keep]
    events = unique_rows(EVENTS, "event_id")
    source_row = np.asarray([int(events[event_id]["source_row"]) for event_id in ids])
    event_split = site.split[event_day]
    archived = {row["event_id"]: (row["date"], int(row["source_row"]),
                                  *(int(row[axis]) for axis in ("ix", "iy", "iz")))
                for row in read_csv(FROZEN_EVENTS) if row["cohort"] == "common"}
    test = event_split == "evaluation"
    computed = {event_id: (day, int(record), *map(int, cell)) for event_id, day, record, cell in
                zip(ids[test], day_codes[event_day[test]], source_row[test], voxel[test], strict=True)}
    if len(archived) != 137 or computed != archived:
        raise ValueError("The scored 6306 events, source rows or voxels changed")
    return event_day, ids, source_row, event_split, voxel, site.xyz[keep]


def load_data():
    site = load_site("6306")
    days = np.asarray([day.isoformat() for day in site.dates])
    face, mining, mining_names, sequence, sequence_names, audit = engineering(site)
    layer_features, z_feature_names = reference_layers(site.edges[2])
    event_day, ids, source_row, event_split, voxel, xyz = labels(site, days)
    source_info = {
        "engineering": audit,
        "geology": "Static 170 borehole L06-L20 + unknown overlap fractions. Horizontally broadcast, not validated"
                   " three-dimensional geology; absolute catalogue Z alignment is unresolved.",
        "labels": {name: {"days": int(np.count_nonzero((site.split == name) & site.strict)),
                          "events": int(np.count_nonzero(event_split == name))}
                   for name in ("train", "validation", "evaluation")},
        "cohort_policy": "Frozen strict causal sample keys; availability inferred from catalogue activity only"
                         " for cohort definition, never supplied as a model feature.",
        "frozen_evaluation_event_key_parity": True,
        "input_sha256": {**site.source_hashes,
                         **{p.relative_to(WORKSPACE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (PROFILE, PROFILE_RUNTIME, FACE_AUDIT, FROZEN_EVENTS)}},
    }
    return Data(days, site.split, site.strict, face, mining, mining_names, sequence, sequence_names, site.edges,
                site, layer_features, z_feature_names, event_day, ids, source_row, event_split, voxel, xyz,
                source_info)


if __name__ == "__main__":
    data = load_data()
    print(json.dumps(data.source_info, ensure_ascii=False, indent=2))
