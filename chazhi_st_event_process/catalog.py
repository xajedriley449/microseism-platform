"""Read the frozen 6306 and 1208 sources without writing to either project."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np


PROJECTS = Path(__file__).resolve().parents[1]
BEIJING = timezone(timedelta(hours=8))
SPLITS = ("train", "validation", "evaluation")
C_D_MIN_J = 10_000.0
MINING_COLUMNS = ("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m")


@dataclass(frozen=True)
class Site:
    name: str
    dates: list[date]
    event_ids: np.ndarray
    times: np.ndarray
    xyz: np.ndarray
    voxels: np.ndarray
    energy_j: np.ndarray
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    observed: np.ndarray
    target_ok: np.ndarray
    primary: np.ndarray
    strict: np.ndarray
    split: np.ndarray
    mining: np.ndarray
    source_hashes: dict[str, str]
    meta: dict
    face_x_m: np.ndarray
    explicit_blast: np.ndarray
    long_blank: np.ndarray


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def calendar(start: date, end: date) -> list[date]:
    return [start + timedelta(days=index) for index in range((end - start).days + 1)]


def grid_edges(bounds: list, steps: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(
        np.r_[np.arange(lo, hi, step, dtype=float), float(hi)]
        for (lo, hi), step in zip(bounds, steps, strict=True)
    )


def load_events(path: Path, dates: list[date], edges: tuple, cuts: list[float]):
    rows = read_csv(path)
    ids = np.array([row["event_id"] for row in rows], dtype=str)
    stamps = [datetime.fromisoformat(row["timestamp"]) for row in rows]
    if any(stamp.utcoffset() != timedelta(hours=8) for stamp in stamps):
        raise ValueError(f"Expected Beijing event times in {path}")
    midnight = datetime.combine(dates[0], time.min, tzinfo=BEIJING)
    times = np.array([(stamp - midnight).total_seconds() / 86_400 for stamp in stamps])
    if len(set(ids)) != len(ids) or np.any(ids == ""):
        raise ValueError(f"Expected unique, nonempty event IDs in {path}")
    if not np.all((times >= 0) & (times < len(dates))):
        raise ValueError(f"Timestamp outside of the frozen calendar in {path}")

    xyz = np.array([[float(row[key]) for key in ("local_x_m", "local_y_m", "z_m")]
                    for row in rows])
    energy = np.array([float(row["energy_j"]) for row in rows])
    source_bands = np.array([int(row["energy_band"]) for row in rows])
    bands = np.searchsorted(cuts, energy, side="right")
    if (not np.isfinite(xyz).all() or not np.isfinite(energy).all()
            or np.any(energy < 0) or not np.array_equal(source_bands, bands)):
        raise ValueError(f"Invalid coordinates, energy or A/B/C/D labels in {path}")

    inside = np.logical_and.reduce([
        (values >= axis_edges[0]) & (values <= axis_edges[-1])
        for values, axis_edges in zip(xyz.T, edges, strict=True)
    ])
    # Legacy voxel indices belong to the old grid. Reindex from the continuous coordinates.
    indices = np.flatnonzero(inside)
    order = np.lexsort((np.array([int(rows[i]["source_row"]) for i in indices]), times[indices]))
    indices = indices[order]
    xyz = xyz[indices]
    voxels = np.column_stack([
        np.minimum(np.searchsorted(axis_edges, values, side="right") - 1, len(axis_edges) - 2)
        for values, axis_edges in zip(xyz.T, edges, strict=True)
    ])
    explicit_blast = np.array([
        rows[i].get("event_type_hint") == "explicit_blast_or_presplit" for i in indices
    ], dtype=bool)
    return ids[indices], times[indices], xyz, voxels, energy[indices], explicit_blast, {
        "raw_events": len(rows),
        "excluded_outside_xyz": int((~inside).sum()),
        "events_by_energy_band_abcd": np.bincount(bands[indices], minlength=4).tolist(),
    }


def known_history(observed: np.ndarray, lookback: int) -> np.ndarray:
    history = np.r_[0, np.cumsum(observed)]
    day = np.arange(lookback, len(observed))
    return np.r_[np.zeros(lookback, dtype=bool), history[day] - history[day - lookback] == lookback]


def long_blanks(observed: np.ndarray, dates: list[date], minimum: int):
    edges = np.flatnonzero(np.diff(np.r_[False, ~observed, False]))
    inactive = np.zeros(len(dates), dtype=bool)
    segments = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start >= minimum:
            inactive[start:end] = True
            segments.append({"start": dates[start].isoformat(), "end": dates[end - 1].isoformat(),
                             "days": int(end - start)})
    return inactive, segments


def advance_values(rows: list[dict], name: str) -> dict[date, float]:
    advance = {}
    for row in rows:
        if name == "6306":
            day = row["source_day"]
            text = row["advance_m"] if row["advance_valid"] == "1" else ""
        else:
            day = row["date"]
            text = row["direct_report_daily_advance_m"]
            if not text and row["advance_step_mismatch"] != "1":
                text = row["daily_advance_m"]
        if text:
            value = float(text)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name} advance on {day}: {text}")
            advance[date.fromisoformat(day)] = value
    return advance


def lagged_advance(advance: dict[date, float], dates: list[date]) -> np.ndarray:
    lag_days = [timedelta(days=lag) for lag in range(2, 9)]
    history = np.array([[advance.get(day - lag, np.nan) for lag in lag_days] for day in dates])
    return np.column_stack([history[:, :width].sum(axis=1) for width in (1, 3, 7)])


def summary_by_split(split, primary, strict, observed, target_ok, n_cd, mining):
    result = {}
    for name in SPLITS:
        mask = split == name
        result[name] = {"calendar_days": int(mask.sum())}
        for label, cohort in (("observed", observed), ("target_ok", target_ok),
                              ("primary", primary), ("strict", strict)):
            selected = mask & cohort
            result[name][label] = {
                "days": int(selected.sum()),
                "cd_events": int(n_cd[selected].sum()),
                "positive_days": int((n_cd[selected] > 0).sum()),
                "full_advance_days": int(np.isfinite(mining[selected]).all(axis=1).sum()),
            }
    return result


def load_site(name: str) -> Site:
    """Return a site's chronological events and day masks on its frozen XYZ grid.

    times uses elapsed 24 h days since the first Beijing midnight. Day i's
    forecast history uses times < i. mining[i] already enforces the D−2 lag.
    """
    if name not in {"6306", "1208"}:
        raise ValueError(f"Unknown research site {name!r}")

    source = PROJECTS / f"chazhi_{name}_new6"
    domain_path = source / "config/domain.json"
    event_path = source / "data/source/events_local.csv"
    domain = read_json(domain_path)
    dates = calendar(*(date.fromisoformat(value) for value in domain["calendar"]))
    day_index = {day.isoformat(): index for index, day in enumerate(dates)}
    lookback = domain["history"]["lookback_days"]
    if domain["energy_edges_j"][1] != C_D_MIN_J or domain["timezone"] != "Asia/Shanghai":
        raise ValueError("The task requires the frozen Beijing calendar and 10,000 J threshold")

    if name == "6306":
        bounds = [[domain[f"{axis}_min_m"], domain[f"{axis}_max_m"]] for axis in "xyz"]
        steps = (domain["xy_cell_m"], domain["xy_cell_m"], domain["z_nominal_cell_m"])
        production_path = source / "data/reference/production_daily.csv"
        face_path = source / "data/reference/mining_positions_calibrated.csv"
        calibration_path = source / "data/reference/mining_calibration.json"
        manifest_path = source / "data/source/manifest.json"
        frozen_manifest = read_json(manifest_path)
        expected_catalog = next(item["snapshot_sha256"] for item in frozen_manifest
                                if item["file"] == "events_local.csv")
        expected_hashes = {event_path: expected_catalog}
        sources = [domain_path, event_path, production_path, face_path, calibration_path,
                   manifest_path]
    else:
        pilot_path = source / "config/spatial_pilot.json"
        pilot = read_json(pilot_path)
        bounds = pilot["grid"]["bounds_xyz_m"]
        steps = (pilot["grid"]["cell_m"],) * 3
        production_path = source / "data/source/daily_catalog.csv"
        monitoring_path = source / "data/raw/monitoring/sos_observation_calendar.csv"
        cohort_path = source / "results/new6_spatial_pilot_v1/cohort.csv"
        expected_hashes = {path: pilot["sources"][path.name] for path in (event_path, production_path)}
        sources = [domain_path, event_path, production_path, monitoring_path, pilot_path, cohort_path]

    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    for path, expected in expected_hashes.items():
        if hashes[path] != expected:
            raise ValueError(f"Source no longer matches the frozen SHA-256: {path}")
    source_hashes = {f"{source.name}/{path.relative_to(source).as_posix()}": hash_value
                     for path, hash_value in hashes.items()}

    edges = grid_edges(bounds, steps)
    shape = [len(axis) - 1 for axis in edges]
    if name == "6306" and shape != domain["shape_xyz"]:
        raise ValueError("6306 grid does not match frozen shape")
    event_ids, times, xyz, voxels, energy_j, explicit_blast, meta = load_events(
        event_path, dates, edges, domain["energy_edges_j"])
    if name == "1208" and meta["events_by_energy_band_abcd"] != pilot["grid"]["expected_catalog_abcd"]:
        raise ValueError("1208 grid does not contain the frozen catalogue")
    event_day = np.floor(times).astype(int)
    n_events = np.bincount(event_day, minlength=len(dates))
    n_cd = np.bincount(event_day[energy_j >= C_D_MIN_J], minlength=len(dates))
    production = read_csv(production_path)
    mining = lagged_advance(advance_values(production, name), dates)
    split = np.full(len(dates), "out", dtype="<U10")
    face_x_m = np.full(len(dates), np.nan)

    if name == "6306":
        train_end = date.fromisoformat(domain["splits"]["train_end"])
        evaluation_start = date.fromisoformat(domain["splits"]["evaluation_start"])
        validation_year = domain["splits"]["validation_year"]
        for i, day in enumerate(dates):
            if day <= train_end:
                split[i] = "train"
            elif day.year == validation_year:
                split[i] = "validation"
            elif day >= evaluation_start:
                split[i] = "evaluation"
        observed = n_events > 0
        target_ok = observed.copy()
        masked, segments = long_blanks(observed, dates, lookback)
        primary = (np.arange(len(dates)) >= lookback) & ~masked & (split != "out")
        strict = primary & target_ok & known_history(observed, lookback)
        positions = {date.fromisoformat(row["source_day"]): float(row["face_u_m"])
                     for row in read_csv(face_path) if row["chainage_status"] == "reported_valid"}
        face_x_m = np.array([positions.get(day - timedelta(days=2), np.nan) for day in dates])
        meta.update({
            "domain_role": "6306 full XYZ rectangle; relative x/y and catalogue z in metres",
            "monitoring": "Recorded in-domain events establish presence only. Unrecorded days have no independent monitoring verification.",
            "target_ok_rule": "At least one recorded in-domain event of any energy.",
            "primary_rule": "Require nine days of calendar history. Use catalogue zeros on short blanks, and exclude target days in consecutive blanks of at least nine days.",
            "strict_rule": "At least one in-domain record on target day and on each of the preceding nine days.",
            "blank_days_excluded_primary": int(masked.sum()),
            "long_blank_segments": segments,
            "short_blank_days_with_catalogue_zero_in_primary": int((primary & ~observed).sum()),
            "face_x_m": "Auxiliary D−2 retrospectively CAD-calibrated reported position. Excludes interpolated positions. Survey and real release time unverified.",
        })
    else:
        ledger = {row["date"]: row for row in production}
        monitoring = {row["date"]: row for row in read_csv(monitoring_path)}
        if ledger.keys() != day_index.keys() or monitoring.keys() != day_index.keys():
            raise ValueError("1208 daily and SOS ledgers must cover the same frozen calendar")
        for name_split, limits in pilot["splits"].items():
            first, last = [day_index[day] for day in limits]
            split[first:last + 1] = name_split
        observed = np.zeros(len(dates), dtype=bool)
        target_ok = np.zeros(len(dates), dtype=bool)
        for iso_day, i in day_index.items():
            row, sos = ledger[iso_day], monitoring[iso_day]
            recorded = row["catalog_status"] == "catalog_has_records"
            confirmed_zero = row["catalog_status"] == "report_confirmed_zero"
            if (int(row["n_catalog"]) != n_events[i]
                    or recorded != bool(n_events[i])
                    or (row["n_cd"] and int(row["n_cd"]) != n_cd[i])
                    or (row["sos_matches_cd"] != sos["matches_cd_count"])):
                raise ValueError(f"1208 catalogue and SOS evidence disagree on {iso_day}")
            observed[i] = (recorded or confirmed_zero) and row["n_cd"] != ""
            target_ok[i] = observed[i] and row["sos_matches_cd"] == "True"

        masked, _ = long_blanks(observed, dates, lookback)
        primary = ((split != "out") & target_ok & known_history(observed, lookback)
                   & np.isfinite(mining[:, -1]))
        strict = primary.copy()
        frozen = {row["date"]: (row["split"], int(row["n_cd"])) for row in read_csv(cohort_path)}
        rebuilt = {dates[i].isoformat(): (split[i], int(n_cd[i])) for i in np.flatnonzero(primary)}
        if rebuilt != frozen:
            raise ValueError("The reconstructed 1208 cohort does not match the frozen dates and C+D counts")
        meta.update({
            "domain_role": "1208 frozen descriptive full XYZ pilot rectangle, SOS catalogue z in metres. Formal XYZ domain and vertical alignment remain unverified.",
            "monitoring": "History availability comes from catalogue records or SOS-confirmed zero days; unresolved blanks are masked.",
            "target_ok_rule": "SOS C+D agreement on a known target day, including confirmed zeros.",
            "primary_rule": "Same frozen cohort: SOS agrees on target C+D, all nine history days are known, and all seven mining reports D−8 to D−2 are valid.",
            "strict_rule": "The frozen cohort already requires strict target and history availability.",
            "catalog_status_counts": dict(Counter(row["catalog_status"] for row in production)),
            "explicit_blast_or_presplit_rows_in_frozen_catalogue": int(explicit_blast.sum()),
            "blast_label_scope": "Only affirmative event_type_hint labels in the canonical intake. Blank or ambiguous annotations are unclassified.",
        })

    meta.update({
        "calendar": [dates[0].isoformat(), dates[-1].isoformat()],
        "calendar_days": len(dates),
        "observed_days": int(observed.sum()),
        "target_ok_days": int(target_ok.sum()),
        "domain_bounds_xyz_m": bounds,
        "shape_xyz": shape,
        "volume_m3": float(np.prod([axis[-1] - axis[0] for axis in edges])),
        "last_cell_width_xyz_m": [float(axis[-1] - axis[-2]) for axis in edges],
        "time": "Asia/Shanghai D 00:00 publication, use event times below D and score [D,D+1). The event catalogue does not include verified ingestion times.",
        "energy": "Canonical energy_j in joules; target is energy_j >= 10000.",
        "mining_columns": list(MINING_COLUMNS),
        "mining_availability": "D−2 report availability is an assumption; missing input leaves the corresponding aggregate as NaN.",
        "by_split": summary_by_split(split, primary, strict, observed, target_ok, n_cd, mining),
    })
    return Site(name, dates, event_ids, times, xyz, voxels, energy_j, edges, observed, target_ok,
                primary, strict, split, mining, source_hashes, meta, face_x_m, explicit_blast, masked)

