"""Dongtan 6306 catalog and date-aligned engineering inputs.

The historical faces are case records. They remain separate from the
catalog, supervision, and calendar observation proxies for 6306.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
HIGH_ENERGY_J = 100_000.0
ENGINEERING_LAG_DAYS = 2


@dataclass
class ExperimentData:
    events: pd.DataFrame
    days: pd.DataFrame
    domain: dict
    historical: dict
    repo: Path
    root: Path
    geometry: dict
    audit: dict


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def domain_edges(domain: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the configured final Z boundary and the canonical XY cell widths."""
    x = np.linspace(domain["x_min_m"], domain["x_max_m"], domain["shape_xyz"][0] + 1)
    y = np.linspace(domain["y_min_m"], domain["y_max_m"], domain["shape_xyz"][1] + 1)
    z = np.r_[np.arange(domain["z_min_m"], domain["z_max_m"], domain["z_nominal_cell_m"]), domain["z_max_m"]]
    if ([len(edge) - 1 for edge in (x, y, z)] != domain["shape_xyz"]
            or not np.allclose(np.diff(x), domain["xy_cell_m"])
            or not np.allclose(np.diff(y), domain["xy_cell_m"])):
        raise ValueError("Domain shape and coordinate edges disagree")
    return x, y, z


def _load_events(path: Path, domain: dict) -> tuple[pd.DataFrame, int]:
    columns = ["timestamp", "local_x_m", "local_y_m", "world_x_m", "world_y_m",
               "z_m", "energy_j", "event_id", "source_row"]
    raw = pd.read_csv(path, usecols=columns, dtype={"event_id": "string", "source_row": "int64"})
    if raw[columns].isna().any().any() or raw.event_id.duplicated().any() or raw.source_row.duplicated().any():
        raise ValueError("Missing fields or duplicate event identity in canonical catalog")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True).dt.tz_convert(domain["timezone"])
    raw["day"] = raw.timestamp.dt.tz_localize(None).dt.normalize()
    x, y, z = domain_edges(domain)
    lower_day, upper_day = map(pd.Timestamp, domain["calendar"])
    selected = (raw.local_x_m.between(x[0], x[-1]) & raw.local_y_m.between(y[0], y[-1])
                & raw.z_m.between(z[0], z[-1]) & raw.day.between(lower_day, upper_day))
    return raw.loc[selected].sort_values(["timestamp", "source_row"]).reset_index(drop=True), len(raw)


def _dated_csv(path: Path, date_column: str, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[date_column, *columns], parse_dates=[date_column])
    return frame.set_index(date_column, verify_integrity=True).sort_index()


def _shift_asof(frame: pd.DataFrame, index: pd.DatetimeIndex, indicator: str) -> pd.DataFrame:
    asof = index - pd.Timedelta(days=ENGINEERING_LAG_DAYS)
    shifted = frame.reindex(asof).set_axis(index).add_suffix("_d2")
    shifted[indicator] = pd.Series(asof, index=index).where(asof.isin(frame.index))
    return shifted


def _load_days(paths: dict[str, Path], domain: dict, events: pd.DataFrame) -> pd.DataFrame:
    index = pd.date_range(*domain["calendar"], freq="D", name="day")
    production = _dated_csv(paths["production"], "source_day", [
        "advance_m", "advance_valid", "cumulative_m", "chainage_valid", "production_opinion", "opinion_valid",
    ]).rename(columns={"production_opinion": "production_state"})
    production["advance_m"] = production.advance_m.where(production.advance_valid.eq(1))
    production["cumulative_m"] = production.cumulative_m.where(production.chainage_valid.eq(1))
    production["production_state"] = production.production_state.where(production.opinion_valid.eq(1))

    positions = _dated_csv(paths["positions"], "source_day", [
        "face_u_m", "v_min_m", "v_max_m", "chainage_status", "available_at",
    ]).rename(columns={"chainage_status": "position_quality", "available_at": "position_available_at"})
    positions["cutting_width_m"] = positions.v_max_m - positions.v_min_m
    asof_positions = positions.loc[positions.position_quality.eq("reported_valid")]

    monitoring = _dated_csv(paths["monitoring"], "date", ["monitor_status_raw"])
    monitoring = monitoring.rename(columns={"monitor_status_raw": "monitor_status"})
    monitoring["monitor_reported_normal"] = monitoring.monitor_status.eq("系统运行正常").astype("boolean")
    monitoring["monitor_reported_normal"] = monitoring.monitor_reported_normal.where(monitoring.monitor_status.notna())

    days = pd.concat([
        production.reindex(index), positions.reindex(index), monitoring.reindex(index),
        _shift_asof(production, index, "production_asof_day"),
        _shift_asof(asof_positions, index, "position_asof_day"),
        _shift_asof(monitoring, index, "monitor_asof_day"),
    ], axis=1)
    days["observed"] = days.monitor_reported_normal.fillna(False).astype(bool)
    days["catalog_count"] = events.groupby("day").size().reindex(index, fill_value=0)
    days["high_count"] = events.loc[events.energy_j.gt(HIGH_ENERGY_J)].groupby("day").size().reindex(index, fill_value=0)
    days["split"] = "validation"
    days.loc[days.index <= domain["splits"]["train_end"], "split"] = "train"
    days.loc[days.index >= domain["splits"]["evaluation_start"], "split"] = "evaluation"
    days.loc[days.index[:domain["history"]["lookback_days"]], "split"] = "warmup"
    return days


def _load_geometry(paths: dict[str, Path]) -> dict:
    registered = _read_json(paths["engineering_elements"])
    if isinstance(registered, dict):
        registered = registered["elements"]
    faults = [row["xy"] for row in registered if "断层" in row["layer"] and len(row["xy"]) >= 2]
    return {
        "polygons": _read_json(paths["polygons"]),
        "faults": faults,
        "registration": _read_json(paths["registration"]),
        "layers_170": pd.read_csv(paths["layers_170"]),
        "paths": {name: str(paths[name]) for name in ("polygons", "engineering_elements", "registration", "layers_170")},
    }


def load_data(repo: Path = REPO) -> ExperimentData:
    """Load 6306 and its fixed calendar, plus historical Dongtan case evidence."""
    repo = Path(repo).resolve()
    root = repo.parent
    reference = repo / "data" / "reference"
    geo = root / "chazhi_6306_new2" / "input" / "sources"
    paths = {
        "events": repo / "data/source/events_local.csv",
        "catalog_manifest": repo / "data/source/manifest.json",
        "domain": repo / "config/domain.json",
        "production": reference / "production_daily.csv",
        "positions": reference / "mining_positions_calibrated.csv",
        "position_calibration": reference / "mining_calibration.json",
        "monitoring": root / "chazhi_st_mining_pressure/daily_reports.csv",
        "historical": root / "lunwen/6306论文修订/东滩数据核查/6303-6305历史矿震_汇报表逐震摘录.json",
        "polygons": geo / "engineering_polygons.geojson",
        "engineering_elements": geo / "cad_elements.json",
        "registration": geo / "cad_registration.json",
        "layers_170": root / "chazhi_6306_new4/results/kde_borehole170_diagnostic/layers_170.csv",
    }
    sources = {name: {"path": str(path), "sha256": _hash(path)} for name, path in paths.items()}
    manifest = _read_json(paths["catalog_manifest"])
    expected = next(row["snapshot_sha256"] for row in manifest if row["file"] == "events_local.csv")
    if sources["events"]["sha256"] != expected:
        raise ValueError("Canonical 6306 catalog SHA256 does not match the archived source manifest")

    domain = _read_json(paths["domain"])
    events, source_count = _load_events(paths["events"], domain)
    days = _load_days(paths, domain, events)
    historical = _read_json(paths["historical"])
    geometry = _load_geometry(paths)
    audit = {
        "sources": sources,
        "raw_event_rows": source_count,
        "domain_event_rows": len(events),
        "domain_calendar_days": len(days),
        "catalog_first_timestamp": events.timestamp.min().isoformat(),
        "catalog_last_timestamp": events.timestamp.max().isoformat(),
        "counts_by_split": {str(key): {k: int(v) for k, v in row.items()}
                            for key, row in days.assign(calendar_days=1).groupby("split")[["calendar_days", "catalog_count", "high_count"]].sum().iterrows()},
        "high_threshold_j": HIGH_ENERGY_J,
        "high_comparison": ">",
        "normal_monitor_report_days": int(days.observed.sum()),
        "days_without_normal_monitor_report": days.index[~days.observed].strftime("%Y-%m-%d").tolist(),
        "asof_lag_calendar_days": ENGINEERING_LAG_DAYS,
        "asof_source_availability": "D−2 is an assumption from existing report audits. Historical publication timestamps were unavailable.",
        "position_status": "Retrospective CAD-calibrated proxy. The D−2 inputs exclude two-sided interpolated position rows.",
        "position_calibration": _read_json(paths["position_calibration"]),
        "excluded_interpolated_position_days": days.index[
            days.position_quality.eq("interpolated_retrospective")
        ].strftime("%Y-%m-%d").tolist(),
        "monitoring_status": "Reported system status is a proxy. Sensor coverage, completeness and partial endpoint days remain unresolved.",
    }
    return ExperimentData(events, days, domain, historical, repo, root, geometry, audit)


def world_to_local(points: np.ndarray, registration: dict) -> np.ndarray:
    frame = registration["world_to_face_local"]
    angle = np.deg2rad(frame["clockwise_degrees"])
    c, s = np.cos(angle), np.sin(angle)
    return (np.asarray(points) - frame["origin_world_xy_m"]) @ np.array([[c, -s], [s, c]])


def _signed_polygon_distance(point: np.ndarray, polygon: np.ndarray) -> float:
    """Distance to final outline, negative inside. On-edge is zero."""
    a, b = polygon[:-1], polygon[1:]
    edge = b - a
    length_sq = np.einsum("ij,ij->i", edge, edge)
    delta = point - a
    fraction = np.divide(np.einsum("ij,ij->i", delta, edge), length_sq,
                         out=np.zeros(len(edge)), where=length_sq > 0)
    distance = float(np.linalg.norm(delta - edge * np.clip(fraction, 0, 1)[:, None], axis=1).min())
    vertical = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    intersections = a[vertical, 0] + (point[1] - a[vertical, 1]) * edge[vertical, 0] / edge[vertical, 1]
    inside = (np.count_nonzero(intersections > point[0]) % 2) == 1
    return -distance if inside else distance


def historical_cases(data: ExperimentData) -> pd.DataFrame:
    """Review report-only cases by source, approximate region, and face position."""
    polygons = {f["properties"]["id"]: np.asarray(f["geometry"]["coordinates"][0])
                for f in data.geometry["polygons"]["features"]}
    outline_names = {"6304": "6304_mined_envelope", "6305": "6305_mined_reference"}
    records = []
    for row in data.historical["records"]:
        face = row["working_face_during_event"]
        plot = row.get("figure_reconstruction") or {}
        xy = plot.get("approx_xy_m")
        local = world_to_local(xy, data.geometry["registration"]) if xy else [np.nan, np.nan]
        signed_distance = (_signed_polygon_distance(local, polygons[outline_names[face]])
                           if xy and face in outline_names else np.nan)
        energy = row.get("energy_j")
        source = row["source_table"] if energy is not None else None
        if energy is None and plot.get("energy_read_from_report_figure_or_prose_j") is not None:
            energy = plot["energy_read_from_report_figure_or_prose_j"]
            source = "报告正文或图件配对"
        z = row.get("reported_z_m")
        if z is None:
            z = plot.get("reported_z_m")
        location = row["reported_location"]
        records.append({
            "case_id": row["case_id"], "face": face, "source_table": row["source_table"],
            "table_selection_label": row["table_selection_label"], "date": row["date"],
            "time_of_day": row["time_of_day"], "energy_j": energy, "energy_source": source,
            "known_high": energy > HIGH_ENERGY_J if energy is not None else pd.NA,
            "reported_z_m": z, "report_field_face_position_m": row["face_advance_or_position_m"],
            "reported_location": location, "location_mentions_goaf": "采空区" in location,
            "approx_world_x_m": xy[0] if xy else np.nan, "approx_world_y_m": xy[1] if xy else np.nan,
            "approx_local_x_m": local[0], "approx_local_y_m": local[1],
            "xy_source": plot.get("report_figure"), "final_own_face_outline": outline_names.get(face),
            "signed_final_outline_distance_m": signed_distance,
        })
    cases = pd.DataFrame.from_records(records)
    cases["known_high"] = cases.known_high.astype("boolean")
    if cases.case_id.duplicated().any():
        raise ValueError("Historical case evidence contains duplicate case identifiers")
    return cases


def historical_summary(data: ExperimentData) -> dict:
    """Summarize reported cases only; position and boundary thresholds are sensitivity checks."""
    cases = historical_cases(data)
    by_face = {}
    for face, group in cases.groupby("face"):
        position = group.report_field_face_position_m.dropna()
        high_position = group.loc[group.known_high.fillna(False), "report_field_face_position_m"].dropna()
        distances = group.signed_final_outline_distance_m.dropna()
        by_face[face] = {
            "report_table_cases": len(group),
            "cases_with_energy": int(group.energy_j.notna().sum()),
            "cases_high_by_available_energy": int(group.known_high.sum()),
            "cases_with_xy": int(group.approx_world_x_m.notna().sum()),
            "cases_whose_text_mentions_goaf": int(group.location_mentions_goaf.sum()),
            "reported_face_position_known": len(position),
            "case_counts_by_position_cutoff_m": {
                str(cutoff): {
                    "at_or_before": int(position.le(cutoff).sum()),
                    "after": int(position.gt(cutoff).sum()),
                    "high_with_energy_at_or_before": int(high_position.le(cutoff).sum()),
                    "high_with_energy_after": int(high_position.gt(cutoff).sum()),
                }
                for cutoff in (200, 250, 300, 400)
            },
            "final_own_face_region_checks": {str(band): {"inside_beyond_band": int(distances.lt(-band).sum()),
                                                         "boundary_band": int(distances.abs().le(band).sum()),
                                                         "outside_beyond_band": int(distances.gt(band).sum())}
                                            for band in (0, 25, 50)} if len(distances) else None,
        }
    return {
        "role": "Case-only comparisons. No monitored exposure, negative windows, rate estimates or probability calibration.",
        "source_scope_by_face": data.historical["source_scope_by_face"],
        "source_field_notes": data.historical["field_notes"],
        "reported_energy_threshold_j": HIGH_ENERGY_J,
        "source_discrepancies": [
            "6304 table selection is magnitude >=2.0 and reported energy figure includes a different event count (35 vs 39).",
            "6305 magnitude-selected table has 55 entries, figure pairs cover 54, and small events just above the energy threshold could be omitted.",
            "6303 Table 1-3 has 17 rows, 16 have E>100000 J. The report separately states 15 and 19 above the same threshold.",
        ],
        "region_caution": "Distances use final CAD outlines, not an event-day goaf boundary. Tolerance bands are sensitivity scenarios, not error bounds. A corresponding 6303 polygon was unavailable.",
        "location_caution": "The goaf mention count is literal text coverage. In particular, most 6305 rows give distances instead of naming a region.",
        "position_caution": "Advance and face-position columns retain report meanings. Threshold calculations are descriptive and do not reconstruct one-square conditions.",
        "by_face": by_face,
    }
