import datetime as dt
import hashlib
import re

import numpy as np
import pandas as pd

from .io import read_table, sha256


ALIASES = {
    "date": ["Data", "date", "日期"],
    "time": ["CZAS", "time", "时间"],
    "x": ["X", "X[m]", "x", "world_x_m"],
    "y": ["Y", "Y[m]", "y", "world_y_m"],
    "z": ["Z", "Z[m]", "z", "z_m"],
    "energy": ["ENERGIA", "能量[J]", "能量", "E", "e", "energy_j"],
}


def parse_day(value, date_format=None):
    if pd.isna(value):
        raise ValueError("missing_date")
    if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
        return pd.Timestamp(value).normalize()
    if isinstance(value, (int, float, np.number)) and 20000 <= float(value) <= 80000:
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(value))).normalize()
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    if date_format:
        return pd.to_datetime(s, format=date_format, errors="raise").normalize()
    if not re.match(r"^\d{4}([-/.]\d{1,2}[-/.]\d{1,2}|\d{4})(\s|T|$)", s):
        raise ValueError("ambiguous_date_set_catalog_date_format")
    return pd.to_datetime(s, errors="raise").normalize()


def parse_time(value):
    if pd.isna(value):
        raise ValueError("missing_time")
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        value = value.time()
    if isinstance(value, dt.time):
        return pd.Timedelta(hours=value.hour, minutes=value.minute, seconds=value.second, microseconds=value.microsecond)
    if isinstance(value, (int, float, np.number)):
        if 0 <= float(value) < 1:
            return pd.Timedelta(microseconds=round(float(value) * 86400 * 1e6))
        raise ValueError("invalid_excel_time")
    s = str(value).strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{1,2})(?::(\d{1,2}(?:\.\d+)?))?", s)
    if not match:
        raise ValueError("invalid_time")
    h, m, sec = int(match[1]), int(match[2]), float(match[3] or 0)
    if h >= 24 or m >= 60 or sec >= 60:
        raise ValueError("invalid_time_range")
    return pd.Timedelta(hours=h, minutes=m, seconds=sec)


def normalize_catalog(raw, config):
    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    mapping = {}
    for field, candidates in ALIASES.items():
        named = config.get("columns", {}).get(field)
        found = [named] if named else [c for c in candidates if c in raw.columns]
        found = list(dict.fromkeys(found))
        if not found or found[0] not in raw.columns:
            raise ValueError(f"目录缺少 {field} 列；现有列={list(raw.columns)}；可在 config/project.json 中指定 catalog.columns")
        if len(found) > 1:
            raise ValueError(f"{field} 存在多个候选列 {found}，请指定 catalog.columns")
        mapping[field] = found[0]
    records, rejected = [], []
    for idx, row in raw.iterrows():
        source_row = int(idx) + 2
        try:
            stamp = parse_day(row[mapping["date"]], config.get("date_format")) + parse_time(row[mapping["time"]])
            if stamp.tzinfo is not None:
                raise ValueError("date_must_be_local_naive")
            stamp = stamp.tz_localize(config["timezone"], ambiguous="raise", nonexistent="raise")
            values = [float(row[mapping[k]]) for k in ("x", "y", "z", "energy")]
            if not np.isfinite(values).all():
                raise ValueError("non_finite_coordinates_or_energy")
            if values[3] <= 0:
                raise ValueError("non_positive_energy")
            key = stamp.isoformat() + "|" + "|".join(v.hex() for v in values)
            records.append({"event_id": hashlib.sha256(key.encode()).hexdigest()[:24], "source_row": source_row,
                            "timestamp": stamp, "world_x_m": values[0], "world_y_m": values[1],
                            "z_m": values[2], "energy_j": values[3]})
        except (ValueError, TypeError, OverflowError) as exc:
            rejected.append({"source_row": source_row, "reason": str(exc),
                             **{str(k): str(v) for k, v in row.items()}})
    columns = ["event_id", "source_row", "timestamp", "world_x_m", "world_y_m", "z_m", "energy_j"]
    events = pd.DataFrame(records, columns=columns)
    duplicate_mask = events.duplicated("event_id", keep="first")
    duplicates = events.loc[duplicate_mask].copy()
    events = events.loc[~duplicate_mask].sort_values(["timestamp", "source_row"]).reset_index(drop=True)
    return events, pd.DataFrame(rejected, columns=["source_row", "reason", *raw.columns]), duplicates, mapping


def load_catalog(path, config):
    raw, file_format = read_table(path, config.get("sheet", 0))
    events, rejected, duplicates, mapping = normalize_catalog(raw, config)
    digest = sha256(path)
    meta = {"format": file_format, "sha256": digest, "reference_hash_matches": digest == config.get("expected_reference_sha256"),
            "source_rows": len(raw), "valid_unique_events": len(events), "rejected_rows": len(rejected),
            "exact_duplicate_rows": len(duplicates), "columns": mapping,
            "deduplication": "同一时间、XYZ、能量完全相同，仅保留首次；其余写入duplicates.csv供复核"}
    return events, rejected, duplicates, meta


def add_bands(events, edges):
    edges = np.asarray(edges, dtype=float)
    if edges.shape != (3,) or not (np.diff(edges) > 0).all() or edges[0] <= 0:
        raise ValueError("energy_band_edges_j 必须是三个严格递增的正数")
    result = events.copy()
    result["energy_band"] = np.searchsorted(edges, result.energy_j.to_numpy(), side="right")
    return result
