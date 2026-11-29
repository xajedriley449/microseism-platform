"""Train a pooled source-only packet from audited panel-day and event tables."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import EngineeringCount, RelativeGaussian, Workface


ADVANCE = ("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m")
DAY_FIELDS = {"face_id", "date", "observed_day", "front_x", "center_y", "width"}
EVENT_FIELDS = {"face_id", "date", "event_id", "x_m", "y_m", "energy_j"}
KEY = ["face_id", "date"]


def load(path, required):
    frame = pd.read_csv(path, dtype={"face_id": str, "date": str, "event_id": str}, encoding="utf-8-sig")
    if required - set(frame):
        raise ValueError(f"{path.name} is missing {sorted(required - set(frame))}")
    if frame["face_id"].isna().any() or frame["date"].isna().any():
        raise ValueError(f"{path.name} must give each record a face ID and date")
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
    return frame


def fit_tables(days_path, events_path, target, cutoff, dimension):
    cutoff = pd.Timestamp(cutoff).strftime("%Y-%m-%d")
    days = load(days_path, DAY_FIELDS)
    required = EVENT_FIELDS | ({"z_m", "roof_z_m"} if dimension == "xyz" else set())
    events = load(events_path, required)
    days = days.loc[days.face_id.ne(target) & days.date.le(cutoff)].copy()
    events = events.loc[events.face_id.ne(target) & events.date.le(cutoff)].copy()
    if days.duplicated(KEY).any() or events.event_id.isna().any() or events.event_id.duplicated().any():
        raise ValueError("Source day keys and source event IDs must be unique across the included faces")
    if not days.observed_day.isin([0, 1]).all():
        raise ValueError("observed_day requires 1 for usable monitoring or 0 for unknown/unusable monitoring")
    days = days.loc[days.observed_day.eq(1)].copy()
    for column in ADVANCE:
        if column not in days:
            days[column] = np.nan
    energy = pd.to_numeric(events.energy_j, errors="raise")
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Source events need finite nonnegative energies in joules")
    high = events.loc[energy.ge(10_000)].merge(days, on=KEY, validate="many_to_one")
    counts = high.groupby(KEY).size().rename("n_cd")
    days = days.join(counts, on=KEY).fillna({"n_cd": 0})
    count = EngineeringCount.fit(days[list(ADVANCE)].apply(pd.to_numeric, errors="raise").to_numpy(), days.n_cd)
    relative = []
    for _, group in high.groupby(KEY, sort=False):
        issue = group.iloc[0]
        if pd.isna(issue[["front_x", "center_y", "width"]]).any():
            continue
        frame = Workface(float(issue.front_x), float(issue.center_y), float(issue.width),
                         int(issue.get("advance_sign", 1)), int(issue.get("cross_sign", 1)))
        points = group[["x_m", "y_m"] + (["z_m"] if dimension == "xyz" else [])].to_numpy(float)
        roof = group.roof_z_m.to_numpy(float) if dimension == "xyz" else None
        relative.append(frame.transform(points, "width_fraction", roof_z_at_points=roof))
    if not relative:
        raise ValueError("No qualifying events have matching source-day geometry")
    model = RelativeGaussian.fit(np.concatenate(relative))
    return {"schema": "workface_relative_gaussian_v1", "target_excluded_from_fit": target,
            "source_cutoff_inclusive": cutoff, "energy_threshold_j": 10_000, "dimensions": dimension.upper(),
            "source_faces": sorted(days.face_id.unique()), "training_days": len(days),
            "training_cd_records": int(days.n_cd.sum()), "training_cd_with_frame": sum(map(len, relative)),
            "spatial": {"relative_width": asdict(model)}, "count_constant": count.missing_rate,
            "count_engineering": asdict(count), "advance_columns": ADVANCE,
            "input_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest()
                             for key, path in {"source_days": days_path, "source_events": events_path}.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--days", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--dimension", choices=("xy", "xyz"), default="xy")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packet = fit_tables(args.days, args.events, args.target, args.cutoff, args.dimension)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Fitted {packet['dimensions']} from {packet['training_cd_with_frame']} events in {len(packet['source_faces'])} source faces")


if __name__ == "__main__":
    main()
