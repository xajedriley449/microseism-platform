"""Issue a new midnight XYZ forecast from a frozen v4 parameter packet."""

import argparse
from collections import Counter
import csv
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from frozen_v3 import ARMS, load_packet


VERSION = Path(__file__).resolve().parent
BEIJING = timezone(timedelta(hours=8))
HISTORY_DAYS = 9
POSITION_COLUMNS = ("local_x_m", "local_y_m", "z_m")
COVERAGE = {"recorded", "coverage_unknown", "sos_confirmed_zero", "report_confirmed_zero"}
ZERO = {"sos_confirmed_zero", "report_confirmed_zero"}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing CSV columns in {path}: {sorted(required - set(reader.fieldnames or ()))}")
        return list(reader)


def _timestamp(value):
    ts = datetime.fromisoformat(value)
    if ts.utcoffset() != BEIJING.utcoffset(ts):
        raise ValueError(f"Expected explicit北京时间 +08:00: {value}")
    return ts


def _load_history(packet, issue, path):
    records = _rows(path, {"event_id", "timestamp", "energy_j", *POSITION_COLUMNS})
    source_ids = [row["event_id"].strip() for row in records]
    if any(not key for key in source_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError("History event_id values must be nonempty and unique")
    issue_time = datetime.combine(issue, time.min, tzinfo=BEIJING)
    first_time = issue_time - timedelta(days=HISTORY_DAYS)
    events = []
    arrival_verified = 0
    for row, event_id in zip(records, source_ids, strict=True):
        ts = _timestamp(row["timestamp"])
        if not first_time <= ts < issue_time:
            raise ValueError(f"Event {event_id} is outside the nine complete pre-release days: {ts}")
        if row.get("available_at"):
            known = _timestamp(row["available_at"])
            if not ts <= known <= issue_time:
                raise ValueError(f"Event {event_id} was not available at release: {known}")
            arrival_verified += 1
        events.append((ts, event_id, tuple(float(row[key]) for key in POSITION_COLUMNS), float(row["energy_j"])))
    events.sort(key=lambda item: item[0])
    times = np.array([(row[0] - first_time).total_seconds() / 86400.0 for row in events])
    edges = tuple(np.asarray(axis, dtype=float) for axis in packet["xyz_edges_m"])
    positions = np.array([row[2] for row in events], dtype=float).reshape(-1, 3)
    energies = np.array([row[3] for row in events], dtype=float)
    if not np.all(np.isfinite(energies)) or np.any(energies < 0):
        raise ValueError("Energy must be finite, non-negative and in raw joules")
    cells = []
    for coords, edge in zip(positions.T, edges, strict=True):
        if not np.all((coords >= edge[0]) & (coords <= edge[-1])):
            raise ValueError("A historical event lies outside the frozen local XYZ domain")
        cells.append(np.minimum(np.searchsorted(edge, coords, side="right") - 1, len(edge) - 2))
    dates = [first_time.date() + timedelta(days=i) for i in range(HISTORY_DAYS + 1)]
    return SimpleNamespace(name=packet["site"], dates=dates, edges=edges, times=times, xyz=positions,
                           voxels=np.column_stack(cells), energy_j=energies, event_ids=np.array([row[1] for row in events]),
                           event_arrival_verified=arrival_verified)


def _load_coverage(site, path):
    records = _rows(path, {"date", "status"})
    dates = [day.isoformat() for day in site.dates[:-1]]
    status = {str(date.fromisoformat(row["date"])): row["status"] for row in records}
    if len(records) != HISTORY_DAYS or set(status) != set(dates) or not set(status.values()) <= COVERAGE:
        raise ValueError("Coverage must contain one valid status for each complete pre-release day")
    totals = np.bincount(site.times.astype(int), minlength=HISTORY_DAYS)
    coverage = []
    for day, n in zip(dates, totals, strict=True):
        label = status[day]
        if (label == "recorded" and n == 0) or (label in ZERO and n != 0):
            raise ValueError(f"History rows disagree with coverage state {label} on {day}")
        coverage.append({"date": day, "status": label, "catalogue_events": int(n)})
    return coverage


def predict(args):
    packet = json.loads(args.model_state.read_text(encoding="utf-8-sig"))
    if packet["site"] != args.site:
        raise ValueError("The model packet is for another workface")
    site = _load_history(packet, args.date, args.events)
    coverage = _load_coverage(site, args.coverage)
    issue_at = datetime.combine(args.date, time.min, tzinfo=BEIJING)
    if args.face_available_at is not None and (args.face_x_d2 is None or _timestamp(args.face_available_at) > issue_at):
        raise ValueError("A work-face report timestamp must accompany a known D−2 coordinate and be available by release")
    if args.face_x_d2 is not None and not np.isfinite(args.face_x_d2):
        raise ValueError("D−2 work-face X must be finite and in the frozen local coordinates")
    if args.mu_cd is not None and (not np.isfinite(args.mu_cd) or args.mu_cd < 0.0):
        raise ValueError("Optional external C+D daily mean must be finite and non-negative")
    face = np.full(len(site.dates), np.nan)
    if args.face_x_d2 is not None:
        face[-1] = args.face_x_d2
    model = load_packet(site, packet, face)
    directory = args.output.resolve()
    if not directory.is_relative_to(VERSION.resolve()):
        raise ValueError(f"Prediction outputs must stay under {VERSION}")
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.site}_{args.date.isoformat()}"
    output = []
    for arm, state in model.day(HISTORY_DAYS, args.arm or ("rawJ",)).items():
        p_xyz = state.density_field()
        total = float(p_xyz.sum(dtype=np.float64))
        if np.any(p_xyz <= 0) or abs(total - 1.0) > 2e-7:
            raise ValueError(f"Materialized {arm} probabilities do not sum to one")
        extras = {} if args.mu_cd is None else {"mu_cd": args.mu_cd, "expected_count_xyz": args.mu_cd * p_xyz.astype(float)}
        path = directory / f"{prefix}_{arm}.npz"
        np.savez_compressed(path, p_xyz=p_xyz, x_edges_m=site.edges[0], y_edges_m=site.edges[1], z_edges_m=site.edges[2],
                            issue_at=issue_at.isoformat(), forecast_hours=24, arm=arm, **extras)
        output.append({"arm": arm, "file": path.name, "sha256": _sha(path), "total_probability": total})

    audit = {"input_sha256": {"model_state": _sha(args.model_state), "events": _sha(args.events), "coverage": _sha(args.coverage)},
             "site": site.name, "issue_at": issue_at.isoformat(), "forecast_hours": 24, "coverage": coverage,
             "coverage_states": dict(Counter(row["status"] for row in coverage)),
             "history_total": len(site.times), "history_cd": int(np.count_nonzero(site.energy_j >= 10000.0)),
             "history_with_available_at": site.event_arrival_verified,
             "history_availability_policy": "Verify supplied available_at against release; remaining history asserted available by caller",
             "uses_unknown_days_as_available_catalogue_only": True,
             "dminus2_face_day": str(args.date - timedelta(days=2)), "dminus2_face_x_m": args.face_x_d2,
             "dminus2_face_available_at": args.face_available_at,
             "face_availability_evidence": ("missing" if args.face_x_d2 is None else
                                            "caller_timestamp" if args.face_available_at else "caller_asserted"),
             "mu_cd": args.mu_cd, "mu_cd_provenance": "caller external count arm" if args.mu_cd is not None else "missing",
             "field_shape_xyz": [len(axis) - 1 for axis in site.edges], "outputs": output}
    audit_path = directory / f"{prefix}_forecast_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(audit_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-state", type=Path, required=True)
    parser.add_argument("--site", choices=("6306", "1208"), required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--face-x-d2", type=float)
    parser.add_argument("--face-available-at")
    parser.add_argument("--mu-cd", type=float)
    parser.add_argument("--arm", choices=ARMS, action="append", help="default: rawJ; repeat to export more arms")
    parser.add_argument("--output", type=Path, default=VERSION / "forecasts")
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
