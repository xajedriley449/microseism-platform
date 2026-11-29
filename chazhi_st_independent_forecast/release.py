"""Materialize a frozen 24-hour forecast using its own count model."""

import argparse
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import gammainc


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
V4 = WORKSPACE / "chazhi_st_event_process/results/v4_energy_attribution"
ADAPTIVE = WORKSPACE / "chazhi_st_adaptive_octree/adaptive_kde"
sys.path.insert(0, str(V4))
sys.path.insert(0, str(ADAPTIVE))

from count_model import predict_count
from frozen_v3 import load_packet
from kernel_adaptation import rescale_frozen, scales_from_history
from predict_frozen import (
    BEIJING, COVERAGE, HISTORY_DAYS, ZERO, _load_coverage, _load_history, _rows, _sha, _timestamp,
)


CD_THRESHOLD = 10_000.0
ARMS = ("local_marked", "v4_marked")
MINING_COLUMNS = frozenset(("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m"))


def availability(value, source_date, issue_at):
    """Check caller-supplied release timestamps when they exist."""
    if not value:
        return None
    known_at = _timestamp(value)
    earliest = datetime.combine(source_date, time.min, tzinfo=BEIJING)
    if not earliest <= known_at <= issue_at:
        raise ValueError(f"Availability for {source_date} outside its source date and issue cutoff: {value}")
    return known_at.isoformat()


def read_count_history(path, count, site, coverage, issue_at):
    """Verify day ordering and the overlap with the recent event input."""
    rows = _rows(path, {"date", "n_cd", "status"})
    first = date.fromisoformat(count["calendar_start"])
    n_days = (issue_at.date() - first).days
    if n_days < HISTORY_DAYS or len(rows) != n_days:
        raise ValueError(f"Count history must span {first} through the day before issue, one row per day")
    recent = {
        row["date"]: (int(n_cd), row["status"])
        for row, n_cd in zip(coverage, np.bincount(
            site.times.astype(int)[site.energy_j >= CD_THRESHOLD], minlength=HISTORY_DAYS,
        ), strict=True)
    }
    counts = []
    availability_verified = 0
    coverage_unknown = 0
    for i, row in enumerate(rows):
        expected = first + timedelta(days=i)
        status = row["status"]
        if date.fromisoformat(row["date"]) != expected or status not in COVERAGE:
            raise ValueError(f"Expected a valid count history row for {expected}")
        n_cd = int(row["n_cd"])
        if n_cd < 0 or (status in ZERO and n_cd != 0):
            raise ValueError(f"Count does not agree with coverage on {expected}")
        if expected.isoformat() in recent and recent[expected.isoformat()] != (n_cd, status):
            raise ValueError(f"Count history differs from the recent event/coverage input on {expected}")
        availability_verified += availability(row.get("available_at"), expected, issue_at) is not None
        coverage_unknown += status == "coverage_unknown"
        counts.append(n_cd)
    audit = {"first_date": first.isoformat(), "days": len(counts), "unknown_coverage_days": coverage_unknown,
             "days_with_available_at": availability_verified,
             "counts_are": "source catalogue records; unknown coverage is retained"}
    return np.asarray(counts, dtype=int), audit


def read_mining(path, issue_at):
    if path is None:
        return None, None
    source_day = issue_at.date() - timedelta(days=2)
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if date.fromisoformat(raw["date"]) != source_day:
        raise ValueError(f"Mining summary must be aligned to the D−2 source date {source_day}")
    if set(raw) - MINING_COLUMNS - {"date", "available_at"}:
        raise ValueError("Unexpected fields in the D−2 mining summary")
    known_at = availability(raw.get("available_at"), source_day, issue_at)
    values = {}
    for column in sorted(MINING_COLUMNS):
        value = raw.get(column)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value)):
            raise ValueError(f"Invalid D−2 mining summary value for {column}")
        values[column] = value
    return values, {"source_date": source_day.isoformat(), "available_at": known_at, "values": values}


def materialize(spatial, site, face_x, arm, alpha):
    face = np.full(len(site.dates), np.nan)
    if face_x is not None:
        face[-1] = face_x
    model = load_packet(site, spatial, face)
    raw = model.day(HISTORY_DAYS, ("unweighted", "raw_dynamic"))
    forecast = raw["raw_dynamic"]
    factors = None
    if arm == "local_marked":
        base = raw["unweighted"].base
        settings = model.settings["all"]
        widths = (settings.sigma_xy, settings.sigma_xy, settings.sigma_z)
        factors = scales_from_history(site.xyz[base.source_indices[1:]], base.weight[1:], widths, alpha)
        forecast = rescale_frozen(forecast, site, widths, factors)
    field = forecast.density_field()
    mass = float(field.sum(dtype=np.float64))
    if not np.isfinite(mass) or abs(mass - 1.0) > 2e-7 or np.any(field <= 0):
        raise ValueError(f"Spatial probability field must be positive and sum to one, got {mass}")
    return field, mass, factors


def predict(args):
    state_path = args.model_state or PROJECT / "results" / f"{args.site}_forecast_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    if state["site"] != args.site or state["count"]["site"] != args.site:
        raise ValueError("Forecast state does not match the requested workface")
    if state["count"]["energy_threshold_j"] != CD_THRESHOLD or state["count"]["forecast_hours"] != 24:
        raise ValueError("Count packet must use the same C+D energy threshold and forecast window")
    issue_at = datetime.combine(args.date, time.min, tzinfo=BEIJING)
    site = _load_history(state["spatial"], args.date, args.events)
    coverage = _load_coverage(site, args.coverage)
    coverage_times = {date.fromisoformat(row["date"]): row.get("available_at")
                      for row in _rows(args.coverage, {"date", "status"})}
    for item in coverage:
        covered_day = date.fromisoformat(item["date"])
        item["available_at"] = availability(coverage_times[covered_day], covered_day, issue_at)
    source_face_day = args.date - timedelta(days=2)
    if args.face_available_at is not None and args.face_x_d2 is None:
        raise ValueError("A face timestamp needs a D−2 workface X coordinate")
    if args.face_x_d2 is not None and not np.isfinite(args.face_x_d2):
        raise ValueError("D−2 workface X must be finite and in the frozen local domain coordinates")
    face_known_at = availability(args.face_available_at, source_face_day, issue_at)

    counts, counts_audit = read_count_history(args.count_history, state["count"], site, coverage, issue_at)
    mining, mining_audit = read_mining(args.mining, issue_at)
    mu = float(predict_count(state["count"], counts, mining))
    if not np.isfinite(mu) or mu < 0:
        raise ValueError("Count forecast must be finite and nonnegative")
    count_probabilities = {"zero": float(np.exp(-mu)), "at_least_1": float(-np.expm1(-mu)),
                           "at_least_2": float(gammainc(2, mu))}
    p_xyz, spatial_total, factors = materialize(state["spatial"], site, args.face_x_d2, args.arm, state["local_alpha"])
    expected_count = p_xyz * mu
    count_total = float(expected_count.sum(dtype=np.float64))
    if not np.isfinite(count_total) or abs(count_total - mu) > 5e-7 * max(1.0, mu):
        raise ValueError(f"Gridded expected count differs from daily mean: {count_total} vs {mu}")

    out = args.output.resolve()
    if not out.is_relative_to(PROJECT):
        raise ValueError(f"Forecast outputs must stay under {PROJECT}")
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{site.name}_{args.date.isoformat()}_{args.arm}"
    grid_name = f"{prefix}.npz"
    audit_name = f"{prefix}_audit.json"
    sources = {"model_state": state_path, "events": args.events, "coverage": args.coverage, "count_history": args.count_history}
    if args.mining is not None:
        sources["mining"] = args.mining
    with TemporaryDirectory(prefix="forecast_", dir=out) as staging:
        stage = Path(staging)
        np.savez_compressed(
            stage / grid_name, p_xyz=p_xyz, expected_count_xyz=expected_count,
            x_edges_m=site.edges[0], y_edges_m=site.edges[1], z_edges_m=site.edges[2],
            issue_at=issue_at.isoformat(), forecast_hours=24, arm=args.arm,
            target_energy_min_j=CD_THRESHOLD, mu_cd=mu, p_cd_zero=count_probabilities["zero"],
            p_cd_at_least_1=count_probabilities["at_least_1"], p_cd_at_least_2=count_probabilities["at_least_2"],
        )
        audit = {
            "site": site.name, "issue_at": issue_at.isoformat(), "forecast_hours": 24,
            "target_energy_min_j": CD_THRESHOLD, "count_method": state["count"]["method"],
            "count_assumption": "Poisson", "mu_cd": mu, "count_probabilities": count_probabilities,
            "count_history": counts_audit, "coverage": coverage, "recent_event_count": len(site.times),
            "events_with_available_at": site.event_arrival_verified,
            "unverified_availability_policy": "Caller asserts that undated inputs are available by issue",
            "mining": mining_audit,
            "face": {"source_date": source_face_day.isoformat(), "face_x_m": args.face_x_d2, "available_at": face_known_at},
            "spatial_arm": args.arm, "local_alpha": state["local_alpha"] if factors is not None else None,
            "local_scale_median": float(np.median(factors)) if factors is not None and len(factors) else None,
            "physical_shape_xyz": list(p_xyz.shape), "total_spatial_probability": spatial_total,
            "total_expected_count": count_total, "grid_file": grid_name, "grid_sha256": _sha(stage / grid_name),
            "input_sha256": {name: _sha(path) for name, path in sources.items()},
            "release_code_sha256": _sha(Path(__file__)),
        }
        (stage / audit_name).write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / grid_name).replace(out / grid_name)
        (stage / audit_name).replace(out / audit_name)
    print(out / audit_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("6306", "1208"), required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--model-state", type=Path)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--count-history", type=Path, required=True)
    parser.add_argument("--mining", type=Path)
    parser.add_argument("--face-x-d2", type=float)
    parser.add_argument("--face-available-at")
    parser.add_argument("--arm", choices=ARMS, default="local_marked")
    parser.add_argument("--output", type=Path, default=PROJECT / "forecasts")
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
