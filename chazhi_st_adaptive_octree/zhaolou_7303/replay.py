"""Run the frozen He et al. Figure 15 catalog-domain case check."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "29d17e00043886e3922691a135b77ae9e9d18e78c7346b25718b6f7bf3c5f3da"
CALIBRATE_FROM = datetime(2023, 7, 5)
CALIBRATE_UNTIL = datetime(2023, 7, 25)
CASES = [(4, "2023-06-06"), (6, "2023-10-03"), (9, "2023-11-06"), (10, "2023-11-23")]
LEVEL = 8


def read_catalog(path):
    with path.open(encoding="gb18030", newline="") as f:
        records = list(csv.DictReader(f))
    times = [datetime.strptime(f"{r['日期']} {r['时间']}", "%Y/%m/%d %H:%M:%S") for r in records]
    positions = np.array([[float(r[name]) for name in ("X[m]", "Y[m]", "Z[m]")] for r in records])
    energy = np.array([float(r["能量[J]"]) for r in records])
    if not np.isfinite(positions).all() or not np.isfinite(energy).all():
        raise ValueError("The source includes non-finite coordinates or energy.")
    return np.array(times, dtype="datetime64[s]"), positions, energy


def inside(points, low, high):
    return ((points >= low) & (points < high)).all(axis=-1)


def octree(history, target, low, high, split_at_three=False):
    """Collect nonempty level-eight regions and follow the target to its actual leaf."""
    threshold = 3 if split_at_three else 4
    regions = []
    depth = count = 0
    stack = [(history, low, high, 0)]
    while stack:
        events, a, b, level = stack.pop()
        contains_target = inside(target, a, b)
        if level == LEVEL and len(events):
            regions.append((a, b))
        midpoint = (a + b) / 2
        if len(events) < threshold or np.min(b - midpoint) < 1:
            if contains_target:
                depth, count = level, len(events)
            continue
        halves = events >= midpoint
        for bits in np.ndindex(2, 2, 2):
            mask = np.asarray(bits, dtype=bool)
            subset = events[(halves == mask).all(axis=1)]
            left = np.where(mask, midpoint, a)
            right = np.where(mask, b, midpoint)
            if len(subset) or inside(target, left, right):
                stack.append((subset, left, right, level + 1))
    return regions, depth if inside(target, low, high) else None, count


def occupied_fixed_grid(history, low, high):
    side = (high - low) / (2**LEVEL)
    indices = np.floor((history - low) / side).astype(int)
    unique = np.unique(np.minimum(indices, 2**LEVEL - 1), axis=0)
    lower = low + unique * side
    return list(zip(lower, lower + side))


def score(regions, target):
    if not regions:
        return False, None, 0.0
    a, b = np.moveaxis(np.array(regions), 1, 0)
    delta = np.maximum(np.maximum(a - target, target - b), 0)
    return (
        bool(inside(target, a, b).any()),
        float(np.linalg.norm(delta, axis=1).min()),
        float(np.prod(b - a, axis=1).sum()),
    )


def jitter(history, target, low, high, case_number):
    rng = np.random.default_rng(730300 + case_number)
    distances, hits = [], []
    for _ in range(40):
        direction = rng.normal(size=history.shape)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        moved = history + direction * (10 * np.cbrt(rng.random((len(history), 1))))
        regions, _, _ = octree(moved[inside(moved, low, high)], target, low, high)
        hit, distance, _ = score(regions, target)
        hits.append(hit)
        if distance is not None:
            distances.append(distance)
    return {
        "draws": len(hits),
        "hit_draws": sum(hits),
        "draws_with_nonempty_level8": len(distances),
        "distance_median_m": float(np.median(distances)) if distances else None,
        "distance_p90_m": float(np.quantile(distances, 0.9)) if distances else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=HERE.parent.parent / "all_data" / "7303_all.csv")
    parser.add_argument("--output", type=Path, default=HERE / "case_diagnostics.json")
    args = parser.parse_args()
    if sha256((HERE / "protocol.md").read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Protocol does not match the frozen SHA-256.")
    time, xyz, energy = read_catalog(args.catalog)
    calibration = (time >= np.datetime64(CALIBRATE_FROM)) & (time < np.datetime64(CALIBRATE_UNTIL))
    if not calibration.any():
        raise ValueError("No historical events in the preregistered root-calibration interval.")
    low = np.floor((xyz[calibration].min(axis=0) - 100) / 50) * 50
    high = np.ceil((xyz[calibration].max(axis=0) + 100) / 50) * 50
    catalog_start_day = time.min().astype("datetime64[D]")
    in_root = inside(xyz, low, high)
    results = []
    for case_number, issue in CASES:
        cutoff = np.datetime64(datetime.fromisoformat(issue))
        verification_date = cutoff.astype("datetime64[D]") + np.timedelta64(3, "D")
        case = {"paper_id": case_number, "issue_date": issue, "verification_date": str(verification_date)}
        results.append(case)
        if cutoff < np.datetime64(CALIBRATE_UNTIL) or verification_date < catalog_start_day:
            case["status"] = "before_catalog_cover"
            continue
        target_mask = (time.astype("datetime64[D]") == verification_date) & (energy >= 10000)
        if target_mask.sum() != 1:
            case.update(status="no_unique_target", candidate_count=int(target_mask.sum()))
            continue
        target = xyz[target_mask][0]
        actual_time = time[target_mask][0]
        case.update(
            status="matching_catalog_record",
            target_time=str(actual_time),
            hours_from_issue=float((actual_time - cutoff) / np.timedelta64(1, "h")),
            target_energy_j=float(energy[target_mask][0]),
            target_inside_root=bool(inside(target, low, high)),
            windows={},
        )
        for name, start in (("20_days", cutoff - np.timedelta64(20, "D")), ("cumulative", np.datetime64(CALIBRATE_FROM))):
            wanted = (time >= start) & (time < cutoff)
            history = xyz[wanted & in_root]
            summary = {
                "window_start": str(start.astype("datetime64[D]")),
                "events_in_root": len(history),
                "events_outside_root": int((wanted & ~in_root).sum()),
            }
            case["windows"][name] = summary
            for label, split_three in (("octree", False), ("octree_split_at_three", True)):
                regions, depth, n = octree(history, target, low, high, split_three)
                hit, distance, volume = score(regions, target)
                summary[label] = dict(leaf_depth=depth, leaf_events=n, hit=hit, distance_m=distance, volume_m3=volume)
            hit, distance, volume = score(occupied_fixed_grid(history, low, high), target)
            summary["fixed_occupied_grid"] = dict(hit=hit, distance_m=distance, volume_m3=volume)
            if name == "20_days":
                summary["historical_jitter_10m"] = jitter(history, target, low, high, case_number)
    result = {
        "protocol_sha256": PROTOCOL_SHA256,
        "catalog_sha256": sha256(args.catalog.read_bytes()).hexdigest(),
        "catalog_times_local": [str(time.min()), str(time.max())],
        "catalog_events": len(time),
        "catalog_events_ge_10000j": int((energy >= 10000).sum()),
        "root_low_xyz": low.tolist(),
        "root_high_xyz_exclusive": high.tolist(),
        "root_calibration_events": int(calibration.sum()),
        "cases": results,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
