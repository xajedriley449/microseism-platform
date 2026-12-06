"""Independently audit the 6306 D−2 100 J history comparison on CPU."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
from struct import pack, unpack


WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT = WORKSPACE / "chazhi_6306_new6"
SOURCE = PROJECT / "data/source/events_local.csv"
DOMAIN = PROJECT / "config/domain.json"
KEYS = PROJECT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
REFERENCE = PROJECT / "results/strict_d2_spatial_20261204"
FILTERED = PROJECT / "results/strict_d2_history_100j_v1"
CUTOFF = 100.0
MIN_TARGET = 10_000.0
MIN_D = 100_000.0
LAGS = tuple(timedelta(days=i) for i in range(2, 11))
MODELS = {"KDE", "three_view", "xy_yz"} | {
    f"{arm}_seed{seed}" for arm in ("three_view", "xy_yz") for seed in (42, 43, 44)
}
PROJECTIONS = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def catalogue():
    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    intervals = [
        (domain[f"{axis}_min_m"], domain[f"{axis}_max_m"])
        for axis in ("x", "y", "z")
    ]
    rows = read_csv(SOURCE)
    for fields in [
        ("event_id",),
        ("source_row",),
        ("timestamp", "world_x_m", "world_y_m", "z_m"),
    ]:
        assert len({tuple(row[field] for field in fields) for row in rows}) == len(rows)
    inside, outside = [], []
    for row in rows:
        row["day"] = date.fromisoformat(row["timestamp"][:10])
        row["energy"] = float(row["energy_j"])
        coordinates = (float(row[k]) for k in ("local_x_m", "local_y_m", "z_m"))
        in_domain = all(lo <= value <= hi for value, (lo, hi) in zip(coordinates, intervals, strict=True))
        (inside if in_domain else outside).append(row)
    assert all(row["energy"] > 0 for row in rows)
    assert all(row["energy"] != CUTOFF for row in rows)
    assert (len(rows), len(inside)) == (14156, 13332)
    return domain, inside, outside


def split_for(day, split):
    if day <= date.fromisoformat(split["train_end"]):
        return "train"
    if day.year == split["validation_year"]:
        return "validation"
    assert day >= date.fromisoformat(split["evaluation_start"])
    return "evaluation"


def input_audit(domain, inside, outside):
    start, end = (date.fromisoformat(day) for day in domain["calendar"])
    days = {start + timedelta(days=i) for i in range((end - start).days + 1)}
    low = [item for item in inside if item["energy"] < CUTOFF]
    low_counts = Counter(item["day"] for item in low)
    all_counts = Counter(item["day"] for item in inside)
    event_days = {day: sum(low_counts[day - lag] for lag in LAGS) for day in sorted(days)}
    targets = defaultdict(list)
    for item in inside:
        day = item["day"]
        assert day in days
        if day >= start + max(LAGS) and item["energy"] >= MIN_TARGET:
            targets[split_for(day, domain["splits"])].append(item)
    assert len(low) == 107 and len(low_counts) == 73
    assert {key: len(items) for key, items in targets.items()} == {
        "train": 515, "validation": 36, "evaluation": 139
    }
    split_statistics = {}
    target_keys = set()
    for split, items in targets.items():
        target_dates = {item["day"] for item in items}
        affected = {day for day in target_dates if event_days[day] > 0}
        affected_items = [item for item in items if item["day"] in affected]
        split_days = {day for day in days if split_for(day, domain["splits"]) == split}
        split_statistics[split] = {
            "affected_calendar_windows": sum(
                bool(event_days[day]) for day in split_days if day >= start + max(LAGS)
            ),
            "target_dates": len(target_dates),
            "target_events": len(items),
            "target_d_events": sum(item["energy"] >= MIN_D for item in items),
            "target_dates_with_directly_affected_inputs": [day.isoformat() for day in sorted(affected)],
            "target_events_with_directly_affected_inputs": len(affected_items),
            "target_d_events_with_directly_affected_inputs": sum(item["energy"] >= MIN_D for item in affected_items),
            "max_rows_removed_per_target_window": max(event_days[day] for day in target_dates),
        }
        if split != "train":
            target_keys.update(
                (split, item["day"].isoformat(), item["source_row"], item["event_id"],
                 3 if item["energy"] >= MIN_D else 2)
                for item in items
            )
    return {
        "archive_positive_records_under_100_j": len(low) + sum(row["energy"] < CUTOFF for row in outside),
        "domain_total_records": len(inside),
        "domain_records_under_100_j": len(low),
        "domain_records_at_least_100_j": len(inside) - len(low),
        "domain_dates_with_removed_records": len(low_counts),
        "domain_dates_empty_after_cut": sum(count == all_counts[day] for day, count in low_counts.items()),
        "windows": split_statistics,
    }, target_keys, event_days


def float32(value):
    return unpack("<f", pack("<f", value))[0]


def verify_training_normalization(domain, inside, folder, minimum_energy):
    """Use sparse occupied-cell counts and account for implicit zero cells."""
    shapes = domain["shape_xyz"]
    start = date.fromisoformat(domain["calendar"][0])
    stop = date.fromisoformat(domain["splits"]["train_end"])
    train_days = (stop - start).days + 1
    edges = [
        [domain[f"{axis}_min_m"] + i * domain["xy_cell_m"] for i in range(count)]
        + [domain[f"{axis}_max_m"]]
        for axis, count in zip("xyz", shapes, strict=True)
    ]
    counts = {view: Counter() for view in PROJECTIONS}
    for item in inside:
        if item["day"] > stop or item["energy"] < minimum_energy:
            continue
        point = (float(item[field]) for field in ("local_x_m", "local_y_m", "z_m"))
        cells = [
            min(count - 1, bisect_right(bounds, value) - 1)
            for count, bounds, value in zip(shapes, edges, point, strict=True)
        ]
        band = int(item["energy"] >= MIN_TARGET)
        for view, (i, j) in PROJECTIONS.items():
            counts[view][item["day"], band, cells[i], cells[j]] += 1
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    recorded = protocol["training_setup"]["normalization"]
    output = {}
    for view, (i, j) in PROJECTIONS.items():
        normalizer = train_days * shapes[i] * shapes[j]
        means, scales = [], []
        for band in (0, 1):
            logs = [float32(math.log1p(count)) for cell, count in counts[view].items() if cell[1] == band]
            mean = math.fsum(logs) / normalizer
            variance = (math.fsum((value - mean) ** 2 for value in logs)
                        + (normalizer - len(logs)) * mean ** 2) / normalizer
            means.append(float32(mean))
            scales.append(float32(math.sqrt(variance)))
        assert means == recorded[view]["mean"], (view, means, recorded[view]["mean"])
        assert scales == recorded[view]["std"], (view, scales, recorded[view]["std"])
        output[view] = {"mean": means, "std": scales}
    return output


def key(row):
    return (row["split"], row["date"], row["source_row"], row["event_id"],
            int(row["band"] if "band" in row else row["energy_band"]))


def verify_scores(folder, expected):
    scores = read_csv(folder / "event_scores.csv")
    by_model = defaultdict(dict)
    for row in scores:
        match = key(row)
        model_scores = by_model[row["model"]]
        assert match not in model_scores
        nll = float(row["xyz_density_nll"])
        hits = int(row["hit_1pct"]), int(row["hit_5pct"])
        assert math.isfinite(nll) and 0 <= hits[0] <= hits[1] <= 1
        model_scores[match] = nll, *hits
    assert by_model.keys() == MODELS
    assert all(values.keys() == expected for values in by_model.values())
    summary = {}
    for row in read_csv(folder / "summary.csv"):
        group = row["split"], row["model"], row["energy_group"]
        assert group not in summary
        split, model, energy = group
        assert energy in ("C", "D", "C+D")
        values = [
            value for event, value in by_model[model].items()
            if event[0] == split and (energy == "C+D" or event[-1] == (2 if energy == "C" else 3))
        ]
        assert len(values) == int(row["events"])
        nll = math.fsum(value[0] for value in values) / len(values)
        assert math.isclose(nll, float(row["xyz_density_nll"]), rel_tol=0, abs_tol=1e-12)
        hits = tuple(sum(value[i] for value in values) for i in (1, 2))
        assert hits == (int(row["hits_1pct"]), int(row["hits_5pct"]))
        summary[group] = {"events": len(values), "nll": nll, "hits_1pct": hits[0], "hits_5pct": hits[1]}
    assert len(summary) == len(MODELS) * 2 * 3
    candidates = read_csv(folder / "kde_validation.csv")
    winners = [row for row in candidates if row["selected"] == "True"]
    assert len(winners) == 1 and winners[0] == min(candidates, key=lambda row: float(row["xyz_nll"]))
    return {
        "event_scores_sha256": digest(folder / "event_scores.csv"),
        "summary_sha256": digest(folder / "summary.csv"),
        "unique_event_model_scores": len(scores),
        "kde_bandwidth_selected_in_validation": winners[0],
        "holdout_primary": {model: summary["evaluation", model, "C+D"]
                            for model in ("KDE", "xy_yz", "three_view")},
    }, by_model


def compare(reference, filtered, event_days):
    outcome = {}
    for model in ("KDE", "xy_yz", "three_view"):
        differences = defaultdict(list)
        for event, current in filtered[model].items():
            split, day = event[:2]
            direct = bool(event_days[date.fromisoformat(day)])
            previous = reference[model][event]
            differences[split, direct].append(tuple(a - b for a, b in zip(current, previous, strict=True)))
        outcome[model] = {
            f"{split}_{'affected' if direct else 'unchanged_raw_window'}": {
                "events": len(values),
                "mean_delta_nll": math.fsum(value[0] for value in values) / len(values),
                "delta_hits_1pct": sum(value[1] for value in values),
                "delta_hits_5pct": sum(value[2] for value in values),
            } for (split, direct), values in sorted(differences.items())
        }
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filtered", action="store_true", help="also audit the completed 100 J run")
    parser.add_argument("--filtered-protocol", action="store_true", help="audit 100 J setup before scoring finishes")
    args = parser.parse_args()
    domain, inside, outside = catalogue()
    audit, expected, event_days = input_audit(domain, inside, outside)
    stored_keys = [key(row) for row in read_csv(KEYS)]
    assert len(expected) == len(stored_keys) == len(set(stored_keys)) == 175
    assert expected == set(stored_keys)
    report = {
        "canonical_event_rows_sha256": digest(SOURCE),
        "domain_sha256": digest(DOMAIN),
        "validation_and_evaluation_keys_sha256": digest(KEYS),
        "history_window_days_inclusive": [2, 10],
        "history_cut_eligibility": audit,
    }
    report["original"], original = verify_scores(REFERENCE, expected)
    report["original"]["verified_train_only_normalization"] = verify_training_normalization(domain, inside, REFERENCE, 0.0)
    if args.filtered or args.filtered_protocol:
        report["filtered_setup"] = verify_training_normalization(domain, inside, FILTERED, CUTOFF)
        assert all(
            values["mean"][1] == report["original"]["verified_train_only_normalization"][view]["mean"][1]
            and values["std"][1] == report["original"]["verified_train_only_normalization"][view]["std"][1]
            for view, values in report["filtered_setup"].items()
        )
    if args.filtered:
        report["filtered"], comparison = verify_scores(FILTERED, expected)
        report["filtered_minus_original"] = compare(original, comparison, event_days)
        old = report["original"]["kde_bandwidth_selected_in_validation"]
        new = report["filtered"]["kde_bandwidth_selected_in_validation"]
        if all(old[field] == new[field] for field in ("source", "horizontal_m", "vertical_m")):
            for event, current in comparison["KDE"].items():
                day = date.fromisoformat(event[1])
                if event_days[day] == 0:
                    assert current == original["KDE"][event]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
