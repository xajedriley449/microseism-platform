"""Rebuild the 6306 catalog calendar and verify the frozen count baselines."""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NEW6 = ROOT.parent / "chazhi_6306_new6"
EVENTS = NEW6 / "data/source/events_local.csv"
DOMAIN = NEW6 / "config/domain.json"
ARCHIVE = NEW6 / "results/new6_count_field_integration_v1/daily_predictions.csv"
ARCHIVE_METRICS = ARCHIVE.with_name("count_summary.csv")
EXPECTED_SERIES = {("history9", "NA"), ("constant", "NA"), *(("HM", str(seed)) for seed in (42, 43, 44))}
SHANGHAI_TIME = timezone(timedelta(hours=8))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_calendar(config, events):
    start, end = map(date.fromisoformat, config["calendar"])
    train_end = date.fromisoformat(config["splits"]["train_end"])
    eval_start = date.fromisoformat(config["splits"]["evaluation_start"])
    eligible_history = config["history"]["lookback_days"]
    edges = config["energy_edges_j"]
    rows = []
    for i in range((end - start).days + 1):
        d = start + timedelta(days=i)
        split = "train" if d <= train_end else "validation" if d < eval_start else "evaluation"
        rows.append({
            "date": d.isoformat(), "split": split, "day_index": i,
            "eligible": int(i >= eligible_history), "monitoring_complete": "pending",
            "n_a": 0, "n_b": 0, "n_c": 0, "n_d": 0, "n_ab": 0, "n_cd": 0, "n_total": 0,
            "energy_total_j": 0.0, "energy_ab_j": 0.0, "energy_cd_j": 0.0, "energy_max_j": 0.0,
            "history9_mu": None, "cd_ewma60_preupdate": 0.0,
        })
    source_ids = set()
    for event in events:
        xyz = (float(event["local_x_m"]), float(event["local_y_m"]), float(event["z_m"]))
        if not all(config[f"{axis}_min_m"] <= value <= config[f"{axis}_max_m"]
                   for axis, value in zip("xyz", xyz)):
            continue
        stamp = datetime.fromisoformat(event["timestamp"])
        require(stamp.utcoffset() is not None, f"Event timezone missing: {event['event_id']}")
        d = stamp.astimezone(SHANGHAI_TIME).date()
        if not start <= d <= end:
            continue
        energy = float(event["energy_j"])
        band = sum(energy >= limit for limit in edges)
        require(math.isfinite(energy) and energy >= 0 and band == int(event["energy_band"]),
                f"Invalid event energy/band: {event['event_id']}")
        require(event["event_id"] not in source_ids, f"Duplicate event ID: {event['event_id']}")
        source_ids.add(event["event_id"])
        row = rows[(d - start).days]
        row[f"n_{'abcd'[band]}"] += 1
        group = "ab" if band < 2 else "cd"
        row[f"n_{group}"] += 1
        row[f"energy_{group}_j"] += energy
        row["n_total"] += 1
        row["energy_total_j"] += energy
        row["energy_max_j"] = max(row["energy_max_j"], energy)
    decay = math.exp(-1 / 60)
    memory = 0.0
    for i, row in enumerate(rows):
        row["cd_ewma60_preupdate"] = memory
        memory = decay * memory + (1 - decay) * row["n_cd"]
        if row["eligible"]:
            prior = sum(day["n_cd"] for day in rows[i - eligible_history:i])
            row["history9_mu"] = prior / eligible_history + 1e-6
    return rows


def frozen_predictions(calendar):
    lookup = {r["date"]: r for r in calendar if r["eligible"]}
    predictions = []
    seen = set()
    for row in read_csv(ARCHIVE):
        d, method, seed = (row[k] for k in ("date", "method", "seed"))
        if (method, seed) not in EXPECTED_SERIES:
            continue
        key = (d, method, seed)
        require(key not in seen, f"Duplicate archived prediction: {key}")
        seen.add(key)
        target = lookup[d]
        y = int(row["n_cd"])
        require(y == target["n_cd"] and row["split"] == target["split"]
                and int(row["day_index"]) == target["day_index"], f"Archived target mismatch: {key}")
        mu = float(row["mu"])
        require(mu > 0 and math.isfinite(mu), f"Invalid archived mean: {key}")
        occurrence = -math.expm1(-mu)
        require(abs(occurrence - float(row["p_any"])) < 1e-6, f"Inconsistent archive probability: {key}")
        if method == "history9":
            require(abs(mu - target["history9_mu"]) < 1e-12, f"History9 reconstruction mismatch: {key}")
        predictions.append({
            "date": d, "split": row["split"], "method": method, "seed": seed, "y": y, "mu": mu,
            "occurrence_probability": occurrence,
            "poisson_nll": mu - y * math.log(mu) + math.lgamma(y + 1),
        })
    require(seen == {(d, m, s) for d in lookup for m, s in EXPECTED_SERIES}, "Incomplete frozen predictions")
    return sorted(predictions, key=lambda r: (r["date"], r["method"], r["seed"]))


def frozen_metrics(predictions):
    archive = {(r["split"], r["method"], r["seed"]): r for r in read_csv(ARCHIVE_METRICS)}
    result = []
    for split in ("train", "validation", "evaluation"):
        for method, seed in sorted(EXPECTED_SERIES):
            period = [r for r in predictions if (r["split"], r["method"], r["seed"]) == (split, method, seed)]
            for subgroup, rows in (("all", period), ("zero", [r for r in period if r["y"] == 0]),
                                   ("active", [r for r in period if r["y"] > 0])):
                n = len(rows)
                result.append({
                    "split": split, "method": method, "seed": seed, "subgroup": subgroup, "days": n,
                    "cd_events": sum(r["y"] for r in rows),
                    "poisson_nll": sum(r["poisson_nll"] for r in rows) / n,
                    "mae": sum(abs(r["mu"] - r["y"]) for r in rows) / n,
                    "rmse": math.sqrt(sum((r["mu"] - r["y"]) ** 2 for r in rows) / n),
                    "brier_any": sum((r["occurrence_probability"] - (r["y"] > 0)) ** 2 for r in rows) / n,
                    "mean_mu": sum(r["mu"] for r in rows) / n,
                })
                if subgroup == "all" and (split, method, seed) in archive:
                    stored = archive[split, method, seed]
                    require(n == int(stored["days"]), f"Archived metrics denominator mismatch: {split}/{method}/{seed}")
                    for metric in ("poisson_nll", "mae", "rmse", "brier_any", "mean_mu"):
                        require(abs(result[-1][metric] - float(stored[metric])) < 1e-7,
                                f"Archived {metric} mismatch: {split}/{method}/{seed}")
    for split in ("train", "validation", "evaluation"):
        for subgroup in ("all", "zero", "active"):
            seeds = [r for r in result if r["split"] == split and r["method"] == "HM" and r["subgroup"] == subgroup]
            result.append({**seeds[0], "seed": "mean_of_seed_metrics", **{
                metric: sum(r[metric] for r in seeds) / len(seeds)
                for metric in ("poisson_nll", "mae", "rmse", "brier_any", "mean_mu")
            }})
    return result


def main():
    config = json.loads(DOMAIN.read_text(encoding="utf-8"))
    require(config["timezone"] == "Asia/Shanghai" and config["history"]["lookback_days"] == 9,
            "This extractor is configured for the archived Shanghai calendar and 9-day baseline")
    events = read_csv(EVENTS)
    calendar = build_calendar(config, events)
    predictions = frozen_predictions(calendar)
    metrics = frozen_metrics(predictions)
    band_totals = {band: sum(r[f"n_{band}"] for r in calendar) for band in "abcd"}
    split_counts = Counter(r["split"] for r in calendar if r["eligible"])
    require(band_totals == dict(zip("abcd", (6553, 6088, 637, 54))), "Unexpected in-domain event totals")
    require(split_counts == {"train": 678, "validation": 365, "evaluation": 383}, "Unexpected calendar split sizes")
    write_csv("catalog_daily.csv", calendar)
    write_csv("catalog_frozen_predictions.csv", predictions)
    write_csv("catalog_frozen_metrics.csv", metrics)
    summary = {
        "calendar": config["calendar"], "raw_calendar_days": len(calendar),
        "warmup_days": len(calendar) - sum(split_counts.values()), "eligible_split_days": dict(split_counts),
        "event_rows_before_box_and_calendar": len(events), "event_rows_in_box_and_calendar": sum(band_totals.values()),
        "band_totals": band_totals,
        "comparison": "Every eligible date, count, day_index, split, history9 mean and frozen metric reconciled",
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (DOMAIN, EVENTS, ARCHIVE, ARCHIVE_METRICS)},
    }
    (ROOT / "catalog_checks.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
