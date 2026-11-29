"""Rescore fixed archived next-day C+D rates on the two v2 date cohorts."""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT.parent / "chazhi_1208_new6"
TARGET = ROOT.parent / "chazhi_6306_new6"
EXISTING = ROOT / "existing_1208_count"
INPUTS = {
    "v2_protocol": OUT.parent / "PROTOCOL.md",
    "source_evaluation_cohort": SOURCE / "results/new6_spatial_pilot_v1/cohort.csv",
    "source_sos_catalogue_reconciliation": SOURCE / "data/source/daily_catalog.csv",
    "target_catalogue": TARGET / "data/source/events_local.csv",
    "target_domain": TARGET / "config/domain.json",
    "target_canonical_xy_events": TARGET / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv",
    "frozen_daily_rates": EXISTING / "daily_6306.csv",
    "frozen_protocol": EXISTING / "protocol.json",
    "local_and_frozen_daily_rates": EXISTING / "local_h0/daily_comparison.csv",
    "local_protocol": EXISTING / "local_h0/protocol.json",
    "fixed_floor_history9_daily_rates": ROOT / "cd_transfer/results/daily_predictions.csv",
    "v1_history9_protocol": ROOT / "cd_transfer/results/protocol.json",
}
FIRST = date(2023, 4, 1)
LAST = date(2023, 7, 31)
CALENDAR = [FIRST + timedelta(days=i) for i in range((LAST - FIRST).days + 1)]
ARMS = ("frozen_1208_h0", "local_6306_h0", "history9_floor_005")
CONTRASTS = ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2]))
METRICS = ("poisson_nll", "absolute_error")
BLOCK_DAYS = 14
N_RESAMPLES = 4000
RNG_SEED = 20261121
FLOOR = 0.05


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(key):
    with INPUTS[key].open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(key):
    return json.loads(INPUTS[key].read_text(encoding="utf-8-sig"))


def index_dates(rows):
    indexed = {date.fromisoformat(row["date"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate prediction or reconciliation dates")
    return indexed


def in_target_domain(event, domain):
    coords = {"x": "local_x_m", "y": "local_y_m", "z": "z_m"}
    return all(domain[f"{axis}_min_m"] <= float(event[key]) <= domain[f"{axis}_max_m"]
               for axis, key in coords.items())


def domain_counts():
    events = read_csv("target_catalogue")
    domain = read_json("target_domain")
    reported_days = set()
    counts = Counter()
    high = Counter()
    actual_keys = set()
    for event in events:
        day = date.fromisoformat(event["timestamp"][:10])
        reported_days.add(day)
        energy = float(event["energy_j"])
        if energy >= 10_000 and in_target_domain(event, domain):
            counts[day] += 1
            high[day] += int(energy >= 100_000)
            if FIRST <= day <= LAST:
                actual_keys.add((day.isoformat(), event["event_id"]))
    expected_keys = {
        (r["date"], r["event_id"]) for r in read_csv("target_canonical_xy_events")
        if FIRST.isoformat() <= r["date"] <= LAST.isoformat()
    }
    if len(actual_keys) != 82 or actual_keys != expected_keys:
        raise ValueError("6306 in-domain C+D keys differ from the canonical saved evaluation")
    return reported_days, counts, high


def score(n, mu):
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("Archived mean rate must be finite and positive")
    return mu - n * math.log(mu) + math.lgamma(n + 1), abs(mu - n)


def assert_archive_rate_average(record, stem):
    members = [float(record[f"{stem}_seed{seed}"]) for seed in (42, 43, 44)]
    archive_mu = float(record[f"{stem}_ensemble"])
    if not math.isclose(archive_mu, math.fsum(members) / len(members), abs_tol=1e-14, rel_tol=0):
        raise ValueError(f"Ensemble rate mismatch for {stem} on {record['date']}")
    return archive_mu


def build_daily():
    local = index_dates(read_csv("local_and_frozen_daily_rates"))
    frozen = index_dates(read_csv("frozen_daily_rates"))
    history = index_dates([r for r in read_csv("fixed_floor_history9_daily_rates")
                           if r["face"] == "6306" and r["model"] == "history9"])
    if any(set(arm) != set(CALENDAR) for arm in (local, frozen, history)):
        raise ValueError("The fixed arms do not have matching 122-date support")
    pilot = index_dates([r for r in read_csv("source_evaluation_cohort")
                         if r["split"] == "evaluation"])
    sos = index_dates(read_csv("source_sos_catalogue_reconciliation"))
    if len(pilot) != 120 or set(pilot) - set(CALENDAR):
        raise ValueError("The saved 1208 evaluation cohort differs from the fixed protocol")
    reported_days, counts, high = domain_counts()
    daily = []
    for day in CALENDAR:
        seen = day in reported_days
        lags = [day - timedelta(days=k) for k in range(9, 0, -1)]
        missing = "|".join(d.isoformat() for d in lags if d not in reported_days)
        n = counts[day]
        in_pilot = day in pilot
        sos_row = sos[day]
        if in_pilot and not (sos_row["sos_matches_cd"] == "True"
                             and sos_row["sos_report_source"]
                             and int(sos_row["sos_full_day_report_count"]) > 0
                             and int(sos_row["sos_report_cd_events"]) == int(pilot[day]["n_cd"])):
            raise ValueError(f"Missing 1208 SOS C+D confirmation in its saved cohort on {day}")
        record = local[day]
        if frozen[day] != {key: record[key] for key in frozen[day]}:
            raise ValueError(f"Standalone and joined frozen predictions differ on {day}")
        if (seen, missing, in_pilot, n, high[day]) != (
            record["catalog_has_records"] == "True",
            record["blank_catalog_history_days"],
            record["in_1208_evaluation_cohort"] == "True",
            int(record["n_cd"]),
            int(record["n_d"]),
        ) or n != int(history[day]["n_cd"]):
            raise ValueError(f"Target dates, counts or historical availability differ on {day}")
        mu_hist = float(history[day]["mu"])
        if not math.isclose(mu_hist, max(sum(counts[d] for d in lags) / 9, FLOOR),
                            abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"Archived history9 rate differs from its fixed formula on {day}")
        rates = {
            ARMS[0]: assert_archive_rate_average(record, "h0_mu"),
            ARMS[1]: assert_archive_rate_average(record, "local_h0_mu"),
            ARMS[2]: mu_hist,
        }
        scored = {
            f"{arm}_{metric}": value
            for arm, mu in rates.items() for metric, value in zip(METRICS, score(n, mu), strict=True)
        }
        daily.append({
            "date": day,
            "target_6306_catalog_has_records": seen,
            "target_6306_d9_d1_all_nonempty": not missing,
            "target_6306_blank_history_dates": missing,
            "source_1208_sos_cd_matches": sos_row["sos_matches_cd"],
            "source_1208_sos_status": sos_row["sos_report_status"],
            "source_1208_evaluation_date": in_pilot,
            "source_1208_sos_report": sos_row["sos_report_source"],
            "strict_pairing_111": in_pilot and not missing,
            "target_6306_c_d": n, "target_6306_d": high[day],
            **{f"{arm}_mu": mu for arm, mu in rates.items()},
            **scored,
        })
    return daily


def cohort_results(cohort, daily):
    calendar_offsets = np.array([(row["date"] - FIRST).days for row in daily])
    block_ids, row_blocks = np.unique(calendar_offsets // BLOCK_DAYS, return_inverse=True)
    denominators = np.bincount(row_blocks)
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(len(block_ids), size=(N_RESAMPLES, len(block_ids)))
    draw_sizes = denominators[draws].sum(axis=1)
    months = np.array([row["date"].isoformat()[:7] for row in daily])
    n = np.asarray([row["target_6306_c_d"] for row in daily])
    totals = {"days": len(n), "c_d": int(n.sum()), "d": sum(r["target_6306_d"] for r in daily)}
    losses = {
        (arm, m): np.array([row[f"{arm}_{m}"] for row in daily])
        for arm in ARMS for m in METRICS
    }
    overall = [
        {"cohort": cohort, "arm": arm, **totals,
         "mean_mu": np.mean([row[f"{arm}_mu"] for row in daily]),
         **{m: losses[arm, m].mean() for m in METRICS}}
        for arm in ARMS
    ]
    paired, month_rows = [], []
    for a, b in CONTRASTS:
        for metric in METRICS:
            differences = losses[a, metric] - losses[b, metric]
            drawn = np.bincount(row_blocks, weights=differences)[draws].sum(axis=1) / draw_sizes
            lo, hi = np.quantile(drawn, [0.025, 0.975])
            comparison = {"cohort": cohort, "a": a, "b": b, "metric": metric}
            omissions = []
            for month in sorted(set(months)):
                for mode, use in (("month_only", months == month), ("leave_one_month_out", months != month)):
                    delta = differences[use].mean() if use.any() else None
                    month_rows.append({
                        **comparison, "mode": mode, "month": month,
                        "days": int(use.sum()), "c_d": int(n[use].sum()), "delta_a_minus_b": delta,
                    })
                    if mode == "leave_one_month_out" and delta is not None:
                        omissions.append(delta)
            paired.append({
                **comparison, **totals, "delta_a_minus_b": differences.mean(),
                "block14_ci95_lo": lo, "block14_ci95_hi": hi, "blocks": len(block_ids),
                "leave_one_month_out_min": min(omissions), "leave_one_month_out_max": max(omissions),
            })
    return overall, paired, month_rows


def write_csv(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    checksums = {name: digest(path) for name, path in INPUTS.items()}
    daily = build_daily()
    cohorts = {
        "paired_111_strict": [r for r in daily if r["strict_pairing_111"]],
        "full_122": daily,
    }
    if [(len(rows), sum(r["target_6306_c_d"] for r in rows)) for rows in cohorts.values()] != [(111, 81), (122, 82)]:
        raise ValueError("The event or date denominator differs from the predeclared cohorts")
    overall, paired, months = [], [], []
    for cohort, rows in cohorts.items():
        summary, comparisons, month_details = cohort_results(cohort, rows)
        overall.extend(summary)
        paired.extend(comparisons)
        months.extend(month_details)
    if any(digest(path) != checksums[name] for name, path in INPUTS.items()):
        raise RuntimeError("An input changed during the read-only evaluation")
    write_csv("daily_scores.csv", daily)
    write_csv("metrics.csv", overall)
    write_csv("paired_deltas.csv", paired)
    write_csv("monthly_and_leave_one_out.csv", months)
    audit = {
        "scope": "Archived forecast rescoring only, no fitting or inference in v2",
        "analysis_script_sha256": digest(Path(__file__)),
        "inputs": {name: {"path": path.as_posix(), "sha256": checksums[name]} for name, path in INPUTS.items()},
        "holdout_dates_inclusive": [FIRST, LAST],
        "calendar_timezone": "Asia/Shanghai",
        "forecast_days_excluded_missing_6306_history": [
            d["date"] for d in daily if not d["target_6306_d9_d1_all_nonempty"]
        ],
        "forecast_days_excluded_1208_sos_mismatch": [d["date"] for d in daily if not d["source_1208_evaluation_date"]],
        "evidence_limit": "1208 SOS corroborates 1208 C+D on matching dates, not the 6306 target counts or 6306 sensor coverage",
        "source_train_and_selection": {
            "train": read_json("frozen_protocol")["source"]["train_calendar"],
            "validation": read_json("frozen_protocol")["source"]["validation_calendar"],
        },
        "local_train_and_selection": {
            split: read_json("local_protocol")["stratification"][split] for split in ("train", "validation")
        },
        "date_block_resampling": {"anchor_date": FIRST, "days": BLOCK_DAYS, "draws": N_RESAMPLES, "seed": RNG_SEED},
    }
    (OUT / "input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    for r in overall:
        print(f"{r['cohort']:17} {r['arm']:19} days={r['days']} CD={r['c_d']} "
              f"NLL={r['poisson_nll']:.6f} MAE={r['absolute_error']:.6f}")


if __name__ == "__main__":
    main()
