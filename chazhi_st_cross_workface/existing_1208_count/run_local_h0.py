"""Refit the same H0 architecture on the 6306 chronology and compare matched rates."""

from collections import Counter, defaultdict
from datetime import date, timedelta
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run_frozen_h0 import (
    ARMS, FIRST, LAST, OUT, SEEDS, SOURCE_RESULT, TARGET, TARGET_CATALOG, TARGET_DOMAIN,
    count_bands, design, evaluation_cohorts, full_count_nll, history_counts, input_in_domain, prior_dates,
    read_csv, read_json, sha256, summarize, write_csv, write_json,
)
import run_count_heads as original


LOCAL = OUT / "local_h0"
PRODUCTION_LEDGER = TARGET / "data/reference/production_daily.csv"


def local_features(observed, domain, catalogue_presence):
    training_start = date.fromisoformat(domain["calendar"][0]) + timedelta(days=9)
    training_end = date.fromisoformat(domain["splits"]["train_end"])
    validation_year = domain["splits"]["validation_year"]
    chronology = {
        "train": (training_start, training_end),
        "validation": (date(validation_year, 1, 1), date(validation_year, 12, 31)),
        "evaluation": (FIRST, LAST),
    }
    dates, splits, status = [], {}, {}
    for split, (start, end) in chronology.items():
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        splits[split] = np.arange(len(dates), len(dates) + len(days))
        status[split] = {
            "start": start.isoformat(), "end": end.isoformat(), "days": len(days),
            "cd_events": sum(int(observed[day][2:].sum()) for day in days),
            "days_no_catalogue_rows": sum(day not in catalogue_presence for day in days),
            "days_with_any_blank_history": sum(
                not set(prior_dates(day)) <= catalogue_presence for day in days
            ),
        }
        dates.extend(days)

    history = np.array([history_counts(day, observed) for day in dates])
    width = ARMS["H0"]
    raw = np.log1p(history.reshape(-1, width).astype(np.float64))
    train = raw[splits["train"]]
    manifest = read_json(SOURCE_RESULT / "feature_manifest.json")
    manifest["mean"] = train.mean(axis=0).tolist()
    manifest["std"] = train.std(axis=0).tolist()
    manifest["constant"] = (train.ptp(axis=0) == 0).tolist()
    inputs, _ = design(history, manifest)
    targets = np.array([observed[day][2:].sum() for day in dates], dtype=np.int32)
    features = SimpleNamespace(
        dates=[day.isoformat() for day in dates], design=inputs.numpy(), targets=targets, splits=splits,
    )
    return features, manifest, status


def paired_month_intervals(cohorts):
    """Enumerate all four-month-block resamples, conditioning on the four observed months."""
    comparisons = {
        "frozen_1208_H0_minus_history9": ("h0_mu_ensemble", "history9_mu"),
        "local_6306_H0_minus_history9": ("local_h0_mu_ensemble", "history9_mu"),
        "frozen_1208_H0_minus_local_6306_H0": ("h0_mu_ensemble", "local_h0_mu_ensemble"),
    }
    scores = {
        "poisson_nll": full_count_nll,
        "mae": lambda mu, n: abs(mu - n),
    }
    intervals = []
    for cohort, rows in cohorts.items():
        month = [row["date"][:7] for row in rows]
        counts = Counter(month)
        month_names = tuple(sorted(counts))
        for comparison, (left, right) in comparisons.items():
            for metric, score in scores.items():
                sums = defaultdict(float)
                for row, block in zip(rows, month, strict=True):
                    n = row["n_cd"]
                    sums[block] += score(row[left], n) - score(row[right], n)
                draws = [
                    math.fsum(sums[key] for key in blocks) / sum(counts[key] for key in blocks)
                    for blocks in product(month_names, repeat=len(month_names))
                ]
                lo, hi = np.quantile(draws, (0.025, 0.975))
                intervals.append({
                    "cohort": cohort, "comparison": comparison, "metric": metric, "days": len(rows),
                    "months": len(month_names), "month_block_draws_enumerated": len(draws),
                    "estimate": math.fsum(sums.values()) / len(rows), "case_resampling_lo_95": float(lo),
                    "case_resampling_hi_95": float(hi),
                })
    return intervals


def run():
    torch.set_num_threads(1)
    original.OUT = LOCAL
    domain = read_json(TARGET_DOMAIN)
    target_events = read_csv(TARGET_CATALOG)
    observed = count_bands(row for row in target_events if input_in_domain(row, domain))
    catalogue_presence = {date.fromisoformat(row["timestamp"][:10]) for row in target_events}
    features, manifest, status = local_features(observed, domain, catalogue_presence)
    training_mean = float(features.targets[features.splits["train"]].mean())
    full_march = Counter(row["energy_band"] for row in target_events if row["timestamp"].startswith("2023-03-"))
    domain_march = np.sum([observed[date(2023, 3, i)] for i in range(1, 32)], axis=0)
    march_production = [row for row in read_csv(PRODUCTION_LEDGER) if row["source_day"].startswith("2023-03-")]
    files = (TARGET_CATALOG, TARGET_DOMAIN, PRODUCTION_LEDGER, OUT / "run_frozen_h0.py",
             SOURCE_RESULT.parents[1] / "scripts/run_count_heads.py", OUT / "daily_6306.csv", Path(__file__))
    protocol = {
        "method": "6306 H0 refit; 1208 H0 architecture, optimizer and selection rules, seeds 42/43/44",
        "stratification": status,
        "epochs": {"optimizer": "AdamW", "max": original.CAP, "patience": original.PATIENCE,
                   "selection": "earliest best full daily Poisson NLL on 2022, including epoch 0"},
        "local_training_mean": training_mean,
        "local_scaler_columns": manifest["design_columns"][:ARMS["H0"]],
        "local_scaler_mean": manifest["mean"], "local_scaler_std": manifest["std"],
        "blank_catalogue_convention": "training and validation use full inherited 6306 calendar and provisional zero counts",
        "march_2023_check": {
            "which_month": "2023-03",
            "all_catalogue_events_by_ABCD": [full_march[str(band)] for band in range(4)],
            "domain_events_by_ABCD": [int(n) for n in domain_march],
            "days_with_catalogue_records": sum(date(2023, 3, i) in catalogue_presence for i in range(1, 32)),
            "production_days": len(march_production),
            "production_days_advance_positive": sum(row["advance_valid"] == "1" and float(row["advance_m"]) > 0
                                                    for row in march_production),
            "use": "no March target calibration; zero observed C+D is not an independently confirmed month of zero risk",
        },
        "uncertainty": "paired calendar-month resampling, score dates weighted equally, all 4^4 draws enumerated",
        "input_sha256": {str(path): sha256(path) for path in files},
    }
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    runs = []
    predictions_by_day = defaultdict(dict)
    for seed in SEEDS:
        fit, forecasts = original.fit_one("H0", seed, features, training_mean, signature)
        runs.append(fit)
        for row in forecasts:
            if row["split"] == "evaluation":
                predictions_by_day[row["date"]][f"local_h0_mu_seed{seed}"] = row["mu"]

    daily = []
    for row in read_csv(OUT / "daily_6306.csv"):
        values = predictions_by_day[row["date"]]
        if len(values) != len(SEEDS):
            raise ValueError(f"Incomplete local predictions on {row['date']}")
        day = date.fromisoformat(row["date"])
        row["n_cd"], row["n_d"] = int(row["n_cd"]), int(row["n_d"])
        if int(observed[day][2:].sum()) != row["n_cd"]:
            raise ValueError(f"Frozen and local H0 use different target counts on {day}")
        for column in ("history9_mu", "h0_mu_ensemble"):
            row[column] = float(row[column])
        row["in_1208_evaluation_cohort"] = row["in_1208_evaluation_cohort"] == "True"
        daily.append({**row, **values, "local_h0_mu_ensemble": math.fsum(values.values()) / len(values)})
    if len(daily) != len(predictions_by_day):
        raise ValueError("Frozen and local H0 use different target dates")
    cohorts = evaluation_cohorts(daily)
    columns = {"history9": "history9_mu", "1208_H0_frozen": "h0_mu_ensemble",
               "6306_H0_refit": "local_h0_mu_ensemble",
               **{f"6306_H0_refit_seed{s}": f"local_h0_mu_seed{s}" for s in SEEDS}}
    metrics = [summarize(cohort, rows, method, column) for cohort, rows in cohorts.items()
               for method, column in columns.items()]
    intervals = paired_month_intervals(cohorts)
    write_csv(LOCAL / "training/runs.csv", runs)
    write_csv(LOCAL / "daily_comparison.csv", daily)
    write_csv(LOCAL / "metrics.csv", metrics)
    write_csv(LOCAL / "paired_month_intervals.csv", intervals)
    write_json(LOCAL / "protocol.json", {**protocol, "sha256": signature})
    for row in intervals:
        if row["metric"] == "poisson_nll":
            print(row["cohort"], row["comparison"], round(row["estimate"], 9),
                  [round(row["case_resampling_lo_95"], 9), round(row["case_resampling_hi_95"], 9)])


if __name__ == "__main__":
    run()
