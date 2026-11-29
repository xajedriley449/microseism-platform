"""Fit a one-parameter calibration of frozen HM forecasts on validation dates only."""

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/new6_count_field_integration_v1/daily_predictions.csv"
OUT = ROOT / "results/new6_hm_scale_calibration_v1"
SEEDS = ("42", "43", "44")
SPLITS = {"validation": (365, 36), "evaluation": (383, 139)}


def scores(mu, y):
    nll = mu - y * np.log(np.maximum(mu, 1e-12)) + np.array(
        [math.lgamma(n + 1) for n in y]
    )
    error = mu - y
    return nll, np.abs(error), error**2, error


def write_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    records = {}
    with INPUT.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["method"] not in ("HM", "history9") or row["split"] not in SPLITS:
                continue
            key = row["split"], row["method"], row["seed"], row["date"]
            if key in records:
                raise ValueError(f"Duplicate prediction {key}")
            records[key] = int(row["n_cd"]), float(row["mu"])

    def collect(split, method, seed):
        return {date: pair for (s, m, k, date), pair in records.items()
                if (s, m, k) == (split, method, seed)}

    calibration = {}
    for seed in SEEDS:
        fit_data = collect("validation", "HM", seed)
        assert len(fit_data) == 365 and sum(y for y, _ in fit_data.values()) == 36
        s = sum(y for y, _ in fit_data.values()) / sum(mu for _, mu in fit_data.values())
        assert 0 < s < 1
        calibration[seed] = s

    # The coefficient depends on validation counts and forecasts only.
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "fit_split": "validation",
        "fit_dates": ["2022-01-01", "2022-12-31"],
        "rule": "s = sum(validation observations) / sum(frozen HM validation means), by seed",
        "coefficients": calibration,
        "evaluation_used_for_fit": False,
        "evaluation_status": "additional exploratory replay of previously examined dates",
        "spatial_ranking_preserved": True,
        "random_seed_for_paired_calendar_month_bootstrap": 6306,
    }
    (OUT / "fit_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    metrics, predictions = [], []
    evaluation = defaultdict(list)
    grouped_metrics = defaultdict(list)
    for split, (days, count) in SPLITS.items():
        history_seed, = {seed for s, m, seed, _ in records if (s, m) == (split, "history9")}
        history = collect(split, "history9", history_seed)
        dates = sorted(history)
        assert len(dates) == days
        y = np.array([history[date][0] for date in dates])
        assert y.sum() == count
        historical_mu = np.array([history[date][1] for date in dates])
        for seed in SEEDS:
            hm = collect(split, "HM", seed)
            assert sorted(hm) == dates and all(hm[date][0] == n for date, n in zip(dates, y))
            unchanged = np.array([hm[date][1] for date in dates])
            adjusted = calibration[seed] * unchanged
            for method, mu in (("history9", historical_mu), ("HM", unchanged), ("HM_scaled", adjusted)):
                nll, ae, se, error = scores(mu, y)
                if split == "evaluation":
                    evaluation[method].append(np.stack([nll, ae]))
                grouped_metrics[split, method].append(
                    np.array([nll.mean(), ae.mean(), np.sqrt(se.mean()), error.mean(), mu.mean()])
                )
                for index, date in enumerate(dates):
                    if method == "history9" and seed != SEEDS[0]:
                        continue
                    predictions.append({
                        "split": split, "date": date, "method": method,
                        "seed": seed if method != "history9" else history_seed,
                        "catalog_count": y[index], "mu": mu[index], "poisson_nll": nll[index],
                        "absolute_error": ae[index],
                    })
    for (split, method), data in grouped_metrics.items():
        nll, mae, rmse, bias, mean = np.mean(data, axis=0)
        metrics.append({
            "split": split, "method": method, "nll": nll, "mae": mae,
            "rmse": rmse, "bias": bias, "mean_mu": mean,
        })
    assert math.isclose(
        next(row["nll"] for row in metrics if row["split"] == "evaluation" and row["method"] == "HM"),
        0.693541, abs_tol=5e-7,
    )
    month_index = np.array([date[:7] for date in dates])
    months = np.unique(month_index)
    month_days = np.array([(month_index == month).sum() for month in months])
    samples = np.random.default_rng(6306).integers(len(months), size=(2000, len(months)))
    contrasts = []
    for benchmark in ("HM", "history9"):
        delta = np.mean(evaluation["HM_scaled"], axis=0) - np.mean(evaluation[benchmark], axis=0)
        for name, effects in zip(("nll", "mae"), delta):
            month_sums = np.array([effects[month_index == month].sum() for month in months])
            estimates = month_sums[samples].sum(axis=1) / month_days[samples].sum(axis=1)
            low, high = np.quantile(estimates, (0.025, 0.975))
            contrasts.append({
                "comparison": f"HM_scaled - {benchmark}", "metric": name,
                "delta": effects.mean(), "lo95_month_block": low, "hi95_month_block": high,
            })
    write_table("metrics.csv", metrics)
    write_table("daily_predictions.csv", predictions)
    write_table("paired_month_bootstrap.csv", contrasts)


if __name__ == "__main__":
    main()

