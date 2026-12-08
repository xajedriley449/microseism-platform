"""Recompute the thesis comparison of direct and C+D-derived D-grade rates."""

import argparse
from csv import DictReader, DictWriter
from datetime import date
import json
from math import lgamma
from pathlib import Path

import numpy as np


COHORTS = {"evaluation": (383, 10), "extension": (93, 1)}
SOURCES = ("recent_rate", "chronos-3_multienergy", "chronos-3_multienergy_operations")
D_THRESHOLD_J = 100_000
D_RATE_FLOOR = 0.01
BLOCK_DAYS = 14
BOOTSTRAP_SEED = 20261208
BOOTSTRAP_SAMPLES = 5_000


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from DictReader(stream)


def poisson_nll(observed, rate):
    log_factorial = np.array([lgamma(int(n) + 1) for n in observed])
    return rate - observed * np.log(rate) + log_factorial


def paired_block_interval(differences):
    starts = np.arange(0, len(differences), BLOCK_DAYS)
    totals = np.add.reduceat(differences, starts)
    days = np.diff(np.r_[starts, len(differences)])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(starts), size=(BOOTSTRAP_SAMPLES, len(starts)))
    samples = totals[indices].sum(axis=1) / days[indices].sum(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def compare(root):
    archived = root / "chazhi_6306_new6" / "results"
    temporal = root / "dongtan_foundation_20261208" / "temporal"
    receipt = temporal / "敏感性结果" / "verification.json"
    audit = json.loads(receipt.read_text(encoding="utf-8"))
    share = float(audit["frozen_d_mark"])
    fit_cutoff = audit["d_mark_fit_last_day"]
    if fit_cutoff != "2021-12-30" or not 0.0 < share < 1.0:
        raise ValueError("The D-grade share must come from the frozen early calibration.")

    direct = {
        "evaluation": {
            row["day"]: (row["asof_day"], float(row["mu"]), int(row["n_obs"]))
            for row in rows(archived / "dongtan_engineering_prior_v3" / "temporal_forecasts.csv")
            if (row["threshold_j"], row["model"], row["split"])
            == (str(D_THRESHOLD_J), "recent_rate", "evaluation")
        },
        "extension": {
            row["day"]: (row["asof_day"], float(row["mu"]), int(row["observed"]))
            for row in rows(archived / "6306_frozen_temporal_extension_v1" / "daily_forecasts.csv")
            if (row["threshold_j"], row["model"]) == (str(D_THRESHOLD_J), "d_direct_recent_rate")
        },
    }
    forecasts = {(row["split"], row["model"], row["day"]): (row["asof_day"], float(row["rate"]))
                 for row in rows(temporal / "已核验结果" / "daily_count_scores.csv")
                 if row["arm"] == "locked_mix" and row["split"] in COHORTS and row["model"] in SOURCES}

    summary = []
    intervals = {}
    for split, (expected_days, expected_events) in COHORTS.items():
        days = sorted(day for period, model, day in forecasts if period == split and model == SOURCES[0])
        if len(days) != expected_days:
            raise ValueError(f"Incorrect number of days in {split}.")
        calendar = [date.fromisoformat(day) for day in days]
        if (calendar[-1] - calendar[0]).days != expected_days - 1:
            raise ValueError(f"Noncontiguous calendar in {split}.")
        cutoff_days, direct_rate, counts = zip(*(direct[split][day] for day in days), strict=True)
        if any((day - date.fromisoformat(cutoff)).days != 2
               for day, cutoff in zip(calendar, cutoff_days, strict=True)):
            raise ValueError(f"Incorrect issue dates in {split}.")
        observed = np.asarray(counts)
        if observed.sum() != expected_events:
            raise ValueError(f"Incorrect number of D-grade events in {split}.")
        losses = {"d_direct_recent_rate": poisson_nll(observed, np.asarray(direct_rate))}
        for source in SOURCES:
            cutoffs, rates = zip(*(forecasts[split, source, day] for day in days), strict=True)
            if cutoffs != cutoff_days:
                raise ValueError(f"Issue dates for {source} do not match the D-grade baseline in {split}.")
            losses[source] = poisson_nll(observed, np.maximum(D_RATE_FLOOR, share * np.asarray(rates)))
        for model, values in losses.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite scores for {model} in {split}.")
            summary.append({"split": split, "days": expected_days, "d_events": expected_events,
                            "count_source": model, "mean_d_poisson_nll": f"{values.mean():.5f}"})
        diff = losses["chronos-3_multienergy"] - losses["recent_rate"]
        intervals[split] = {"mean_nll_difference": float(diff.mean()), "ci95": paired_block_interval(diff)}
    metadata = {"threshold_j": D_THRESHOLD_J, "frozen_d_mark": share, "d_mark_fit_last_day": fit_cutoff,
                "shared_rate_floor": D_RATE_FLOOR, "contrast": "chronos-3_multienergy minus recent_rate",
                "block_days": BLOCK_DAYS, "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED, "paired_results": intervals}
    return summary, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Experiment root containing both chazhi_6306_new6 and dongtan_foundation_20261208.")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the two aggregate result files.")
    args = parser.parse_args()
    summary, metadata = compare(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "d_mark_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    (args.out / "d_mark_intervals.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
