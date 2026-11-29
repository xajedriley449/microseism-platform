"""Locked metrics, paired intervals, and claim gates for historical replay."""

import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean

import numpy as np


BUDGETS = (14, 30, 241)
SEEDS = (42, 43, 44, 45, 46)
NEURAL = (
    "random_frozen", "random_e2e", "source_frozen", "source_finetune", "target_frozen", "target_finetune",
)
METRICS = ("poisson_nll", "brier_any", "absolute_error")
ANCHOR = date(2023, 4, 1)
BLOCK_DAYS, DRAWS, BOOTSTRAP_SEED = 14, 4000, 20261121
ENSEMBLE = "ensemble"


def target_days(start, stop):
    return {start + timedelta(days=i) for i in range((stop - start).days + 1)}


def as_bool(value):
    if value is True or value == "True" or value == 1:
        return True
    if value is False or value == "False" or value == 0:
        return False
    raise ValueError(f"Invalid double-agreement flag: {value!r}")


def forecast_rows(raw_rows):
    """Validate shared outcomes and add or verify a five-rate mean for each neural forecast."""
    grouped = defaultdict(dict)
    observed = {}
    valid_arms = set(NEURAL) | {"matched_ridge", "training_mean", "history9"}
    for raw in raw_rows:
        phase, day = raw["phase"], date.fromisoformat(str(raw["date"]))
        arm, budget = raw["arm"], int(raw["budget"])
        if phase not in ("test", "stress") or arm not in valid_arms:
            raise ValueError(f"Unknown phase or arm: {phase}, {arm}")
        if (arm == "history9" and budget != 0) or (arm != "history9" and budget not in BUDGETS):
            raise ValueError(f"Invalid budget for {arm}: {budget}")
        token = raw["seed"]
        seed = ENSEMBLE if token in (None, "baseline", ENSEMBLE) else int(token)
        if (arm not in NEURAL and seed != ENSEMBLE) or (seed != ENSEMBLE and seed not in SEEDS):
            raise ValueError(f"Unexpected seed for {arm}: {seed}")
        count, mu = float(raw["n_cd"]), float(raw["mu"])
        if not math.isfinite(count) or count < 0 or not count.is_integer():
            raise ValueError(f"Invalid observed C+D on {day}")
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError(f"Invalid Poisson rate for {arm}, {day}")
        flag = as_bool(raw.get("double_agreement", False)) if phase == "test" else as_bool(raw["double_agreement"])
        outcome = (int(count), flag)
        if observed.setdefault((phase, day), outcome) != outcome:
            raise ValueError(f"Forecasts disagree about the outcome or eligibility on {day}")
        key = (phase, day, budget, arm)
        if seed in grouped[key]:
            raise ValueError(f"Duplicate forecast for {key}, {seed}")
        grouped[key][seed] = mu

    main = target_days(ANCHOR, date(2023, 7, 31)) - {date(2023, 4, 25), date(2023, 4, 26)}
    stress = target_days(date(2023, 8, 1), date(2023, 9, 26))
    if {day for phase, day in observed if phase == "test"} != main:
        raise ValueError("Forecast dates do not match the original 120-day held-out cohort")
    if {day for phase, day in observed if phase == "stress"} != stress:
        raise ValueError("Forecast dates do not match the 57-day pressure cohort")
    main_observed = [observed["test", day][0] for day in main]
    if sum(main_observed) != 105 or sum(value > 0 for value in main_observed) != 65:
        raise ValueError("Held-out C+D outcome denominator disagrees with the SOS-matched cohort")
    if any(observed["stress", day][0] for day in stress):
        raise ValueError("Nonzero outcomes in the fixed pressure cohort")
    if {day for day in stress if not observed["stress", day][1]} != {date(2023, 9, 18)}:
        raise ValueError("The double-agreement pressure cohort does not equal the original 56 dates")
    expected = {(phase, day, 0, "history9") for phase, day in observed}
    expected.update(
        (phase, day, budget, arm)
        for phase, day in observed for budget in BUDGETS for arm in valid_arms - {"history9"}
    )
    if set(grouped) != expected:
        raise ValueError(f"Incomplete forecast grid with {len(expected - set(grouped))} missing panels")

    result = []
    for (phase, day, budget, arm), rates in sorted(grouped.items()):
        if arm in NEURAL:
            if not set(SEEDS) <= rates.keys():
                raise ValueError(f"Incomplete neural seed forecasts: {arm}, {budget}, {day}")
            mu = fmean(rates[seed] for seed in SEEDS)
            if ENSEMBLE in rates and not math.isclose(mu, rates[ENSEMBLE], rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f"Ensemble rate is not the mean of the five seeds: {arm}, {budget}, {day}")
            rates[ENSEMBLE] = mu
        count, flag = observed[phase, day]
        for seed, mu in sorted(rates.items(), key=lambda item: str(item[0])):
            p = -math.expm1(-mu)
            result.append({
                "phase": phase, "date": day.isoformat(), "budget": budget, "arm": arm, "seed": seed,
                "n_cd": count, "mu": mu, "double_agreement": flag, "prob_any": p,
                "poisson_nll": mu - count * math.log(mu) + math.lgamma(count + 1),
                "brier_any": (p - (count > 0)) ** 2, "absolute_error": abs(mu - count),
            })
    return result


def summarize(scored):
    grouped = defaultdict(list)
    for row in scored:
        key = (row["budget"], row["arm"], str(row["seed"]))
        scopes = ("historical_test_120",) if row["phase"] == "test" else (
            ("zero_stress_57", "zero_stress_double_56") if row["double_agreement"] else ("zero_stress_57",)
        )
        for scope in scopes:
            grouped[(scope, *key)].append(row)
    result = []
    for (scope, budget, arm, seed), rows in sorted(grouped.items()):
        positives = [r["prob_any"] for r in rows if r["n_cd"]]
        zeros = [r["prob_any"] for r in rows if not r["n_cd"]]
        result.append({
            "scope": scope, "budget": budget, "arm": arm, "seed": seed,
            "days": len(rows), "observed_cd": sum(r["n_cd"] for r in rows), "positive_days": len(positives),
            **{metric: fmean(r[metric] for r in rows) for metric in METRICS},
            "mean_mu": fmean(r["mu"] for r in rows),
            "cumulative_mu": math.fsum(r["mu"] for r in rows),
            "mean_p_any_on_positive_days": fmean(positives) if positives else "",
            "mean_p_any_on_zero_days": fmean(zeros) if zeros else "",
        })
    return result


def fixed_contrasts():
    planned = []
    for budget in BUDGETS:
        for arm, refs in (
            ("source_frozen", ("random_frozen", "random_e2e", "matched_ridge", "target_frozen", "history9")),
            ("source_finetune", ("random_e2e", "source_frozen", "target_finetune")),
        ):
            for ref in refs:
                planned.append((budget, arm, 0 if ref == "history9" else budget, ref, "same_budget"))
        for arm in (*NEURAL, "matched_ridge"):
            planned.append((budget, arm, budget, "training_mean", "training_mean"))
        planned.append((0, "history9", budget, "training_mean", "training_mean"))
        if budget != 241:
            planned.append((budget, "source_finetune", budget, "matched_ridge", "same_budget"))
            for arm in ("source_frozen", "source_finetune"):
                planned.append((budget, arm, 241, "random_e2e", "label_savings"))
    return planned


def paired_evaluation(scored):
    outcomes = defaultdict(dict)
    for row in scored:
        if row["phase"] == "test" and row["seed"] == ENSEMBLE:
            outcomes[row["budget"], row["arm"]][row["date"]] = row
    dates = sorted(outcomes[0, "history9"])
    days = np.asarray([(date.fromisoformat(day) - ANCHOR).days for day in dates])
    _, blocks = np.unique(days // BLOCK_DAYS, return_inverse=True)
    block_counts = np.bincount(blocks)
    block_n = len(block_counts)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(block_n, size=(DRAWS, block_n))
    draws_n = block_counts[draws].sum(axis=1)
    months = sorted({day[:7] for day in dates})
    masks = {month: np.asarray([day.startswith(month) for day in dates]) for month in months}
    paired, stability = [], []
    for budget, arm, ref_budget, ref, contrast in fixed_contrasts():
        a, b = outcomes[budget, arm], outcomes[ref_budget, ref]
        if set(a) != set(dates) or set(b) != set(dates):
            raise ValueError(f"Lost shared test dates in {arm}, {ref}")
        labels = {"a_budget": budget, "a_arm": arm, "b_budget": ref_budget, "b_arm": ref, "contrast": contrast}
        for metric in METRICS:
            diff = np.asarray([a[day][metric] - b[day][metric] for day in dates])
            block_sums = np.bincount(blocks, weights=diff)
            sample = block_sums[draws].sum(axis=1) / draws_n
            lo, hi = np.quantile(sample, [0.025, 0.975])
            leave = {month: float(diff[~mask].mean()) for month, mask in masks.items()}
            paired.append({
                **labels, "metric": metric, "days": len(dates), "blocks": block_n,
                "delta": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
                "leave_one_month_out_min": min(leave.values()), "leave_one_month_out_max": max(leave.values()),
            })
            for month, mask in masks.items():
                stability.append({
                    **labels, "metric": metric, "month": month, "days_in_month": int(mask.sum()),
                    "month_delta": float(diff[mask].mean()), "days_retained": int((~mask).sum()),
                    "leave_one_month_out_delta": leave[month],
                })
    return paired, stability


def claim_gates(paired):
    lookup = {
        (r["a_budget"], r["a_arm"], r["b_budget"], r["b_arm"], r["metric"]): r for r in paired
    }

    def evidence(budget, arm, ref_budget, ref, metric="poisson_nll"):
        row = lookup[budget, arm, ref_budget, ref, metric]
        return {key: row[key] for key in ("delta", "ci95_low", "ci95_high")}

    primary = evidence(30, "source_frozen", 30, "random_e2e")
    ridge = evidence(30, "source_frozen", 30, "matched_ridge")
    target = evidence(30, "source_frozen", 30, "target_frozen")
    main_pass = primary["ci95_high"] < 0 and ridge["ci95_high"] < 0
    savings = []
    for budget in (14, 30):
        for arm in ("source_frozen", "source_finetune"):
            nll = evidence(budget, arm, 241, "random_e2e")
            brier = evidence(budget, arm, 241, "random_e2e", "brier_any")
            same_random = evidence(budget, arm, budget, "random_e2e")
            same_ridge = evidence(budget, arm, budget, "matched_ridge")
            passed = (
                nll["ci95_high"] <= 0.02 and brier["ci95_high"] <= 0.005
                and same_random["ci95_high"] < 0 and same_ridge["ci95_high"] < 0
            )
            savings.append({
                "budget": budget, "arm": arm, "passed": passed, "training_label_days_saved": 241-budget if passed else None,
                "vs_full_random_nll": nll, "vs_full_random_brier": brier,
                "vs_same_budget_random_nll": same_random, "vs_same_budget_ridge_nll": same_ridge,
            })
    return {
        "primary": {
            "budget": 30, "arm": "source_frozen", "passed": main_pass,
            "vs_same_budget_random_nll": primary, "vs_same_budget_ridge_nll": ridge,
            "vs_target_only_frozen_nll": target, "source_specific_superiority": main_pass and target["ci95_high"] < 0,
        },
        "label_savings": savings,
        "intervals": {
            "anchor": ANCHOR.isoformat(), "calendar_block_days": BLOCK_DAYS, "resamples": DRAWS,
            "random_seed": BOOTSTRAP_SEED, "confidence": 0.95,
        },
        "scope": "Known historical holdout; zero window only describes prediction burden.",
    }


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation(rows, output_dir):
    """Write aligned day- and arm-level scores, pairwise stability, and preregistered gates."""
    output_dir = Path(output_dir)
    scored = forecast_rows(rows)
    metrics = summarize(scored)
    pairs, stability = paired_evaluation(scored)
    gates = claim_gates(pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "daily_predictions.csv", scored)
    save_csv(output_dir / "metrics.csv", metrics)
    save_csv(output_dir / "paired_deltas.csv", pairs)
    save_csv(output_dir / "monthly_stability.csv", stability)
    (output_dir / "gates.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return gates
