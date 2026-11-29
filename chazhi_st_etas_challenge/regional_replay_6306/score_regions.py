"""Score a fixed paired 6306 regional expected-count replay by calendar day."""

import argparse
import csv
import json
from datetime import date
from math import lgamma
from pathlib import Path

import numpy as np


ZONES = ("front", "back", "neighbor_6305", "other")
REQUIRED_DAYS = 254
REQUIRED_EVENTS = 137
ARCHIVE = Path(__file__).resolve().parents[1] / "trained_optimization/results/count_forecasts.csv"


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_aligned_inputs(path, ledger_path):
    rows = load_csv(path)
    if len(rows) != REQUIRED_DAYS * len(ZONES):
        raise ValueError(f"Expected {REQUIRED_DAYS * len(ZONES)} rows, found {len(rows)}")
    by_key = {(date.fromisoformat(row["date"]), row["zone"]): row for row in rows}
    days = sorted({key[0] for key in by_key})
    if len(days) != REQUIRED_DAYS or set(by_key) != {(d, z) for d in days for z in ZONES}:
        raise ValueError("Every strict date must contain the four zones exactly once")

    def column(name):
        values = np.array([[float(by_key[d, z][name]) for z in ZONES] for d in days])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must be finite and non-negative")
        return values

    observed = column("observed")
    mu = column("mu_common")
    p_reference = column("p_reference")
    p_corrected = column("p_corrected")
    expected_reference = column("expected_reference")
    expected_corrected = column("expected_corrected")
    if not np.equal(observed, np.floor(observed)).all() or observed.sum() != REQUIRED_EVENTS:
        raise ValueError(f"Observed counts must be integers summing to {REQUIRED_EVENTS}")

    count_ledger = [row for row in load_csv(ledger_path)
                    if (row["site"], row["cohort"], row["method"]) == ("6306", "common", "route3")]
    count_by_day = {date.fromisoformat(row["date"]): row for row in count_ledger}
    if len(count_ledger) != REQUIRED_DAYS or set(count_by_day) != set(days):
        raise ValueError("Dates do not match the frozen 6306 strict count ledger")
    archived_counts = np.array([float(count_by_day[d]["n_cd"]) for d in days])
    archived_mu = np.array([float(count_by_day[d]["mu"]) for d in days])
    np.testing.assert_array_equal(observed.sum(axis=1), archived_counts,
                                  err_msg="Zone counts do not conserve daily observed counts")
    np.testing.assert_allclose(mu, np.broadcast_to(archived_mu[:, None], mu.shape),
                               rtol=1e-9, atol=1e-9, err_msg="Daily count predictions differ from the frozen ledger")
    checks = {}
    for model, probs, expected in (("reference", p_reference, expected_reference),
                                    ("corrected", p_corrected, expected_corrected)):
        np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=2e-7,
                                   err_msg=f"{model} spatial mass does not sum to one")
        np.testing.assert_allclose(expected, probs * mu, rtol=1e-7, atol=1e-8,
                                   err_msg=f"{model} zone expectation differs from mu * probability")
        np.testing.assert_allclose(expected.sum(axis=1), archived_mu, rtol=1e-7, atol=1e-8,
                                   err_msg=f"{model} regional forecasts do not conserve the daily total")
        checks[f"{model}_maximum_probability_sum_error"] = float(np.abs(probs.sum(axis=1) - 1).max())
        checks[f"{model}_maximum_expected_sum_error"] = float(np.abs(expected.sum(axis=1) - archived_mu).max())
    return days, observed, expected_reference, expected_corrected, checks


def poisson_nll(observed, expectation):
    active = observed > 0
    if (expectation[active] == 0).any():
        raise ValueError("A positive observed count received zero expected count, causing infinite Poisson loss")
    loss = expectation.copy()
    log_factorials = np.array([lgamma(n + 1) for n in observed[active]])
    loss[active] += log_factorials - observed[active] * np.log(expectation[active])
    return loss


def block_resamples(keys, resamples, random):
    unique = {key: idx for idx, key in enumerate(dict.fromkeys(keys))}
    inverse = np.array([unique[k] for k in keys])
    counts = np.bincount(inverse)
    draw = random.integers(0, len(unique), size=(resamples, len(unique)))
    return inverse, draw, counts[draw].sum(axis=1)


def bootstrap_interval(deltas, blocks):
    block_index, draw, draws_days = blocks
    scores = np.bincount(block_index, weights=deltas, minlength=draw.shape[1])
    trials = scores[draw].sum(axis=1) / draws_days
    lower, upper = np.quantile(trials, [0.025, 0.975])
    return float(lower), float(upper)


def average_when(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def score_regions(days, observed, reference, corrected, resamples, seed):
    random = np.random.default_rng(seed)
    partitions = {
        "14d": [(d - days[0]).days // 14 for d in days],
        "month": [(d.year, d.month) for d in days],
    }
    blocks = {name: block_resamples(keys, resamples, random) for name, keys in partitions.items()}
    nll_ref = poisson_nll(observed, reference)
    nll_cor = poisson_nll(observed, corrected)
    mae_ref = np.abs(reference - observed)
    mae_cor = np.abs(corrected - observed)
    summaries = []
    for idx, zone in enumerate(ZONES):
        obs = observed[:, idx]
        ref = reference[:, idx]
        cor = corrected[:, idx]
        positive = obs > 0
        row = {
            "zone": zone,
            "days": len(days),
            "observed_positive_days": int(positive.sum()),
            "observed_total": int(obs.sum()),
            "expected_reference_total": float(ref.sum()),
            "expected_corrected_total": float(cor.sum()),
            "mean_signed_bias_reference": float((ref - obs).mean()),
            "mean_signed_bias_corrected": float((cor - obs).mean()),
            "mae_positive_reference": average_when(mae_ref[:, idx], positive),
            "mae_positive_corrected": average_when(mae_cor[:, idx], positive),
            "mae_zero_reference": average_when(mae_ref[:, idx], ~positive),
            "mae_zero_corrected": average_when(mae_cor[:, idx], ~positive),
        }
        for name, base, candidate in (("mae", mae_ref[:, idx], mae_cor[:, idx]),
                                       ("poisson_nll", nll_ref[:, idx], nll_cor[:, idx])):
            delta = candidate - base
            row[f"{name}_reference"] = float(base.mean())
            row[f"{name}_corrected"] = float(candidate.mean())
            row[f"{name}_delta"] = float(delta.mean())
            for block_name, block in blocks.items():
                low, high = bootstrap_interval(delta, block)
                row[f"{name}_delta_{block_name}_lower95"] = low
                row[f"{name}_delta_{block_name}_upper95"] = high
        if zone in ("front", "back"):
            if all(row[f"mae_delta_{name}_upper95"] < 0 for name in blocks):
                row["primary_mae_verdict"] = "improvement"
            elif all(row[f"mae_delta_{name}_lower95"] > 0 for name in blocks):
                row["primary_mae_verdict"] = "deterioration"
            else:
                row["primary_mae_verdict"] = "inconclusive"
        else:
            row["primary_mae_verdict"] = "descriptive"
        summaries.append(row)

    # Each daily score adds the four regional Poisson losses; resample whole dates together.
    joint_ref = nll_ref.sum(axis=1)
    joint_cor = nll_cor.sum(axis=1)
    joint_delta = joint_cor - joint_ref
    joint = {
        "reference": float(joint_ref.mean()),
        "corrected": float(joint_cor.mean()),
        "delta": float(joint_delta.mean()),
        "paired_95_intervals": {name: bootstrap_interval(joint_delta, block) for name, block in blocks.items()},
    }
    # With identical daily totals, the joint delta is also the sum of differences
    # in negative log zone probabilities over the observed events.
    event_days, event_zones = np.nonzero(observed)
    event_counts = observed[event_days, event_zones]

    def conditional_location_loss(forecast):
        zone_probabilities = forecast[event_days, event_zones] / forecast.sum(axis=1)[event_days]
        return -(event_counts * np.log(zone_probabilities)).sum()

    location_ref = conditional_location_loss(reference)
    location_cor = conditional_location_loss(corrected)
    np.testing.assert_allclose(location_cor - location_ref, joint_delta.sum(), rtol=1e-7, atol=1e-6)
    events = int(observed.sum())
    location = {"reference": float(location_ref / events), "corrected": float(location_cor / events),
                "delta": float((location_cor - location_ref) / events)}
    return summaries, joint, location, {key: len(set(value)) for key, value in partitions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily_regions", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count-ledger", type=Path, default=ARCHIVE)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=6306)
    args = parser.parse_args()
    if args.resamples < 1000:
        parser.error("--resamples must be at least 1000")
    days, observed, ref, cor, checks = load_aligned_inputs(args.daily_regions, args.count_ledger)
    summaries, joint, location, blocks = score_regions(days, observed, ref, cor, args.resamples, args.seed)
    report = {
        "input": str(args.daily_regions.resolve()),
        "count_ledger": str(args.count_ledger.resolve()),
        "cohort": {"days": len(days), "events": int(observed.sum()),
                   "from": days[0].isoformat(), "to": days[-1].isoformat()},
        "primary": {"zones": ["front", "back"], "metric": "same-date MAE difference",
                    "difference": "corrected minus reference, negative indicates lower error",
                    "decision": "both 14-day and monthly paired 95% intervals on the same side of zero",
                    "sample": "historical retrospective evaluation, not a new prospective cohort"},
        "secondary": {"poisson_nll": "expected-count scoring, includes every zero-count date",
                      "neighbor_6305_and_other": "descriptive because few observed events"},
        "bootstrap": {"resamples": args.resamples, "random_seed": args.seed,
                      "calendar_blocks": blocks},
        "conservation": checks,
        "regions": summaries,
        "four_zone_joint_poisson_nll_per_day": joint,
        "four_zone_conditional_location_nll_per_observed_event": location,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "region_scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    with (args.output_dir / "region_scores.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    for row in summaries:
        print(f"{row['zone']}: MAE {row['mae_reference']:.6f} -> {row['mae_corrected']:.6f}, "
              f"delta {row['mae_delta']:+.6f}, {row['primary_mae_verdict']}")


if __name__ == "__main__":
    main()
