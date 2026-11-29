"""Test a persistent regional bias correction with a time-ordered calibration prefix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import regional_calibration as r
from front_refit import move_front


def ratios(indices, rows, base, target, prefix):
    age = indices[rows, None] - indices[None, :]
    mature = age >= 2
    short = np.exp(-np.log(2.0) * np.maximum(age, 2) / 14) * mature
    first = (np.arange(len(indices)) < prefix)[None, :]
    prefix_known = mature & first
    result = {"base": np.ones(len(rows)), "short_v3": (16 + short @ target) / (16 + short @ base)}
    for strength in (4, 12, 24):
        fixed = (strength + prefix_known @ target) / (strength + prefix_known @ base)
        expanding = (strength + mature @ target) / (strength + mature @ base)
        current_weight = short * ~first
        result[f"constant_p{strength}"] = fixed
        result[f"expanding_p{strength}"] = expanding
        local_residual = (16 + current_weight @ target) / (16 + fixed * (current_weight @ base))
        result[f"constant_and_short_p{strength}"] = fixed * local_residual
    return {name: np.clip(series, 0.6, 1.8) for name, series in result.items()}


def apply(guard, total, factor, scenario):
    expected = guard * total[:, None]
    expected[:, 1] *= factor
    if scenario == "fixed":
        respective_total = (1 - guard[:, 0]) * total
        expected[:, 1:] *= (respective_total / expected[:, 1:].sum(axis=1))[:, None]
        np.testing.assert_allclose(expected.sum(axis=1), total, atol=1e-9, rtol=0)
    np.testing.assert_allclose(expected[:, 0], guard[:, 0] * total, atol=1e-9, rtol=0)
    return expected, r.normalize(expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    p.add_argument("--validation", type=Path, default=r.PARENT / "shared/validation_marginals.npz")
    p.add_argument("--out", type=Path, default=r.HERE / "persistent_back_results")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze = args.stage == "freeze"
    path = args.out / "selection_lock.json"
    if freeze and path.exists():
        raise FileExistsError(path)
    last = r.HERE / "results/selection_lock.json"
    paths = [Path(__file__), last, r.HERE / "protocol_persistent_back.json", Path(r.__file__), args.validation]
    hashes = {file.name: r.sha(file) for file in paths}
    if not freeze:
        locked = json.loads(path.read_text(encoding="utf-8"))
        if locked["input_sha256"] != hashes:
            raise ValueError("Inputs changed after validation selection")

    site, region, dates, (tr, va, ev), mu, face, actual, rec = r.calendar_data()
    ref_val, e20_val = r.from_npz(args.validation, dates[va], face[va], region)
    if freeze:
        indices, prefix = va, 40
        rows = np.arange(prefix, len(va))
        ref, e20 = ref_val, e20_val
    else:
        indices, prefix = np.r_[va, ev], len(va)
        rows = np.arange(prefix, len(indices))
        ref_ev, e20_ev = r.historic_archive(dates[ev], actual[ev], mu[ev])
        ref, e20 = np.r_[ref_val, ref_ev], np.r_[e20_val, e20_ev]
    obs = actual[indices]
    test, total = indices[rows], mu[indices]
    y = actual[test]
    raw, _ = r.known_features(indices, site, region, face, rec, r.normalize(actual[tr].sum(axis=0) + 1))
    name = json.loads(last.read_text(encoding="utf-8"))["secondary_share_winners"]["current_mask_history"]
    prior, _, frac = name.partition("_mix_e20_")
    fraction = float(frac) if frac else 1
    history = fraction * raw[prior] + (1 - fraction) * e20
    guard = move_front(history, e20[:, 0])
    factors = ratios(indices, rows, total * guard[:, 1], obs[:, 1], prefix)
    guard_means = guard[rows] * total[rows, None]
    models = {"route3": (ref[rows] * total[rows, None], ref[rows]),
              "e20": (e20[rows] * total[rows, None], e20[rows]),
              "static": (raw["static"][rows] * total[rows, None], raw["static"][rows]),
              "history": (history[rows] * total[rows, None], history[rows]),
              "front_guard": (guard_means, guard[rows])}
    cutoff = r.poisson_nll(y, guard_means).sum(axis=1).mean()
    ranking, winners = [], {}
    for scenario in ("fixed", "free"):
        each = {key: apply(guard[rows], total[rows], factor, scenario) for key, factor in factors.items()}
        if freeze:
            losses = []
            for candidate, (expected, _) in each.items():
                loss = r.poisson_nll(y, expected)
                nll = loss.sum(axis=1).mean()
                losses.append({"scenario": scenario, "name": candidate, "joint_nll": nll,
                               "back_nll": loss[:, 1].mean(), "back_expected_total": expected[:, 1].sum(),
                               "eligible": nll <= cutoff + 1e-10})
            ranking.extend(losses)
            winners[scenario] = min((row for row in losses if row["eligible"]), key=lambda row: row["back_nll"])["name"]
        else:
            models[f"persistent_{scenario}"] = each[locked["winners"][scenario]]
            models[f"short_v3_{scenario}"] = each["short_v3"]

    if freeze:
        locked = {"input_sha256": hashes, "winners": winners, "calibration_days": prefix, "selection_days": len(rows),
                  "selection_events": int(y.sum()), "selection_back_events": int(y[:, 1].sum())}
        pd.DataFrame(ranking).to_csv(args.out / "validation_scores.csv", index=False)
        r.write_json(path, locked)
        print(json.dumps(locked, indent=2), flush=True)
        return

    summary, comparison = r.compare(dates[test], y, models)
    summary.to_csv(args.out / "evaluation_region_scores.csv", index=False)
    comparison.to_csv(args.out / "evaluation_region_paired.csv", index=False)
    totals, ledger = [], []
    blocks = r.paired_blocks(dates[test])
    rate_nll = r.poisson_nll(y.sum(axis=1), total[rows])
    for model, (means, probs) in models.items():
        forecast = means.sum(axis=1)
        nll = r.poisson_nll(y.sum(axis=1), forecast)
        delta = nll - rate_nll
        a, b = r.bootstrap_interval(delta, blocks["14d"])
        c, d = r.bootstrap_interval(delta, blocks["month"])
        totals.append({"model": model, "observed_total": y.sum(), "expected_total": forecast.sum(),
                       "nll": nll.mean(), "delta_total_nll": delta.mean(), "low_14d": a, "high_14d": b,
                       "low_month": c, "high_month": d, "mae": np.abs(y.sum(axis=1) - forecast).mean()})
        for i, day in enumerate(dates[test]):
            for k, zone in enumerate(r.ZONES):
                ledger.append({"date": day, "model": model, "zone": zone, "share": probs[i, k],
                               "mean_count": means[i, k], "observed": y[i, k]})
    pd.DataFrame(totals).to_csv(args.out / "evaluation_total_scores.csv", index=False)
    pd.DataFrame(ledger).to_csv(args.out / "evaluation_daily.csv", index=False)
    print(summary[summary.region.isin(["all", "front", "back"])][
        ["model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae"]].to_string(index=False),
        flush=True)


if __name__ == "__main__":
    main()
