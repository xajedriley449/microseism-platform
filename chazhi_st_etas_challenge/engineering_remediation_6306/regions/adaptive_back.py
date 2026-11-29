"""Causally calibrate back-region counts while keeping front estimates fixed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import regional_calibration as r
from front_refit import move_front


def calibrated(share, total, counts_back, indices, rows, scenario):
    means = share * total[:, None]
    result = {"base": (means[rows], share[rows])}
    ages = indices[rows, None] - indices[None, :]
    for half_life in (14, 45, 120):
        age_weight = np.exp(-np.log(2.0) * np.maximum(ages, 2) / half_life) * (ages >= 2)
        score_weight = age_weight @ means[:, 1]
        target_weight = age_weight @ counts_back
        for strength in (4, 8, 16, 32):
            factor = np.clip((strength + target_weight) / (strength + score_weight), 0.6, 1.8)
            if scenario == "free":
                expected = means[rows].copy()
                expected[:, 1] *= factor
            else:
                calibrated_share = share[rows].copy()
                calibrated_share[:, 1] *= factor
                calibrated_share[:, 1:] *= ((1 - calibrated_share[:, 0]) /
                                             calibrated_share[:, 1:].sum(axis=1))[:, None]
                np.testing.assert_allclose(calibrated_share.sum(axis=1), 1, atol=1e-8, rtol=0)
                expected = total[rows, None] * calibrated_share
            np.testing.assert_allclose(expected[:, 0], means[rows, 0], atol=1e-9, rtol=0)
            result[f"h{half_life}_p{strength}"] = expected, r.normalize(expected)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("freeze", "evaluate"))
    p.add_argument("--validation", type=Path, default=r.PARENT / "shared/validation_marginals.npz")
    p.add_argument("--out", type=Path, default=r.HERE / "back_results")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze = args.stage == "freeze"
    lockpath = args.out / "selection_lock.json"
    if freeze and lockpath.exists():
        raise FileExistsError(lockpath)
    first_lock = r.HERE / "results/selection_lock.json"
    paths = [Path(__file__), r.HERE / "protocol_back.json", Path(r.__file__), first_lock, args.validation]
    hashes = {file.name: r.sha(file) for file in paths}
    if not freeze:
        locked = json.loads(lockpath.read_text(encoding="utf-8"))
        if locked["input_sha256"] != hashes:
            raise ValueError("Inputs changed since the back calibration freeze")
    spatial = json.loads(first_lock.read_text(encoding="utf-8"))["secondary_share_winners"]["current_mask_history"]
    site, regions, dates, (tr, va, ev), mu, faces, actual, rec = r.calendar_data()
    ref_va, e20_va = r.from_npz(args.validation, dates[va], faces[va], regions)
    if freeze:
        history_dates = va
        score_days = va
        ref, e20 = ref_va, e20_va
        idx = np.arange(len(va))
    else:
        history_dates = np.r_[va, ev]
        score_days = ev
        ref_ev, e20_ev = r.historic_archive(dates[ev], actual[ev], mu[ev])
        ref, e20 = np.concatenate((ref_va, ref_ev)), np.concatenate((e20_va, e20_ev))
        idx = np.arange(len(va), len(history_dates))
    static = r.normalize(actual[tr].sum(axis=0) + 1)
    raw, _ = r.known_features(history_dates, site, regions, faces, rec, static)
    prior, _, fraction = spatial.partition("_mix_e20_")
    mixing = float(fraction) if fraction else 1
    h = mixing * raw[prior] + (1 - mixing) * e20
    anchors = {"history": h, "front_guard": move_front(h, e20[:, 0])}
    y = actual[score_days]
    models = {"route3": (ref[idx] * mu[score_days, None], ref[idx]),
              "e20": (e20[idx] * mu[score_days, None], e20[idx]),
              "static": (mu[score_days, None] * raw["static"][idx], raw["static"][idx])}
    validation = []
    winners = {}
    for name, anchor in anchors.items():
        for scenario in ("fixed", "free"):
            family = f"{name}_{scenario}"
            series = calibrated(anchor, mu[history_dates], actual[history_dates, 1],
                                history_dates, idx, scenario)
            models[name] = series["base"]
            if freeze:
                base_score = r.poisson_nll(y, series["base"][0]).sum(axis=1).mean()
                scores = []
                for option, (means, _) in series.items():
                    loss = r.poisson_nll(y, means)
                    overall = loss.sum(axis=1).mean()
                    scores.append({"family": family, "model": option, "joint_nll": overall,
                                   "back_nll": loss[:, 1].mean(), "passes_joint_constraint": overall <= base_score})
                validation.extend(scores)
                pool = (row for row in scores if row["passes_joint_constraint"])
                winners[family] = min(pool, key=lambda row: row["back_nll"])["model"]
            else:
                models[family] = series[locked["winners"][family]]
    if freeze:
        pd.DataFrame(validation).to_csv(args.out / "validation_scores.csv", index=False)
        locked = {"input_sha256": hashes, "winners": winners, "validation_days": len(va),
                  "validation_back_events": int(actual[va, 1].sum())}
        r.write_json(lockpath, locked)
        print(json.dumps(locked, indent=2), flush=True)
        return

    summary, comparison = r.compare(dates[score_days], actual[score_days], models)
    summary.to_csv(args.out / "evaluation_region_scores.csv", index=False)
    comparison.to_csv(args.out / "evaluation_region_paired.csv", index=False)
    shares = {name: row[1] for name, row in models.items()}
    r.finer_replay(dates[score_days], models, actual[score_days], shares).to_csv(
        args.out / "evaluation_e20_within_zone_spatial.csv", index=False)
    total = []
    day_rows = []
    for name, (means, probs) in models.items():
        row_mu = means.sum(axis=1)
        count = actual[score_days].sum(axis=1)
        total.append({"model": name, "observed": count.sum(), "forecast": row_mu.sum(),
                      "mae": np.abs(count - row_mu).mean(), "nll": r.poisson_nll(count, row_mu).mean()})
        for i, d in enumerate(dates[score_days]):
            for j, zone in enumerate(r.ZONES):
                day_rows.append({"model": name, "date": d, "zone": zone, "share": probs[i, j],
                                 "mean_count": means[i, j], "observed": actual[score_days[i], j]})
    pd.DataFrame(day_rows).to_csv(args.out / "evaluation_daily.csv", index=False)
    pd.DataFrame(total).to_csv(args.out / "evaluation_total_scores.csv", index=False)
    print(summary[summary.region.isin(["all", "front", "back"])][
        ["model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae"]].to_string(index=False),
        flush=True)


if __name__ == "__main__":
    main()
