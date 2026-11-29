"""Test front-targeted regional occurrence and total-rate refits, separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

import regional_calibration as r


def front_features(indices, site, regions, faces, rec):
    dates = rec.day.to_numpy()
    x, y = rec[["ix", "iy"]].to_numpy(dtype=int).T
    vox_x = regions.x[x]
    energy = rec.energy.to_numpy()
    sig = np.log1p(np.minimum(energy, 1e6))
    production_history, event_summary = [], []
    for i in indices:
        age = i - dates
        dist = vox_x - faces[i]
        eligible = (age >= 2) & (age <= 27) & regions.on_panel[x, y] & (np.abs(dist) <= 300)
        advance = site.mining[i]
        dx = np.maximum(advance, 0)
        production_history.append(np.r_[faces[i], np.log1p(dx), dx[:1] > 0,
                                        np.log1p(max(0, faces[i] - faces[max(0, i - 10)]))])
        row = []
        for window in (4, 12, 27):
            lookback = eligible & (age <= window)
            zones = [lookback & (dist > 0), lookback & (dist <= 0)]
            for mask in zones:
                row.extend((np.log1p(mask.sum()), np.log1p((mask & (energy >= 1e4)).sum()),
                            np.log1p((mask & (energy >= 1000)).sum()),
                            np.log1p((mask & (np.abs(dist) <= 100)).sum()),
                            float(sig[mask].sum() / max(1, mask.sum()))))
            local_ratio = (2 + zones[0].sum()) / (4 + lookback.sum())
            row.append(float(logit(local_ratio)))
        event_summary.append(row)
    production_history = np.asarray(production_history)
    event_summary = np.asarray(event_summary)
    return {"production": production_history, "local": event_summary,
            "combined": np.column_stack((production_history, event_summary))}


def fit_logistic(design, positive, total, penalty):
    ridge = np.r_[0.0, np.full(design.shape[1] - 1, float(penalty))]

    def value_grad(beta):
        eta = design @ beta
        value = np.dot(total, np.logaddexp(0.0, eta)) - np.dot(positive, eta) + 0.5 * np.dot(ridge, beta**2)
        gradient = design.T @ (total * expit(eta) - positive) + ridge * beta
        return float(value), gradient

    fit = minimize(value_grad, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 600, "ftol": 1e-12})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def move_front(prob, front):
    new = prob.copy()
    new[:, 0] = np.clip(front, 1e-9, 0.75)
    new[:, 1:] *= ((1 - new[:, 0]) / (1 - prob[:, 0]))[:, None]
    np.testing.assert_allclose(new.sum(axis=1), 1, atol=1e-8)
    return new


def candidates(feature, train, rows, validation_local, obs, totals, e20, history):
    result = {"history": history[rows], "e20": e20[rows]}
    for key, base in (("history", history), ("e20", e20)):
        if key == "e20":
            result["e20front_historyrest"] = move_front(history[rows], base[rows, 0])
        for ridge in (8, 32):
            for layout, these in feature.items():
                x = r.scaled(these, train)
                front_n = obs[:, 0]
                occurrence = (front_n > 0).astype(int)
                for head, positive, support in (
                        ("occ", occurrence, np.ones(len(obs))),
                        ("marks", front_n, obs.sum(axis=1))):
                    beta = fit_logistic(x[train], positive[train], support[train], ridge)
                    q = expit(x @ beta)
                    if head == "occ":
                        conditional_size = (obs[validation_local, 0].sum() + 10) / (
                            occurrence[validation_local].sum() + 10)
                        mean = q * conditional_size
                        by_date = mean / totals
                    else:
                        mean = q * totals
                        by_date = q
                    factor = (mean[validation_local].sum() + 10) / (front_n[validation_local].sum() + 10)
                    for calibrate in (False, True):
                        calibrated_front = by_date / factor if calibrate else by_date
                        for weight in (0.33, 0.67, 1.0):
                            front = (1 - weight) * base[rows, 0] + weight * calibrated_front[rows]
                            name = f"{key}_refit_{head}_{layout}_r{ridge}_c{int(calibrate)}_w{weight:g}"
                            result[name] = move_front(base[rows], front)
    return result


def total_candidates(features, tr, vals, rows, y, mu):
    result = {"frozen": mu[rows]}
    for key, feature in features.items():
        x = r.scaled(feature, tr)
        for ridge in (8, 32, 128):
            beta = r.fit_poisson(x[tr], y[tr], ridge)
            direct = np.exp(np.clip(x @ beta, -30, 20))
            scale = y[vals].sum() / direct[vals].sum()
            for mixing in (0.25, 0.5, 0.75, 1.0):
                candidate = mixing * direct[rows] * scale + (1 - mixing) * mu[rows]
                result[f"scaled_direct_{key}_r{ridge}_w{mixing:g}"] = candidate
    return result


def front_score(shares, mu, counts):
    mask = counts[:, 0] > 0
    front_base = mu * shares["e20"][:, 0]
    ae_base = np.abs(front_base - counts[:, 0])
    hist_nll = r.poisson_nll(counts, mu[:, None] * shares["history"]).sum(axis=1).mean()
    rows = []
    for name, share in shares.items():
        means = share * mu[:, None]
        front = means[:, 0]
        ae = np.abs(front - counts[:, 0])
        all_loss = r.poisson_nll(counts, means)
        pos_mae, zero_mae = ae[mask].mean(), ae[~mask].mean()
        delta_pos, delta_zero = pos_mae - ae_base[mask].mean(), zero_mae - ae_base[~mask].mean()
        all_nll = all_loss.sum(axis=1).mean()
        rows.append({"model": name, "front_nll": all_loss[:, 0].mean(), "joint_nll": all_nll,
                     "positive_mae": pos_mae, "zero_mae": zero_mae,
                     "positive_delta_vs_e20": delta_pos, "zero_delta_vs_e20": delta_zero,
                     "front_occurrence_brier": ((-np.expm1(-front) - mask) ** 2).mean(),
                     "passes_paired_point_constraints": delta_pos < 0 and delta_zero < 0 and all_nll <= hist_nll,
                     "passes_joint_constraint": all_nll <= hist_nll})
    return pd.DataFrame(rows).sort_values("front_nll", kind="stable", ignore_index=True)


def operational(dates, y, predictions):
    """Score ordering at identical day budget. Mine inspection outcomes are unavailable."""
    result = []
    for i, region in enumerate(r.ZONES[:2]):
        observed = y[:, i] > 0
        for name, (means, _) in predictions.items():
            probability = -np.expm1(-means[:, i])
            rank = rankdata(probability, method="average")
            n = int(observed.sum())
            auc = (rank[observed].sum() - n * (n + 1) / 2) / (n * (len(rank) - n))
            for budget in (0.1, 0.2, 0.4):
                k = int(np.ceil(len(dates) * budget))
                selected = np.argsort(-probability, kind="stable")[:k]
                hits = observed[selected].sum()
                result.append({"model": name, "region": region, "review_fraction": budget,
                               "days": len(dates), "reviews": k, "positive_days": n, "positive_days_reviewed": hits,
                               "precision": hits / k, "recall": hits / n, "rank_auc": auc})
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    parser.add_argument("--validation", type=Path, default=r.PARENT / "shared/validation_marginals.npz")
    parser.add_argument("--out", type=Path, default=r.HERE / "front_results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze = args.stage == "freeze"
    path_lock = args.out / "selection_lock.json"
    if freeze and path_lock.exists():
        raise FileExistsError(path_lock)
    last_lock = r.HERE / "results/selection_lock.json"
    files = [Path(__file__), r.HERE / "protocol_front.json", args.validation, last_lock, Path(r.__file__)]
    hashes = {file.name: r.sha(file) for file in files}
    if not freeze:
        locked = json.loads(path_lock.read_text(encoding="utf-8"))
        if hashes != locked["input_sha256"]:
            raise ValueError("An input changed after validation selection")
    stage1 = json.loads(last_lock.read_text(encoding="utf-8"))
    site, regions, dates, (tr, va, ev), mu, faces, actual, rec = r.calendar_data()
    validation_maps = r.from_npz(args.validation, dates[va], faces[va], regions)
    slate = (tr, va) if freeze else (tr, va, ev)
    indices = np.concatenate(slate)
    raw, features = r.known_features(indices, site, regions, faces, rec, r.normalize(actual[tr].sum(axis=0) + 1))
    spatial_name = stage1["secondary_share_winners"]["current_mask_history"]
    # Family winner's frozen name states its exact percent of e20 mixture.
    prior, _, fraction = spatial_name.partition("_mix_e20_")
    blend = float(fraction) if fraction else 1.0
    base = raw[prior]
    trn = np.arange(len(tr))
    val = np.arange(len(tr), len(tr) + len(va))
    row = val if freeze else np.arange(len(tr) + len(va), len(indices))
    full_e20 = np.empty_like(base)
    full_e20[trn] = base[trn]  # no e20 figures are used to train an occurrence model
    full_e20[val] = validation_maps[1]
    cohort = va if freeze else ev
    if not freeze:
        ref, full_e20[row] = r.historic_archive(dates[ev], actual[ev], mu[ev])
    hist = blend * base + (1 - blend) * full_e20
    modeling = front_features(indices, site, regions, faces, rec)
    front = candidates(modeling, trn, row, val, actual[indices], mu[indices], full_e20, hist)
    site_total = actual[indices].sum(axis=1)
    totals = total_candidates(modeling, trn, val, row, site_total, mu[indices])

    if freeze:
        front_rank = front_score(front, mu[va], actual[va])
        options = front_rank[front_rank.passes_paired_point_constraints]
        passed = len(options) > 0
        if not passed:
            options = front_rank[front_rank.passes_joint_constraint]
        total_rank = r.total_ranking(totals, site_total[row])
        locked = {"input_sha256": hashes, "front_winner": options.model.iloc[0],
                  "front_passes_validation_constraints": passed, "total_winner": total_rank.model.iloc[0],
                  "cohorts": {"train": len(tr), "validation": len(va)},
                  "validation_front_event_days": int((actual[va, 0] > 0).sum())}
        front_rank.to_csv(args.out / "validation_front_scores.csv", index=False)
        total_rank.to_csv(args.out / "validation_total_scores.csv", index=False)
        r.write_json(path_lock, locked)
        print(json.dumps(locked, indent=2), flush=True)
        return

    chosen_front = front[locked["front_winner"]]
    chosen_total = totals[locked["total_winner"]]
    shares = {"route3": ref, "e20": full_e20[row], "static": raw["static"][row],
              "history": hist[row], "e20front_historyrest": front["e20front_historyrest"], "front_refit": chosen_front,
              "front_refit_newtotal": chosen_front, "history_newtotal": hist[row], "e20_newtotal": full_e20[row]}
    predictions = {}
    for name, prob in shares.items():
        mean = chosen_total if name.endswith("newtotal") else mu[ev]
        predictions[name] = prob * mean[:, None], prob
    summary, contrast = r.compare(dates[ev], actual[ev], predictions)
    summary.to_csv(args.out / "evaluation_region_scores.csv", index=False)
    contrast.to_csv(args.out / "evaluation_region_paired.csv", index=False)
    r.finer_replay(dates[ev], predictions, actual[ev], shares).to_csv(
        args.out / "evaluation_e20_within_zone_spatial.csv", index=False)
    operational(dates[ev], actual[ev], predictions).to_csv(args.out / "evaluation_day_review_budget.csv", index=False)
    day_counts = actual[ev].sum(axis=1)
    outcome = []
    for name, rate in (("frozen", mu[ev]), ("selected", chosen_total)):
        outcome.append({"model": name, "sum_observed": day_counts.sum(), "sum_expected": rate.sum(),
                        "mae": np.abs(day_counts - rate).mean(), "nll": r.poisson_nll(day_counts, rate).mean()})
    pd.DataFrame(outcome).to_csv(args.out / "evaluation_total_scores.csv", index=False)
    days = []
    for name, (means, probs) in predictions.items():
        for i, d in enumerate(dates[ev]):
            for z, zone in enumerate(r.ZONES):
                days.append({"date": d, "model": name, "zone": zone, "share": probs[i, z],
                             "mean_count": means[i, z], "observed": actual[ev[i], z]})
    pd.DataFrame(days).to_csv(args.out / "evaluation_daily.csv", index=False)
    print(summary[summary.region.isin(["all", "front", "back"])][[
        "model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae"]].to_string(index=False),
        flush=True)


if __name__ == "__main__":
    main()
