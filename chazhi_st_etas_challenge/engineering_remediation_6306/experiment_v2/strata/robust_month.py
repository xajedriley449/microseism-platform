"""Check whether calendar-balanced and worst-period loss improves original layer labels."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from fine_layer import (BASELINES, FINE_GUARD, FORWARD, HERE, OLD, SHARED, Vertical, adjusted,
                        design, digest, effect, evaluate, labels, make_day_metadata, npz, release_context,
                        replay, stage_candidates, stage_events, write_json)


def fit_month(site, grid, cache):
    dates, release, _, cd = make_day_metadata(site)
    day = cache["days"]
    before = cache["reference_z"]
    context = release_context(site, day, before, grid)
    stats = context.mean(axis=0), np.maximum(.02, context.std(axis=0))
    holds = np.flatnonzero(np.isin(release, day) & cd)
    ix = np.searchsorted(day, release[holds])
    prior = grid.expand(before[ix])
    seen = site.xyz[holds, 2]
    depth_label = labels(grid, seen)
    hard_map = grid.hard[:, depth_label].T
    clean_baseline = -np.log(np.sum(prior * hard_map, axis=1))
    voxel_mask = grid.remap[:, site.voxels[holds, 2]].T
    # Use observed quarters as groups, averaging excess loss after removing baseline difficulty.
    periods = pd.DatetimeIndex(dates[release[holds]]).to_period("Q").astype(str)
    unique, group = np.unique(periods, return_inverse=True)
    counts = np.bincount(group, minlength=len(unique)).astype(float)
    group_reference = np.bincount(group, weights=clean_baseline) / counts
    models = {}
    for family in ("static", "conditional"):
        x = design(grid, context, stats, family)[ix]
        for grouping in ("quarter_balanced", "worst_quarter"):
            for ridge in (.03, .12):
                def objective(beta):
                    q = adjusted(prior, x, beta)
                    p_focus = np.sum(q * hard_map, axis=1)
                    p_voxel = np.sum(q * voxel_mask, axis=1)
                    losses = -np.log(p_focus)
                    group_delta = np.bincount(group, weights=losses) / counts - group_reference
                    if grouping == "quarter_balanced":
                        challenge = group_delta.mean()
                        group_weight = np.full(len(unique), 1. / len(unique))
                    else:
                        temperature = .12
                        rescaled = group_delta / temperature
                        log_norm = logsumexp(rescaled)
                        group_weight = np.exp(rescaled - log_norm)
                        challenge = temperature * (log_norm - np.log(len(unique)))
                    event_weight = group_weight[group] / counts[group]
                    # Shared 5 m voxel likelihood adds a guard during fitting, in addition to validation.
                    voxel_guard_weight = .25
                    loss = challenge - voxel_guard_weight * np.log(p_voxel).mean() + ridge * (beta @ beta) / 2.
                    hard_gradient = event_weight[:, None] * q * (1. - hard_map / p_focus[:, None])
                    voxel_gradient = (voxel_guard_weight / len(q)) * q * (1. - voxel_mask / p_voxel[:, None])
                    grad = np.einsum("na,nak->k", hard_gradient + voxel_gradient, x) + ridge * beta
                    return loss, grad

                fit = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B",
                               bounds=[(-1.5, 1.5)] * x.shape[2],
                               options={"ftol": 4e-11, "gtol": 1e-7, "maxiter": 200})
                if not fit.success:
                    raise ValueError(fit.message)
                models[f"{family}_{grouping}_ridge_{ridge:g}"] = (family, grouping, fit.x)
    return stats, models, dict(zip(unique.tolist(), counts.astype(int).tolist()))


def run(phase):
    raw = npz(FORWARD)
    site = replay.frozen_replay.load_site("6306")
    geometry = Vertical.build(site.edges[2])
    stats, fits, cohorts = fit_month(site, geometry, raw)
    if phase == "select":
        target = npz(SHARED / "validation_marginals.npz")
        events, day = stage_events(site, target, "validation")
        plans = stage_candidates(site, geometry, target, stats, fits)
        scores, _, _ = evaluate(site, geometry, target, events, day, plans)
        credible = scores.drop(index=list(BASELINES))
        credible = credible[credible.voxel_nll.le(scores.loc["e20", "voxel_nll"] + FINE_GUARD)]
        best = credible.hard_nll.idxmin() if len(credible) else "e20"
        lock = {"selected_using_validation_hard_nll": best, "quarter_event_counts": cohorts,
                "validation_model_count": len(credible), "frozen_before_eval_sha256": digest(HERE / "robust_month.py")}
        scores.sort_values("hard_nll").to_csv(HERE / "robust_month_validation.csv", encoding="utf-8-sig")
        write_json(HERE / "robust_month_lock.json", lock)
        print(lock, flush=True)
        return
    lock = json.loads((HERE / "robust_month_lock.json").read_text(encoding="utf-8"))
    assert lock["frozen_before_eval_sha256"] == digest(HERE / "robust_month.py")
    target = npz(OLD / "probability_marginals.npz")
    events, day = stage_events(site, target, "evaluation")
    chosen = lock["selected_using_validation_hard_nll"]
    arm = (chosen,)
    plans = stage_candidates(site, geometry, target, stats, fits, names=arm)
    scores, paired, _ = evaluate(site, geometry, target, events, day, plans)
    observed_by_day = np.bincount(day, minlength=len(target["dates"]))
    changes = {}
    for baseline in BASELINES:
        for metric, value in paired[chosen].items():
            changes[f"{metric}_versus_{baseline}"] = effect(value - paired[baseline][metric],
                                                            observed_by_day, target["dates"])
    summary = {"header": lock, "values": scores.to_dict(orient="index"), "contrasts": changes}
    write_json(HERE / "robust_month_summary.json", summary)
    print(scores.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "holdout"))
    run(parser.parse_args().phase)
