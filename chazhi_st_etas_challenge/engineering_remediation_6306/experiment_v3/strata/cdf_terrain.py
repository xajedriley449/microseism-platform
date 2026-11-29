"""Train a monotone CDF correction with chronological prequential folds."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betainc, softmax

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1] / "experiment_v2/strata"
sys.path.insert(0, str(V2))
from fine_layer import (FORWARD, Vertical, labels, make_day_metadata, npz, release_context, replay, digest)


@dataclass(frozen=True)
class WarpSpec:
    beta_bins: int
    context: bool
    quarterly: bool

    @property
    def label(self):
        scale = "context" if self.context else "fixed"
        weight = "quarterly" if self.quarterly else "events"
        return f"beta{self.beta_bins}_{scale}_{weight}"


@dataclass(frozen=True)
class Model:
    method: WarpSpec
    coefficient: np.ndarray
    scale: tuple

    def transform(self, p_atoms, context):
        stacks = basis(p_atoms, self.method.beta_bins)
        gate = features(context, self.scale, self.method.context)
        weights = softmax(gate @ self.coefficient, axis=1)
        mass = .30 * p_atoms + .70 * np.einsum("nak,nk->na", stacks, weights)
        np.testing.assert_allclose(mass.sum(axis=1), 1.)
        return mass


SPECS = tuple(WarpSpec(k, contextual, grouped)
              for k in (4, 7) for contextual in (False, True) for grouped in (False, True))
QUARTERS = ("2021Q1", "2021Q2", "2021Q3")


def features(context, stat, contextual):
    centre, scale = stat
    if not contextual:
        return np.ones((len(context), 1))
    direction = np.clip((context - centre) / scale, -3., 3.)
    return np.column_stack((np.ones(len(context)), direction))


def basis(p, n_order):
    count = np.arange(1, n_order + 1)
    cdf = np.clip(np.cumsum(p, axis=1), 0, 1)
    cdf[:, -1] = 1.
    points = np.column_stack((np.zeros(len(cdf)), cdf))
    maps = betainc(count[None, None, :], (n_order + 1 - count)[None, None, :], points[:, :, None])
    stacks = np.maximum(np.diff(maps, axis=1), 0.)
    np.testing.assert_allclose(stacks.sum(axis=1), 1.)
    np.testing.assert_allclose(stacks.mean(axis=2), p, atol=2e-14, rtol=0)
    return stacks


def observed_state(site, profile, source):
    dates, day_number, _, energetic = make_day_metadata(site)
    event = np.flatnonzero(energetic & np.isin(day_number, source["days"]))
    idx = np.searchsorted(source["days"], day_number[event])
    event_quarters = pd.DatetimeIndex(dates[day_number[event]]).to_period("Q").astype(str).to_numpy()
    context = release_context(site, source["days"], source["reference_z"], profile)
    return {"events": event, "context": context[idx],
            "p": profile.expand(source["reference_z"])[idx],
            "quarter": event_quarters, "hard_index": labels(profile, site.xyz[event, 2]),
            "voxel_index": site.voxels[event, 2]}


def fit(method, train, profile, rows):
    contexts = train["context"][rows]
    stat = (contexts.mean(axis=0), np.maximum(contexts.std(axis=0), .02))
    gate = features(contexts, stat, method.context)
    n_params, k = gate.shape[1], method.beta_bins
    seq = train["p"][rows]
    b = basis(seq, k)
    class_membership = profile.hard[:, train["hard_index"][rows]].T
    voxel_membership = profile.remap[:, train["voxel_index"][rows]].T
    targets = (class_membership, voxel_membership)
    h0 = np.column_stack([(mask * seq).sum(axis=1) for mask in targets])
    hb = np.stack([np.einsum("na,nak->nk", mask, b) for mask in targets], axis=1)
    reg = .06
    if method.quarterly:
        unique, group = np.unique(train["quarter"][rows], return_inverse=True)
        sample_weight = 1. / (len(unique) * np.bincount(group)[group])
    else:
        sample_weight = np.full(len(rows), 1. / len(rows))
    ratio = np.array([1., .25])

    def objective(coefficients):
        flat = coefficients.reshape(n_params, k)
        w = softmax(gate @ flat, axis=1)
        mapped = np.einsum("nmk,nk->nm", hb, w)
        hits = .30 * h0 + .70 * mapped
        loss = -sample_weight @ (np.log(hits) @ ratio)
        d_weight = -.70 * np.einsum("nm,nmk->nk", ratio / hits, hb)
        centred = w * (d_weight - (d_weight * w).sum(axis=1, keepdims=True))
        grad = gate.T @ (sample_weight[:, None] * centred)
        return loss + .5 * reg * (coefficients @ coefficients), grad.ravel() + reg * coefficients

    model = minimize(objective, np.zeros(n_params * k), jac=True, method="L-BFGS-B",
                     bounds=[(-2., 2.)] * (n_params * k),
                     options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 180})
    if not model.success:
        raise RuntimeError(str(model.message))
    return Model(method, model.x.reshape(n_params, k), stat)


def selection(profile, target):
    states = []
    for method in SPECS:
        for quarter in QUARTERS:
            past = np.flatnonzero(target["quarter"] < quarter)
            test = np.flatnonzero(target["quarter"] == quarter)
            initial = target["p"][test]
            chosen = fit(method, target, profile, past)
            revised = chosen.transform(initial, target["context"][test])
            depth = target["hard_index"][test]
            ix = target["voxel_index"][test]
            event_index = np.arange(len(test))
            p_layer = (initial @ profile.hard)[event_index, depth]
            q_layer = (revised @ profile.hard)[event_index, depth]
            p_height = (initial @ profile.remap)[event_index, ix]
            q_height = (revised @ profile.remap)[event_index, ix]
            states.append({"model": method.label, "test_quarter": quarter, "train_events": len(past),
                           "score_events": len(test), "hard_nll_delta": np.mean(np.log(p_layer / q_layer)),
                           "voxel_height_nll_delta": np.mean(np.log(p_height / q_height))})
    folds = pd.DataFrame(states)
    by_method = folds.groupby("model")[["hard_nll_delta", "voxel_height_nll_delta"]].mean()
    admissible = by_method[by_method.voxel_height_nll_delta.le(.04)]
    if len(admissible):
        winner = admissible.hard_nll_delta.idxmin()
    else:
        winner = by_method.hard_nll_delta.idxmin()
    return dict(winner=winner, qualifies=bool(winner in admissible.index),
                improves_hard_cv=bool(by_method.loc[winner, "hard_nll_delta"] < 0.)), folds


def prepare():
    site = replay.frozen_replay.load_site("6306")
    grid = Vertical.build(site.edges[2])
    data = npz(FORWARD)
    target = observed_state(site, grid, data)
    status, folds = selection(grid, target)
    method = next(arm for arm in SPECS if arm.label == status["winner"])
    model = fit(method, target, grid, np.arange(len(target["p"])))
    lock = dict(status, inputs={"forward": digest(FORWARD), "script": digest(Path(__file__)),
                               "protocol": digest(HERE / "协议.md")})
    folds.to_csv(HERE / "cdf_warp_forward_cv.csv", index=False, encoding="utf-8-sig")
    np.savez(HERE / "cdf_warp_weights.npz", coefficient=model.coefficient,
             mean=model.scale[0], std=model.scale[1], method=method.label)
    return lock


def load_model():
    state = npz(HERE / "cdf_warp_weights.npz")
    method = next(arm for arm in SPECS if arm.label == state["method"].item())
    return Model(method, state["coefficient"], (state["mean"], state["std"]))


if __name__ == "__main__":
    from fine_layer import write_json
    plan = prepare()
    write_json(HERE / "cdf_warp_lock.json", plan)
    print(plan, flush=True)
