"""Train separate hard and uncertainty-aware 6306 fine-layer probability corrections."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1]
sys.path.insert(0, str(AUDIT / "strata"))
from calibrate import (OLD, SHARED, archive, digest, effect, load_layers, make_day_metadata, npz,
                       raw_labels, replay, write_json)

FORWARD = AUDIT / "strata/forward_training_z.npz"
SIGMA = (5., 15.)
STRENGTH = (.25, .50, 1.)
FINE_GUARD = .04
MODES = ("hard", "joint_5m", "joint_15m")
BASELINES = ("Route3", "e20")


@dataclass(frozen=True)
class Vertical:
    refinement: np.ndarray
    parent: np.ndarray
    hard: np.ndarray
    smooth: dict
    cdf: dict
    remap: np.ndarray
    centre: np.ndarray
    depths: np.ndarray
    distances: np.ndarray
    level: object

    @classmethod
    def build(cls, edges):
        levels = load_layers()
        cuts = np.sort(np.unique(np.r_[levels.top, levels.bottom]))
        atom_edges = np.unique(np.r_[edges, cuts[(cuts > edges[0]) & (cuts < edges[-1])]])
        width = np.diff(atom_edges)
        mid = atom_edges[:-1] + width * .5
        parent = np.searchsorted(edges, mid, side="right") - 1
        labels = raw_labels(mid, levels.top.to_numpy(), levels.bottom.to_numpy())
        hard = np.eye(len(levels) + 1)[labels]
        remap = np.eye(len(edges) - 1)[parent]
        weight = width / np.diff(edges)[parent]
        np.testing.assert_allclose(remap.T @ weight, 1.)
        # Three-point Gaussian quadrature averages probabilities over each sub-voxel.
        points = mid[:, None] + .5 * width[:, None] * np.sqrt(.6) * np.array([-1., 0., 1.])
        order = (5 / 18, 4 / 9, 5 / 18)
        smooth = {}
        cdf = {}
        for sigma in SIGMA:
            smooth[sigma] = np.einsum("adk,d->ak", layer_uncertainty(points, levels, sigma), order)
            cdf[sigma] = np.einsum("adk,d->ak", ndtr((cuts - points[..., None]) / sigma), order)
            np.testing.assert_allclose(smooth[sigma].sum(axis=1), 1.)
        grid = np.arange(edges[0], edges[-1] + 1.)
        return cls(weight, parent, hard, smooth, cdf, remap, mid, cuts, grid, levels)

    def expand(self, p):
        return p[:, self.parent] * self.refinement


def layer_uncertainty(z, layers, sigma):
    top = ndtr((layers.top.to_numpy() - z[..., None]) / sigma)
    bottom = ndtr((layers.bottom.to_numpy() - z[..., None]) / sigma)
    level = np.maximum(top - bottom, 0.)
    other = np.clip(1. - level.sum(axis=-1, keepdims=True), 0., 1.)
    return np.concatenate((level, other), axis=-1)


def labels(grid, z):
    return raw_labels(z, grid.level.top.to_numpy(), grid.level.bottom.to_numpy())


def release_context(site, days, p, grid):
    time = site.times
    masses = grid.expand(p)
    direction = masses @ grid.centre
    width = np.sqrt(np.sum(masses * (grid.centre - direction[:, None]) ** 2, axis=1))
    high = site.energy_j >= 1e4
    times = time[high]
    elevation = site.xyz[high, 2]
    lows = np.searchsorted(time, days - 9)
    highs = np.searchsorted(time, days)
    lag_drift = []
    for i, day in enumerate(days):
        initial, end = np.searchsorted(times, (day - 35, day))
        weights = np.exp((times[initial:end] - day) / 10.)
        total = weights.sum()
        prior = direction[i]
        departure = (weights @ elevation[initial:end] + 4 * prior) / (total + 4.) - prior
        lag_drift.append(departure)
    return np.column_stack((direction, np.log1p(width), np.log1p(highs - lows), lag_drift))


def design(grid, context, stats, family):
    if family == "static":
        return np.broadcast_to(grid.hard[:, :-1], (len(context), len(grid.centre), grid.hard.shape[1] - 1))
    centre, scale = stats
    conditions = np.clip((context - centre) / scale, -3, 3)
    # Baseline-dependent location and breadth, plus recent history, drive a smooth shared tilt.
    z_rel = (grid.centre[None, :] - context[:, :1]) / 35.
    z_basis = np.stack((np.tanh(z_rel), np.exp(-.5 * z_rel ** 2),
                        np.exp(-.5 * (z_rel - 1.) ** 2)), axis=-1)
    varying = (conditions[:, None, :, None] * z_basis[:, :, None, :]).reshape(len(context), len(grid.centre), -1)
    basic = np.broadcast_to(grid.hard[:, :-1], (len(context), len(grid.centre), grid.hard.shape[1] - 1))
    return np.concatenate((basic, z_basis, varying), axis=-1)


def adjusted(p, design_matrix, beta):
    log_weight = np.einsum("nak,k->na", design_matrix, beta)
    mass = p * np.exp(log_weight)
    return mass / mass.sum(axis=1, keepdims=True)


def train_model(p, grid, z, design_matrix, mode, penalty):
    hard_label = labels(grid, z)
    hard_map = grid.hard[:, hard_label].T
    sigma = float(mode[6:-1]) if mode != "hard" else None
    if sigma:
        y_soft = layer_uncertainty(z, grid.level, sigma)
        y_cdf = ndtr((grid.depths[None, :] - z[:, None]) / sigma)
        soft_map = grid.smooth[sigma]
        cdf_mat = grid.cdf[sigma]

    def objective(beta):
        q = adjusted(p, design_matrix, beta)
        selected = (q * hard_map).sum(axis=1)
        loss = -np.log(selected).mean()
        d_loss_d_prob = -hard_map / selected[:, None]
        if sigma:
            p_soft = np.maximum(q @ soft_map, 1e-15)
            p_cdf = q @ cdf_mat
            loss = .35 * loss - .65 * (y_soft * np.log(p_soft)).sum(axis=1).mean()
            loss += 1.5 * ((p_cdf - y_cdf) ** 2).mean()
            d_loss_d_prob = (.35 * d_loss_d_prob - .65 * (y_soft / p_soft) @ soft_map.T
                             + 3. * (p_cdf - y_cdf) @ cdf_mat.T / cdf_mat.shape[1])
        projected = q * (d_loss_d_prob - (q * d_loss_d_prob).sum(axis=1, keepdims=True))
        gradient = np.einsum("na,nak->k", projected, design_matrix) / len(q)
        return loss + penalty * (beta @ beta) / 2., gradient + penalty * beta

    model = minimize(objective, np.zeros(design_matrix.shape[2]), jac=True, method="L-BFGS-B",
                     bounds=[(-1.5, 1.5)] * design_matrix.shape[2],
                     options={"ftol": 5e-11, "gtol": 1e-7, "maxiter": 200})
    if not model.success:
        raise ValueError(model.message)
    return model.x


def fitted_models(site, grid, source):
    days = source["days"]
    raw = source["reference_z"]
    context = release_context(site, days, raw, grid)
    statistics = np.mean(context, axis=0), np.maximum(.02, np.std(context, axis=0))
    release = site.times.astype(int)
    use = np.flatnonzero(np.isin(release, days) & (site.energy_j >= 1e4))
    obs_pos = site.xyz[use, 2]
    hits = np.searchsorted(days, release[use])
    p = grid.expand(raw[hits])
    models = {}
    for family in ("static", "conditional"):
        matrix = design(grid, context, statistics, family)[hits]
        for mode in MODES:
            for penalty in (.015, .10):
                name = f"{family}_{mode}_l2_{penalty:g}"
                beta = train_model(p, grid, obs_pos, matrix, mode, penalty)
                models[name] = (family, mode, beta)
    return statistics, models, len(use)


def stage_candidates(site, grid, source, statistics, model_map, names=None):
    dates, _, _, _ = make_day_metadata(site)
    days = np.searchsorted(dates, source["dates"])
    prior = source["reference_z"]
    regime = release_context(site, days, prior, grid)
    designs = {kind: design(grid, regime, statistics, kind) for kind in ("static", "conditional")}
    for key, xyz_marginal in zip(BASELINES, (prior, source["corrected_z"]), strict=True):
        p = grid.expand(xyz_marginal)
        yield key, key, p
        for model_name, (family, mode, beta) in model_map.items():
            q = adjusted(p, designs[family], beta)
            for strength in STRENGTH:
                name = f"{key}_{model_name}_weight_{strength:g}"
                if names is None or name in names:
                    yield name, key, p * (1. - strength) + q * strength


def stage_events(site, source, split):
    if split == "validation":
        events = pd.read_csv(SHARED / "validation_events.csv", dtype={"event_id": str})
    else:
        _, events = archive()
    labels_by_id = pd.Series(site.xyz[:, 2], index=site.event_ids)
    events["continuous_z"] = labels_by_id.loc[events.event_id].to_numpy()
    day = np.searchsorted(source["dates"], events.date)
    np.testing.assert_array_equal(source["dates"][day], events.date)
    return events, day


def evaluate(site, grid, source, events, day, components):
    event_z = events.continuous_z.to_numpy()
    obs_layer = labels(grid, event_z)
    voxel = events.iz.to_numpy(dtype=int)
    physical_cuts = grid.distances
    cdf_matrix = (grid.centre[:, None] <= physical_cuts).astype(float)
    cdf_label = (event_z[:, None] <= physical_cuts).astype(float)
    target_smooth = {sigma: layer_uncertainty(event_z, grid.level, sigma) for sigma in SIGMA}
    target_cdf = {sigma: ndtr((grid.depths - event_z[:, None]) / sigma) for sigma in SIGMA}
    names, full, daily = [], {}, {}
    for name, base, q in components:
        np.testing.assert_allclose(q.sum(axis=1), 1.)
        qb = q @ grid.hard
        hard = -np.log(qb[day, obs_layer])
        fine_parent = ("reference" if base == "Route3" else "corrected")
        p_base = source[f"{fine_parent}_z"][day, voxel]
        voxel_reconstructed = q @ grid.remap
        fine = events[f"mass_nll_{fine_parent}"].to_numpy() - np.log(voxel_reconstructed[day, voxel] / p_base)
        crps = ((q[day] @ cdf_matrix - cdf_label) ** 2).sum(axis=1)
        metric = {"hard_nll": hard, "voxel_nll": fine, "raw_height_crps_m": crps}
        for sigma in SIGMA:
            pk = np.maximum((q @ grid.smooth[sigma])[day], 1e-15)
            loss = -(target_smooth[sigma] * np.log(pk)).sum(axis=1)
            ck = (q @ grid.cdf[sigma])[day]
            rps = ((ck - target_cdf[sigma]) ** 2).mean(axis=1)
            metric[f"soft_nll_{int(sigma)}m"] = loss
            metric[f"soft_rps_{int(sigma)}m"] = rps
        names.append({"method": name, **{key: float(values.mean()) for key, values in metric.items()}})
        full[name] = q
        daily[name] = {key: np.bincount(day, weights=values, minlength=len(source["dates"]))
                       for key, values in metric.items()}
    return pd.DataFrame(names).set_index("method"), daily, full


def phase(kind):
    site = replay.frozen_replay.load_site("6306")
    grid = Vertical.build(site.edges[2])
    val_path, protocol = SHARED / "validation_marginals.npz", HERE / "协议.md"
    files = (FORWARD, val_path, SHARED / "validation_events.csv", protocol, Path(__file__))
    current_hash = {p.name: digest(p) for p in files}
    statistics, model_map, train_count = fitted_models(site, grid, npz(FORWARD))
    if kind == "select":
        validation = npz(val_path)
        events, day = stage_events(site, validation, "validation")
        models = stage_candidates(site, grid, validation, statistics, model_map)
        score, _, _ = evaluate(site, grid, validation, events, day, models)
        guard = score.loc["e20", "voxel_nll"] + FINE_GUARD
        choose = score.drop(index=list(BASELINES)).loc[lambda frame: frame.voxel_nll <= guard]
        objectives = ("hard_nll", "soft_nll_5m")
        ranks = {key: choose.sort_values(key).index[0] if len(choose) else "e20" for key in objectives}
        beats = {key: bool(score.loc[name, key] < score.loc[list(BASELINES), key].min())
                 for key, name in ranks.items()}
        locked = {"lock": ranks, "outperforms_both_baselines_on_validation": beats,
                  "validation_events": len(events), "validation_days": len(validation["dates"]),
                  "forward_train_events": train_count, "voxel_guard": float(guard), "hashes": current_hash,
                  "candidates": len(score) - len(BASELINES), "refined_z_atoms": len(grid.centre)}
        score.sort_values("hard_nll").to_csv(HERE / "validation_all.csv", encoding="utf-8-sig")
        write_json(HERE / "lock.json", locked)
        print(json.dumps(locked, indent=2), flush=True)
        return
    locked = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    assert locked["hashes"] == current_hash
    data = npz(OLD / "probability_marginals.npz")
    events, day = stage_events(site, data, "evaluation")
    score_names = list(dict.fromkeys([*BASELINES, *locked["lock"].values()]))
    models = stage_candidates(site, grid, data, statistics, model_map, names=score_names)
    score, metrics, masses = evaluate(site, grid, data, events, day, models)
    duration = len(data["dates"])
    counts = np.bincount(day, minlength=duration)
    days_table = pd.DataFrame({"date": data["dates"], "event_count": counts})
    pair = {}
    for candidate in score_names[2:]:
        for base in BASELINES:
            pair[f"{candidate}_minus_{base}"] = {
                key: effect(value - metrics[base][key], counts, data["dates"])
                for key, value in metrics[candidate].items()}
    for model, values in metrics.items():
        for key, value in values.items():
            days_table[f"{model}_{key}"] = value
    # Preserve all data for exact same-day cross-tabulations and voxel verification.
    packaged = {name: q @ grid.remap for name, q in masses.items()}
    for name, expected in zip(BASELINES, ("reference_z", "corrected_z"), strict=True):
        np.testing.assert_allclose(packaged[name], data[expected], atol=1e-12, rtol=0.)
    np.savez(HERE / "heldout_z.npz", dates=data["dates"], z_edges=data["z_edges"], **packaged)
    score.to_csv(HERE / "heldout.csv", encoding="utf-8-sig")
    days_table.to_csv(HERE / "heldout_paired_daily.csv", index=False, encoding="utf-8-sig")
    result = {"validation_lock": locked, "days": duration, "events": len(events),
              "values": score.to_dict(orient="index"), "paired": pair}
    write_json(HERE / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "holdout"))
    phase(parser.parse_args().phase)
