"""Compare a real YZ correction against the same-capacity shuffled correction."""

import argparse
from dataclasses import dataclass
from datetime import date
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch


HERE = Path(__file__).resolve().parent
LAB = HERE.parent
spec = importlib.util.spec_from_file_location("residual6306", LAB / "6306_run.py")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)
from summarize_space import paired_interval


ARMS = ("aligned_yz", "shuffled_yz", "axis_only_yz")
SETUPS = {"historical": "6306", "forward": "6306_forward"}


@dataclass
class Marginal:
    features: np.ndarray
    log_probability: np.ndarray
    target_index: np.ndarray
    target_log_base: np.ndarray


def views(raw, label, seed):
    shape = raw.shape
    vectors = raw.reshape(shape[0], -1)
    generator = np.random.default_rng([630620, seed, date.fromisoformat(label).toordinal()])
    order = generator.permutation(vectors.shape[1])
    # Use one permutation for all channels to keep each feature vector intact.
    shuffled = vectors[:, order].reshape(shape)
    axis_only = raw.mean(axis=1, keepdims=True) + raw.mean(axis=2, keepdims=True) - raw.mean(axis=(1, 2), keepdims=True)
    return {"aligned_yz": raw, "shuffled_yz": shuffled, "axis_only_yz": axis_only}


@torch.inference_mode()
def dual_and_yz(day, i, lock, device):
    scale = np.asarray(lock["seed_scales"][i], dtype=np.float32)
    prior, positions, features = base.inputs(day, i, scale, device)
    coefficients = torch.as_tensor(lock["dual"]["coefficients"][i], dtype=torch.float32, device=device)
    return base.log_field(prior, features, coefficients), positions, views(features[2].cpu().numpy(), day.key, base.SEEDS[i])


@torch.inference_mode()
def reduce(day, i, lock, device):
    log_field, positions, yz = dual_and_yz(day, i, lock, device)
    z, y, x = positions.T
    marginal = torch.logsumexp(log_field, dim=2).cpu().numpy().astype(np.float64)
    target_log_base = log_field[z, y, x].cpu().numpy().astype(np.float64)
    index = np.ravel_multi_index((z.cpu().numpy(), y.cpu().numpy()), marginal.shape)
    if abs(logsumexp(marginal)) > 5e-6:
        raise ValueError(f"The shared dual-view prior is not normalized on {day.key}")
    return {arm: Marginal(np.ascontiguousarray(m.reshape(m.shape[0], -1).T, dtype=np.float64), marginal.ravel(),
                          index, target_log_base) for arm, m in yz.items()}


def objective(weight, examples, ridge):
    loss = 0.0
    gradient = np.zeros_like(weight)
    total = 0
    for ex in examples:
        zyx = ex.features @ weight
        scores = ex.log_probability + zyx
        norm = logsumexp(scores)
        n = len(ex.target_index)
        loss += n * norm - zyx[ex.target_index].sum()
        gradient += n * (np.exp(scores - norm) @ ex.features) - ex.features[ex.target_index].sum(axis=0)
        total += n
    return loss / total + ridge * (weight @ weight) / 2, gradient / total + ridge * weight


def valid_mass(weight, examples):
    values = []
    for ex in examples:
        shifts = ex.features @ weight
        values.extend(ex.target_log_base + shifts[ex.target_index] - logsumexp(ex.log_probability + shifts))
    return np.exp(values)


def learn(training, validation, lock, output, device):
    candidates = {}
    audit = []
    zero_mass = []
    for i, seed in enumerate(base.SEEDS):
        train = [reduce(day, i, lock, device) for day in training]
        valid = [reduce(day, i, lock, device) for day in validation]
        zero = np.zeros(base.WIDTH)
        zero_mass.append(valid_mass(zero, [v[ARMS[0]] for v in valid]))
        for arm in ARMS:
            samples = [v[arm] for v in train]
            held = [v[arm] for v in valid]
            for ridge in base.RIDGES:
                model = minimize(objective, zero, args=(samples, ridge), jac=True, method="L-BFGS-B",
                                 options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 50})
                gradient = np.abs(model.jac).max()
                if not np.isfinite(model.fun) or gradient > 1e-3:
                    raise ValueError(f"Third-view fit failed for {seed}, {arm}, {ridge}: {model.message}")
                masses = valid_mass(model.x, held)
                candidates[arm, ridge, i] = model.x, masses
                audit.append({"arm": arm, "seed": seed, "ridge": ridge, "training_loss": model.fun,
                              "iterations": model.nit, "gradient_max": gradient, "status": str(model.message)})
    validation_results = {"dual": -np.log(np.asarray(zero_mass).mean(axis=0)).mean()}
    for ridge in base.RIDGES:
        validation_results[ridge] = {arm: -np.log(np.mean([candidates[arm, ridge, i][1] for i in range(len(base.SEEDS))], axis=0)).mean()
                                     for arm in ARMS}
    chosen = min(base.RIDGES, key=lambda ridge: (np.mean([validation_results[ridge][arm] for arm in ARMS[:2]]), -ridge))
    selected = {arm: [candidates[arm, chosen, i][0].tolist() for i in range(len(base.SEEDS))] for arm in ARMS}
    pd.DataFrame(audit).to_csv(output / "fits.csv", index=False)
    summary = {"shared_ridge": chosen, "validation_loss": validation_results, "coefficients": selected}
    (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{output.name} shared ridge {chosen}: {validation_results[chosen]}", flush=True)
    return selected, {key: value[0] for key, value in candidates.items()}


@torch.inference_mode()
def score(days, lock, grid, selected, reference, device):
    results = []
    ref_cols = [*base.KEYS, "mass_nll", "hit_1", "hit_2p5"]
    for day in days:
        arms = {name: np.zeros(grid.shape, dtype=np.float64) for name in ("dual", *ARMS)}
        for i in range(len(base.SEEDS)):
            log_field, _, yz = dual_and_yz(day, i, lock, device)
            arms["dual"] += log_field.exp().cpu().numpy().astype(np.float64) / len(base.SEEDS)
            for name in ARMS:
                coef = np.asarray(selected[name][i], dtype=np.float32)
                offset = np.einsum("c,czy->zy", coef, yz[name], optimize=True)
                adjusted = log_field + torch.as_tensor(offset[:, :, None], device=device)
                p = (adjusted - torch.logsumexp(adjusted.flatten(), 0)).exp().cpu().numpy()
                arms[name] += p.astype(np.float64) / len(base.SEEDS)
        coords = tuple(day.cells.T)
        ids = np.ravel_multi_index(coords, grid.shape)
        volume = grid.area * grid.dz[day.cells[:, 0]]
        for name, field in arms.items():
            np.testing.assert_allclose(field.sum(), 1, rtol=0, atol=4e-6)
            loss = -np.log(field[coords])
            frame = day.rows[[*base.KEYS, "in_strict"]].assign(arm=name, mass_nll=loss, density_nll=loss + np.log(volume))
            order = grid.density_rank(field.transpose(2, 1, 0))
            for budget, fraction in base.BUDGETS:
                region, _ = grid.region(order, fraction)
                frame[f"hit_{budget}"] = np.isin(ids, region).astype(int)
            if name == "dual":
                old = reference.loc[reference.date.eq(day.key), ref_cols]
                match = frame.merge(old, on=base.KEYS, suffixes=("", "_old"), validate="one_to_one")
                if len(match) != len(frame) or len(frame) != len(old):
                    raise ValueError(f"Frozen dual-view event alignment failed: {day.key}")
                np.testing.assert_allclose(match.mass_nll, match.mass_nll_old, rtol=0, atol=3e-6)
                for budget, _ in base.BUDGETS:
                    np.testing.assert_array_equal(match[f"hit_{budget}"], match[f"hit_{budget}_old"])
            results.append(frame)
    return pd.concat(results, ignore_index=True)


def summarize(output, events, setup):
    groups = {"strict": events.loc[events.in_strict.eq(1)]}
    if setup == "historical":
        groups["expanded"] = events
    summary, comparisons, monthly = [], [], []
    for cohort, table in groups.items():
        summary.append(table.groupby("arm", as_index=False).agg(events=("event_id", "size"), density_nll=("density_nll", "mean"),
                       hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).assign(cohort=cohort))
        reference = table.loc[table.arm.eq("aligned_yz")]
        for arm in ("dual", "shuffled_yz", "axis_only_yz"):
            pair = reference.merge(table.loc[table.arm.eq(arm)], on=base.KEYS, suffixes=("_real", "_other"), validate="one_to_one")
            if len(pair) != len(reference):
                raise ValueError("Third-view evaluation event pairing lost target rows")
            pair = pair.set_index("date")
            for metric in ("density_nll", "hit_1", "hit_2p5"):
                delta = pair[f"{metric}_real"] - pair[f"{metric}_other"]
                changes = {} if metric == "density_nll" else {"gained": int(delta.gt(0).sum()), "lost": int(delta.lt(0).sum())}
                for block in ("14d", "month"):
                    comparisons.append({"cohort": cohort, "reference": arm, "metric": metric,
                                        **changes, **paired_interval(delta, block)})
                if metric == "density_nll":
                    by_month = delta.groupby(delta.index.str.slice(0, 7)).agg(["size", "mean"])
                    monthly.append(by_month.reset_index(names="month").assign(cohort=cohort, reference=arm))
    pd.concat(summary, ignore_index=True).to_csv(output / "summary.csv", index=False)
    pd.concat(monthly, ignore_index=True).to_csv(output / "monthly.csv", index=False)
    with np.errstate(invalid="ignore"):
        pd.DataFrame(comparisons).to_csv(output / "paired.csv", index=False)


def density_scan(output, evaluation, lock, candidates, setup, grid, device):
    rows = []
    for day in evaluation:
        per_seed = [reduce(day, i, lock, device) for i in range(len(base.SEEDS))]
        log_volume = np.log(grid.dz[day.cells[:, 0]] * grid.area)
        weights = np.column_stack([
            np.mean([valid_mass(candidates[arm, ridge, i], [seed[arm]]) for i, seed in enumerate(per_seed)], axis=0)
            for arm in ARMS for ridge in base.RIDGES])
        row = pd.DataFrame(log_volume[:, None] - np.log(weights), columns=pd.MultiIndex.from_product((ARMS, base.RIDGES)))
        row["in_strict", ""] = day.rows.in_strict.values
        rows.append(row)
    combined = pd.concat(rows, ignore_index=True)
    subsets = {"strict": combined.loc[combined["in_strict", ""].eq(1)]}
    if setup == "historical":
        subsets["expanded"] = combined
    results = []
    for cohort, group in subsets.items():
        for arm in ARMS:
            for ridge in base.RIDGES:
                results.append({"cohort": cohort, "events": len(group), "arm": arm, "ridge": ridge,
                                "density_nll": group[arm, ridge].mean()})
    pd.DataFrame(results).to_csv(output / "ridge_density_sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density-only", action="store_true", help="Recompute only the prelisted regularization grid's density scores")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    sets = {setup: base.partitions(setup)[:3] for setup in SETUPS}
    union = pd.concat(sets["historical"], ignore_index=True)
    days, grid = base.prepare(union, None, device)
    for setup, source in SETUPS.items():
        train, validation, evaluation = [[days[key] for key in sorted(table.date.unique())] for table in sets[setup]]
        original = LAB / source
        lock = json.loads((original / "selected.json").read_text(encoding="utf-8"))
        reference = pd.read_csv(original / "events.csv", dtype={"event_id": str}).query("arm == 'dual'")
        output = HERE / source
        output.mkdir(exist_ok=True)
        selected, candidates = learn(train, validation, lock, output, device)
        if not args.density_only:
            scored = score(evaluation, lock, grid, selected, reference, device)
            scored.to_csv(output / "events.csv", index=False)
            summarize(output, scored, setup)
            print(f"{setup}: full-grid comparison complete ({len(scored)} event-arm rows)", flush=True)
        density_scan(output, evaluation, lock, candidates, setup, grid, device)


if __name__ == "__main__":
    main()
