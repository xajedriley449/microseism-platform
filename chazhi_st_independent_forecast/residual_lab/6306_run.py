"""Fit spatial residuals on a frozen 6306 probability field in a sibling project."""

import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BENCHMARK = PROJECT.parent / "chazhi_st_release_benchmark"
sys.path[:0] = [str(PROJECT / "fusion_check"), str(BENCHMARK)]
from space_replay import BUDGETS, Grid, KEYS, XYZ, frozen_run
import release_t_6306 as neural


SEEDS = neural.SEEDS
VIEWS = ("xy", "xz", "yz")
ARMS = {"dual": 2, "triple": 3}
RIDGES = (1.0, 0.2, 0.05)
ARCHIVE = BENCHMARK / "t_6306/event_scores.csv"
WIDTH = 8


@dataclass
class Day:
    key: str
    rows: pd.DataFrame
    prior: np.ndarray
    cells: np.ndarray
    maps: tuple


def load_neural(device):
    protocol = neural.sha(ARCHIVE.with_name("protocol.json"))
    models = []
    for seed in SEEDS:
        path = ARCHIVE.parent / "training/checkpoints" / f"T_seed{seed}_best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["protocol_hash"] != protocol or checkpoint["seed"] != seed:
            raise ValueError(f"D-2 reference checkpoint changed: {path}")
        model = neural.train.build_model("T", seed, device)
        model.load_state_dict(checkpoint["model"])
        models.append(model.eval().requires_grad_(False))
    return models


def local_targets(split):
    path = PROJECT / "fusion_check/6306" / f"{split}_events.csv"
    rows = pd.read_csv(path, dtype={"event_id": str})
    keep = [*KEYS, "mass_nll", "density_nll", "hit_1", "hit_2p5"]
    if "in_strict" in rows:
        keep.append("in_strict")
    return rows.loc[rows.local_weight.eq(1), keep].sort_values(KEYS).reset_index(drop=True)


def partitions(adaptation):
    val = local_targets("validation")
    test = local_targets("evaluation")
    if adaptation == "historical":
        return val.loc[val.date.lt("2022-09-01")], val.loc[val.date.ge("2022-09-01")], test, (14, 19, 139)
    if adaptation == "forward":
        test = test.loc[test.in_strict.eq(1)]
        return (test.loc[test.date.lt("2023-08-01")], test.loc[test.date.ge("2023-08-01") & test.date.lt("2023-09-01")],
                test.loc[test.date.ge("2023-09-01")], (82, 23, 32))
    site, _, catalogue = frozen_run.get_site("6306")
    dates = np.array([day.isoformat() for day in site.dates])
    event_days = site.times.astype(int)
    selected = site.strict[event_days] & (site.energy_j >= 10000)
    selected &= (dates[event_days] >= "2021-01-01") & (dates[event_days] < "2021-09-01")
    index = pd.DataFrame([catalogue[str(key)] for key in site.event_ids[selected]])[KEYS]
    index[KEYS[2:]] = index[KEYS[2:]].astype(int)
    return index.sort_values(KEYS).reset_index(drop=True), val, test, (387, 33, 139)


def load_alternate_prior():
    spec = importlib.util.spec_from_file_location("early_prior_6306", HERE / "6306_train_prior.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    return package.EarlyPrior6306()


@torch.inference_mode()
def frozen_features(models, batch, static):
    result = []
    with torch.autocast("cuda", dtype=torch.float16):
        for model in models:
            projected = model.decoder.project(model.features(batch))
            result.append(tuple(a[0].cpu().numpy().copy() for a in projected))
    return tuple(result)


def prepare(all_targets, alternate_prior, device):
    site, frozen, catalogue = frozen_run.get_site("6306")
    widths = frozen_run.bandwidths(frozen)
    grid = Grid.from_site(site)
    lookup = {day.isoformat(): i for i, day in enumerate(site.dates)}
    lock = json.loads((frozen_run.RESULTS / "selection.json").read_text(encoding="utf-8"))
    if lock["files"] != frozen_run.source_fingerprints():
        raise ValueError("Original local prior inputs differ from the frozen setup")
    alpha = lock["selected"]["6306"]["local"]
    models, context = load_neural(device), neural.train.context()
    geometry = context["geo"]
    for axis, original in zip(site.edges, (geometry.x_edges, geometry.y_edges, geometry.z_edges), strict=True):
        np.testing.assert_allclose(axis, original, rtol=0, atol=1e-9)
    days = {}
    n_days = all_targets.date.nunique()
    for progress, (label, group) in enumerate(all_targets.groupby("date"), 1):
        idx = lookup[label]
        expected = pd.DataFrame([catalogue[str(key)] for key in group.event_id])[KEYS]
        for name in KEYS[2:]:
            np.testing.assert_array_equal(expected[name].astype(int), group[name].astype(int))
        np.testing.assert_array_equal(expected.date, group.date)
        cells = group[XYZ].to_numpy(int)[:, ::-1].copy()
        if alternate_prior is None:
            fields, xyz, history_weights = frozen_run.history(frozen, idx)
            scales = frozen_run.scales_from_history(xyz, history_weights, widths, alpha)
            model = frozen_run.rescale_frozen(fields["raw_dynamic"], site, widths, scales)
            prior = model.density_field().transpose(2, 1, 0).copy()
            np.testing.assert_allclose(-np.log(model.at_cells(cells[:, ::-1])), group.mass_nll, rtol=0, atol=1e-8)
        else:
            prior = np.ascontiguousarray(alternate_prior.q(label), dtype=np.float32)
        if prior.shape != grid.shape or not np.isfinite(prior).all() or prior.min() <= 0:
            raise ValueError(f"Invalid prior on {label}")
        np.testing.assert_allclose(prior.sum(dtype=np.float64), 1, rtol=0, atol=2e-6)
        batch, static = neural.prediction_inputs(context, "T", idx, device)
        days[label] = Day(label, group.reset_index(drop=True), prior, cells, frozen_features(models, batch, static))
        if progress % 25 == 0 or progress == n_days:
            print(f"Prepared {progress}/{n_days} positive days", flush=True)
    return days, grid


def normalization(train_days, seed):
    scales = []
    for plane in range(len(VIEWS)):
        variances = [np.var(day.maps[seed][plane].astype(np.float32), axis=(1, 2)) for day in train_days]
        scales.append(np.maximum(np.sqrt(np.mean(variances, axis=0)), 1e-3))
    return np.asarray(scales)


def inputs(day, seed, scale, device):
    maps = []
    for raw, norm in zip(day.maps[seed], scale, strict=True):
        value = raw.astype(np.float32)
        value -= value.mean(axis=(1, 2), keepdims=True)
        value /= norm[:, None, None]
        maps.append(torch.as_tensor(np.clip(value, -6, 6), device=device))
    log_prior = torch.from_numpy(day.prior).to(device).log()
    cells = torch.as_tensor(day.cells, device=device)
    return log_prior, cells, tuple(maps)


@torch.no_grad()
def residual(maps, coefficients):
    xy, xz = [(plane * coeff[:, None, None]).sum(dim=0)
              for plane, coeff in zip(maps[:2], coefficients[:2], strict=True)]
    score = xy[None, :, :] + xz[:, None, :]
    if coefficients.shape[0] == 3:
        yz = (maps[2] * coefficients[2, :, None, None]).sum(dim=0)
        score += yz[:, :, None]
    return score


@torch.no_grad()
def log_field(log_prior, maps, coefficients):
    score = log_prior + residual(maps, coefficients)
    return score - torch.logsumexp(score.flatten(), dim=0)


@torch.no_grad()
def objective(candidate, data, views, ridge, device):
    coefficients = torch.as_tensor(candidate.reshape(views, WIDTH), device=device, dtype=torch.float32)
    grad = torch.zeros_like(coefficients)
    loss = torch.zeros((), device=device, dtype=torch.float64)
    total = 0
    for prior, cells, maps in data:
        z, y, x = cells.T
        score = residual(maps, coefficients)
        maximum = score.max()
        weights = prior * (score - maximum).exp()
        normalizer = weights.sum(dtype=torch.float64)
        # The original event log probability is constant across residual weights.
        loss += len(cells) * (normalizer.log() + maximum) - score[z, y, x].sum(dtype=torch.float64)
        mass = weights / normalizer.to(weights.dtype)
        marginals = (mass.sum(dim=0), mass.sum(dim=1), mass.sum(dim=2))
        observed = (maps[0][:, y, x], maps[1][:, z, x], maps[2][:, z, y])
        number = len(cells)
        total += number
        for v, marginal in enumerate(marginals[:views]):
            grad[v] += number * (maps[v] * marginal[None]).sum(dim=(1, 2)) - observed[v].sum(dim=1)
    loss = float(loss) / total + ridge * float(np.dot(candidate, candidate)) / 2
    gradient = grad.cpu().numpy().astype(np.float64).reshape(-1) / total + ridge * candidate
    return loss, gradient


def verify_gradient(data, device):
    point = np.linspace(-0.04, 0.04, 3 * WIDTH)
    direction = np.cos(np.arange(3 * WIDTH))
    _, grad = objective(point, data[:1], 3, 0.2, device)
    step = 0.004
    high, _ = objective(point + step * direction, data[:1], 3, 0.2, device)
    low, _ = objective(point - step * direction, data[:1], 3, 0.2, device)
    np.testing.assert_allclose((high - low) / (2 * step), grad @ direction, rtol=0.01, atol=0.002)
    prior, _, maps = data[0]
    zero = torch.zeros((3, WIDTH), device=device)
    torch.testing.assert_close(log_field(prior.log(), maps, zero).exp(), prior, rtol=5e-6, atol=1e-12)


@torch.no_grad()
def event_mass(day_inputs, coefficient, device):
    log_prior, cells, maps = day_inputs
    z, y, x = cells.T
    tensor = torch.as_tensor(coefficient, device=device, dtype=torch.float32)
    return log_field(log_prior, maps, tensor)[z, y, x].exp().cpu().numpy()


def fit(train_days, validation, output, device):
    fits, rows = {}, []
    shared_scales = [normalization(train_days, i) for i in range(len(SEEDS))]
    for i, seed in enumerate(SEEDS):
        # Keep the prior mass on the accelerator for stable partition reduction.
        data = [(log_prior.exp(), cells, maps) for log_prior, cells, maps in
                (inputs(day, i, shared_scales[i], device) for day in train_days)]
        valid = [inputs(day, i, shared_scales[i], device) for day in validation]
        if i == 0:
            verify_gradient(data, device)
        for name, views in ARMS.items():
            for ridge in RIDGES:
                start = np.zeros(views * WIDTH)
                result = minimize(objective, start, args=(data, views, ridge, device), method="L-BFGS-B", jac=True,
                                  options={"maxiter": 36, "gtol": 4e-5, "ftol": 4e-9})
                if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
                    raise ValueError(f"Optimization failed for {name}, seed {seed}, ridge {ridge}")
                coefficients = result.x.reshape(views, WIDTH)
                masses = np.concatenate([event_mass(item, coefficients, device) for item in valid])
                fits[name, ridge, i] = coefficients, masses
                rows.append({"arm": name, "seed": seed, "ridge": ridge, "training_relative_nll_penalized": result.fun,
                             "validation_mass_nll": -np.log(masses).mean(), "iterations": result.nit,
                             "success": bool(result.success), "exit_reason": str(result.message),
                             "gradient_norm": float(np.linalg.norm(result.jac, ord=np.inf))})
                print(f"Fit {name} seed {seed} ridge {ridge:g}: {rows[-1]['validation_mass_nll']:.5f} validation", flush=True)
        del data, valid

    selected, candidate_rows = {}, []
    for name in ARMS:
        candidates = []
        for ridge in RIDGES:
            average = np.mean([fits[name, ridge, i][1].astype(np.float64) for i in range(len(SEEDS))], axis=0)
            candidates.append((-np.log(average).mean(), ridge))
        score, chosen = min(candidates, key=lambda result: (result[0], -result[1]))
        selected[name] = {"ridge": chosen, "validation_mass_nll": float(score),
                          "coefficients": [fits[name, chosen, i][0].tolist() for i in range(len(SEEDS))]}
        for loss, ridge in candidates:
            candidate_rows.append({"arm": name, "ridge": ridge, "validation_mass_nll": loss, "selected": ridge == chosen})
    selected["seed_scales"] = [scale.tolist() for scale in shared_scales]
    pd.DataFrame(rows).to_csv(output / "training_runs.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(output / "validation.csv", index=False)
    (output / "selected.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def original_rows(targets):
    archive = pd.read_csv(ARCHIVE, dtype={"seed": str, "event_id": str})
    archive = archive.loc[archive.seed.eq("mean_p") & archive.method.eq("T_D2_refit") & archive.split.eq("evaluation")]
    rows = targets[[*KEYS, "in_strict"]].copy()
    for label, fraction in BUDGETS:
        names = {"hit": f"hit_{label}", "realized_budget": f"realized_{label}"}
        columns = [*KEYS, *names]
        if label == "1":
            columns += ["mass_nll", "density_nll"]
        rows = rows.merge(archive.loc[archive.budget.eq(fraction), columns].rename(columns=names),
                          on=KEYS, validate="one_to_one")
    if len(rows) != len(targets):
        raise ValueError("Archived main predictions differ from the evaluation targets")
    return rows.assign(arm="main")


@torch.no_grad()
def evaluate(days, grid, selected, output, alternate, device):
    records = []
    seed_scales = [np.asarray(scale, dtype=np.float32) for scale in selected["seed_scales"]]
    coefficients = {name: [torch.as_tensor(v, device=device, dtype=torch.float32)
                           for v in selected[name]["coefficients"]] for name in ARMS}
    for day in days:
        fields = {name: np.zeros(grid.shape, dtype=np.float64) for name in ARMS}
        fields["prior"] = day.prior
        for i in range(len(SEEDS)):
            log_prior, _, maps = inputs(day, i, seed_scales[i], device)
            for name in ARMS:
                p = log_field(log_prior, maps, coefficients[name][i]).exp().cpu().numpy()
                fields[name] += p.astype(np.float64) / len(SEEDS)
        cells = tuple(day.cells.T)
        ix = np.ravel_multi_index(cells, grid.shape)
        volume = grid.area * grid.dz[day.cells[:, 0]]
        for name, field in fields.items():
            # Act on cell probabilities, with physical density only for ranking.
            np.testing.assert_allclose(field.sum(dtype=np.float64), 1, rtol=0, atol=3e-6)
            loss = -np.log(field[cells].astype(np.float64))
            if name == "prior" and not alternate:
                np.testing.assert_allclose(loss, day.rows.mass_nll, rtol=0, atol=3e-6)
            rows = day.rows[[*KEYS, "in_strict"]].assign(arm=name, mass_nll=loss, density_nll=loss+np.log(volume))
            ranking = grid.density_rank(field.transpose(2, 1, 0))
            for label, fraction in BUDGETS:
                ids, realized = grid.region(ranking, fraction)
                rows[f"hit_{label}"] = np.isin(ix, ids).astype(int)
                rows[f"realized_{label}"] = realized
                if name == "prior" and not alternate:
                    np.testing.assert_array_equal(rows[f"hit_{label}"], day.rows[f"hit_{label}"])
            records.append(rows)
    targets = pd.concat([day.rows for day in days], ignore_index=True)
    event_scores = pd.concat([*records, original_rows(targets)], ignore_index=True)
    event_scores.to_csv(output / "events.csv", index=False)
    summary = []
    for name, frame in (("strict", event_scores.loc[event_scores.in_strict.eq(1)]), ("all", event_scores)):
        group = frame.groupby("arm", as_index=False).agg(events=("event_id", "size"), density_nll=("density_nll", "mean"),
                                                        hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"))
        summary.append(group.assign(cohort=name))
    table = pd.concat(summary, ignore_index=True)
    table.to_csv(output / "snapshot.csv", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptation", choices=("historical", "forward", "early"), default="historical")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    training, validation, testing, sizes = partitions(args.adaptation)
    if (len(training), len(validation), len(testing)) != sizes or not (training.date.max() < validation.date.min() < testing.date.min()):
        raise ValueError("Time partitions or sample counts differ from the fixed protocol")
    prior = None
    if args.adaptation == "early":
        prior = load_alternate_prior()
    output = HERE / {"historical": "6306", "forward": "6306_forward", "early": "6306_early"}[args.adaptation]
    output.mkdir(exist_ok=True)
    dates_per_split = [sorted(set(table.date)) for table in (training, validation, testing)]
    audit = {"adaptation": args.adaptation, "splits": {label: {"first_positive": dates[0], "last_positive": dates[-1],
             "positive_days": len(dates), "events": size} for label, dates, size in
             zip(("training", "validation", "evaluation"), dates_per_split, sizes, strict=True)},
             "seeds": list(SEEDS), "device": torch.cuda.get_device_name(device), "neural": "frozen T_D2_refit"}
    (output / "run.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    all_targets = pd.concat([training, validation, testing], ignore_index=True)
    days, grid = prepare(all_targets, prior, device)
    prepared = [[days[key] for key in dates] for dates in dates_per_split]
    selected = fit(prepared[0], prepared[1], output, device)
    evaluate(prepared[2], grid, selected, output, prior is not None, device)


if __name__ == "__main__":
    main()
