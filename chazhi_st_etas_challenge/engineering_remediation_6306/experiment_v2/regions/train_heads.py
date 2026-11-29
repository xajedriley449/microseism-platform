"""Train and evaluate regional multistage count heads on existing strict 6306 records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PREVIOUS = BASE / "regions"
sys.path.insert(0, str(PREVIOUS))
import regional_calibration as old
from front_refit import front_features

LOSSES = ("poisson", "hurdle", "hurdle_weight", "hurdle_rank", "hurdle_ab")
SEEDS = (8401, 8402)
PREFIX = 40
PRIOR = 6.0
Z = len(old.ZONES)


def auxiliary_labels(records, n):
    day = records.day.to_numpy()
    zone = records.label.to_numpy()
    en = records.energy.to_numpy()
    target = np.zeros((n, Z, 2), dtype=int)
    for j, selected in enumerate((en < 1000, (en >= 1000) & (en < 1e4))):
        np.add.at(target[:, :, j], (day[selected], zone[selected]), 1)
    return target.reshape(n, -1)


def extended_features(indices, region, faces, records):
    date = records.day.to_numpy()
    ix, iy = records[["ix", "iy"]].to_numpy().T
    energy = records.energy.to_numpy()
    out = []
    for i in indices:
        target_labels = region.labels(faces[i])[ix, iy]
        age = i - date
        known = (age >= 2) & (age <= 70)
        each = []
        for hl in (3, 10, 30):
            timestamp_weight = np.exp(-np.log(2.0) * age[known] / hl)
            for ea, eb in [(0, 1000), (1000, 1e4), (1e4, np.inf)]:
                mark = (energy[known] >= ea) & (energy[known] < eb)
                weighted = np.bincount(target_labels[known][mark], weights=timestamp_weight[mark], minlength=Z)
                each.extend(np.log1p(weighted))
        out.append(each)
    return np.asarray(out)


class CountHead(nn.Module):
    def __init__(self, width, architecture):
        super().__init__()
        if architecture == "linear":
            self.network = nn.Linear(width, Z * 4)
        else:
            self.network = nn.Sequential(nn.Linear(width, 12), nn.SiLU(), nn.Linear(12, Z * 4))
        nn.init.zeros_(self.network.bias if architecture == "linear" else self.network[-1].bias)

    def forward(self, design):
        g, raw, ab1, ab2 = self.network(design).split(Z, dim=1)
        cond = F.softplus(raw) + 1e-5
        aux = F.softplus(torch.stack((ab1, ab2), dim=2).flatten(1)) + 1e-5
        return g, cond, aux


def loss_for(method, occurrence, intensity, aux, observed, ab, n_pairs):
    pos = observed > 0
    if method == "poisson":
        return (intensity - observed * torch.log(intensity)).mean()
    bce = F.binary_cross_entropy_with_logits(occurrence, pos.to(observed.dtype), reduction="none")
    if method == "hurdle_weight":
        weight = torch.where(pos, 2, 1)
        bce = bce * weight
    # Conditional severity follows N = 1 + Pois(lambda); positive-only optimization separates two targets.
    residual_positive = torch.where(pos, observed - 1, 0)
    size = torch.where(pos, intensity - residual_positive * torch.log(intensity), 0)
    fit = bce.mean() + size.sum() / pos.sum()
    if method == "hurdle_rank":
        ranking = []
        for i in range(2):
            positive, negative = occurrence[pos[:, i], i], occurrence[~pos[:, i], i]
            ranking.append(F.softplus(negative.unsqueeze(0) - positive.unsqueeze(1)).mean())
        fit = fit + 0.25 * torch.stack(ranking).mean()
    if method == "hurdle_ab":
        # Normalize each A/B count task before summing, so frequent A/B events cannot dominate.
        aux_loss = (aux - ab * torch.log(aux)).mean(dim=0) / (1 + ab.mean(dim=0))
        fit = fit + 0.3 * aux_loss.mean()
    return fit


def fit_models(design, tr, y, ab):
    torch.set_num_threads(1)
    x = torch.tensor(design[:, 1:], dtype=torch.float64)
    train_x = x[tr]
    observed = torch.tensor(y[tr], dtype=torch.float64)
    training_ab = torch.tensor(ab[tr], dtype=torch.float64)
    for architecture in ("linear", "mlp"):
        for method in LOSSES:
            calibrated_means, occurrences, severities = [], [], []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = CountHead(train_x.shape[1], architecture).double()
                optimizer = torch.optim.LBFGS(model.parameters(), line_search_fn="strong_wolfe",
                                              max_iter=125, lr=0.5, tolerance_grad=1e-6)
                coefficient = 0.018 if architecture == "linear" else 0.034

                def closure():
                    optimizer.zero_grad()
                    scores = loss_for(method, *model(train_x), observed, training_ab, 0)
                    regularizer = sum(parameter.square().sum() for key, parameter in model.named_parameters()
                                      if key.endswith("weight"))
                    total = scores + coefficient * regularizer
                    total.backward()
                    return total

                optimizer.step(closure)
                with torch.no_grad():
                    logits, fit_mean, _ = model(x)
                    if method == "poisson":
                        expected = fit_mean
                        probability = -torch.expm1(-fit_mean)
                        conditional = fit_mean / probability
                    else:
                        if method == "hurdle_weight":
                            logits = logits - np.log(2.0)
                        probability = torch.sigmoid(logits)
                        conditional = 1 + fit_mean
                        expected = probability * conditional
                    calibrated_means.append(expected.numpy())
                    occurrences.append(probability.numpy())
                    severities.append(conditional.numpy())
            mean = np.mean(calibrated_means, axis=0)
            occurrence = np.mean(occurrences, axis=0)
            # The ensemble positive-size mean uses probability-weighted mixtures.
            severity = mean / occurrence
            if not (np.isfinite(mean).all() and (mean > 0).all() and (occurrence > 0).all()):
                raise ValueError(f"Nonfinite output in {architecture}/{method}")
            yield architecture, method, mean, occurrence, severity


def expected_recipes(forecasts, anchors, total, y, calibration, rows):
    recipes = {key: (value[rows] * total[rows, None], "baseline", key) for key, value in anchors.items()}
    for key, (_, _, mean, _, _) in forecasts.items():
        family = key.split(".")[1]
        scale = (y[calibration].sum(axis=0) + PRIOR) / (mean[calibration].sum(axis=0) + PRIOR)
        for tag, ex in (("raw", mean), ("cal", mean * scale)):
            recipes[f"{key}.{tag}"] = (ex[rows], family, key)
            for anchor in ("e20", "history"):
                for w in (0.25, 0.5, 0.75, 1):
                    probs = (1 - w) * anchors[anchor][rows] + w * old.normalize(ex[rows])
                    form = f"{key}.{tag}.fixed_{anchor}_w{w:g}"
                    recipes[form] = (probs * total[rows, None], family, key)
    return recipes


def all_score(recipes, obs):
    baseline = recipes["e20"][0]
    base_loss = old.poisson_nll(obs, baseline).sum(axis=1).mean()
    masks = [(obs[:, zone] > 0, zone) for zone in (0, 1) for _ in (0, 1)]
    masks = [(mask if row % 2 == 0 else ~mask, zone) for row, (mask, zone) in enumerate(masks)]
    baseline_errors = np.array([np.abs(obs[mask, zone] - baseline[mask, zone]).mean() for mask, zone in masks])
    if not np.isfinite(baseline_errors).all():
        raise ValueError("No front or back positive dates in validation tail")
    output = []
    for name, (mean, family, method) in recipes.items():
        nll = old.poisson_nll(obs, mean).sum(axis=1).mean()
        maes = np.array([np.abs(obs[mask, zone] - mean[mask, zone]).mean() for mask, zone in masks])
        delta = maes - baseline_errors
        relative = delta / baseline_errors
        output.append({"method": name, "head": method, "family": family, "joint_nll": nll,
                       "vs_e20_nll": nll - base_loss, "front_pos_mae": maes[0], "front_zero_mae": maes[1],
                       "back_pos_mae": maes[2], "back_zero_mae": maes[3], "front_pos_delta": delta[0],
                       "front_zero_delta": delta[1], "back_pos_delta": delta[2], "back_zero_delta": delta[3],
                       "all_subgroups_nonworse": bool((delta <= 1e-10).all() and nll <= base_loss + 1e-10),
                       "max_relative_regret": relative.max(), "sum_delta": delta.sum()})
    return pd.DataFrame(output).sort_values("joint_nll", kind="stable")


def occurrence_score(obs, models, date):
    comparisons = []
    for name, (means, p, severity) in models.items():
        occurrence = obs > 0
        for i, zone in enumerate(old.ZONES):
            positive = occurrence[:, i]
            count = int(positive.sum())
            days = len(date)
            ranked = rankdata(p[:, i])
            auc = (ranked[positive].sum() - count * (count + 1) / 2) / max(1, count * (days - count))
            error = np.abs(severity[positive, i] - obs[positive, i])
            k = int(np.ceil(0.2 * len(date)))
            reviewed = np.argsort(-p[:, i], kind="stable")[:k]
            clipped = np.clip(p[:, i], 1e-10, 1 - 1e-10)
            nll = -np.where(positive, np.log(clipped), np.log1p(-clipped)).mean()
            comparisons.append({"model": name, "zone": zone, "positive_days": count, "expected_pos": p[:, i].sum(),
                                "auc": auc, "brier": ((p[:, i] - positive)**2).mean(), "binary_nll": nll,
                                "conditional_severity_mae": error.mean(), "top_20pct_hits": positive[reviewed].sum()})
    return pd.DataFrame(comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    args = p.parse_args()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    validate_source = BASE / "shared/validation_marginals.npz"
    inputs = [Path(__file__), HERE / "protocol.json", validate_source, Path(old.__file__)]
    lock = out / "selection_lock.json"
    hashes = {file.name: old.sha(file) for file in inputs}
    freeze = args.stage == "freeze"
    if freeze and lock.exists():
        raise FileExistsError(lock)
    if not freeze:
        locked = json.loads(lock.read_text(encoding="utf-8"))
        if locked["input_hashes"] != hashes:
            raise ValueError("An input changed after validation selection")
    site, region, dates, (train, val, test), mu, face, actual, rec = old.calendar_data()
    ref_val, e20_val = old.from_npz(validate_source, dates[val], face[val], region)
    indices = np.r_[train, val] if freeze else np.r_[train, val, test]
    tr = np.arange(len(train))
    va = np.arange(len(train), len(train) + len(val))
    y = actual[indices]
    aux = auxiliary_labels(rec, len(dates))[indices]
    initial_cal = va[:PREFIX]
    val_rows = va[PREFIX:][indices[va[PREFIX:]] - indices[initial_cal[-1]] >= 2]
    compared = val_rows if freeze else np.arange(len(train) + len(val), len(indices))
    static = old.normalize(y[tr].sum(axis=0) + 1)
    cards, raw = old.known_features(indices, site, region, face, rec, static)
    core = raw["history"]
    wide = np.column_stack((core, front_features(indices, site, region, face, rec)["combined"],
                            extended_features(indices, region, face, rec)))
    heads = {}
    for key, features in (("compact", core), ("wide", wide)):
        for arch, method, predicted, p, positive in fit_models(old.scaled(features, tr), tr, y, aux):
            head = f"{key}.{method}.{arch}"
            heads[head] = (arch, method, predicted, p, positive)
            print(f"Trained {head}", flush=True)
    e20 = cards["cd_current_45d_p8"].copy()
    ref = e20.copy()
    ref[va], e20[va] = ref_val, e20_val
    if not freeze:
        ref[compared], e20[compared] = old.historic_archive(dates[test], actual[test], mu[test])
    history = 0.5 * cards["cd_current_45d_p8"] + 0.5 * e20
    anchors = {"route3": ref, "e20": e20, "history": history, "static": cards["static"]}
    choices = expected_recipes(heads, anchors, mu[indices], y, initial_cal, compared)
    if freeze:
        scores = all_score(choices, y[compared])
        scores.to_csv(out / "validation_all.csv", index=False)
        fits = scores[~scores.family.eq("baseline")]
        viable = fits[fits.all_subgroups_nonworse]
        ranking = fits.drop_duplicates("family").set_index("family").method.to_dict()
        locked = {"input_hashes": hashes, "n_train": int(len(tr)), "n_calibrate": int(len(initial_cal)),
                  "n_select": int(len(compared)), "select_events": int(y[compared].sum()),
                  "select_positive_days": (y[compared] > 0).sum(axis=0).tolist(),
                  "n_head_candidates": int(len(fits)), "top": fits.method.iloc[0], "family_best": ranking,
                  "pareto": viable.method.iloc[0] if len(viable) else None,
                  "closest": fits.sort_values(["max_relative_regret", "joint_nll"]).method.iloc[0],
                  "best_linear": fits[fits.method.str.contains(".linear.", regex=False)].method.iloc[0],
                  "best_mlp": fits[fits.method.str.contains(".mlp.", regex=False)].method.iloc[0]}
        old.write_json(lock, locked)
        print(json.dumps(locked, indent=2), flush=True)
        return

    point_models = {key: choices[key][0] for key in anchors}
    outcomes = {"winner": locked["top"], "closest_pareto": locked["closest"], "best_linear": locked["best_linear"],
                "best_mlp": locked["best_mlp"], **{f"loss_{k}": v for k, v in locked["family_best"].items()}}
    if locked["pareto"] is not None:
        outcomes["strict_pareto"] = locked["pareto"]
    point_models.update({name: choices[recipe][0] for name, recipe in outcomes.items()})
    probs = {key: old.normalize(value) for key, value in point_models.items()}
    results, paired = old.compare(dates[test], y[compared], {key: (value, probs[key]) for key, value in point_models.items()})
    results.to_csv(out / "evaluation_scores.csv", index=False)
    paired.to_csv(out / "evaluation_paired.csv", index=False)
    old.write_json(out / "locked_method_roster.json", outcomes)
    seen = set()
    occ = {}
    for name, recipe in outcomes.items():
        _, _, head = choices[recipe]
        if head not in seen:
            s = heads[head]
            occ[head] = tuple(row[compared] for row in s[2:])
            seen.add(head)
    for key in anchors:
        mean = point_models[key]
        probability = -np.expm1(-mean)
        occ[key] = mean, probability, mean / probability
    occurrence_score(y[compared], occ, dates[test]).to_csv(out / "evaluation_occurrence_severity.csv", index=False)
    out_rows = []
    for name, mean in point_models.items():
        for i, d in enumerate(dates[test]):
            for j, zone in enumerate(old.ZONES):
                out_rows.append({"model": name, "date": d, "zone": zone, "observed": y[compared][i, j],
                                 "mean_count": mean[i, j], "share": probs[name][i, j]})
    pd.DataFrame(out_rows).to_csv(out / "evaluation_daily.csv", index=False)
    display = results[results.region.isin(["all", "front", "back"])][
        ["model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae"]]
    print(display.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
