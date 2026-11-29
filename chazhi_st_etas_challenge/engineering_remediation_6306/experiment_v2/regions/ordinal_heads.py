"""Replace the positive-day Poisson tail with a regularized ordinal count model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch
from torch.nn import functional as F

import train_heads as core
from train_heads import old

HERE = Path(__file__).resolve().parent


def neural_probability(x, train, y, ab):
    torch.set_num_threads(1)
    x = torch.as_tensor(x[:, 1:], dtype=torch.float64)
    active = torch.as_tensor(y[train] > 0)
    multiple = torch.as_tensor(y[train] >= 2, dtype=torch.float64)
    active_f = active.double()
    lower = torch.as_tensor(ab[train], dtype=torch.float64)
    for arch in ("linear", "mlp"):
        for auxiliary in (False, True):
            estimate = []
            for seed in core.SEEDS:
                torch.manual_seed(seed)
                model = core.CountHead(x.shape[1], arch).double()
                optimizer = torch.optim.LBFGS(model.parameters(), max_iter=125, line_search_fn="strong_wolfe",
                                              lr=0.5, tolerance_grad=1e-6)
                penalty = 0.018 if arch == "linear" else 0.034

                def closure():
                    optimizer.zero_grad()
                    first, raw_second, extra = model.network(x[train]).split((core.Z, core.Z, 2 * core.Z), dim=1)
                    ll = (F.binary_cross_entropy_with_logits(first, active_f) +
                          F.binary_cross_entropy_with_logits(raw_second[active], multiple[active]))
                    if auxiliary:
                        means = F.softplus(extra) + 1e-5
                        ll = ll + 0.3 * ((means - lower * torch.log(means)).mean(0) / (1 + lower.mean(0))).mean()
                    ll = ll + penalty * sum(par.square().sum() for name, par in model.named_parameters()
                                            if name.endswith("weight"))
                    ll.backward()
                    return ll

                optimizer.step(closure)
                with torch.no_grad():
                    fitted = torch.sigmoid(model.network(x)[:, :2 * core.Z]).numpy()
                    estimate.append(fitted)
            fitting_mean = np.mean(estimate, axis=0)
            yield arch, auxiliary, fitting_mean[:, :core.Z], fitting_mean[:, core.Z:]


def transform(q, second, actual, calibration):
    eps = 1e-7
    x = actual[calibration]
    positive = x > 0
    multiple = x >= 2
    n_pos, n_multiple = positive.sum(axis=0), multiple.sum(axis=0)
    tail_excess = (np.where(multiple, x - 2, 0).sum(axis=0) + 1) / (n_multiple + 4)
    assumed_positive = (x.sum(axis=0) + 8 * 1.1) / (n_pos + 8)
    prob = (n_pos + q[calibration].sum(axis=0) * 0.25 + 1.0) / (1.25 * len(calibration) + 2.0)
    original = q[calibration].mean(axis=0)
    corrected_occ = expit(logit(q.clip(eps, 1 - eps)) + logit(prob) - logit(original.clip(eps, 1 - eps)))
    recur = (n_multiple + 1) / (n_pos + 8)
    ordinal_raw = 1 + second * (1 + tail_excess)
    target = np.vstack([second[calibration][positive[:, k], k].mean()
                        if n_pos[k] else 0.25 for k in range(core.Z)]).ravel()
    multiplicity = expit(logit(second.clip(eps, 1 - eps)) + logit(recur) - logit(target.clip(eps, 1 - eps)))
    ordinal_calibrated = 1 + multiplicity * (1 + tail_excess)
    return {"ordinal_raw": (q, ordinal_raw), "ordinal_cal": (corrected_occ, ordinal_calibrated),
            "constant_size": (corrected_occ, np.broadcast_to(assumed_positive, q.shape))}


def score_positive(name, p, sev, y):
    keep = y > 0
    ae = np.abs(sev - y)
    return {"model": name, "front_severity_mae": ae[keep[:, 0], 0].mean(),
            "back_severity_mae": ae[keep[:, 1], 1].mean(),
            "sum_front_back_severity_mae": ae[keep[:, 0], 0].mean() + ae[keep[:, 1], 1].mean(),
            "front_occurrence_brier": np.mean((p[:, 0] - keep[:, 0])**2),
            "back_occurrence_brier": np.mean((p[:, 1] - keep[:, 1])**2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    args = parser.parse_args()
    freeze = args.stage == "freeze"
    out = HERE / "ordinal_results"
    out.mkdir(exist_ok=True)
    validation_source = core.BASE / "shared/validation_marginals.npz"
    files = [Path(__file__), HERE / "protocol_ordinal.json", Path(core.__file__), validation_source]
    hashes = {file.name: old.sha(file) for file in files}
    lockpath = out / "selection_lock.json"
    if freeze and lockpath.exists():
        raise FileExistsError(lockpath)
    if not freeze:
        locked = json.loads(lockpath.read_text(encoding="utf-8"))
        if locked["input_hashes"] != hashes:
            raise ValueError("Inputs changed after validation")
    site, region, dates, (train, validation, test), mu, face, actual, rec = old.calendar_data()
    ref_val, e20_val = old.from_npz(validation_source, dates[validation], face[validation], region)
    ids = np.r_[train, validation] if freeze else np.r_[train, validation, test]
    training = np.arange(len(train))
    val = np.arange(len(train), len(train) + len(validation))
    prefix = val[:core.PREFIX]
    select = val[core.PREFIX:][ids[val[core.PREFIX:]] - ids[prefix[-1]] >= 2]
    equivalent = select if freeze else np.arange(len(train) + len(validation), len(ids))
    labels = actual[ids]
    ab = core.auxiliary_labels(rec, len(dates))[ids]
    histories, features = old.known_features(ids, site, region, face, rec, old.normalize(actual[train].sum(0) + 1))
    context = features["history"]
    wide = np.column_stack((context, core.front_features(ids, site, region, face, rec)["combined"],
                            core.extended_features(ids, region, face, rec)))
    ref = histories["cd_current_45d_p8"].copy()
    e20 = ref.copy()
    ref[val], e20[val] = ref_val, e20_val
    if not freeze:
        ref[equivalent], e20[equivalent] = old.historic_archive(dates[test], actual[test], mu[test])
    history = 0.5 * histories["cd_current_45d_p8"] + 0.5 * e20
    maps = {"route3": ref, "e20": e20, "static": histories["static"], "history": history}
    forecasts = {}
    direct = {}
    for covars, x in (("compact", context), ("wide", wide)):
        scaling = old.scaled(x, training)
        for arch, auxiliary, fitted1, fitted2 in neural_probability(scaling, training, labels, ab):
            for mode, (p, severity) in transform(fitted1, fitted2, labels, prefix).items():
                model = f"{covars}.{arch}.aux{int(auxiliary)}.{mode}"
                direct[model] = (p[equivalent], severity[equivalent])
                forecasts[model] = (arch, "ordinal", p * severity, p, severity)
    predictions = core.expected_recipes(forecasts, maps, mu[ids], labels, prefix, equivalent)
    sorted_positive = pd.DataFrame([
        score_positive(name, p, severity, labels[equivalent]) for name, (p, severity) in direct.items()
    ]).sort_values("sum_front_back_severity_mae", kind="stable")
    if freeze:
        sorted_positive.to_csv(out / "validation_positive_severity.csv", index=False)
        sorted_points = core.all_score(predictions, labels[equivalent])
        sorted_points.to_csv(out / "validation_regional_counts.csv", index=False)
        training_only = sorted_points[~sorted_points.family.eq("baseline")]
        simplest = training_only[~training_only.method.str.contains("fixed", regex=False)]
        pareto = training_only[training_only.all_subgroups_nonworse]
        locked = {"input_hashes": hashes, "positive_severity": sorted_positive.model.iloc[0],
                  "point_winner": training_only.method.iloc[0], "point_unblended": simplest.method.iloc[0],
                  "point_pareto": pareto.method.iloc[0] if len(pareto) else None,
                  "actual_models": len(direct), "point_recipes": len(training_only)}
        old.write_json(lockpath, locked)
        print(json.dumps(locked, indent=2))
        return

    y = labels[equivalent]
    choices = {"point_winner": locked["point_winner"], "point_unblended": locked["point_unblended"]}
    if locked["point_pareto"] is not None:
        choices["point_pareto"] = locked["point_pareto"]
    trained = {name: predictions[key][0] for name, key in choices.items()}
    pure_size = locked["positive_severity"]
    occurs, size = direct[pure_size]
    trained["severity_winner_raw_mean"] = occurs * size
    total_models = {name: predictions[name][0] for name in maps} | trained
    region_scores, contrasts = old.compare(
        dates[test], y, {name: (calc, old.normalize(calc)) for name, calc in total_models.items()})
    region_scores.to_csv(out / "evaluation_region_scores.csv", index=False)
    contrasts.to_csv(out / "evaluation_region_paired.csv", index=False)
    # The plain hurdle, rank-hurdle and Poisson from the matched first-stage output.
    occurrence = {key: (p * severity, p, severity) for key, (p, severity) in direct.items()
                  if key in {pure_size, predictions[locked["point_winner"]][2]}}
    for name in maps:
        mean = total_models[name]
        prob = -np.expm1(-mean)
        occurrence[name] = mean, prob, mean / prob
    unit = core.occurrence_score(y, occurrence, dates[test])
    unit.to_csv(out / "evaluation_occurrence_severity.csv", index=False)
    ledger = []
    for m, ex in total_models.items():
        for i, d in enumerate(dates[test]):
            for z, region_name in enumerate(old.ZONES):
                ledger.append({"model": m, "zone": region_name, "date": d, "observed": y[i, z],
                               "mean_count": ex[i, z], "share": ex[i, z] / ex[i].sum()})
    pd.DataFrame(ledger).to_csv(out / "evaluation_daily.csv", index=False)
    print(unit[unit.zone.isin(["front", "back"])].round(4).to_string(index=False))
    print(region_scores[region_scores.region.isin(("all", "front", "back"))][
        ["model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
