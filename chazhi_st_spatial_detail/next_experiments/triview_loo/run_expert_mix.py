"""Fit small spatial-expert mixtures on held-donor predictions and score unopened target rows."""

from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from assess_loo import independent_pair
from run_loo import (
    DIMS, HERE, METRICS, NAMES, ROOT, Face, feature_data, gate_predict, json_dump,
    sample_bank, select_and_train,
)


OUT = HERE / "expert_mix"
EXPERTS = ("xz_only", "xy_only", "yz_only", "triview")
PRIOR = np.log([.64, .12, .12, .12])
SLOPE_RIDGE = .08
KEYS = ["date", "event_id", "ix", "iy", "iz"]


def history_context(face, days):
    rows = []
    for day in days:
        common, xy, xz, yz = face.issues[day].features
        rows.append(np.r_[common[:2], xy[:2], xz[1], xz[4], yz[4], yz[5]])
    return np.stack(rows)


def expert_data(faces, bank, donors):
    records = {}
    for held in donors:
        training = {other: bank[other] for other in donors if other != held}
        _, fitted, _ = select_and_train(training)
        probabilities = []
        for arm in EXPERTS:
            p, f, _ = feature_data({held: bank[held]}, arm)
            probabilities.append(np.einsum("nvk,nk->nv", p, gate_predict(fitted[arm], f))[:, 0])
        records[held] = (history_context(faces[held], bank[held].day), np.stack(probabilities, axis=1))
    return records


def gate_matrix(raw, model):
    if not model["adaptive"]:
        return np.ones((len(raw), 1))
    features = ((raw - model["center"]) / model["scale"]).clip(-2.5, 2.5)
    return np.column_stack((np.ones(len(features)), features))


def probabilities(matrix, beta):
    z = matrix @ beta + PRIOR
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def mix_fit(records, adaptive):
    context, likelihood = [np.concatenate([v[i] for v in records.values()]) for i in (0, 1)]
    model = {"adaptive": adaptive, "center": context.mean(0).tolist(), "scale": context.std(0).clip(.1).tolist()}
    x = gate_matrix(context, model)
    w = np.concatenate([np.full(len(v[0]), 1 / (len(records) * len(v[0]))) for v in records.values()])
    ridge = np.r_[.018, np.full(x.shape[1] - 1, SLOPE_RIDGE)]

    def obj(terms):
        beta = terms.reshape(x.shape[1], len(EXPERTS))
        mix = probabilities(x, beta)
        p = (mix * likelihood).sum(1)
        posterior = mix * likelihood / p[:, None]
        reg = ridge[:, None] * beta
        return -w @ np.log(p) + .5 * (reg * beta).sum(), (x.T @ (w[:, None] * (mix - posterior)) + reg).ravel()

    result = minimize(obj, np.zeros(x.shape[1] * len(EXPERTS)), jac=True, method="L-BFGS-B",
                      bounds=[(-3., 3.)] * (x.shape[1] * len(EXPERTS)), options={"ftol": 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    model["coefficients"] = result.x.reshape(x.shape[1], len(EXPERTS)).tolist()
    model["regularized_loss"] = float(result.fun)
    return model


def weights_for(face, days, model):
    return probabilities(gate_matrix(history_context(face, days), model), np.asarray(model["coefficients"]))


def assemblage(face, fold, out, models):
    file = fold / "event_scores.csv"
    source = pd.read_csv(file, dtype={"event_id": str})
    observations = source.loc[source.model.eq("xz_only")].set_index(KEYS).sort_index()
    stack = []
    for expert in EXPERTS:
        arm = source.loc[source.model.eq(expert)].set_index(KEYS).sort_index()
        pd.testing.assert_index_equal(arm.index, observations.index)
        stack.append(np.exp(-arm[list(METRICS)].to_numpy()))
    pooled = np.stack(stack, axis=2)
    dates = observations.index.get_level_values("date").to_numpy(dtype="datetime64[D]")
    index = np.searchsorted(face.dates, dates)
    np.testing.assert_array_equal(face.dates[index], dates)
    rows = [observations[list(METRICS)].assign(model="xz_only").reset_index()]
    for name, model in models.items():
        weight = weights_for(face, index, model)
        pred = -np.log(np.einsum("nve,ne->nv", pooled, weight))
        rows.append(pd.DataFrame(pred, index=observations.index, columns=list(METRICS)).assign(model=name).reset_index())
    scored = pd.concat(rows, ignore_index=True)
    scored.to_csv(out / "event_scores.csv", index=False)
    cases = out / "cases"
    cases.mkdir(exist_ok=True)
    for file in sorted((fold / "cases").glob("*.npz")):
        with np.load(file, allow_pickle=False) as packet:
            snapshot = {k: packet[k] for k in ("date", "edges_x", "edges_y", "edges_z", "obs_xyz", "obs_id", "past_xyz", "xz_only")}
            d = int(np.searchsorted(face.dates, np.datetime64(str(packet["date"].item()))))
            candidates = np.stack([packet[expert] for expert in EXPERTS])
            for name, model in models.items():
                w = weights_for(face, [d], model)[0]
                field = np.einsum("eklm,e->klm", candidates, w).astype(np.float32)
                np.testing.assert_allclose(field.sum(dtype=float), 1., rtol=0., atol=2e-6)
                snapshot[name] = field
                for view, metric in zip(DIMS, METRICS, strict=True):
                    projected = field.sum(axis=tuple(j for j in range(3) if j not in view), dtype=float)
                    matched = scored[scored.date.eq(str(packet["date"].item())) & scored.model.eq(name)].set_index("event_id")
                    keep = np.searchsorted(np.sort(face.ids), snapshot["obs_id"])
                    loc = face.cells[np.argsort(face.ids)[keep]]
                    selected = -np.log(projected[tuple(loc[:, view].T)])
                    np.testing.assert_allclose(selected, matched.reindex(snapshot["obs_id"])[metric], atol=4e-6)
        np.savez_compressed(cases / file.name, **snapshot)
    return scored


def score_pairs(site, scored):
    pairs = []
    calendar = pd.read_csv(ROOT / site / "day_scores.csv").query("model=='xz_only'").date
    first, last = pd.Timestamp(calendar.min()), pd.Timestamp(calendar.max())
    base = scored[scored.model.eq("xz_only")].set_index(KEYS).sort_index()
    for model in scored.model.unique():
        if model == "xz_only":
            continue
        alternative = scored[scored.model.eq(model)].set_index(KEYS).sort_index()
        pd.testing.assert_index_equal(base.index, alternative.index)
        original, candidate = base.reset_index(), alternative.reset_index()
        for metric in (*METRICS, *(key for key in ("hit_1","hit_2p5","hit_5","hit_10")
                                  if key in candidate.columns and candidate[key].notna().all())):
            delta, lower, upper, blocks, status = independent_pair(original, candidate, metric, first, last, "event")
            pairs.append({"site": site, "model": model, "contrast": "minus frozen xz_only", "metric": metric,
                          "events": len(base), "delta": delta, "q025": lower, "q975": upper, "blocks": blocks, "status":status})
    return pairs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=NAMES, default=NAMES)
    args = parser.parse_args()
    faces = {n: Face(n) for n in NAMES}
    bank = sample_bank(faces)
    results = []
    for name in args.targets:
        source = ROOT / name
        meta = json.loads((source / "fit.json").read_text(encoding="utf-8"))
        donors = [k for k in NAMES if k != name]
        if set(meta["sources"]) != set(donors) or meta["scope"] != "whole_face":
            raise ValueError("Unexpected frozen fold")
        output = OUT / name
        output.mkdir(parents=True, exist_ok=True)
        outof_fold = expert_data(faces, bank, donors)
        candidates = {"fixed_mix": mix_fit(outof_fold, False), "adaptive_mix": mix_fit(outof_fold, True)}
        json_dump(output / "fit.json", {"target": name, "sources": donors, "models": candidates,
                                      "experts": list(EXPERTS), "target_fit": False,
                                      "method": "Only predictions held out within the donor group train the mixture. "
                                      "Every issue weight depends solely on aggregate legal H7 context."})
        pairs = score_pairs(name, assemblage(faces[name], source, output, candidates))
        pd.DataFrame(pairs).to_csv(output / "paired.csv", index=False)
        results.extend(pairs)
        print(pd.DataFrame(pairs).query("metric == 'xyz_nll'").round(5).to_string(index=False), flush=True)
    pd.DataFrame(results).to_csv(OUT / "paired.csv", index=False)


if __name__ == "__main__":
    main()
