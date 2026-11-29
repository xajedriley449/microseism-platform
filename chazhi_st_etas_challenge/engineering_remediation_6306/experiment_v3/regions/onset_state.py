"""Train state-conditioned regional occurrence to identify onset and continuation days."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

from analog_gate import HERE, BASE, old, asof_state
from front_refit import fit_logistic

PRIOR_PREFIX = 40
FEATURE_LAG_DAYS = 2


def local_features(indices, sites, regions, faces, rec):
    date = rec.day.to_numpy()
    energy = rec.energy.to_numpy()
    x, y = rec[["ix", "iy"]].to_numpy(dtype=int).T
    grid_x = regions.x[x]
    energy_band = np.digitize(energy, [1000.0, 10000.0])
    in_panel = regions.on_panel[x, y]
    local = [[], []]
    for i in indices:
        delta = i - date
        dist = grid_x - faces[i]
        past = (delta >= FEATURE_LAG_DAYS) & (delta <= 30) & in_panel
        near3 = np.digitize(np.abs(dist), [50, 125, 250])
        for zone in (0, 1):
            sign = dist > 0 if zone == 0 else dist <= 0
            selected = past & sign
            recent, farther = selected & (delta <= 8), selected & (delta > 8)
            compact = selected & (near3 == 0) & (energy_band < 2)
            cd = selected & (energy_band == 2)
            rate = [(recent & (energy_band <= 1)).sum() / 7, (farther & (energy_band <= 1)).sum() / 22]
            features = [float(np.log1p(rate[0]) - np.log1p(rate[1])),
                        float((compact & (delta <= 8)).sum() / (1 + (recent & (energy_band < 2)).sum())),
                        float(np.log1p(cd.sum()))]
            for days in (4, 8, 17):
                before = selected & (delta <= days)
                encoded = near3[before] * 3 + energy_band[before]
                features.extend(np.log1p(np.bincount(encoded, minlength=12)))
            local[zone].append(features)
    return [np.asarray(group) for group in local]


def states(ids, y):
    diff = ids[:, None] - ids
    prior = (diff >= 2) & (diff <= 8)
    return (prior @ (y[:, :2] > 0).astype(int)) > 0


def calibration(predicted, truth, prefix):
    fixed = np.clip(predicted, 1e-7, 1 - 1e-7)
    known = fixed[prefix].mean()
    actual = (truth[prefix].sum() + 10 * known) / (len(prefix) + 10)
    return expit(logit(fixed) + logit(actual) - logit(known))


def eval_candidates(design, train, prefix, state, y, anchor):
    y = np.asarray(y, dtype=int)
    prediction = {"e20": anchor["e20"], "route3": anchor["route3"], "history": anchor["history"],
                  "static": anchor["static"]}
    probability = (y[train].sum() + 1) / (len(train) + 2)
    prediction["train_prior"] = np.broadcast_to(probability, y.shape)
    for name, raw in design.items():
        standardized = old.scaled(raw, train)
        variants = {"ridge": standardized, "state": np.column_stack((standardized, standardized[:, 1:] * state[:, None]))}
        for mode, inputs in variants.items():
            for strength in (8.0, 32.0, 120.0):
                beta = fit_logistic(inputs[train], y[train], np.ones(len(train)), strength)
                p = expit(inputs @ beta)
                prediction[f"{mode}.{name}.r{strength:g}"] = p
        if name != "state_only":
            for leaves in (3, 7):
                estimator = HistGradientBoostingClassifier(max_iter=55, learning_rate=0.06, max_leaf_nodes=leaves,
                                                           min_samples_leaf=25, l2_regularization=4,
                                                           early_stopping=False)
                estimator.fit(standardized[train, 1:], y[train])
                prediction[f"tree.{name}.leaves{leaves}"] = estimator.predict_proba(standardized[:, 1:])[:, 1]
    additional = {}
    for name, pred in list(prediction.items()):
        if name not in anchor and name != "train_prior":
            sealed = calibration(pred, y, prefix)
            additional[f"{name}.cal"] = sealed
            for base in ("e20", "history"):
                additional[f"{name}.blend.{base}"] = 0.5 * sealed + 0.5 * anchor[base]
    prediction.update(additional)
    return prediction


def score(y, p):
    if not len(y):
        raise ValueError("No rows for score")
    order = np.argsort(-p, kind="stable")
    k = int(np.ceil(0.20 * len(y)))
    rank = rankdata(p)
    n = int(y.sum())
    auc = (rank[y].sum() - n * (n + 1) / 2) / (n * (len(p) - n)) if 0 < n < len(p) else None
    safe = np.clip(p, 1e-10, 1 - 1e-10)
    return {"daily_brier": ((p - y)**2).mean(), "binary_nll": -np.where(y, np.log(safe), np.log1p(-safe)).mean(),
            "auc": auc, "budget_days": k, "budget_hits": int(y[order[:k]].sum()), "positive": n, "days": len(y)}


def intervals(dates, y, before, after):
    blocks = old.paired_blocks(dates)
    delta = (after - y)**2 - (before - y)**2
    bounds = {name: old.bootstrap_interval(delta, sample) for name, sample in blocks.items()}
    return {"brier_delta": delta.mean(), "low_14d": bounds["14d"][0], "high_14d": bounds["14d"][1],
            "low_month": bounds["month"][0], "high_month": bounds["month"][1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("lock", "evaluate"), required=True)
    args = parser.parse_args()
    locking = args.stage == "lock"
    out = HERE / "onset_outputs"
    out.mkdir(exist_ok=True)
    lock = out / "selection.json"
    if locking and lock.exists():
        raise FileExistsError(lock)
    vsrc = BASE / "shared/validation_marginals.npz"
    files = [Path(__file__), HERE / "protocol_onset.json", HERE / "analog_gate.py", vsrc, Path(old.__file__)]
    hashes = {f.name: old.sha(f) for f in files}
    if not locking:
        chosen = json.loads(lock.read_text(encoding="utf-8"))
        if chosen["source_hashes"] != hashes:
            raise ValueError("Frozen input mismatch")

    sites, region, all_day, (tr, va, ev), mu, face, count, rec = old.calendar_data()
    ids = np.r_[tr, va] if locking else np.r_[tr, va, ev]
    training = np.arange(len(tr))
    prior = np.arange(len(tr), len(tr) + PRIOR_PREFIX)
    select = np.arange(len(tr) + PRIOR_PREFIX, len(tr) + len(va))
    select = select[ids[select] - ids[prior[-1]] >= 2]
    scored = select if locking else np.arange(len(tr) + len(va), len(ids))
    validated = np.arange(len(tr), len(tr) + len(va))
    actual = count[ids]
    recent = states(ids, actual)
    historical, _ = old.known_features(ids, sites, region, face, rec, old.normalize(count[tr].sum(0) + 1))
    a0, a1 = old.from_npz(vsrc, all_day[va], face[va], region)
    ref = historical["cd_current_45d_p8"].copy()
    e20 = ref.copy()
    ref[validated], e20[validated] = a0, a1
    if not locking:
        ref[scored], e20[scored] = old.historic_archive(all_day[ev], count[ev], mu[ev])
    history = 0.5 * historical["cd_current_45d_p8"] + 0.5 * e20
    baseline = {"route3": ref, "e20": e20, "static": historical["static"], "history": history}
    feature_group = asof_state(ids, sites, region, face, rec, 2)
    local = local_features(ids, sites, region, face, rec)
    rows, differences, daily = [], [], []
    selection = {}
    for j, zone in enumerate(old.ZONES[:2]):
        truth = actual[:, j] > 0
        local_state = recent[:, j].astype(int)
        state = np.column_stack((local_state, np.log1p(np.maximum(sites.mining[ids, 0], 0))))
        design = {"state_only": state,
                  "near_face": np.column_stack((state, feature_group["progress"], local[j])),
                  "broad": np.column_stack((state, feature_group["joint"]))}
        references = {key: -np.expm1(-spatial[:, j] * mu[ids]) for key, spatial in baseline.items()}
        fits = eval_candidates(design, training, prior, local_state, truth, references)
        if locking:
            summary = []
            for name, estimate in fits.items():
                stats = score(truth[scored], estimate[scored])
                stats.update(name=name, zone=zone)
                summary.append(stats)
            frame = pd.DataFrame(summary)
            rows.extend(summary)
            fitted = frame[~frame.name.isin((*references, "train_prior"))]
            selection[zone] = {"brier": fitted.sort_values("daily_brier", kind="stable").name.iloc[0],
                               "budget": fitted.sort_values(["budget_hits", "daily_brier"], ascending=[False, True],
                                                            kind="stable").name.iloc[0]}
            continue

        policies = {name: fits[name] for name in (*references, "train_prior")}
        policies.update({key: fits[name] for key, name in chosen["selection"][zone].items()})
        for name, estimate in policies.items():
            decision = estimate[scored]
            for state_name, mask in (
                    ("all", np.full(len(scored), True)), ("quiet", ~recent[scored, j]), ("active", recent[scored, j])):
                summary = score(truth[scored][mask], decision[mask])
                summary.update(model=name, zone=zone, prior_state=state_name)
                rows.append(summary)
                if name in ("brier", "budget"):
                    for base in ("e20", "history", "static"):
                        paired = intervals(all_day[ids[scored]][mask], truth[scored][mask],
                                           fits[base][scored][mask], decision[mask])
                        paired.update(model=name, zone=zone, base=base, prior_state=state_name)
                        differences.append(paired)
            for i, t in enumerate(scored):
                daily.append({"model": name, "date": all_day[ids[t]], "zone": zone, "recently_active": bool(recent[t, j]),
                              "positive": int(truth[t]), "p_positive": estimate[t]})

    if locking:
        pd.DataFrame(rows).to_csv(out / "validation_scores.csv", index=False)
        locked = {"source_hashes": hashes, "selection": selection, "calibration_days": len(prior),
                  "validation_days": len(select), "validation_positives": (actual[scored, :2] > 0).sum(axis=0).tolist()}
        old.write_json(lock, locked)
        print(json.dumps(locked, indent=2))
    else:
        results = pd.DataFrame(rows)
        results.to_csv(out / "evaluation_scores.csv", index=False)
        pd.DataFrame(differences).to_csv(out / "evaluation_paired.csv", index=False)
        pd.DataFrame(daily).to_csv(out / "evaluation_daily.csv", index=False)
        print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
