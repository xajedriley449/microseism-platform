"""Causal analog-based regional and selective occurrence-gate experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "regions"))
import regional_calibration as old
from front_refit import operational

ZONES = old.ZONES
N_ZONES = len(ZONES)
OFFSETS = (1, 2)
LIMITS = (0.45, 2.35)


def asof_state(indices, site, regions, faces, records, lag):
    """Use actual voxel sides relative to the known issue-time face."""
    age_all = records.day.to_numpy()
    ix, iy = records[["ix", "iy"]].to_numpy(dtype=int).T
    energy = records.energy.to_numpy()
    x = regions.x[ix]
    kinds = np.digitize(energy, [1000.0, 10_000.0])
    result = {"progress": [], "activity": [], "joint": []}
    for i in indices:
        age = i - age_all
        usable = (age >= lag) & (age <= 45)
        xi, yi, e = ix[usable], iy[usable], kinds[usable]
        here = faces[i]
        labels = regions.labels(here)[xi, yi]
        near = np.abs(x[usable] - here) <= 125.0
        seq = age[usable]
        observables = []
        for upper in (6, 21, 45):
            when = seq <= upper
            full = np.bincount(labels[when] * 3 + e[when], minlength=N_ZONES * 3).reshape((N_ZONES, 3))
            local = np.bincount(labels[when & near] * 3 + e[when & near], minlength=N_ZONES * 3).reshape((N_ZONES, 3))
            # Neighbor and outside-near data have different support; local features only represent the panel.
            blocks = np.r_[full[:2].ravel(), local[:2].ravel()]
            observables.extend(np.log1p(blocks))
        advances = np.log1p(np.maximum(site.mining[i], 0))
        prior_face = faces[max(0, i - 12)]
        change = np.log1p(max(0, here - prior_face)) if np.isfinite(prior_face) else np.nan
        progress = np.r_[here, advances, change]
        result["progress"].append(progress)
        result["activity"].append(observables)
        result["joint"].append(np.r_[progress, observables])
    return {name: np.asarray(series) for name, series in result.items()}


def locally_weighted_states(x, timeline, history, scale, horizon):
    x_sq = (x * x).mean(axis=1)
    dist = np.maximum(x_sq[:, None] + x_sq[None, :] - 2 * (x @ x.T) / x.shape[1], 0)
    delta = timeline[:, None] - timeline
    effective = (delta >= 2) & history[None, :]
    log_w = -dist / (2 * scale**2)
    if horizon is not None:
        log_w -= np.log(2) * np.maximum(delta, 2) / horizon
    weight = np.where(effective, np.exp(np.maximum(log_w, -700)), 0.0)
    return weight


def mad_gate(analog, reference_history, prefix, timeline):
    """Tilt only when local analog occurrence differs from its causal running reference."""
    age = timeline[:, None] - timeline
    sample = (age >= 2) & (age <= 60) & reference_history[None, :]
    count = sample.sum(axis=1)[:, None]
    background = (sample @ analog + 8 * prefix) / (count + 8)
    signal = np.log(np.clip(analog, 1e-5, 1)) - np.log(np.clip(background, 1e-5, 1))
    return np.clip(signal, -1.50, 1.50)


def name_family(candidate):
    return candidate.split(".")[0]


def build_estimators(site, region, faces, records, absolute_indices, y, total, anchors, fit, geometry_val, rows):
    """Train representations on train and update estimates only using outcomes at least two days old."""
    family = {name: value[rows] for name, value in anchors.items()}
    average = (y[fit].sum(axis=0) + 1) / (len(fit) + 1)
    occurrence_rate = ((y[fit] > 0).sum(axis=0) + 1) / (len(fit) + 2)
    valid = np.ones(len(absolute_indices), dtype=bool)
    exposed = np.arange(len(absolute_indices)) >= geometry_val[0]
    # Exposed-date maps are available in the old archives. Prior training ratios are unavailable.
    for lag in OFFSETS:
        feature = asof_state(absolute_indices, site, region, faces, records, lag)
        for scope, x in feature.items():
            norm = old.scaled(x, fit)[:, 1:]
            for bandwidth in (0.6, 1.4):
                for horizon in (30, 120, None):
                    suffix = f"{scope}.D{lag}.b{bandwidth:g}.T{horizon or 'all'}"
                    state = locally_weighted_states(norm, absolute_indices, valid, bandwidth, horizon)
                    past_d = state.sum(axis=1)[:, None]
                    for strength in (10, 35):
                        together = f"{suffix}.p{strength}"
                        mean = (state @ y + strength * average) / (past_d + strength)
                        event_probability = (state @ (y > 0) + strength * occurrence_rate) / (past_d + strength)
                        projected = old.normalize(mean[rows])
                        signal = mad_gate(event_probability, exposed, occurrence_rate, absolute_indices)[rows]
                        for anchor in ("e20", "history"):
                            previous = anchors[anchor]
                            for mix in (0.25, 0.5, 0.75, 1):
                                family[f"analog.{together}.{anchor}.w{mix:g}"] = (1 - mix) * previous[rows] + mix * projected
                            for factor in (0.45, 0.9):
                                selected = signal.copy()
                                selected[:, 2:] = 0
                                family[f"gate.{together}.{anchor}.x{factor:g}"] = old.normalize(
                                    previous[rows] * np.exp(factor * selected))
                    recent_p = state[rows] * exposed
                    for anchor in ("e20", "history"):
                        previous = anchors[anchor]
                        exposure = recent_p @ (previous * total[:, None])
                        actual_past = recent_p @ y
                        for strength in (3, 9, 25):
                            bias = np.clip((strength + actual_past) / (strength + exposure), *LIMITS)
                            family[f"residual.{suffix}.{anchor}.p{strength}"] = old.normalize(previous[rows] * bias)
    for name, probs in family.items():
        if not np.isfinite(probs).all() or not (probs > 0).all() or not np.allclose(probs.sum(axis=1), 1):
            raise ValueError(f"Invalid probability field for {name}")
    return family


def validation_table(options, actual, total):
    y = actual
    all_scores = []
    masks = [(i, y[:, i] > 0) for i in range(2)]
    ref = options["e20"] * total[:, None]
    ref_ae = np.abs(y - ref)
    benchmark = np.array([[ref_ae[mask, i].mean(), ref_ae[~mask, i].mean()] for i, mask in masks]).ravel()
    baseline_nll = old.poisson_nll(y, ref).sum(axis=1).mean()
    for name, share in options.items():
        mean = share * total[:, None]
        absolute = np.abs(y - mean)
        groups = np.array([[absolute[mask, i].mean(), absolute[~mask, i].mean()] for i, mask in masks]).ravel()
        offsets = groups - benchmark
        relative = offsets / benchmark
        nll = old.poisson_nll(y, mean).sum(axis=1).mean()
        all_scores.append({
            "method": name, "family": name_family(name), "joint_nll": nll, "delta_nll": nll - baseline_nll,
            "conditional_nll": float((-y * np.log(share)).sum() / y.sum()),
            "front_pos_delta": offsets[0], "front_zero_delta": offsets[1],
            "back_pos_delta": offsets[2], "back_zero_delta": offsets[3],
            "front_regret": relative[:2].max(), "back_regret": relative[2:].max(),
            "max_regret": relative.max(),
            "pareto_all": bool(np.all(offsets <= 1e-9) and nll <= baseline_nll),
            "pareto_front": bool(np.all(offsets[:2] < 0) and nll <= baseline_nll),
            "pareto_back": bool(np.all(offsets[2:] < 0) and nll <= baseline_nll),
        })
    return pd.DataFrame(all_scores).sort_values("joint_nll", kind="stable", ignore_index=True)


def select(scores):
    families = ("analog", "gate", "residual")
    fitted = scores[scores.family.isin(families)]
    subset = fitted[fitted.delta_nll <= 0]
    if subset.empty:
        subset = fitted
    return {
        "overall": fitted.method.iloc[0],
        "by_family": fitted.drop_duplicates("family").set_index("family").method.to_dict(),
        "D2_only": fitted[fitted.method.str.contains("D2", regex=False)].method.iloc[0],
        "front_balance": subset.sort_values(["front_regret", "joint_nll"]).method.iloc[0],
        "back_balance": subset.sort_values(["back_regret", "joint_nll"]).method.iloc[0],
        "all_balance": subset.sort_values(["max_regret", "joint_nll"]).method.iloc[0],
        "front_passing": int(fitted.pareto_front.sum()), "back_passing": int(fitted.pareto_back.sum()),
        "all_passing": int(fitted.pareto_all.sum()), "validation_methods": len(fitted),
    }


def extra_paired(dates, actual, models, compare_to):
    paired = old.paired_blocks(dates)
    out = []
    for base in compare_to:
        means = models[base][0]
        l0 = old.poisson_nll(actual, means).sum(axis=1)
        for model, (mean, _) in models.items():
            if model == base:
                continue
            delta = old.poisson_nll(actual, mean).sum(axis=1) - l0
            ranges = {key: old.bootstrap_interval(delta, value) for key, value in paired.items()}
            out.append({"base": base, "model": model, "delta": delta.mean(), "min_14d": ranges["14d"][0],
                        "max_14d": ranges["14d"][1], "min_month": ranges["month"][0], "max_month": ranges["month"][1]})
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("lock", "evaluate"), required=True)
    args = parser.parse_args()
    lock_stage = args.stage == "lock"
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    lock = out / "selection.json"
    validation = BASE / "shared/validation_marginals.npz"
    if lock_stage and lock.exists():
        raise FileExistsError(lock)
    files = [Path(__file__), HERE / "protocol.json", validation, Path(old.__file__)]
    frozen_input = {item.name: old.sha(item) for item in files}
    if not lock_stage:
        winners = json.loads(lock.read_text(encoding="utf-8"))
        if winners["source_hashes"] != frozen_input:
            raise ValueError("Lock and inputs disagree")
    site, region, dates, (train, val, test), all_mean, face, actual, records = old.calendar_data()
    indices = np.r_[train, val] if lock_stage else np.r_[train, val, test]
    training = np.arange(len(train))
    validated = np.arange(len(train), len(train) + len(val))
    scored = validated if lock_stage else np.arange(len(train) + len(val), len(indices))
    score_indices = indices[scored]
    pred_ref, pred_e20 = old.from_npz(validation, dates[val], face[val], region)
    raw_history, _ = old.known_features(indices, site, region, face, records,
                                            old.normalize(actual[train].sum(axis=0) + 1))
    assert "cd_current_45d_p8" in raw_history
    reference = raw_history["cd_current_45d_p8"].copy()
    corrected = reference.copy()
    reference[validated], corrected[validated] = pred_ref, pred_e20
    if not lock_stage:
        reference[scored], corrected[scored] = old.historic_archive(dates[test], actual[test], all_mean[test])
    history = 0.5 * raw_history["cd_current_45d_p8"] + 0.5 * corrected
    anchors = {"route3": reference, "e20": corrected, "static": raw_history["static"], "history": history}
    arrangements = build_estimators(site, region, face, records, indices, actual[indices], all_mean[indices], anchors, training,
                                    validated, scored)
    count = actual[score_indices]
    total = all_mean[score_indices]
    if lock_stage:
        table = validation_table(arrangements, count, total)
        table.to_csv(out / "validation_scores.csv", index=False)
        chosen = select(table)
        chosen.update(source_hashes=frozen_input, n_train=len(training), n_val=len(val), n_val_events=int(count.sum()))
        old.write_json(lock, chosen)
        print(json.dumps(chosen, indent=2), flush=True)
        return

    selection = {key: winners[key] for key in ("overall", "D2_only", "front_balance", "back_balance", "all_balance")}
    selection.update({f"family_{key}": value for key, value in winners["by_family"].items()})
    models = {key: (arrangements[key] * total[:, None], arrangements[key]) for key in anchors}
    models.update({key: (arrangements[method] * total[:, None], arrangements[method]) for key, method in selection.items()})
    summary, paired = old.compare(dates[score_indices], count, models)
    summary.to_csv(out / "evaluation_scores.csv", index=False)
    paired.to_csv(out / "evaluation_paired.csv", index=False)
    extra_paired(dates[score_indices], count, models, ("history",)).to_csv(out / "evaluation_vs_history.csv", index=False)
    operational(dates[score_indices], count, models).to_csv(out / "evaluation_day_budget.csv", index=False)
    ledger = [
        {"model": key, "date": dates[d], "region": zone, "share": p[i, j], "mean": ex[i, j], "count": count[i, j]}
        for key, (ex, p) in models.items() for i, d in enumerate(score_indices) for j, zone in enumerate(ZONES)
    ]
    pd.DataFrame(ledger).to_csv(out / "evaluation_daily.csv", index=False)
    details = summary[summary.region.isin(("all", "front", "back"))][
        ["model", "region", "sum_expected", "poisson_nll", "positive_mae", "zero_mae", "occurrence_brier"]]
    print(details.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
