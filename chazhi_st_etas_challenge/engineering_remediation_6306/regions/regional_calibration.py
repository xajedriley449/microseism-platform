"""Fit regional 6306 count remediations before a fixed, retrospective replay."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PROJECT = PARENT.parent
WORKSPACE = PROJECT.parent
REPLAY = PROJECT / "regional_replay_6306"
V5 = WORKSPACE / "chazhi_st_event_process/results/v5_end_to_end"
COHORT = WORKSPACE / "chazhi_st_event_process/results/v3_marked_process/6306/cohort.csv"
sys.path[:0] = [str(REPLAY), str(V5)]
from replay_regions import Regions, ZONES, MINING, archive, replay
from score_regions import block_resamples, bootstrap_interval, poisson_nll
from fit_rates import load_fit

SUPPORT = {"train": (421, 412), "validation": (119, 33), "evaluation": (254, 137)}
GROUPS = len(ZONES)
SEED = 630624
DR = 20_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def calendar_data():
    site = replay.frozen_replay.load_site("6306")
    regions = Regions(*site.edges[:2])
    days = np.asarray([datetime.isoformat() for datetime in site.dates])
    cohort = pd.read_csv(COHORT).set_index("date", verify_integrity=True).reindex(days)
    strict = cohort.eligible.eq(1) & cohort.d2_face_observed.eq(1)
    train, val, test = [np.flatnonzero(strict & cohort.split.eq(split)) for split in SUPPORT]
    rates, _, _ = load_fit(site)
    face_day = pd.read_csv(MINING).loc[lambda s: s.chainage_status.eq("reported_valid")].set_index(
        "source_day", verify_integrity=True)["face_u_m"]
    faces = face_day.reindex([(day - timedelta(days=2)).isoformat() for day in site.dates]).to_numpy()
    zone_count = np.zeros((len(days), GROUPS), dtype=int)
    ix, iy = site.voxels[:, :2].T
    event_dates = site.times.astype(int)
    actual_labels = np.full(len(ix), -1, dtype=int)
    event_is_in_scope = strict.to_numpy()[event_dates]
    for i in np.flatnonzero(strict):
        events = event_dates == i
        actual_labels[events] = regions.labels(faces[i])[ix[events], iy[events]]
        target_events = events & (site.energy_j >= 10000)
        np.testing.assert_equal(target_events.sum(), cohort.n_cd.iloc[i])
        zone_count[i] = np.bincount(actual_labels[target_events], minlength=GROUPS)
    for (split, support), idx in zip(SUPPORT.items(), (train, val, test), strict=True):
        if (len(idx), zone_count[idx].sum()) != support or not np.isfinite(faces[idx]).all():
            raise ValueError(f"Wrong support for {split}")
    np.testing.assert_array_equal(zone_count[train].sum(axis=0), [78, 227, 96, 11])
    known_face = faces[event_dates]
    is_train = np.isin(event_dates, train)
    rec = pd.DataFrame({"day": event_dates[event_is_in_scope], "ix": ix[event_is_in_scope],
                        "iy": iy[event_is_in_scope], "energy": site.energy_j[event_is_in_scope],
                        "label": actual_labels[event_is_in_scope], "train": is_train[event_is_in_scope],
                        "face": known_face[event_is_in_scope]})
    return site, regions, days, (train, val, test), rates["selected"], faces, zone_count, rec


def counts_by_zone(labels, weights=None):
    return np.bincount(labels, weights=weights, minlength=GROUPS)


def normalize(vector):
    return vector / vector.sum(axis=-1, keepdims=True)


def known_features(indices, site, regions, faces, records, static):
    """Each rolling row sees only labels dated at or before D-2."""
    history_cd = {}
    history_ab = {}
    geo_cd, geo_ab = [], []
    lag_advance = []
    short_ab, short_cd = [], []
    labels_at_time = records.label.to_numpy()
    event_days = records.day.to_numpy()
    event_xy = records[["ix", "iy"]].to_numpy().T
    event_faces = records.face.to_numpy()
    is_cd = records.energy.to_numpy() >= 10000
    is_train = records.train.to_numpy()
    for key in [(mode, hl) for mode in ("current", "old") for hl in (14, 45, 120, 270)] + [
            ("phase", b) for b in (75, 200)]:
        history_cd[key] = []
    for key in (30, 90):
        history_ab[key] = []
    for i in indices:
        labels_now = regions.labels(faces[i])[tuple(event_xy)]
        geo_cd.append(normalize(counts_by_zone(labels_now[is_train & is_cd]) + 1))
        geo_ab.append(normalize(counts_by_zone(labels_now[is_train & ~is_cd]) + 1))
        age = i - event_days
        supports = (age >= 2) & (age <= 1000)  # oldest contribution otherwise immaterial
        cd = supports & is_cd
        ab = supports & ~is_cd
        for hl in (14, 45, 120, 270):
            weight = np.exp(-np.log(2.0) * age[cd] / hl)
            history_cd[("current", hl)].append(counts_by_zone(labels_now[cd], weight))
            history_cd[("old", hl)].append(counts_by_zone(labels_at_time[cd], weight))
        for bw in (75, 200):
            phase = (faces[i] - event_faces[cd]) / bw
            weight = np.exp(-np.log(2.0) * age[cd] / 120 - 0.5 * phase**2)
            history_cd[("phase", bw)].append(counts_by_zone(labels_now[cd], weight))
        for hl in (30, 90):
            weight = np.exp(-np.log(2.0) * age[ab] / hl)
            history_ab[hl].append(counts_by_zone(labels_now[ab], weight))
        short_ab.append(counts_by_zone(labels_now[ab & (age <= 14)]))
        short_cd.append(counts_by_zone(labels_now[cd & (age <= 14)]))
        lag_advance.append(site.mining[i, :])
    share_arrays = {"static": np.broadcast_to(static, (len(indices), GROUPS)),
                    "geometry_fixed": np.asarray(geo_cd)}
    for (mode, window), series in history_cd.items():
        prior = share_arrays["static" if mode == "old" else "geometry_fixed"]
        for strength in (8, 24):
            share_arrays[f"cd_{mode}_{window}d_p{strength}"] = normalize(np.asarray(series) + strength * prior)
    geo_ab = np.asarray(geo_ab)
    for window, series in history_ab.items():
        posterior = normalize(np.asarray(series) + 1)
        for stabilizer in (0.25, 0.5):
            share = ((1 - stabilizer) * posterior + stabilizer * geo_ab) * share_arrays["geometry_fixed"] / geo_ab
            share_arrays[f"ab_transfer_{window}d_s{stabilizer}"] = normalize(share)
    geometry = faces[indices, None]
    recent = np.column_stack((geometry, np.log1p(np.maximum(lag_advance, 0)),
                             np.log1p(short_ab), np.log1p(short_cd)))
    return share_arrays, {"geometry": geometry, "history": recent}


def scaled(x, train_rows):
    center = np.nanmedian(x[train_rows], axis=0)
    center = np.nan_to_num(center)
    filled = np.where(np.isfinite(x), x, center)
    scale = filled[train_rows].std(axis=0)
    z = (filled - center) / np.where(scale > 1e-9, scale, 1)
    return np.column_stack((np.ones(len(z)), np.clip(z, -3, 3)))


def fit_multinomial(x, y, ridge):
    """Center the prior and shrink slopes while leaving the intercept free."""
    penalty = np.r_[0.0, np.full(x.shape[1] - 1, float(ridge))][:, None]

    def loss_grad(flat):
        coeff = flat.reshape(x.shape[1], GROUPS)
        logits = x @ coeff
        loss = (-y * (logits - logsumexp(logits, axis=1, keepdims=True))).sum()
        grad = x.T @ (softmax(logits, axis=1) * y.sum(axis=1, keepdims=True) - y)
        return float(loss + 0.5 * (penalty * coeff**2).sum()), (grad + penalty * coeff).ravel()

    result = minimize(loss_grad, np.zeros(x.shape[1] * GROUPS), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-11, "maxiter": 500})
    if not result.success:
        raise ValueError(f"Multinomial solver failed: {result.message}")
    return result.x.reshape(x.shape[1], GROUPS)


def fit_poisson(x, y, ridge):
    penalty = np.r_[0.0, np.full(x.shape[1] - 1, float(ridge))]

    def loss_grad(beta):
        eta = x @ beta
        mean = np.exp(np.clip(eta, -35, 20))
        return float((mean - y * eta).sum() + 0.5 * np.dot(penalty, beta**2)), x.T @ (mean - y) + penalty * beta

    result = minimize(loss_grad, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-11, "maxiter": 500})
    if not result.success:
        raise ValueError(f"Poisson solver failed: {result.message}")
    return result.x


def rate_candidates(mu, observed, indices, support):
    """Gamma-Poisson causal total-rate multiplier, using post-training verified history."""
    candidates = {"frozen_route3": mu[indices]}
    ages = indices[:, None] - support[None, :]
    for half_life in (14, 28, 56, 112):
        weight = np.exp(-np.log(2.0) * np.maximum(ages, 2) / half_life) * (ages >= 2)
        total_n = weight @ observed[support]
        total_mu = weight @ mu[support]
        for strength in (6, 12, 24):
            factor = np.clip((strength + total_n) / (strength + total_mu), 0.5, 2.0)
            candidates[f"route3_gamma_{half_life}d_p{strength}"] = mu[indices] * factor
    return candidates


def family(name):
    if name in ("route3", "e20"):
        return "archived_maps"
    if name.startswith(("static", "geometry_fixed")):
        return "fixed"
    if name.startswith("cd_current"):
        return "current_mask_history"
    if name.startswith("cd_old"):
        return "old_mask_history"
    if name.startswith("cd_phase"):
        return "phase_history"
    if name.startswith("ab_transfer"):
        return "lower_band_history"
    if name.startswith("ridge"):
        return "ridge_multinomial"
    raise ValueError(name)


def calibrated_candidates(features, rows, train_rows, y, ref, corrected, share_arrays):
    result = {"route3": ref, "e20": corrected}
    candidate_arrays = dict(share_arrays)
    for key, covars in features.items():
        design = scaled(covars, train_rows)
        for ridge in (8, 32, 128):
            params = fit_multinomial(design[train_rows], y[train_rows], ridge)
            candidate_arrays[f"ridge_{key}_r{ridge}"] = softmax(design @ params, axis=1)
    for name, array in candidate_arrays.items():
        for mixing in (1.0, 0.75, 0.5):
            suffix = "" if mixing == 1.0 else f"_mix_e20_{mixing:g}"
            result[name + suffix] = mixing * array[rows] + (1 - mixing) * corrected
    for item in result.values():
        if (item <= 0).any():
            raise ValueError("A regional candidate has a zero or negative share")
        np.testing.assert_allclose(item.sum(axis=1), 1, atol=1e-8, rtol=0)
    return result


def from_npz(path, dates, faces, regions):
    with np.load(path) as data:
        np.testing.assert_array_equal(data["dates"], dates)
        np.testing.assert_allclose(data["face_x"], faces, atol=1e-4, rtol=0)
        np.testing.assert_array_equal(data["x_edges"], regions.x_edges)
        np.testing.assert_array_equal(data["y_edges"], regions.y_edges)
        shares = [[], []]
        for i, face in enumerate(faces):
            mask = regions.labels(face).ravel()
            np.testing.assert_array_equal(mask, regions.labels(data["face_x"][i]).ravel())
            for bucket, key in zip(shares, ("reference_xy", "corrected_xy"), strict=True):
                bucket.append(counts_by_zone(mask, data[key][i].ravel()))
    return [normalize(np.asarray(series)) for series in shares]


def historic_archive(dates, obs, mu):
    daily = pd.read_csv(REPLAY / "results/daily_regions.csv")
    def from_table(column):
        wide = daily.pivot(index="date", columns="zone", values=column)
        np.testing.assert_array_equal(wide.index, dates)
        return wide.loc[:, ZONES].to_numpy()

    np.testing.assert_array_equal(from_table("observed"), obs)
    np.testing.assert_allclose(from_table("mu_common"), mu[:, None] + np.zeros_like(obs), atol=1e-8, rtol=1e-8)
    return from_table("p_reference"), from_table("p_corrected")


def ranking(shares, counts, mu):
    score = []
    for name, share in shares.items():
        nll = poisson_nll(counts, share * mu[:, None]).sum(axis=1).mean()
        score.append({"model": name, "family": family(name), "validation_nll": nll,
                      "validation_conditional_nll": float((-counts * np.log(share)).sum() / counts.sum())})
    return pd.DataFrame(score).sort_values("validation_nll", kind="stable", ignore_index=True)


def total_ranking(rates, counts):
    return pd.DataFrame([{"model": name, "validation_nll": poisson_nll(counts, rate).mean(),
                          "validation_total": rate.sum()} for name, rate in rates.items()]
                        ).sort_values("validation_nll", kind="stable", ignore_index=True)


def paired_blocks(dates, mask=None):
    days = [date.fromisoformat(value) for value in dates]
    partitions = {"14d": np.asarray([(value - days[0]).days // 14 for value in days]),
                  "month": np.asarray([value.year * 12 + value.month for value in days])}
    rng = np.random.default_rng(SEED)
    return {k: block_resamples(v if mask is None else v[mask], DR, rng) for k, v in partitions.items()}


def compare(dates, y, models):
    blocks = paired_blocks(dates)
    summaries, contrasts = [], []
    loss_map, ae_map, brier_map = {}, {}, {}
    for name, (means, probs) in models.items():
        error = means - y
        loss = poisson_nll(y, means)
        abs_error = np.abs(error)
        brier = (-np.expm1(-means) - (y > 0)) ** 2
        loss_map[name], ae_map[name], brier_map[name] = loss, abs_error, brier
        for zone in ("all", *ZONES):
            i = ZONES.index(zone) if zone != "all" else slice(None)
            positive, zero = y[:, i] > 0, y[:, i] == 0
            output = {"model": name, "region": zone, "events": int(y[:, i].sum()),
                      "mean_expected": means[:, i].sum() / len(y), "sum_expected": means[:, i].sum(),
                      "sum_error": error[:, i].sum(), "poisson_nll": loss[:, i].sum() / len(y),
                      "conditional_nll_contrib": float((-y[:, i] * np.log(probs[:, i])).sum() / y.sum()),
                      "mean_abs_error": abs_error[:, i].sum() / len(y),
                      "positive_days": int(positive.sum()), "zero_days": int(zero.sum()),
                      "positive_mae": abs_error[:, i][positive].mean() if positive.any() else None,
                      "zero_mae": abs_error[:, i][zero].mean() if zero.any() else None,
                      "occurrence_brier": brier[:, i].mean()}
            if zone == "all":
                output.update(positive_days=None, zero_days=None, positive_mae=None, zero_mae=None,
                              occurrence_brier=None)
            summaries.append(output)

    def contrast(focus, base, zone, metric, difference, mask=None):
        relevant = difference if mask is None else difference[mask]
        indices = blocks if mask is None else paired_blocks(dates, mask)
        intervals = {name: bootstrap_interval(relevant, block) for name, block in indices.items()}
        contrasts.append({"model": focus, "base": base, "region": zone, "metric": metric,
                          "days": len(relevant), "delta": relevant.mean(),
                          "low_14d": intervals["14d"][0], "high_14d": intervals["14d"][1],
                          "low_month": intervals["month"][0], "high_month": intervals["month"][1]})

    for focus in models:
        for base in ("route3", "e20", "static"):
            if focus == base:
                continue
            loss = loss_map[focus] - loss_map[base]
            ae = ae_map[focus] - ae_map[base]
            brier = brier_map[focus] - brier_map[base]
            contrast(focus, base, "all", "joint_nll", loss.sum(axis=1))
            contrast(focus, base, "all", "sum_abs_errors", ae.sum(axis=1))
            for i, zone in enumerate(ZONES):
                contrast(focus, base, zone, "nll", loss[:, i])
                contrast(focus, base, zone, "mae", ae[:, i])
                if zone in ("front", "back"):
                    contrast(focus, base, zone, "occurrence_brier", brier[:, i])
                    contrast(focus, base, zone, "mae_positive", ae[:, i], y[:, i] > 0)
                    contrast(focus, base, zone, "mae_zero", ae[:, i], y[:, i] == 0)
    return pd.DataFrame(summaries), pd.DataFrame(contrasts)


def finer_replay(dates, models, actual, shares):
    _count, events = archive()
    events = events.merge(pd.read_csv(REPLAY / "results/event_assignments.csv"),
                          on=["date", "event_id"], validate="one_to_one")
    indices = pd.Index(dates).get_indexer(events.date)
    zones = pd.Index(ZONES).get_indexer(events.voxel_zone)
    assert len(events) == actual.sum() and (indices >= 0).all() and (zones >= 0).all()
    observed_rebuilt = np.zeros_like(actual)
    np.add.at(observed_rebuilt, (indices, zones), 1)
    np.testing.assert_array_equal(observed_rebuilt, actual)
    e20, route = events.mass_nll_corrected.to_numpy(), events.mass_nll_reference.to_numpy()
    archived = shares["e20"][indices, zones]
    results = []
    for model, (_, probs) in models.items():
        after = e20 + np.log(archived) - np.log(probs[indices, zones])
        if model == "route3":
            after = route
        if model == "e20":
            np.testing.assert_allclose(after, e20, rtol=0, atol=1e-12)
        for baseline, before in (("route3", route), ("e20", e20)):
            # Divide by events per resample, not calendar days, preserving event weights.
            blocks = paired_blocks(events.date.to_numpy())
            delta = after - before
            intervals = {key: bootstrap_interval(delta, block) for key, block in blocks.items()}
            results.append({"model": model, "base": baseline, "events": len(after), "nll": after.mean(),
                            "delta": delta.mean(), "low_14d": intervals["14d"][0],
                            "high_14d": intervals["14d"][1], "low_month": intervals["month"][0],
                            "high_month": intervals["month"][1]})
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=("freeze", "evaluate"))
    p.add_argument("--validation", type=Path, default=PARENT / "shared/validation_marginals.npz")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = HERE / "protocol.json"
    lockfile = args.out / "selection_lock.json"
    if args.stage == "freeze" and lockfile.exists():
        raise FileExistsError(f"{lockfile} already exists")
    input_files = [Path(__file__), protocol, args.validation, MINING, COHORT]
    hashes = {item.name: sha(item) for item in input_files}
    site, regions, dates, (tr, va, ev), mu, faces, actual, rec = calendar_data()
    indices = np.r_[tr, va] if args.stage == "freeze" else np.r_[tr, va, ev]
    train_rows = np.arange(len(tr))
    if args.stage == "freeze":
        rows = np.arange(len(tr), len(tr) + len(va))
        score_rows = va
        ref, e20 = from_npz(args.validation, dates[va], faces[va], regions)
        support = va
    else:
        selected = json.loads(lockfile.read_text(encoding="utf-8"))
        if selected["input_sha256"] != hashes:
            raise ValueError("Inputs, protocol or code changed after validation freeze")
        rows = np.arange(len(tr) + len(va), len(indices))
        score_rows = ev
        ref, e20 = historic_archive(dates[ev], actual[ev], mu[ev])
        support = np.r_[va, ev]
    y = actual[indices]
    static = normalize(actual[tr].sum(axis=0) + 1)
    raw, features = known_features(indices, site, regions, faces, rec, static)
    if args.stage == "evaluate":
        support = np.r_[va, ev]
    candidates = calibrated_candidates(features, rows, train_rows, y, ref, e20, raw)
    daily_counts = actual.sum(axis=1)
    rates = rate_candidates(mu, daily_counts, score_rows, support)
    direct_design = scaled(features["history"], train_rows)
    direct = {}
    for ridge in (8, 32, 128):
        beta = fit_poisson(direct_design[train_rows], y[train_rows].sum(axis=1), ridge)
        mean = np.exp(np.clip(direct_design[rows] @ beta, -30, 20))
        direct[f"direct_poisson_r{ridge}"] = mean
    if args.stage == "freeze":
        act = actual[va]
        scores = ranking(candidates, act, mu[va])
        totals = total_ranking(rates, daily_counts[va])
        direct_scores = total_ranking(direct, daily_counts[va])
        winners = scores.drop_duplicates("family").set_index("family").model.to_dict()
        selected = {"input_sha256": hashes, "share_winner": scores.model.iloc[0], "secondary_share_winners": winners,
                    "adaptive_total_winner": totals.model.iloc[0], "direct_total_winner": direct_scores.model.iloc[0],
                    "train_dates": [dates[tr[0]], dates[tr[-1]]], "validation_dates": [dates[va[0]], dates[va[-1]]],
                    "strict_training_count": len(tr), "strict_validation_count": len(va),
                    "training_events": int(actual[tr].sum()), "validation_events": int(act.sum())}
        scores.to_csv(args.out / "validation_share_scores.csv", index=False)
        totals.to_csv(args.out / "validation_adaptive_total_scores.csv", index=False)
        direct_scores.to_csv(args.out / "validation_direct_total_scores.csv", index=False)
        write_json(lockfile, selected)
        print(json.dumps(selected, ensure_ascii=False, indent=2), flush=True)
        return

    choice = selected["share_winner"]
    total_winner = selected["adaptive_total_winner"]
    direct_winner = selected["direct_total_winner"]
    new_shares = candidates[choice]
    core_baselines = ("route3", "e20", "static", "geometry_fixed")
    models = {name: (mu[ev, None] * candidates[name], candidates[name]) for name in core_baselines}
    models["selected_fixed_total"] = mu[ev, None] * new_shares, new_shares
    models["selected_adaptive_total"] = rates[total_winner][:, None] * new_shares, new_shares
    models["selected_direct_total"] = direct[direct_winner][:, None] * new_shares, new_shares
    models["e20_adaptive_total"] = rates[total_winner][:, None] * e20, e20
    models["e20_direct_total"] = direct[direct_winner][:, None] * e20, e20
    for family_name, name in selected["secondary_share_winners"].items():
        if name not in (*core_baselines, choice):
            models["secondary_" + family_name] = mu[ev, None] * candidates[name], candidates[name]
    day_totals = []
    for name, (means, probs) in models.items():
        total = means.sum(axis=1)
        day_totals.append({"model": name, "expected_total": total.sum(), "observed_total": actual[ev].sum(),
                           "daily_mae": np.abs(total - daily_counts[ev]).mean(),
                           "daily_nll": poisson_nll(daily_counts[ev], total).mean()})
        np.testing.assert_allclose(means, probs * total[:, None], atol=1e-9, rtol=0)
    pd.DataFrame(day_totals).to_csv(args.out / "evaluation_totals.csv", index=False)
    summaries, contrasts = compare(dates[ev], actual[ev], models)
    finer = finer_replay(dates[ev], models, actual[ev], candidates)
    summaries.to_csv(args.out / "evaluation_region_scores.csv", index=False)
    contrasts.to_csv(args.out / "evaluation_region_paired.csv", index=False)
    finer.to_csv(args.out / "evaluation_e20_within_zone_spatial.csv", index=False)
    payload = []
    for name, (means, probs) in models.items():
        for i, d in enumerate(dates[ev]):
            for k, zone in enumerate(ZONES):
                payload.append({"date": d, "model": name, "zone": zone, "share": probs[i, k],
                                "mean_count": means[i, k], "observed": actual[ev[i], k]})
    pd.DataFrame(payload).to_csv(args.out / "evaluation_daily.csv", index=False)
    summary_main = summaries[summaries.region.eq("all")]
    print(summary_main[["model", "sum_expected", "poisson_nll", "mean_abs_error"]].to_string(index=False), flush=True)
    print(f"Selected fixed total method {choice}, adaptive total {total_winner}, direct {direct_winner}", flush=True)


if __name__ == "__main__":
    main()
