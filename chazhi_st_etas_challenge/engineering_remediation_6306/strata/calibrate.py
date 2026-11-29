"""Causal 6306 vertical replay, validation lock, and one held-out comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OLD = PROJECT / "engineering_ppt_6306"
SHARED = HERE.parent / "shared"
TRAINED = PROJECT / "trained_optimization/6306/extended"
sys.path[:0] = [str(OLD / "strata"), str(PROJECT / "regional_replay_6306")]
from strata_replay import geometry, load_layers, raw_labels
from replay_regions import archive, replay
from spatial import axis_mass

SEED = 6306170
MAX_EFFECT = 1.5
STRENGTHS = (0.25, 0.50)
MARGIN = 0.025
VOXEL_GUARD = 0.04


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def normalized(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def make_day_metadata(site):
    dates = np.array([day.isoformat() for day in site.dates])
    released = site.times.astype(int)
    strict = site.strict
    cd = site.energy_j >= 1e4
    return dates, released, strict, cd


def integrate_z(parts):
    base = parts.base
    conditioned_z = base.z if parts.h_xz is None else base.z * (base.x @ parts.h_xz)
    return normalized(base.weight @ conditioned_z)


def build_inputs(site, frozen, bounds, dates, released, strict, cd):
    train = strict & (site.split == "train")
    train_present = np.bincount(released[cd], minlength=len(dates)) > 0
    train_days = np.flatnonzero(train & train_present & (np.arange(len(dates)) >= 112))
    prefix_mass, prefixes = [], {}
    for day in train_days:
        prefix = 112 + ((day - 112) // 56) * 56
        if prefix not in prefixes:
            prefixes[prefix] = replay.prior_for_prefix(site, frozen, prefix)
        parts = prefixes[prefix].day(day, ("raw_dynamic",))["raw_dynamic"]
        prefix_mass.append(integrate_z(parts))
    np.savez(HERE / "forward_training_z.npz", dates=dates[train_days], days=train_days,
             reference_z=np.stack(prefix_mass), z_edges=bounds)


def fit_lift(p, hist, overlap, design, ridge, clip):
    """Estimate regularized log-mass adjustment using only the supplied forward training events."""
    if design.ndim != 2:
        raise ValueError("Expected 2-D design")

    def objective(beta):
        logits = design @ beta
        q = normalized(p * np.exp(logits))
        label_overlap = overlap[:, hist].T
        by_label = q * label_overlap
        label_probability = by_label.sum(axis=1)
        gradient_z = q - by_label / label_probability[:, None]
        loss = -np.log(label_probability).mean() + ridge * beta @ beta / 2
        grad = gradient_z.mean(axis=0) @ design + ridge * beta
        return loss, grad

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   bounds=[(-clip, clip)] * design.shape[1],
                   options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 250})
    if not fit.success:
        raise RuntimeError(f"Training calibration failed: {fit.message}")
    return np.clip(design @ fit.x, -clip, clip)


def smooth_design(support, training_heights):
    knots = np.unique(np.quantile(training_heights, [.10, .30, .50, .70, .90]))
    centre = np.median(training_heights)
    distances = support[:, None] - knots
    return np.column_stack((np.clip((support - centre) / 50, -3., 3.),
                            np.exp(-0.5 * (distances / 20.) ** 2)))


def fit_mark(support, xyz, cd, training_events):
    z_train = xyz[training_events, 2]
    target = cd[training_events].astype(float)
    n = len(target)
    # The frozen mark is linear in Z; radial bases permit locally different energy composition.
    combined = smooth_design(np.r_[z_train, support], z_train)
    combined = np.column_stack((np.ones(len(combined)), combined))
    design, at_grid = combined[:n], combined[n:]
    penalty = np.r_[0., np.repeat(0.01, design.shape[1] - 1)]

    def objective(beta):
        linear = design @ beta
        loss = np.mean(np.logaddexp(0., linear) - target * linear) + .5 * np.dot(penalty, beta ** 2)
        gradient = design.T @ (expit(linear) - target) / n + penalty * beta
        return loss, gradient

    model = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                     options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 250})
    if not model.success:
        raise RuntimeError(f"Training energy mark failed: {model.message}")
    return expit(at_grid @ model.x)


def observed_counts(days, labels, n_days, n_layers):
    count = np.zeros((n_days, n_layers), dtype=int)
    np.add.at(count, (days, labels), 1)
    return count


def recent_high_forecasts(days, site, cd, edges, width, lookback):
    pool = site.times[cd]
    density = axis_mass(edges, site.xyz[cd, 2], width)
    starts = np.searchsorted(pool, days - lookback)
    stops = np.searchsorted(pool, days)
    initial = (site.split[site.times[cd].astype(int)] == "train") & site.strict[site.times[cd].astype(int)]
    prior = density[initial].mean(axis=0)
    result = []
    for day, start, stop in zip(days, starts, stops, strict=True):
        # Remaining mass is equivalent to four training-period marks.
        recent_weights = np.exp((pool[start:stop] - day) / (lookback / 3))
        result.append((recent_weights @ density[start:stop] + 4 * prior) / (recent_weights.sum() + 4))
    return np.stack(result)


def daily_update(days, q, previous_days, previous_ref, observed, overlap, half_window):
    """Compare observed with forecast reference-layer shares from previous complete days."""
    if not np.all(np.diff(previous_days) > 0):
        raise ValueError("Previously forecast calendar must be strictly ordered")
    observed_by_day = observed[previous_days]
    expected_by_day = (previous_ref @ overlap) * observed_by_day.sum(axis=1, keepdims=True)
    calibrated = []
    for day, row in zip(days, q, strict=True):
        keep = (previous_days < day) & (previous_days >= day - 4 * half_window)
        age = day - previous_days[keep]
        weight = 0.5 ** (age / half_window)
        before = weight @ observed_by_day[keep]
        expect = weight @ expected_by_day[keep]
        lift = np.log((before + 3.) / (expect + 3.))
        calibrated.append(normalized(row * np.exp(overlap @ np.clip(lift, -MAX_EFFECT, MAX_EFFECT))))
    return np.stack(calibrated)


def read_exact_validation(expected_ids):
    source = pd.read_csv(SHARED / "validation_events.csv", dtype={"event_id": str})
    assert len(source) == len(expected_ids) == 33
    return source


def make_stages(stage, site, frozen, layers, stage_days, obs, val, stage_archive, forward):
    z_edges = site.edges[2]
    for pack in (val, stage_archive, forward):
        np.testing.assert_array_equal(pack["z_edges"], z_edges)
    raw = stage_archive["reference_z"]
    corrected = stage_archive["corrected_z"]
    assert raw.shape == corrected.shape == (len(stage_days), len(z_edges) - 1)
    cases = {"reference": ("reference", raw), "corrected": ("corrected", corrected)}
    dates, released, strict, cd = make_day_metadata(site)
    top, bottom, overlap = geometry(layers, z_edges, 0)
    labels = raw_labels(site.xyz[:, 2], top, bottom)
    support = (z_edges[1:] + z_edges[:-1]) / 2
    training_events = (site.split[released] == "train") & strict[released]
    forward_days = forward["days"]
    filtered = np.isin(released, forward_days) & cd
    p_train = forward["reference_z"][np.searchsorted(forward_days, released[filtered])]
    hist = labels[filtered]
    mark = fit_mark(support, site.xyz, cd, training_events)
    recent_raw = []
    for day in stage_days:
        parts = frozen.day(day, ("rawJ",))["rawJ"]
        recent_raw.append(integrate_z(parts))
    methods = {
        "train_layer": normalized(raw * np.exp(fit_lift(p_train, hist, overlap, overlap, .025, MAX_EFFECT))),
        "train_smooth": normalized(raw * np.exp(fit_lift(p_train, hist, overlap,
            smooth_design(support, site.xyz[filtered, 2]), .025, MAX_EFFECT))),
        "energy_mark": normalized(np.stack(recent_raw) * mark),
        "spread_6m": normalized(raw @ axis_mass(z_edges, support, 6.)),
        "spread_12m": normalized(raw @ axis_mass(z_edges, support, 12.)),
        "recent_cd_28d": recent_high_forecasts(stage_days, site, cd, z_edges, 9., 28),
        "recent_cd_84d": recent_high_forecasts(stage_days, site, cd, z_edges, 12., 84),
    }
    val_days = np.searchsorted(dates, val["dates"])
    previous_days = np.r_[forward_days, val_days] if stage == "validation" else np.r_[forward_days, val_days, stage_days]
    previous_ref = (np.vstack((forward["reference_z"], val["reference_z"])) if stage == "validation"
                    else np.vstack((forward["reference_z"], val["reference_z"], raw)))
    for half_window in (14, 42):
        methods[f"online_layer_{half_window}d"] = daily_update(
            stage_days, raw, previous_days, previous_ref, obs, overlap, half_window)
    linear = {
        "reference": raw,
        "corrected": corrected,
    }
    for name, q in methods.items():
        for parent, base in linear.items():
            for strength in STRENGTHS:
                cases[f"{parent}_{name}_{strength:g}"] = (parent, normalized(base * (1 - strength) + q * strength))
    return cases


def score_cases(pack, cases, event_table, target, overlap):
    days = pack["dates"]
    event_days = np.searchsorted(days, event_table.date.to_numpy())
    np.testing.assert_array_equal(days[event_days], event_table.date.to_numpy())
    iz = event_table.iz.to_numpy(dtype=int)
    active = target > 0
    loss, rows, voxel, absolute = {}, [], {}, {}
    mu = pack.get("mu")
    for name, (base, q) in cases.items():
        assert np.isfinite(q).all() and (q > 0).all()
        np.testing.assert_allclose(q.sum(axis=1), 1., atol=5e-13, rtol=0.)
        prob = q @ overlap
        parts = np.zeros_like(prob)
        parts[active] = -target[active] * np.log(prob[active])
        loss[name] = parts.sum(axis=1)
        voxel[name] = (event_table[f"mass_nll_{base}"].to_numpy()
                       - np.log(q[event_days, iz] / pack[f"{base}_z"][event_days, iz]))
        row = {"candidate": name, "layer_nll_per_event": loss[name].sum() / target.sum(),
               "voxel_nll_per_event": voxel[name].mean()}
        if mu is not None:
            expected = mu[:, None] * prob
            layer_count = np.broadcast_to(gammaln(target + 1), expected.shape).copy()
            layer_count[active] -= target[active] * np.log(expected[active])
            row["layer_poisson_nll_per_day"] = (expected + layer_count).sum(axis=1).mean()
            absolute[name] = np.abs(expected - target).sum(axis=1)
            row["layer_abs_error_sum_per_day"] = absolute[name].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("candidate").sort_values("layer_nll_per_event"), loss, voxel, absolute


def interval(delta, denominator, blocks, seed):
    keys, index = np.unique(blocks, return_inverse=True)
    sums = np.bincount(index, weights=delta)
    counts = np.bincount(index, weights=denominator)
    sampling = np.random.default_rng(seed).integers(len(keys), size=(20_000, len(keys)))
    total = counts[sampling].sum(axis=1)
    keep = total > 0
    statistics = sums[sampling[keep]].sum(axis=1) / total[keep]
    return np.quantile(statistics, [.025, .975]).tolist()


def effect(delta, denominator, dates):
    dates = pd.DatetimeIndex(dates)
    centres = (dates - dates[0]).days.to_numpy()
    return {
        "mean": float(delta.sum() / denominator.sum()),
        "calendar_month_ci95": interval(delta, denominator, dates.strftime("%Y-%m"), SEED),
        "fourteen_day_ci95": interval(delta, denominator, centres // 14, SEED),
    }


def npz(path):
    with np.load(path) as source:
        return {name: source[name].copy() for name in source.files}


def event_context(site, layers, stage_archive, archive_events, shift=0):
    stage_dates = stage_archive["dates"]
    dates, released, strict, cd = make_day_metadata(site)
    by_date = np.searchsorted(dates, stage_dates)
    top, bottom, overlap = geometry(layers, site.edges[2], shift)
    labels = raw_labels(site.xyz[:, 2], top, bottom)
    trusted = cd & strict[released]
    obs = observed_counts(released[trusted], labels[trusted], len(dates), overlap.shape[1])
    ids = site.event_ids[trusted & np.isin(released, by_date)]
    if archive_events is None:
        archive_events = read_exact_validation(ids)
    evaluation_events = archive_events.sort_values(["date", "event_id"])
    np.testing.assert_array_equal(np.sort(evaluation_events.event_id), np.sort(ids))
    return by_date, obs, evaluation_events, overlap


def lock_selection(site, frozen, layers, stage, forward):
    days, obs, events, overlap = event_context(site, layers, stage, None)
    cases = make_stages("validation", site, frozen, layers, days, obs, stage, stage, forward)
    scores, _, _, _ = score_cases(stage, cases, events, obs[days], overlap)
    threshold = min(scores.loc["reference", "layer_nll_per_event"],
                    scores.loc["corrected", "layer_nll_per_event"]) - MARGIN
    fine_threshold = scores.loc["corrected", "voxel_nll_per_event"] + VOXEL_GUARD
    qualify = scores[(scores.layer_nll_per_event <= threshold) & (scores.voxel_nll_per_event <= fine_threshold)]
    challenges = scores.drop(index=["reference", "corrected"])
    chosen = qualify.index[0] if len(qualify) else "corrected"
    result = {"chosen": chosen, "diagnostic_if_rejected": None if len(qualify) else challenges.index[0],
              "n_validation_days": len(days), "n_validation_events": len(events),
              "qualifying_candidates": qualify.index.tolist(), "layer_threshold": float(threshold),
              "voxel_threshold": float(fine_threshold), "protocol_sha256": digest(HERE / "PROTOCOL.md"),
              "script_sha256": digest(Path(__file__)),
              "validation_archive_sha256": digest(SHARED / "validation_marginals.npz"),
              "validation_events_sha256": digest(SHARED / "validation_events.csv"),
              "forward_training_archive_sha256": digest(HERE / "forward_training_z.npz")}
    scores.to_csv(HERE / "validation_scores.csv", encoding="utf-8-sig")
    write_json(HERE / "validation_selection.json", result)
    print(json.dumps(result, indent=2), flush=True)


def evaluate(site, frozen, layers, val, forward):
    selection = json.loads((HERE / "validation_selection.json").read_text(encoding="utf-8"))
    assert selection["protocol_sha256"] == digest(HERE / "PROTOCOL.md")
    assert selection["script_sha256"] == digest(Path(__file__))
    assert selection["validation_archive_sha256"] == digest(SHARED / "validation_marginals.npz")
    assert selection["validation_events_sha256"] == digest(SHARED / "validation_events.csv")
    assert selection["forward_training_archive_sha256"] == digest(HERE / "forward_training_z.npz")
    stage = npz(OLD / "probability_marginals.npz")
    _, events = archive()
    days, obs, events, overlap = event_context(site, layers, stage, events)
    candidates = make_stages("evaluation", site, frozen, layers, days, obs, val, stage, forward)
    names = list(dict.fromkeys(filter(None, ["reference", "corrected", selection["chosen"], selection["diagnostic_if_rejected"]])))
    chosen = {name: candidates[name] for name in names}
    for name, (base, q) in chosen.items():
        np.savez(HERE / f"{name}_evaluation_z.npz", dates=stage["dates"], z_edges=stage["z_edges"],
                 z_mass=q, base=np.array(base))
    event_days = np.searchsorted(stage["dates"], events.date.to_numpy())
    n_total = obs[days].sum(axis=1)
    n_days = np.ones(len(days))
    results = {}
    for shift in (0, -5, 5, -15, 15):
        _, obs, _, overlap = event_context(site, layers, stage, events, shift)
        scores, loss, voxel, absolute = score_cases(stage, chosen, events, obs[days], overlap)
        now = {"scores": scores.to_dict(orient="index"), "paired": {}}
        if shift == 0:
            daily = pd.DataFrame({"date": stage["dates"], "observed": n_total, "mu": stage["mu"]})
            layer_names = [*layers.layer, "outside_reference"]
            for j, layer in enumerate(layer_names):
                daily[f"actual_{layer}"] = obs[days, j]
            for name, (_, q) in chosen.items():
                daily[f"loss_{name}"] = loss[name]
                daily[f"absolute_error_{name}"] = absolute[name]
                daily[f"voxel_loss_{name}"] = np.bincount(event_days, weights=voxel[name], minlength=len(days))
                for j, layer in enumerate(layer_names):
                    daily[f"{name}_mean_{layer}"] = stage["mu"] * (q @ overlap)[:, j]
            daily.to_csv(HERE / "paired_evaluation_daily.csv", index=False, encoding="utf-8-sig")
            scores.to_csv(HERE / "heldout_scores.csv", encoding="utf-8-sig")
        for name in names[2:]:
            for base in ("reference", "corrected"):
                active = loss[name] - loss[base]
                voxel_diff = np.bincount(event_days, weights=voxel[name] - voxel[base], minlength=len(days))
                now["paired"][f"{name}_minus_{base}"] = {
                    "layer_nll_per_event": effect(active, n_total, stage["dates"]),
                    "layer_poisson_nll_per_day": effect(active, n_days, stage["dates"]),
                    "voxel_nll_per_event": effect(voxel_diff, n_total, stage["dates"]),
                    "layer_abs_error_sum_per_day": effect(absolute[name] - absolute[base], n_days, stage["dates"]),
                    "geomean_probability_ratio": float(np.exp(-active.sum() / n_total.sum())),
                }
        results[str(shift)] = now
    summary = {"protocol": selection, "days": len(days), "events": int(n_total.sum()), "z_shift_sensitivity": results}
    write_json(HERE / "heldout_summary.json", summary)
    print(json.dumps(summary["z_shift_sensitivity"]["0"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "validate", "evaluate"))
    args = parser.parse_args()
    site = replay.frozen_replay.load_site("6306")
    frozen = replay.frozen_replay.load_frozen(site)
    if args.phase == "prepare":
        build_inputs(site, frozen, site.edges[2], *make_day_metadata(site))
        return
    val = npz(SHARED / "validation_marginals.npz")
    forward = npz(HERE / "forward_training_z.npz")
    layers = load_layers()
    if args.phase == "validate":
        lock_selection(site, frozen, layers, val, forward)
    else:
        evaluate(site, frozen, layers, val, forward)


if __name__ == "__main__":
    main()
