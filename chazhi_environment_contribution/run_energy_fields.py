"""Freeze occurrence and location, then forecast the energy mark at each voxel."""

from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from energy_marks import (ENERGY_BANDS, HISTORY_MODELS, LOCAL_MODELS, MODELS, N_BANDS,
                          MarkFeatures, bands, energy_samples, fit_marks, mark_scores,
                          predict_marks, quantile_j, stack_features)
from fields import Fields
from run_mixed_strengths import original_root
from site_data import HERE, as_days, load_site
from spatial_attribution import intervals

OUTPUT = HERE / "energy_experiment"


def phase_events(field, cohort):
    keep = field.is_high & np.isin(field.day, cohort.day)
    return field.site.events.loc[keep].copy()


def observed_day(field, row, observation):
    _, _, indices = field.rows(row.day)
    observed = field.is_high[indices]
    targets = field.voxels[indices][observed]
    np.testing.assert_array_equal(targets, observation.targets)
    assert len(targets) == row.n_cd
    return field.energy[indices][observed], field.points[indices][observed]


def archive_models(site, cohort):
    archive = original_root(site)
    directory = archive / site
    count = pd.read_csv(directory / "count_metrics.csv").sort_values("mask")
    model = count.loc[count.validation_nll.idxmin(), "arm"]
    forecasts = pd.read_csv(directory / "count_forecast.csv")
    np.testing.assert_array_equal(forecasts[["day", "date", "split", "n_cd"]], cohort[["day", "date", "split", "n_cd"]])
    mu = forecasts.set_index("day")[model]
    spatial = pd.read_csv(directory / "fit_spatial.csv").sort_values("mask")
    configuration = spatial.loc[spatial.validation_delta.idxmin()]
    with np.load(archive / "spatial_weights.npz") as weights:
        coefficient = weights[site][:, int(configuration["mask"])]
    return mu, coefficient, model, str(configuration.arm)


def mark_samples(field, mark, cohort):
    rows, energies = [], []
    for row in cohort[cohort.n_cd.gt(0)].itertuples(index=False):
        obs = field.build(row.day)
        energy, _ = observed_day(field, row, obs)
        rows.append(mark.make(row.day, obs, obs.targets))
        energies.append(energy)
    e = np.concatenate(energies)
    np.testing.assert_array_equal(e, phase_events(field, cohort).energy_j)
    return stack_features(rows), e


def expected_counts(obs, beta, mu):
    logits = np.log(obs.mass.astype(np.float64)) + obs.features @ beta
    rate = float(mu) * np.exp(logits - logsumexp(logits))
    np.testing.assert_allclose(rate.sum(), mu, rtol=1e-11)
    return rate


def verify_probabilities(p):
    if not np.all((p >= 0) & (p <= 1) & np.isfinite(p)):
        raise ValueError("Invalid conditional mark probabilities")
    np.testing.assert_allclose(p.sum(axis=-1), 1., atol=2e-7)


def daily_row(row, p, rate, energy, edges, samples, field):
    expected_band = rate @ p
    np.testing.assert_allclose(expected_band.sum(), rate.sum(), rtol=1e-7)
    actual_band = np.bincount(bands(energy, edges), minlength=N_BANDS)
    means = {name: np.array([x.mean() for x in values]) for name, values in samples.items()}
    recent, _, _ = field.rows(row.day)
    recent_energy = field.energy[recent][field.is_high[recent]]
    return {"date": row.date, "day": row.day, "phase": row.split, "actual_count": row.n_cd,
            "expected_count": rate.sum(), "actual_j": energy.sum(), "recent9_j": recent_energy.sum() / 9,
            **{f"actual_band_{i}": value for i, value in enumerate(actual_band)},
            **{f"expected_band_{i}": value for i, value in enumerate(expected_band)},
            **{f"expected_j_{name}": expected_band @ value for name, value in means.items()}}


def forecast_bundle(field, row, rate, p, p_local, energy, points, support, edges, output):
    shape = field.grid.shape
    rate = rate.reshape(shape)
    p = p.reshape((*shape, N_BANDS))
    p_local = p_local.reshape(p.shape)
    band_count = p * rate[..., None]
    total_j = band_count @ np.array([x.mean() for x in support])
    median = quantile_j(p, support, .5)
    if not np.all(total_j >= edges[0] * rate * (1 - 1e-7)):
        raise ValueError("Expected energy is below the threshold times expected count")
    projections = {}
    for name, drop in (("xy", 2), ("xz", 1), ("yz", 0)):
        projected_count = band_count.sum(axis=drop)
        total_count = rate.sum(axis=drop)
        np.testing.assert_allclose(projected_count.sum(axis=-1), total_count, atol=1e-9)
        np.testing.assert_allclose(total_j.sum(axis=drop).sum(), total_j.sum(), rtol=1e-10)
        projections[f"conditional_median_j_{name}"] = quantile_j(projected_count / total_count[..., None], support, .5)
    np.savez_compressed(output / "forecast_grid.npz", site=field.site.name, date=row.date, threshold_j=edges[0],
                        band_edges_j=edges, x_edges=field.grid.edges[0], y_edges=field.grid.edges[1],
                        z_edges=field.grid.edges[2], expected_count_xyz=rate.astype(np.float32),
                        band_probability_xyz=p.astype(np.float32),
                        expected_energy_j_xyz=total_j.astype(np.float32),
                        conditional_median_j_xyz=median.astype(np.float32),
                        local_candidate_median_j_xyz=quantile_j(p_local, support, .5).astype(np.float32),
                        observed_xyz=points, observed_energy_j=energy, **projections)


def energy_location_scores(rate, p, support, obs, energy, row, name):
    if not len(energy):
        return []
    raw = rate * (p @ np.array([x.mean() for x in support]))
    mass = raw / raw.sum()
    ref = rate / rate.sum()
    nll_gain = np.log(mass[obs.targets]) - np.log(ref[obs.targets])
    rows = []
    for share in (.01, .05, .10):
        size = max(1, int(len(rate) * share))
        boundary = np.partition(raw, -size)[-size]
        reference = np.partition(rate, -size)[-size]
        def hit(x, threshold):
            greater = x > threshold
            available = size - np.count_nonzero(greater)
            return greater[obs.targets] | ((x[obs.targets] == threshold) & (np.cumsum(x == threshold)[obs.targets] <= available))
        rows.append({"date": row.date, "day": row.day, "model": name, "volume_share": share,
                     "observed_j": energy.sum(), "captured_j": energy[hit(raw, boundary)].sum(),
                     "count_field_captured_j": energy[hit(rate, reference)].sum(),
                     "log_gain_times_j": energy @ nll_gain})
    return rows


def write_tables(output, tables):
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")


def main_site(site):
    edges = np.array(ENERGY_BANDS[site])
    data = load_site(site, edges[0], zhaolou_local=True)
    field = Fields(data)
    phases = {phase: cohort for phase, cohort in data.days.groupby("split", sort=False)}
    assert phases["train"].day.max() < phases["validation"].day.min() < phases["evaluation"].day.min()
    mu, beta, count_model, spatial_model = archive_models(site, data.days)
    output = OUTPUT / site
    output.mkdir(parents=True, exist_ok=True)
    source_energy = phase_events(field, phases["train"]).energy_j.to_numpy()
    train_band = bands(source_energy, edges)
    support_count = np.bincount(train_band, minlength=N_BANDS)
    if support_count.min() < 5:
        raise ValueError(f"Insufficient labelled marks for {site}")
    prior = (support_count + .5) / (support_count.sum() + 1.5)
    mark = MarkFeatures(field, edges, prior)
    train, energy = mark_samples(field, mark, phases["train"])
    valid, valid_energy = mark_samples(field, mark, phases["validation"])
    valid_band = bands(valid_energy, edges)
    fitted = fit_marks(train, bands(energy, edges), valid, valid_band, prior)
    samples, cap = energy_samples(source_energy, train_band)
    val_score = {}
    for name in MODELS:
        p = predict_marks(fitted, valid, name)
        val_score[name] = float(-np.log(p[np.arange(len(valid_band)), valid_band]).mean())
    history = min(HISTORY_MODELS, key=val_score.get)
    local = min(LOCAL_MODELS, key=val_score.get)
    selected = min((history, local), key=val_score.get)
    print(site, "fitted", history, local, selected, flush=True)

    daily, evaluation_marks, comparisons, spatial = [], [], {}, []
    selected_rates = mu.loc[phases["evaluation"].day]
    illustration_day = (selected_rates - selected_rates.quantile(.75)).abs().idxmin()
    predicted_models = list(dict.fromkeys(["static", history, local, selected]))
    mean_baseline = source_energy.sum() / len(phases["train"])
    for phase in ("validation", "evaluation"):
        for row in phases[phase].itertuples(index=False):
            obs = field.build(row.day)
            energy, points = observed_day(field, row, obs)
            features = mark.make(row.day, obs)
            rate = expected_counts(obs, beta, mu[row.day])
            current = {}
            for name in predicted_models:
                p = predict_marks(fitted, features, name)
                verify_probabilities(p)
                current[name] = p
                daily.append({"model": name, "train_daily_j": mean_baseline,
                              **daily_row(row, p, rate, energy, edges, samples, field)})
            # Optional alternatives need only be evaluated at recorded event voxels.
            if phase == "evaluation" and len(energy):
                features_at_events = {key: value[obs.targets] for key, value in features.items()}
                obs_band = bands(energy, edges)
                for name in MODELS:
                    p = current[name][obs.targets] if name in current else predict_marks(fitted, features_at_events, name)
                    scores = mark_scores(p, energy, obs_band, samples["empirical"])
                    evaluation_marks.append(pd.DataFrame({"model": name, "day": row.day, "date": row.date,
                        "event_on_day": np.arange(1, len(energy) + 1), "voxel": obs.targets, "energy_j": energy,
                        "x": points[:, 0], "y": points[:, 1], "z": points[:, 2], "band": obs_band,
                        "p0": p[:, 0], "p1": p[:, 1], "p2": p[:, 2], **scores}))
            if phase == "validation" and row.day == phases[phase].day.max():
                valid_daily = pd.DataFrame(daily).query("model == @selected")
                rmses = {name: np.sqrt(np.mean((valid_daily[f"expected_j_{name}"] - valid_daily.actual_j)**2))
                         for name in samples}
                mean_mode = min(rmses, key=rmses.get)
                print(site, "maps and energy scores", mean_mode, flush=True)
            if phase == "evaluation":
                for name in predicted_models:
                    spatial.extend(energy_location_scores(rate, current[name], samples[mean_mode], obs, energy, row, name))
                if row.day == illustration_day:
                    forecast_bundle(field, row, rate, current[selected], current[local], energy, points,
                                    samples[mean_mode], edges, output)

    scored = pd.concat(evaluation_marks, ignore_index=True)
    # Paired confidence intervals use blocks of calendar dates, not independent events.
    nll = scored.pivot(index=["day", "event_on_day"], columns="model", values="band_nll")
    for name in MODELS:
        advance = (nll[history] - nll[name]).to_numpy()[:, None]
        lo, hi = intervals(advance, nll.index.get_level_values("day").to_numpy())
        comparisons[name] = {"model": name, "validation_band_nll": val_score[name],
                             "band_nll_gain_vs_history": advance.mean(), "ci_low": lo[0], "ci_high": hi[0]}
    metrics = scored.groupby("model")[["band_nll", "upper_brier", "log_energy_crps", "log_energy_abs_error",
                                       "interval80_hit"]].mean().reset_index().merge(pd.DataFrame(comparisons.values()), on="model")
    summary = {"site": site, "threshold_j": int(edges[0]), "band_edges_j": edges.tolist(),
               "count_arm": count_model, "location_arm": spatial_model, "history_model": history,
               "local_model": local, "selected_model": selected, "energy_mode": mean_mode,
               "tail_cap_j": cap, "validation_energy_rmse_j": rmses,
               "training_band_sample_count": support_count.tolist(),
               "training_band_mean_j": {name: [float(s.mean()) for s in values] for name, values in samples.items()},
               "phase_days": {phase: len(rows) for phase, rows in phases.items()},
               "phase_events": {phase: int(rows.n_cd.sum()) for phase, rows in phases.items()},
               "illustration_day": pd.to_datetime(illustration_day, unit="D").date().isoformat(),
               "ridge_C": {name: fit["C"] for name, fit in fitted.items() if isinstance(fit, dict)}}
    write_tables(output, {"daily_energy": daily, "energy_event_scores": scored,
                          "conditional_metrics": metrics, "energy_location": spatial})
    (output / "protocol.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(site, "finished", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ENERGY_BANDS)
    for site in parser.parse_args().only or ENERGY_BANDS:
        main_site(site)


if __name__ == "__main__":
    main()
