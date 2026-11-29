"""Forecast native next-day C+D probabilities by simulating frozen ETAS clusters."""

import argparse
from functools import lru_cache

import numpy as np

from temporal_etas import (C_D_MIN_J, FIT_SUPPORT, LOOKBACK, OUTPUT, Omori, catalogue, hash_file,
                           load_site, load_windows, read_json, restore_design, write_csv, write_json)


METHODS = ("etas_selected", "etas_min10000")


def inverse_cdf(kernel, values):
    power = 1 - kernel.power
    c = kernel.c_days
    return c * np.expm1(np.log1p(values * power * kernel.normalizer / c ** power) / power)


def cluster_counts(day, base, times, past_weights, mark_weights, mark_high, kernel, branching,
                   validation_scale, samples, rng):
    """Immigrant and observed-parent direct intensities are multiplied by the frozen calibration scale."""
    first, stop = np.searchsorted(times, [day - LOOKBACK, day], side="left")
    age = day - times[first:stop]
    before = kernel.cdf(age)
    after = kernel.cdf(age + 1.0)
    masses = np.r_[base, branching * past_weights[first:stop] * (after - before)]
    integrated = np.cumsum(masses)
    trajectory = np.repeat(np.arange(samples), rng.poisson(validation_scale * integrated[-1], size=samples))
    source = np.searchsorted(integrated, rng.random(len(trajectory)) * integrated[-1], side="right")
    born = rng.random(len(trajectory))
    inherited = source > 0
    origin = source[inherited] - 1
    if len(origin):
        delays = inverse_cdf(kernel, before[origin] + born[inherited] * (after[origin] - before[origin]))
        born[inherited] = np.clip(delays - age[origin], 0.0, 1.0)

    result = np.zeros(samples, dtype=np.int64)
    while len(born):
        marks = rng.integers(0, len(mark_weights), size=len(born))
        result += np.bincount(trajectory[mark_high[marks]], minlength=samples)
        remaining_mass = kernel.cdf(1.0 - born)
        children = rng.poisson(branching * mark_weights[marks] * remaining_mass)
        father = np.repeat(np.arange(len(born)), children)
        trajectory = trajectory[father]
        born = born[father] + inverse_cdf(kernel, rng.random(len(father)) * remaining_mass[father])
    return result


@lru_cache(maxsize=2)
def daily_working_mean(site):
    import csv
    with (OUTPUT / "daily_forecasts.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = {}
        for row in csv.DictReader(stream):
            if row["site"] == site:
                index[(row["date"], row["method"])] = float(row["mu"])
    return index


def replay(name, samples, mode):
    source = load_site(name)
    state_path = OUTPUT / f"{name}_fit_state.json"
    if hash_file(state_path) != read_json(OUTPUT / "fit_lock.json")[name]:
        raise ValueError(f"Frozen ETAS parameters changed for {name}")
    state = read_json(state_path)
    if state["source_hashes"] != source.source_hashes:
        raise ValueError(f"Frozen catalogue changed for {name}")
    dates = {day.isoformat(): i for i, day in enumerate(source.dates)}
    train = np.zeros(len(dates), dtype=bool)
    train[[dates[day] for day in state["training_dates"]]] = True
    mining = restore_design(source.mining, state["advance_scalers"])
    windows, _, _ = load_windows(source)
    replay_dates = sorted(set.union(*(set(branch) for branch in windows.values())))
    rows = []
    aggregate = []
    stability = {}
    for method_index, method in enumerate(METHODS):
        setting = state["models"][method]
        background = mining[:, :1] if setting["bg"] == "constant" else mining
        base = np.exp(background @ np.asarray(setting["background_coefficients"]))
        cutoff = setting["energy_min_j"]
        times, marks = catalogue(source, cutoff, len(dates))
        fit_truth = train[times.astype(int)]
        weights = np.exp(setting["alpha"] * marks) / setting["energy_weight_normalizer"]
        candidate_energy = source.energy_j[source.energy_j >= cutoff]
        assert len(candidate_energy) == len(times)
        train_weights = weights[fit_truth]
        measured_high = (candidate_energy >= C_D_MIN_J)[fit_truth]
        np.testing.assert_allclose(train_weights.mean(), 1.0, rtol=1e-13)
        np.testing.assert_allclose(measured_high.mean(), setting["train_cd_fraction"], rtol=1e-13)
        kernel = Omori(**setting["kernel"])
        predictions = {}
        deviations = []
        for day in replay_dates:
            day_index = dates[day]
            rng = np.random.default_rng(np.random.SeedSequence([9233, int(name), method_index, day_index]))
            scale = setting["scale"] if mode == "calibrated" else 1.0
            y = cluster_counts(day_index, base[day_index], times, weights, train_weights, measured_high, kernel,
                               setting["branching"], scale, samples, rng)
            prediction = (float(np.mean(y)), float(np.mean(y >= 1)), float(np.mean(y >= 2)),
                          int(np.quantile(y, 0.025, method="higher")), int(np.quantile(y, 0.975, method="higher")))
            target = daily_working_mean(name)[(day, method)] * scale / setting["scale"]
            mean_discrepancy = abs(prediction[0] - target)
            stderr = float(np.std(y, ddof=1)) / np.sqrt(samples)
            if mean_discrepancy > max(8 * stderr, 0.02):
                raise AssertionError(f"Simulated mean differs from the renewal forecast: {name}/{method}/{day}")
            deviations.append(mean_discrepancy)
            predictions[day] = prediction
        stability[method] = max(deviations)
        for window, truth in windows.items():
            window_rows = []
            for day, n_cd in sorted(truth.items()):
                mean, p_one, p_two, lower, upper = predictions[day]
                window_rows.append(dict(site=name, method=method, window=window, date=day, n_cd=int(n_cd),
                                        mu_simulated=mean, p_ge1=p_one, p_ge2=p_two, lo95=lower, hi95=upper,
                                        brier_ge1=(p_one - (n_cd >= 1)) ** 2, brier_ge2=(p_two - (n_cd >= 2)) ** 2))
            rows.extend(window_rows)
            aggregate.append(dict(site=name, method=method, window=window, days=len(truth), observed=sum(truth.values()),
                                  predicted_total=float(sum(row["mu_simulated"] for row in window_rows)),
                                  brier_ge1=float(np.mean([row["brier_ge1"] for row in window_rows])),
                                  brier_ge2=float(np.mean([row["brier_ge2"] for row in window_rows])),
                                  coverage95=float(np.mean([row["lo95"] <= row["n_cd"] <= row["hi95"] for row in window_rows]))))
    return rows, aggregate, stability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--mode", choices=("raw", "calibrated"), default="calibrated")
    args = parser.parse_args()
    if args.samples < 1024:
        raise ValueError("Use at least 1024 trajectories per origin")
    test = Omori(0.02, 1.1)
    values = np.linspace(0.0, 1.0, 101)
    np.testing.assert_allclose(test.cdf(inverse_cdf(test, values)), values, atol=2e-13)
    rows, summary, audit = [], [], {}
    for site in FIT_SUPPORT:
        site_rows, site_summary, stability = replay(site, args.samples, args.mode)
        rows.extend(site_rows)
        summary.extend(site_summary)
        audit[site] = stability
    prefix = f"native_distribution_{args.mode}"
    write_csv(OUTPUT / f"{prefix}.csv", rows)
    write_csv(OUTPUT / f"{prefix}_summary.csv", summary)
    write_json(OUTPUT / f"{prefix}_audit.json", dict(samples=int(args.samples), mode=args.mode,
               max_discrepancy_of_simulated_mean_to_fitted_forecast=audit,
               validation_scaling="Changes direct arrivals only. Child productivity and iid training marks stay fixed.",
               fit_lock_sha256=hash_file(OUTPUT / "fit_lock.json")))


if __name__ == "__main__":
    main()
