"""Check conservation and collect paired held-out results for the four workfaces."""

import json

import numpy as np
import pandas as pd

from energy_marks import ENERGY_BANDS
from run_energy_fields import OUTPUT
from spatial_attribution import intervals


def daily_comparison(data, protocol):
    observations = data[data.model.eq(protocol["selected_model"])].set_index("day").sort_index()
    simple = {"train_daily_mean": "train_daily_j", "recent9_daily_mean": "recent9_j"}
    valid = observations[observations.phase.eq("validation")]
    key = min(simple, key=lambda model: ((valid[simple[model]] - valid.actual_j)**2).mean())
    test = observations[observations.phase.eq("evaluation")]
    labels = test.actual_j.to_numpy() / 1000
    base = test[simple[key]].to_numpy() / 1000
    peak_index = np.argmax(labels)
    ordinary = np.arange(len(labels)) != peak_index
    dates = test.index.to_numpy()
    trials = [(name, "daily_baseline", test[col].to_numpy() / 1000) for name, col in simple.items()]
    for name, arm in data[data.phase.eq("evaluation")].groupby("model"):
        arm = arm.set_index("day").loc[dates]
        for variant in ("empirical", "limited_tail"):
            trials.append((name, variant, arm[f"expected_j_{variant}"].to_numpy() / 1000))
    rows = []
    for name, variant, predicted in trials:
        error = predicted - labels
        gain = np.abs(base - labels) - np.abs(error)
        low, high = intervals(gain[:, None], dates)
        rows.append({"model": name, "energy_mode": variant, "days": len(labels), "observed_mean_kj": labels.mean(),
                     "mean_prediction_kj": predicted.mean(), "mae_kj": np.abs(error).mean(),
                     "rmse_kj": np.sqrt(np.mean(error**2)), "bias_kj": error.mean(),
                     "rmse_without_peak_day_kj": np.sqrt(np.mean(error[ordinary]**2)),
                     "largest_day_kj": labels[peak_index], "largest_day": test.date.iloc[peak_index],
                     "validation_selected_simple_baseline": key, "mae_gain_vs_baseline_kj": gain.mean(),
                     "mae_gain_ci_low": low[0], "mae_gain_ci_high": high[0]})
    return pd.DataFrame(rows), key


def ratio_interval(numerator, denominator, dates):
    blocks = pd.DataFrame({"block": (dates - dates.min()) // 14, "numerator": numerator,
                           "denominator": denominator}).groupby("block").sum().to_numpy()
    if len(blocks) < 3:
        return np.nan, np.nan
    selections = np.random.default_rng(613).integers(len(blocks), size=(1200, len(blocks)))
    samples = blocks[selections].sum(axis=1)
    return np.quantile(samples[:, 0] / samples[:, 1], [.025, .975])


def energy_location(data):
    rows = []
    for (model, volume), arm in data.groupby(["model", "volume_share"]):
        captured = arm.captured_j - arm.count_field_captured_j
        total = arm.observed_j.sum()
        low, high = ratio_interval(captured, arm.observed_j, arm.day)
        nll_low, nll_high = ratio_interval(arm.log_gain_times_j, arm.observed_j, arm.day)
        rows.append({"model": model, "volume_share": volume, "positive_days": len(arm), "total_kj": total / 1000,
                     "count_field_energy_capture": arm.count_field_captured_j.sum() / total,
                     "energy_field_capture": arm.captured_j.sum() / total, "capture_gain": captured.sum() / total,
                     "capture_ci_low": low, "capture_ci_high": high,
                     "energy_weighted_log_gain": arm.log_gain_times_j.sum() / total,
                     "energy_weighted_log_ci_low": nll_low, "energy_weighted_log_ci_high": nll_high})
    return pd.DataFrame(rows)


def check_arrays(folder, protocol):
    with np.load(folder / "forecast_grid.npz") as grid:
        count = grid["expected_count_xyz"].astype(float)
        energy = grid["expected_energy_j_xyz"].astype(float)
        p = grid["band_probability_xyz"].astype(float)
        threshold = protocol["threshold_j"]
        assert str(grid["date"]) == protocol["illustration_day"]
        assert int(grid["threshold_j"]) == threshold
        np.testing.assert_allclose(p.sum(axis=-1), 1., atol=1e-6)
        assert np.all(energy >= threshold * count * (1. - 2e-7))
        for name, axis in (("xy", 2), ("xz", 1), ("yz", 0)):
            np.testing.assert_allclose(count.sum(axis=axis).sum(), count.sum(), rtol=1e-10)
            np.testing.assert_allclose(energy.sum(axis=axis).sum(), energy.sum(), rtol=1e-10)
            median = grid[f"conditional_median_j_{name}"]
            assert median.shape == count.sum(axis=axis).shape and np.isfinite(median).all()
    return count.sum(), energy.sum()


def collect(site):
    folder = OUTPUT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(folder / "daily_energy.csv")
    mark = pd.read_csv(folder / "conditional_metrics.csv")
    spatial = pd.read_csv(folder / "energy_location.csv")
    event = pd.read_csv(folder / "energy_event_scores.csv")
    threshold = protocol["threshold_j"]
    assert tuple(protocol["band_edges_j"]) == ENERGY_BANDS[site]
    np.testing.assert_array_equal(daily[[f"actual_band_{i}" for i in range(3)]].sum(axis=1), daily.actual_count)
    np.testing.assert_allclose(daily[[f"expected_band_{i}" for i in range(3)]].sum(axis=1), daily.expected_count)
    assert np.all(daily.expected_j_limited_tail >= daily.expected_count * threshold * (1. - 1e-7))
    np.testing.assert_allclose(event[["p0", "p1", "p2"]].sum(axis=1), 1., atol=1e-6)
    assert event.groupby("model").size().eq(protocol["phase_events"]["evaluation"]).all()
    sums = check_arrays(folder, protocol)
    chosen = protocol["selected_model"]
    mode = protocol["energy_mode"]
    case = daily[(daily.date == protocol["illustration_day"]) & (daily.model == chosen)].iloc[0]
    np.testing.assert_allclose(sums, [case.expected_count, case[f"expected_j_{mode}"]], rtol=1e-6)
    metadata = {"site": site, "threshold_j": threshold}
    report, base = daily_comparison(daily, protocol)
    table = mark.set_index("model")
    history = protocol["history_model"]
    local = protocol["local_model"]
    result = energy_location(spatial)
    loc = result.loc[(result.model == chosen) & result.volume_share.eq(.05)].iloc[0]
    chosen_daily = report.loc[(report.model == chosen) & (report.energy_mode == mode)].iloc[0]
    recent = report.loc[report.model.eq("recent9_daily_mean")].iloc[0]
    baseline_daily = report.loc[report.model.eq(base)].iloc[0]
    summary = {**metadata, "days": protocol["phase_days"]["evaluation"],
               "events": protocol["phase_events"]["evaluation"], "history_model": history,
               "local_model": local, "selected_model": chosen, "energy_mode": mode,
               "history_band_nll": table.at[history, "band_nll"], "local_band_nll": table.at[local, "band_nll"],
               "local_gain": table.at[local, "band_nll_gain_vs_history"],
               "local_ci_low": table.at[local, "ci_low"], "local_ci_high": table.at[local, "ci_high"],
               "history_log_crps": table.at[history, "log_energy_crps"],
               "local_log_crps": table.at[local, "log_energy_crps"],
               "selected_energy_mae_kj": chosen_daily.mae_kj, "selected_energy_rmse_kj": chosen_daily.rmse_kj,
               "recent9_energy_mae_kj": recent.mae_kj, "recent9_energy_rmse_kj": recent.rmse_kj,
               "simple_baseline": base, "simple_baseline_mae_kj": baseline_daily.mae_kj,
               "simple_baseline_rmse_kj": baseline_daily.rmse_kj,
               "energy_mae_gain_ci_low": chosen_daily.mae_gain_ci_low,
               "energy_mae_gain_ci_high": chosen_daily.mae_gain_ci_high,
               "selected_energy_capture_5pct": loc.energy_field_capture,
               "count_energy_capture_5pct": loc.count_field_energy_capture,
               "illustration_date": protocol["illustration_day"]}
    return (summary, mark.assign(**metadata), report.assign(**metadata), result.assign(**metadata))


def main():
    trials = [collect(site) for site in ENERGY_BANDS]
    columns = list(zip(*trials, strict=True))
    continuous = pd.concat([pd.read_csv(OUTPUT / site / "continuous_energy.csv") for site in ENERGY_BANDS],
                           ignore_index=True)
    files = ("四面结论", "单次强度对照", "累计能量对照", "能量空间定位", "连续能量中位数敏感性")
    tables = (pd.DataFrame(columns[0]), *(pd.concat(x, ignore_index=True) for x in columns[1:]), continuous)
    for filename, frame in zip(files, tables, strict=True):
        frame.to_csv(OUTPUT / f"{filename}.csv", index=False, encoding="utf-8-sig")
        print(filename, len(frame))


if __name__ == "__main__":
    main()
