"""Fit both heads, lock the choices, then score the frozen historical cohort."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

import energy_head
import time_head
from model import (
    COHORTS, CUTOFFS, ENERGY_EDGES, INDEPENDENT, PROJECT, RESULTS, SITES, TIME_BINS,
    before_issue, energy_bin, load_cohorts, read_json, sha, time_and_energy, write_json,
)


EXPECTED = {"6306": (254, 137), "1208": (120, 105)}
ARCHIVE = INDEPENDENT / "results"
AUDITED_REFERENCE = INDEPENDENT / "replacement_check"
MIXTURE_DAY = AUDITED_REFERENCE / "1208_thesis_joint_daily.csv"
MIXTURE_EVENT = AUDITED_REFERENCE / "1208_xyz_mixture_events.csv"
KEY = ["date", "event_id"]
VOXEL = ["ix", "iy", "iz"]
ARCHIVE_MODELS = (("independent", "local_marked"), ("HM", "main"))
ARMS = (
    ("historical_reference", "HM", "main", "uniform", "baseline"),
    ("fixed_marks", "independent", "local_marked", "uniform", "baseline"),
    ("clock_baseline", "independent", "local_marked", "clock_histogram", "baseline"),
    ("selected_time", "independent", "local_marked", None, "baseline"),
    ("selected_energy", "independent", "local_marked", "uniform", None),
    ("joint", "independent", "local_marked", None, None),
)


def state_paths(site):
    return (RESULTS / f"{site}_heads.json", ARCHIVE / f"{site}_forecast_state.json")


def fit():
    days, events = load_cohorts()
    source_files = [
        COHORTS / "days.csv", COHORTS / "events.csv", COHORTS / "manifest.json",
        PROJECT / "方案.md", PROJECT / "model.py", Path(__file__),
        Path(time_head.__file__), Path(energy_head.__file__),
    ]
    digests = {str(path.relative_to(PROJECT.parent)): sha(path) for path in source_files}
    time_rows, energy_rows = [], []
    for site in SITES:
        site_days = days[days.site.eq(site) & days.split.isin(["train", "validation"])]
        site_events = events[events.site.eq(site) & events.date.le(CUTOFFS[site])]
        time_state, time_validation = time_head.fit(site_events, site_days, site)
        energy_state, energy_validation = energy_head.fit(site_events, site_days, site)
        state_path, spatial_path = state_paths(site)
        write_json(state_path, {
            "site": site, "selection_cutoff": CUTOFFS[site],
            "count_spatial_state_sha256": sha(spatial_path), "sources_sha256": digests,
            "time": time_state, "energy": energy_state,
        })
        time_rows.extend({**row, "site": site} for row in time_validation)
        energy_rows.extend({**row, "site": site} for row in energy_validation)
    pd.DataFrame(time_rows).to_csv(RESULTS / "validation_time.csv", index=False)
    pd.DataFrame(energy_rows).to_csv(RESULTS / "validation_energy.csv", index=False)


def locked_state(site):
    heads_path, prior_path = state_paths(site)
    state = read_json(heads_path)
    if state["site"] != site or state["count_spatial_state_sha256"] != sha(prior_path):
        raise ValueError("The frozen count/spatial packet no longer matches the fitted heads")
    return state


def verify_archives(days, targets, daily, spatial, site):
    expected = EXPECTED[site]
    if (len(days), len(targets)) != expected:
        raise ValueError(f"Unexpected target support for {site}")
    observed = targets.groupby("date").size().reindex(days.index, fill_value=0)
    np.testing.assert_array_equal(observed, days.target_cd_count)
    for count, space in ARCHIVE_MODELS:
        day_arch = daily[daily["count"].eq(count) & daily.space.eq(space)].set_index("date")
        by_event = spatial[spatial.space.eq(space)].set_index(KEY)
        if not day_arch.index.is_unique or not by_event.index.is_unique:
            raise ValueError(f"Duplicated archive records for {site}/{count}/{space}")
        if set(day_arch.index) != set(days.index) or set(by_event.index) != set(targets.index):
            raise ValueError(f"Archive and cohort dates or event IDs differ for {site}/{count}/{space}")
        np.testing.assert_array_equal(day_arch.loc[days.index, "n_cd"], days.target_cd_count)
        np.testing.assert_array_equal(by_event.loc[targets.index, ["source_row", *VOXEL]], targets[["source_row", *VOXEL]])
        yield (count, space), (day_arch, by_event)


def event_group_correction(events):
    spatial_counts = events.groupby(VOXEL).size()
    joint_counts = events.groupby([*VOXEL, "time_bin", "energy_bin"]).size()
    return float(np.sum(gammaln(joint_counts + 1)) - np.sum(gammaln(spatial_counts + 1)))


def site_scores(site, days, events, daily, spatial):
    state = locked_state(site)
    days = days[days.eligible & days.split.eq("evaluation")].set_index("date").sort_index()
    targets = events[events.is_cd.eq(1) & events.date.isin(days.index)].copy()
    targets["time_bin"] = targets.event_time.dt.hour // 6
    targets["energy_bin"] = energy_bin(targets.energy_j)
    targets = targets.set_index(KEY).sort_index()
    archives = dict(verify_archives(days, targets, daily, spatial, site))
    day_rows, event_rows = [], []
    for date in days.index:
        history = before_issue(events, date)
        actual = targets.xs(date, drop_level=False) if date in targets.index else targets.iloc[:0]
        event_times = actual.time_bin.to_numpy(int)
        event_bands = actual.energy_bin.to_numpy(int)
        correction = event_group_correction(actual)
        time_models = {
            name: time_head.predict(state["time"], history, date, model=name)
            for name in (None, "uniform", "clock_histogram")
        }
        energy_models = {
            None: energy_head.predict(state["energy"], history, date),
            "baseline": energy_head.predict_baseline(state["energy"]),
        }
        for label, count, space, time_name, energy_name in ARMS:
            archive, by_event = archives[count, space]
            reference = archive.loc[date]
            energy = energy_models[energy_name]
            marks = time_and_energy(float(reference.mu_cd), time_models[time_name], energy.band_probabilities)
            p_time = np.asarray(marks["time_mass"])
            p_energy = np.asarray(marks["energy_band_mass_given_event"])
            t_loss = -np.log(p_time[event_times])
            e_loss = -np.log(p_energy[event_bands])
            true_energy = actual.energy_j.to_numpy()
            quantiles = energy.quantile(np.array([0.1, 0.5, 0.9]))
            per_event = by_event.loc[actual.index]
            per_event = per_event.assign(
                site=site, arm=label, energy_j=true_energy,
                time_bin=event_times, energy_bin=event_bands,
                time_nll=t_loss, energy_band_nll=e_loss,
                energy_log10_density_nll=-energy.log_density(true_energy),
                energy_q10_j=quantiles[0], energy_q50_j=quantiles[1], energy_q90_j=quantiles[2],
            )
            event_rows.extend(per_event.reset_index().to_dict("records"))
            row = {
                "site": site, "date": date, "arm": label, "n_cd": int(reference.n_cd),
                "mu_cd": reference.mu_cd, "p_any": reference.p_ge1, "brier_any": reference.brier_ge1,
                "count_nll": reference.count_nll, "spatial_mass_nll": reference.spatial_mass_nll,
                "time_nll_sum": t_loss.sum(), "energy_band_nll_sum": e_loss.sum(),
                "extra_factorial_correction": correction,
                "joint_nll": reference.joint_nll + t_loss.sum() + e_loss.sum() + correction,
            }
            for i, threshold in enumerate(ENERGY_EDGES):
                row[f"n_time_{i}"] = int(np.count_nonzero(event_times == i))
                row[f"p_time_{i}_any"] = marks["time_p_at_least_one"][i]
                row[f"n_ge_{threshold}"] = int(np.count_nonzero(event_bands >= i))
                row[f"p_ge_{threshold}_any"] = marks["energy_p_day_has_exceedance"][i]
            day_rows.append(row)
    return day_rows, event_rows


def block_interval(paired, columns, per_event):
    days_from_start = (paired.index - paired.index.min()).days
    blocks = paired.groupby(days_from_start // 14)[["n_cd", *columns]].sum()
    blocks["days"] = paired.groupby(days_from_start // 14).size()
    samples = np.random.default_rng(4719).integers(len(blocks), size=(10_000, len(blocks)))
    total = blocks.to_numpy()[samples].sum(axis=1)
    for metric in columns:
        denominator = "n_cd" if metric in per_event else "days"
        divisor = total[:, blocks.columns.get_loc(denominator)]
        draws = total[divisor > 0, blocks.columns.get_loc(metric)] / divisor[divisor > 0]
        low, high = np.quantile(draws, [0.025, 0.975])
        yield {
            "metric": metric, "delta": blocks[metric].sum() / blocks[denominator].sum(),
            "low": low, "high": high, "blocks": len(blocks), "unit": "event" if metric in per_event else "day",
        }


def summarize(daily, events):
    summaries, calibration, deltas = [], [], []
    for (site, arm), rows in daily.groupby(["site", "arm"]):
        e = events[events.site.eq(site) & events.arm.eq(arm)]
        summaries.append({
            "site": site, "arm": arm, "days": len(rows), "events": len(e),
            "predicted_count": rows.mu_cd.sum(), "count_nll_day": rows.count_nll.mean(),
            "any_brier": rows.brier_any.mean(),
            "space_density_nll_event": e.density_nll.mean(), "hits_1pct": e.hit_1.sum(min_count=1),
            "hits_2p5pct": e.hit_2p5.sum(min_count=1), "time_nll_event": e.time_nll.mean(),
            "energy_band_nll_event": e.energy_band_nll.mean(),
            "energy_log10_density_nll_event": e.energy_log10_density_nll.mean(),
            "energy_median_abs_log10_error": (np.log10(e.energy_q50_j) - np.log10(e.energy_j)).abs().median(),
            "energy_80pct_interval_coverage": e.energy_j.between(e.energy_q10_j, e.energy_q90_j).mean(),
            "joint_nll_day": rows.joint_nll.mean(),
        })
        tests = [(f"time_{i}", label) for i, label in enumerate(TIME_BINS)]
        tests.extend((f"ge_{threshold}", f"≥{threshold} J") for threshold in ENERGY_EDGES)
        for key, label in tests:
            actual = rows[f"n_{key}"].gt(0)
            prob = rows[f"p_{key}_any"]
            calibration.append({
                "site": site, "arm": arm, "target": label, "days": len(rows),
                "positive_days": int(actual.sum()), "mean_p": prob.mean(),
                "observed_rate": actual.mean(), "brier": np.mean((prob - actual) ** 2),
            })
    comparisons = (
        ("joint", "historical_reference", ["joint_nll"]),
        ("joint", "fixed_marks", ["joint_nll", "time_nll_sum", "energy_band_nll_sum"]),
        ("joint", "clock_baseline", ["joint_nll", "time_nll_sum", "energy_band_nll_sum"]),
        ("selected_time", "fixed_marks", ["time_nll_sum"]),
        ("selected_energy", "fixed_marks", ["energy_band_nll_sum"]),
    )
    for site, (candidate, baseline, columns) in product(SITES, comparisons):
        rows = daily[daily.site.eq(site)]
        left = rows[rows.arm.eq(candidate)].set_index("date")
        right = rows[rows.arm.eq(baseline)].set_index("date")
        paired = left[columns] - right[columns]
        paired["n_cd"] = left.n_cd
        for values in block_interval(paired, columns, {"time_nll_sum", "energy_band_nll_sum"}):
            deltas.append({**values, "site": site, "candidate": candidate, "baseline": baseline})
    return summaries, calibration, deltas


def evaluate():
    days, events = load_cohorts()
    sources = [
        PROJECT / "replay.py", PROJECT / "model.py", ARCHIVE / "daily.csv", ARCHIVE / "events.csv",
        MIXTURE_DAY, MIXTURE_EVENT,
        *(state_paths(site)[0] for site in SITES),
    ]
    daily_source, event_source = [
        pd.read_csv(ARCHIVE / name, dtype={"site": str}, parse_dates=["date"])
        for name in ("daily.csv", "events.csv")
    ]
    mixture_day = pd.read_csv(MIXTURE_DAY, dtype={"site": str}, parse_dates=["date"])
    mixture_day = mixture_day[mixture_day.arm.eq("thesis_90KDE_10XYZ_HM")].assign(space="main")
    mixture_event = pd.read_csv(MIXTURE_EVENT, parse_dates=["date"]).assign(site="1208", space="main")
    daily_source = pd.concat([
        daily_source[~(daily_source.site.eq("1208") & daily_source["count"].eq("HM") & daily_source.space.eq("main"))],
        mixture_day[daily_source.columns],
    ], ignore_index=True)
    event_source = pd.concat([
        event_source[~(event_source.site.eq("1208") & event_source.space.eq("main"))],
        mixture_event[event_source.columns],
    ], ignore_index=True)
    daily, targets = [], []
    support = []
    for site in SITES:
        state = locked_state(site)
        for path, digest in state["sources_sha256"].items():
            if sha(PROJECT.parent / path) != digest:
                raise ValueError(f"Source changed after the heads were locked: {path}")
        rows, records = site_scores(site, *(table[table.site.eq(site)] for table in (days, events, daily_source, event_source)))
        daily.extend(rows)
        targets.extend(records)
        eligible = days[days.site.eq(site) & days.eligible]
        for split, cohort in eligible.groupby("split"):
            e = events[events.site.eq(site) & events.date.isin(cohort.date) & events.is_cd.eq(1)]
            support.append({
                "site": site, "split": split, "days": len(cohort), "events": len(e),
                "max_j": e.energy_j.max(),
                **{f"n_ge_{t}": int(e.energy_j.ge(t).sum()) for t in ENERGY_EDGES},
            })
    daily, events = pd.DataFrame(daily), pd.DataFrame(targets)
    summary, calibration, deltas = summarize(daily, events)
    for name, rows in (
        ("daily", daily), ("events", events), ("summary", summary), ("calibration", calibration),
        ("paired", deltas), ("energy_support", support),
    ):
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_json(RESULTS / "replay_audit.json", {
        "scope": "historical replay of previously inspected windows",
        "forecast_clock": "00:00 Asia/Shanghai", "hours": 24,
        "cohort_days_and_events": EXPECTED,
        "historical_reference": {"6306": "HM with T_D2_refit", "1208": "HM with frozen thesis 90% KDE + 10% XYZ"},
        "source_sha256": {str(path.relative_to(PROJECT.parent)): sha(path) for path in sources},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    {"fit": fit, "evaluate": evaluate}[parser.parse_args().action]()
