"""Verify the frozen time heads and their separate rolling Gamma exposures."""

import json
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "results" / "temporal"
ARCHIVE = "chazhi_6306_new6/results/dongtan_engineering_prior_v3"
EXTENSION = "chazhi_6306_new6/results/6306_frozen_temporal_extension_v1"
CHRONOS = "dongtan_foundation_20261208/temporal/已核验结果"
GAMMA = "dongtan_validation_optimization_20261205/risk/results_exact"
SOURCE_FILES = {
    "legacy_code": "chazhi_6306_new6/dongtan_prior_experiment/temporal.py",
    "legacy_protocol": f"{ARCHIVE}/temporal_summary.json",
    "legacy_selection": f"{ARCHIVE}/temporal_model_selection.csv",
    "legacy_forecasts": f"{ARCHIVE}/temporal_forecasts.csv",
    "extension_forecasts": f"{EXTENSION}/daily_forecasts.csv",
    "events": "chazhi_6306_new6/data/source/events_local.csv",
    "extension_events": f"{EXTENSION}/extension_events_local.csv",
    "axes": "dongtan_multilevel_coupling_20261205/coupling/results_convgru/axes.npz",
    "chronos_forecasts": f"{CHRONOS}/chronos-3_multienergy.csv",
    "chronos_scored": f"{CHRONOS}/daily_count_scores.csv",
    "chronos_protocol": f"{CHRONOS}/verification.json",
    "gamma_policy": "dongtan_validation_optimization_20261205/risk/calibrate_region_risk.py",
    "gamma_covariates": f"{GAMMA}/daily_covariates.csv",
    "gamma_original_anchors": f"{GAMMA}/daily_update_audit.csv",
    "gamma_corrected_anchors": "dongtan_code_audit_20261207/regional_calibration_recheck/daily_update_audit.csv",
}
COHORTS = {
    "validation": ("2022-01-01", "2022-12-31", 365, 36),
    "evaluation": ("2023-01-01", "2024-01-18", 383, 139),
    "extension": ("2024-01-19", "2024-04-20", 93, 10),
}
ISSUE_LAG = pd.Timedelta(days=2)
STRICT_SELECTION_END = "2022-12-30"
CHRONOS_HEAD = "chronos-3_multienergy"
OPERATIONS = {"reported_stop", "zero_other", "advancing", "unknown"}
RATE_COLUMNS = ["date", "split", "head", "rate", "alpha", "beta", "observed", "asof"]


def read_daily(path, *, date_columns=()):
    result = pd.read_csv(path, parse_dates=["day", *date_columns]).set_index("day").sort_index()
    if not result.index.is_unique or result.index.hasnans:
        raise ValueError(f"Expected one record per day in {path}")
    return result


def frozen_daily(paths):
    main = pd.read_csv(paths["legacy_forecasts"], parse_dates=["day", "asof_day"])
    main = main.query("threshold_j == 10000 and model == 'recent_rate'").rename(columns={"n_obs": "observed"})
    extension = pd.read_csv(paths["extension_forecasts"], parse_dates=["day", "asof_day"])
    extension = extension.query("threshold_j == 10000 and model == 'cd_recent_rate'").assign(split="extension")
    daily = pd.concat([main, extension]).set_index("day").sort_index()
    daily = daily[["split", "asof_day", "observed", "mu"]]
    split_labels = pd.concat([
        pd.Series(split, index=pd.date_range(start, end))
        for split, (start, end, _, _) in COHORTS.items()
    ])
    pd.testing.assert_index_equal(daily.index, split_labels.index, check_names=False)
    np.testing.assert_array_equal(daily["split"], split_labels)
    np.testing.assert_array_equal(daily["asof_day"], daily.index - ISSUE_LAG)
    for split, (_, _, size, count) in COHORTS.items():
        observed = daily.loc[daily["split"].eq(split), "observed"]
        if len(observed) != size or observed.sum() != count:
            raise ValueError(f"Frozen day or event counts do not match for {split}")
    return daily


def exact_cd_history(paths, dates):
    columns = ["timestamp", "event_id", "in_study_domain", "energy_j", "local_x_m", "local_y_m", "z_m"]
    events = pd.concat([pd.read_csv(paths[key], usecols=columns) for key in ("events", "extension_events")])
    located = events.loc[events["in_study_domain"] & events["energy_j"].ge(10_000)]
    with np.load(paths["axes"]) as axes:
        for coordinate, key in (("local_x_m", "x_edges"), ("local_y_m", "y_edges"), ("z_m", "z_edges")):
            lower, upper = axes[key][[0, -1]]
            located = located.loc[located[coordinate].between(lower, upper, inclusive="left")]
    days = pd.to_datetime(located["timestamp"].str[:10], format="%Y-%m-%d")
    if not located["event_id"].is_unique or not days.isin(dates).all():
        raise ValueError("Repeated event identifiers or event dates outside the frozen domain calendar")
    return days.value_counts().reindex(dates, fill_value=0)


def window_sensitivity(paths, daily):
    """Reuse the original time-only formula and loss without importing any model weights."""
    protocol = json.loads(paths["legacy_protocol"].read_text(encoding="utf-8"))["protocol"]
    config = protocol["selected"]["10000"]
    legacy_window = config["recent_rate"]["window_days"]
    if legacy_window != 60 or config["recent_rate"]["prior_exposure_days"] != 7:
        raise ValueError("The historic 60-day time head and seven-day exposure must match the source archive")

    spec = spec_from_file_location("dongtan_legacy_temporal", paths["legacy_code"])
    legacy = module_from_spec(spec)
    spec.loader.exec_module(legacy)
    full_dates = pd.date_range(protocol["first_catalogue_day"], daily.index.max())
    observed = exact_cd_history(paths, full_dates)
    np.testing.assert_array_equal(observed.loc[daily.index], daily["observed"])
    fit = observed.loc[protocol["first_fit_target_day"]:protocol["last_fit_target_day"]]
    train_mean = max(float(fit.mean()), legacy.MIN_RATE)
    np.testing.assert_allclose(train_mean, config["constant_rate"]["train_daily_rate"], rtol=0, atol=1e-15)

    validation_start = protocol["validation_start"]
    legacy_end = protocol["validation_end"]
    validation = observed.loc[validation_start:legacy_end]
    strict_days = len(validation.loc[:STRICT_SELECTION_END])
    by_window = {}
    rows = []
    for window in legacy.RECENT_WINDOWS_DAYS:
        rate = legacy._recent_rate(observed, window, train_mean)
        by_window[window] = rate.loc[daily.index]
        loss = legacy._poisson_losses(validation, rate.loc[validation.index])
        rows.append({"window_days": window, "archived_validation_days": len(loss),
                     "archived_validation_nll": loss.mean(), "strict_validation_days": strict_days,
                     "strict_validation_nll": loss.loc[:STRICT_SELECTION_END].mean()})

    scores = pd.DataFrame(rows).set_index("window_days")
    legacy_best = int(scores.sort_values(["archived_validation_nll", "window_days"]).index[0])
    strict_best = int(scores.sort_values(["strict_validation_nll", "window_days"]).index[0])
    scores["archived_selected"] = scores.index == legacy_best
    scores["strict_selected"] = scores.index == strict_best
    selection = pd.read_csv(paths["legacy_selection"]).query("threshold_j == 10000 and model == 'recent_rate'")
    selection = selection.assign(window_days=selection["value"].astype(int)).set_index("window_days").sort_index()
    np.testing.assert_array_equal(scores.index, selection.index)
    np.testing.assert_allclose(scores["archived_validation_nll"], selection["validation_poisson_nll"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(scores["archived_selected"], selection["selected"])
    np.testing.assert_allclose(by_window[legacy_window], daily["mu"], rtol=0, atol=1e-12)
    if legacy_best != legacy_window or strict_days != 364:
        raise ValueError("Recent-rate archive selection or shortened validation period changed")

    audit = {
        "train_days": len(fit), "train_cd": int(fit.sum()), "train_mean": train_mean,
        "training_period": [protocol["first_fit_target_day"], protocol["last_fit_target_day"]],
        "prior_exposure_days": config["recent_rate"]["prior_exposure_days"],
        "archived_validation_period": [validation_start, legacy_end],
        "strict_validation_period": [validation_start, STRICT_SELECTION_END],
        "archived_selected_window_days": legacy_best, "strict_selected_window_days": strict_best,
        "original_rate_max_abs_difference": float(np.abs(by_window[legacy_window] - daily["mu"]).max()),
    }
    return scores.reset_index(), by_window[strict_best], audit


def frozen_chronos(paths, daily):
    native = read_daily(paths["chronos_forecasts"], date_columns=("history_start", "history_end"))
    scored = pd.read_csv(paths["chronos_scored"], parse_dates=["day", "asof_day"])
    chronos = scored.loc[scored["arm"].eq("locked_mix") & scored["model"].eq(CHRONOS_HEAD)]
    chronos = chronos.set_index("day").sort_index()
    pd.testing.assert_index_equal(native.index, daily.index)
    pd.testing.assert_index_equal(chronos.index, daily.index)
    np.testing.assert_array_equal(native["history_end"], daily["asof_day"])
    np.testing.assert_array_equal(native["history_start"], daily["asof_day"] - pd.Timedelta(days=119))
    np.testing.assert_array_equal(chronos["asof_day"], daily["asof_day"])
    np.testing.assert_array_equal(chronos["split"], daily["split"])
    np.testing.assert_array_equal(chronos["events"], daily["observed"])
    np.testing.assert_allclose(chronos["recent_rate"], daily["mu"], rtol=0, atol=1e-12)
    if not chronos["chosen_weight"].eq(1.0).all():
        raise ValueError("Expected the frozen Chronos-3 multienergy weight of 1.0")
    np.testing.assert_allclose(chronos["rate"], native["raw_rate"], rtol=0, atol=1e-12)

    receipt = json.loads(paths["chronos_protocol"].read_text(encoding="utf-8"))
    if receipt["selection_last_day"] != STRICT_SELECTION_END:
        raise ValueError("Chronos mixing selection deadline no longer matches the strict cutoff")
    info = {"label": CHRONOS_HEAD, "locked_weight": 1.0, "selection_last_day": receipt["selection_last_day"],
            "history_days": 120, "model_revision": receipt["arms"][CHRONOS_HEAD]["model_revision"]}
    return chronos["rate"], info


def gamma_parameters(observed, rate, operation):
    """Evaluate the frozen 120-day operation-state rule for one history of rates."""
    dates = observed.index
    if not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("The Gamma input requires a unique continuous daily calendar")
    pd.testing.assert_index_equal(rate.index, dates)
    pd.testing.assert_index_equal(operation.index, dates)
    counts, rates, states = observed.to_numpy(), rate.to_numpy(), operation.to_numpy()
    if not (np.isfinite(counts).all() and np.isfinite(rates).all() and (rates > 0).all()):
        raise ValueError("The Gamma history must have finite counts and strictly positive rate exposures")
    if not ((counts >= 0).all() and (counts == np.floor(counts)).all() and set(states) <= OPERATIONS):
        raise ValueError("The Gamma history must have integer observations and recognized operation states")

    start = dates.searchsorted(dates - pd.Timedelta(days=121), side="left")
    stop = dates.searchsorted(dates - ISSUE_LAG, side="right")
    rows = []
    for i, (left, right) in enumerate(zip(start, stop, strict=True)):
        known_counts, known_rates = counts[left:right], rates[left:right]
        pooled_alpha, pooled_beta = 10 + known_counts.sum(), 10 + known_rates.sum()
        if states[i] == "unknown":
            alpha, beta = pooled_alpha, pooled_beta
            same_state_days = right - left
        else:
            match = states[left:right] == states[i]
            alpha = 5 * pooled_alpha / pooled_beta + known_counts[match].sum()
            beta = 5 + known_rates[match].sum()
            same_state_days = int(match.sum())
        rows.append({"alpha": alpha, "beta": beta, "alpha_count": pooled_alpha, "beta_count": pooled_beta,
                     "known_days": right - left, "observed_days_operations": same_state_days,
                     "known_max": dates[right - 1] if right > left else pd.NaT})
    return pd.DataFrame(rows, index=dates)


def gamma_covariates(paths, daily):
    covariates = read_daily(paths["gamma_covariates"], date_columns=("asof_day", "report_source_day"))
    pd.testing.assert_index_equal(covariates.index, daily.index)
    np.testing.assert_array_equal(covariates["split"], daily["split"])
    np.testing.assert_array_equal(covariates["asof_day"], daily["asof_day"])
    np.testing.assert_array_equal(covariates["count"], daily["observed"])
    np.testing.assert_allclose(covariates["mu"], daily["mu"], rtol=0, atol=1e-12)
    present = covariates["report_source_day"].notna()
    np.testing.assert_array_equal(covariates.loc[present, "report_source_day"], daily.loc[present, "asof_day"])
    if not covariates.loc[~present, "operation"].eq("unknown").all():
        raise ValueError("Operation state must be unknown when the D−2 report is absent")
    return covariates["operation"]


def verify_gamma_anchors(paths, gamma, operation, split):
    archives = []
    for name in ("gamma_corrected_anchors", "gamma_original_anchors"):
        archive = read_daily(paths[name], date_columns=("known_max", "state_max"))
        archive = archive.rename(columns={"alpha_operations": "alpha", "beta_operations": "beta"})
        pd.testing.assert_index_equal(archive.index, gamma.index)
        np.testing.assert_array_equal(archive["state_max"], gamma.index - ISSUE_LAG)
        pd.testing.assert_series_equal(gamma["known_max"], archive["known_max"])
        archives.append(archive)

    corrected, original = archives
    day_columns = ["known_days", "observed_days_operations"]
    parameter_columns = ["alpha_count", "beta_count", "alpha", "beta"]
    np.testing.assert_array_equal(gamma[day_columns], corrected[day_columns])
    np.testing.assert_allclose(gamma[parameter_columns], corrected[parameter_columns], rtol=0, atol=1e-12)
    changed = ((corrected[parameter_columns] - original[parameter_columns]).abs() > 1e-12).any(axis=1)
    affected = operation.eq("unknown") & split.eq("validation")
    np.testing.assert_array_equal(changed, affected)
    return {
        "corrected_anchor_days": len(gamma),
        "corrected_anchor_max_abs_difference": float((gamma[parameter_columns] - corrected[parameter_columns]).abs().max().max()),
        "original_anchor_unchanged_days": int((~changed).sum()),
        "original_unknown_state_correction_dates": list(gamma.index[changed].strftime("%Y-%m-%d")),
    }


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def build_temporal(root=ROOT):
    paths = {name: root / path for name, path in SOURCE_FILES.items()}
    daily = frozen_daily(paths)
    sensitivity, strict_rate, window_receipt = window_sensitivity(paths, daily)
    chronos, chronos_receipt = frozen_chronos(paths, daily)
    operation = gamma_covariates(paths, daily)
    raw_rates = {"recent": daily["mu"], "chronos": chronos}
    if window_receipt["strict_selected_window_days"] != window_receipt["archived_selected_window_days"]:
        raw_rates["recent_strict"] = strict_rate

    outputs = []
    anchor_receipt = None
    for head, rate in raw_rates.items():
        gamma = gamma_parameters(daily["observed"], rate, operation)
        if head == "recent":
            anchor_receipt = verify_gamma_anchors(paths, gamma, operation, daily["split"])
        for split in ("evaluation", "extension"):
            if not gamma.loc[daily["split"].eq(split), "known_days"].eq(120).all():
                raise ValueError(f"The rolling history is incomplete for {head} in {split}")
        outputs.append(daily.assign(head=head, rate=rate, alpha=gamma["alpha"], beta=gamma["beta"],
                                    asof=daily["asof_day"]).rename_axis("date").reset_index()[RATE_COLUMNS])

    rates = pd.concat(outputs, ignore_index=True)
    receipt = {
        "status": "verified", "source_sha256": {SOURCE_FILES[key]: file_sha256(path) for key, path in paths.items()},
        "heads": list(raw_rates), "forecast_lag_days": ISSUE_LAG.days, "window_selection": window_receipt,
        "count_domain": "Frozen XYZ voxel edges, inclusive lower and exclusive upper bounds",
        "chronos": chronos_receipt, "gamma_window_days": 120, "gamma_pooled_prior_exposure": 10,
        "gamma_state_prior_exposure": 5, "gamma_anchors": anchor_receipt,
        "gamma_exposure": "Each head uses its own archived history of daily forecast means",
        "cohorts": {split: {"start": start, "end": end, "days": size, "events": count,
                            "positive_days": int(daily.loc[daily["split"].eq(split), "observed"].gt(0).sum())}
                    for split, (start, end, size, count) in COHORTS.items()},
    }
    return rates, sensitivity, receipt


def main():
    rates, sensitivity, receipt = build_temporal()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rates.to_csv(OUTPUT / "rates.csv", index=False, date_format="%Y-%m-%d")
    sensitivity.to_csv(OUTPUT / "window_sensitivity.csv", index=False)
    receipt["output_sha256"] = {name: file_sha256(OUTPUT / name) for name in ("rates.csv", "window_sensitivity.csv")}
    (OUTPUT / "verification.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rates)} dated time-head rows to {OUTPUT}")


if __name__ == "__main__":
    main()
