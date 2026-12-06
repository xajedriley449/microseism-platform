"""Freeze choices on validation, then score the 6306 loading/assimilation replay."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pressure_scores import paired as paired_pressure
from pressure_scores import summarize as pressure_metrics
from state_model import Parameters, estimate_loading, forecast

VERSION = Path(__file__).resolve().parent
PROJECT = VERSION.parent
sys.path.insert(0, str(PROJECT))
from evaluation import metrics, paired_bootstrap
from run_experiment import fit, make_features, predict, read_days

TRAIN_START, TRAIN_END = "2020-02-24", "2021-12-30"
VAL_START, VAL_END = "2022-01-01", "2022-12-30"
HOLD_START, HOLD_END = "2023-01-01", "2024-01-18"
REPORT_START, REPORT_END = "2024-01-19", "2024-04-20"
LAG = 2
TAU = (3, 14, 60)
PROCESS_RATIOS = (0.01, 0.1, 1.0)
RIDGE_GRID = (100, 10, 1, 0.1)
LOGISTIC_GRID = (0.01, 0.1, 1, 10)
PRESSURE_PAIRS = (
    ("open_loop", "assimilated"), ("assim_no_loading", "assimilated"),
    ("ridge_history", "assimilated"), ("persistence", "assimilated"),
    ("ridge_masks", "ridge_history"),
)
OCCURRENCE_PAIRS = (
    ("history_masks", "history_open_loop"), ("history_masks", "history_assimilated"),
    ("history_open_loop", "history_assimilated"), ("history_assim_no_loading", "history_assimilated"),
    ("history_pressure_values", "history_assimilated"), ("history_masks", "history_pressure_values"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprints():
    files = [VERSION / name for name in ("实验协议.md", "run.py", "state_model.py", "pressure_scores.py")]
    files += [PROJECT / name for name in (
        "daily_reports.csv", "daily_report_audit.json", "daily_report_field_audit.md",
        "catalog_daily.csv", "catalog_checks.json", "run_experiment.py", "evaluation.py",
    )]
    file_hashes = {file.relative_to(PROJECT).as_posix(): sha(file) for file in files}
    audit = json.loads((PROJECT / "daily_report_audit.json").read_text(encoding="utf-8"))
    workbook = (PROJECT / audit["source_workbook"]).resolve()
    if sha(workbook) != audit["source_sha256"]:
        raise ValueError("Audited original workbook hash mismatch")
    file_hashes[workbook.relative_to(PROJECT.parent).as_posix()] = audit["source_sha256"]
    source = json.loads((PROJECT / "catalog_checks.json").read_text(encoding="utf-8"))
    for item, expected in source["input_sha256"].items():
        path = Path(item)
        if path.name in ("events_local.csv", "domain.json"):
            value = sha(path)
            if value != expected:
                raise ValueError(f"Catalog audit hash mismatch: {item}")
            file_hashes[path.relative_to(PROJECT.parent).as_posix()] = value
    return file_hashes


def load(end):
    report = read_days(PROJECT / "daily_reports.csv").loc[:end].copy()
    catalog = read_days(PROJECT / "catalog_daily.csv").loc[:end, ["n_ab", "n_cd", "n_total", "energy_max_j"]]
    if not report.index.equals(pd.date_range(report.index.min(), end, name="date")):
        raise ValueError("Noncontinuous report calendar")
    return report.join(catalog)


def pressure_inputs(frame):
    measures = frame[["stress_max_mpa", "stress_pos_m"]]
    repeated = measures.notna().all(axis=1) & measures.eq(measures.shift(1)).all(axis=1)
    clean = frame["stress_max_mpa"].where(~repeated)
    pace = frame["report_advance_m"].ffill().fillna(0.0)
    cut_stress = clean.shift(LAG)
    dates = frame.index.to_series()
    latest_stress_day = dates.where(cut_stress.notna()).ffill()
    differential = pd.DataFrame(index=frame.index)
    differential["pressure_at_cutoff"] = cut_stress
    differential["pressure_last_available"] = cut_stress.ffill()
    differential["pressure_week_mean"] = cut_stress.rolling(7, min_periods=1).mean()
    for tau in TAU:
        differential[f"pressure_ewma_{tau}"] = cut_stress.ewm(
            alpha=1 - np.exp(-1 / tau), ignore_na=False
        ).mean()
    masks = pd.DataFrame({
        "stress_observed_at_cutoff": cut_stress.notna().astype(float),
        "stress_observed_in_week": cut_stress.notna().rolling(7, min_periods=1).sum(),
        "stress_age_days_at_issue": (dates - latest_stress_day).dt.days,
    })
    return repeated, clean, pace, masks, differential


def design(frame):
    x, groups = make_features(frame, LAG)
    repeated, clean, pace, masks, values = pressure_inputs(frame)
    baseline = groups["production"] + groups["cumulative_advance"]
    pressure_masks = baseline + list(masks)
    pressure_history = pressure_masks + list(values)
    columns = {"ridge_masks": pressure_masks, "ridge_history": pressure_history}
    for target in ("catalog", "report"):
        activity = groups["catalog_history" if target == "catalog" else "report_history"]
        base = pressure_masks + activity
        columns[target] = {
            "history_masks": base,
            "history_pressure_values": base + list(values),
            "history_open_loop": base + ["open_loop"],
            "history_assimilated": base + ["assimilated"],
            "history_assim_no_loading": base + ["assim_no_loading"],
        }
    return x.join(masks).join(values), columns, repeated, clean, pace


def targets(frame, name):
    field = frame["n_cd" if name == "catalog" else "report_max_energy_j"]
    return field.ge(1 if name == "catalog" else 10_000).where(field.notna()).astype(float)


def ridge(x, labels, dates, alpha):
    y = labels.loc[TRAIN_START:TRAIN_END].dropna()
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=alpha))
    return model.fit(x.loc[y.index], y).predict(x.loc[dates])


def occurrence(x, target, dates, c):
    y = target.loc[TRAIN_START:TRAIN_END].dropna()
    model = fit(x.loc[y.index], y, "occurrence", c)
    return predict(model, x.loc[dates], "occurrence")


def select(out):
    lock = out / "selection.json"
    if lock.exists():
        raise FileExistsError(lock)
    frozen = fingerprints()
    frame = load(VAL_END)
    x, features, _, clean, pace = design(frame)
    train = frame.loc[TRAIN_START:TRAIN_END].index
    valid_pressure = clean.loc[VAL_START:VAL_END].dropna()
    validation_paths = []
    for tau in TAU:
        coefficients = estimate_loading(pace, clean, train, tau)
        for q in PROCESS_RATIOS:
            params = replace(coefficients, process_over_observation=q)
            p = forecast(pace, clean, params, assimilate=True, lag=LAG)["pressure_mpa"]
            validation_paths.append({
                **asdict(params), "validation_mae": float((p.loc[valid_pressure.index] - valid_pressure).abs().mean()),
            })
    winner = min(validation_paths, key=lambda row: row["validation_mae"])
    ridge_scores = [
        {"alpha": alpha, "validation_mae": float(
            np.mean(np.abs(ridge(x[features["ridge_history"]], clean, valid_pressure.index, alpha) - valid_pressure))
        )}
        for alpha in RIDGE_GRID
    ]
    y = targets(frame, "catalog")
    valid_occurrence = y.loc[VAL_START:VAL_END].dropna()
    logistic_scores = [
        {"C": c, "validation_brier": float(
            np.mean((occurrence(x[features["catalog"]["history_pressure_values"]], y, valid_occurrence.index, c)
                     - valid_occurrence) ** 2)
        )}
        for c in LOGISTIC_GRID
    ]
    result = {
        "input_sha256": frozen,
        "state": {key: value for key, value in winner.items() if key != "validation_mae"},
        "alpha": min(ridge_scores, key=lambda row: row["validation_mae"])["alpha"],
        "C": min(logistic_scores, key=lambda row: row["validation_brier"])["C"],
        "pressure_validation": validation_paths,
        "ridge_validation": ridge_scores,
        "occurrence_validation": logistic_scores,
        "pressure_train_clean": int(clean.loc[TRAIN_START:TRAIN_END].count()),
        "pressure_validation_clean": len(valid_pressure),
        "occurrence_validation_days": len(valid_occurrence),
        "occurrence_validation_positive": int(valid_occurrence.sum()),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    save_json(lock, result)
    return result


def state_paths(pace, clean, params):
    return {
        "open_loop": forecast(pace, clean, params, assimilate=False, lag=LAG),
        "assimilated": forecast(pace, clean, params, assimilate=True, lag=LAG),
        "assim_no_loading": forecast(pace, clean, params.without_loading(), assimilate=True, lag=LAG),
    }


def check_timing(frame, paths, x, params):
    for target_date in pd.to_datetime([VAL_START, HOLD_START, "2023-06-09", REPORT_START, "2024-02-26"]):
        changed = frame.copy()
        unavailable = target_date - pd.Timedelta(days=LAG - 1)
        changed.loc[unavailable:, changed.select_dtypes("number").columns] = 99.0
        new_x, _, _, new_clean, new_pace = design(changed)
        pd.testing.assert_series_equal(x.loc[target_date, new_x.columns], new_x.loc[target_date])
        updated = state_paths(new_pace, new_clean, params)
        for name, updated_path in updated.items():
            pd.testing.assert_series_equal(paths[name].loc[target_date], updated_path.loc[target_date])


def pressure_predictions(frame, x, features, repeated, clean, paths, lock):
    collection = []
    for period, start, end in (
        ("validation", VAL_START, VAL_END), ("holdout", HOLD_START, HOLD_END),
        ("report_93", REPORT_START, REPORT_END),
    ):
        days = frame.loc[start:end].index
        forecasts = {name: state.loc[days, "pressure_mpa"] for name, state in paths.items()}
        forecasts["persistence"] = x.loc[days, "pressure_last_available"].fillna(lock["state"]["pressure_mean_mpa"])
        for name in ("ridge_masks", "ridge_history"):
            forecasts[name] = ridge(x[features[name]], clean, days, lock["alpha"])
        for name, p in forecasts.items():
            collection.append(pd.DataFrame({
                "date": days, "period": period, "model": name,
                "latest_input_date": days - pd.Timedelta(days=LAG),
                "y_pressure_mpa": frame.loc[days, "stress_max_mpa"].to_numpy(),
                "repeated": repeated.loc[days].to_numpy(),
                "predicted_pressure_mpa": np.asarray(p),
                "target_source_row": frame.loc[days, "source_rows"].to_numpy(),
                "cutoff_source_rows": frame["source_rows"].shift(LAG).loc[days].to_numpy(),
            }))
    return pd.concat(collection, ignore_index=True)


def event_predictions(frame, x, features, lock):
    collection = []
    for target in ("catalog", "report"):
        y = targets(frame, target)
        windows = [("validation", VAL_START, VAL_END), ("holdout", HOLD_START, HOLD_END)]
        if target == "report":
            windows.append(("report_93", REPORT_START, REPORT_END))
        for period, start, end in windows:
            matched = y.loc[start:end].dropna()
            reported_count = frame.loc[matched.index, "report_total_count"]
            coverage = np.select([reported_count.gt(0), reported_count.eq(0)],
                                 ["report_N_positive", "report_N_zero"], default="report_N_missing")
            for name, columns in features[target].items():
                p = occurrence(x[columns], y, matched.index, lock["C"])
                collection.append(pd.DataFrame({
                    "date": matched.index, "target": target, "period": period, "model": name,
                    "latest_input_date": matched.index - pd.Timedelta(days=LAG),
                    "y_any": matched.to_numpy(), "p_any": p, "monitoring_proxy": coverage,
                    "target_source_row": frame.loc[matched.index, "source_rows"].to_numpy(),
                }))
    predictions = pd.concat(collection, ignore_index=True)
    for target, period, n, positives in (("catalog", "holdout", 383, 107), ("report", "report_93", 93, 8)):
        subset = predictions[(predictions["target"].eq(target)) & (predictions["period"].eq(period))]
        if not subset.groupby("model")["y_any"].agg(["size", "sum"]).eq([n, positives]).all().all():
            raise ValueError(f"Unexpected denominators in {target} {period}")
    return predictions


def state_table(frame, x, repeated, paths, clean):
    daily = pd.DataFrame({
        "latest_input_date": frame.index - pd.Timedelta(days=LAG),
        "target_pressure_repeated": repeated,
        "latest_source_rows": frame["source_rows"].shift(LAG),
        "retained_stress_mpa_at_cutoff": clean.shift(LAG),
        "recent_state_age_days": x["stress_age_days_at_issue"],
    }, index=frame.index)
    for name, states in paths.items():
        daily = daily.join(states.add_prefix(f"{name}_"))
    return daily.loc[VAL_START:REPORT_END].reset_index()


def audit_summary(frame, repeated, clean):
    summary = []
    for period, start, end in (
        ("train", TRAIN_START, TRAIN_END), ("validation", VAL_START, VAL_END),
        ("holdout", HOLD_START, HOLD_END), ("report_93", REPORT_START, REPORT_END),
    ):
        rows = frame.loc[start:end]
        summary.append({
            "period": period, "days": len(rows), "raw_pressure_days": int(rows["stress_max_mpa"].count()),
            "repeated_pressure_days": int(repeated.loc[start:end].sum()),
            "clean_pressure_days": int(clean.loc[start:end].count()),
            "D2_clean_pressure_days": int(clean.shift(LAG).loc[start:end].count()),
            "raw_drill_days": int(rows["drill_max_kg_per_m"].count()),
            "report_R_normal": int(rows["monitor_status_raw"].eq("系统运行正常").sum()),
            "report_N_positive": int(rows["report_total_count"].gt(0).sum()),
            "report_N_zero": int(rows["report_total_count"].eq(0).sum()),
            "report_N_missing": int(rows["report_total_count"].isna().sum()),
            "catalog_observed_events_positive_days": int(rows["n_total"].gt(0).sum()),
        })
    return pd.DataFrame(summary)


def evaluate(out):
    manifest = out / "checks.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    selection = out / "selection.json"
    lock = json.loads(selection.read_text(encoding="utf-8"))
    if lock["input_sha256"] != fingerprints():
        raise ValueError("Input or implementation changed after validation lock")
    frame = load(REPORT_END)
    x, features, repeated, clean, pace = design(frame)
    params = Parameters(**lock["state"])
    paths = state_paths(pace, clean, params)
    check_timing(frame, paths, x, params)
    x = x.join(pd.DataFrame({name: values["pressure_z"] for name, values in paths.items()}))
    pressure = pressure_predictions(frame, x, features, repeated, clean, paths, lock)
    events = event_predictions(frame, x, features, lock)
    pairs = pd.concat([
        paired_bootstrap(events, base, candidate, block_days=block, n_boot=2000, seed=20261121)
        for base, candidate in OCCURRENCE_PAIRS for block in (7, 14)
    ], ignore_index=True).query("period != 'all'")
    by_proxy = metrics(events.assign(period=events["period"] + "/" + events["monitoring_proxy"]))
    tables = {
        "pressure_predictions": pressure,
        "pressure_metrics": pressure_metrics(pressure),
        "pressure_paired": paired_pressure(pressure, PRESSURE_PAIRS),
        "occurrence_predictions": events,
        "occurrence_metrics": metrics(events).query("period != 'all'"),
        "occurrence_paired": pairs,
        "occurrence_monitoring_proxy": by_proxy.query("period != 'all'"),
        "states_by_issue_date": state_table(frame, x, repeated, paths, clean),
        "input_coverage": audit_summary(frame, repeated, clean),
    }
    hashes = {}
    for name, data in tables.items():
        path = out / f"{name}.csv"
        temporary = path.with_suffix(".tmp")
        data.to_csv(temporary, index=False, encoding="utf-8-sig", float_format="%.17g")
        temporary.replace(path)
        hashes[path.name] = sha(path)
    result = {
        "selection_sha256": sha(selection), "results_sha256": hashes,
        "future_feature_and_state_perturbation_passed": True, "lag_days": LAG,
        "pressure_rows": len(pressure), "occurrence_rows": len(events), "feature_groups": features,
    }
    save_json(manifest, result)
    return {name: value for name, value in result.items() if name != "feature_groups"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    parser.add_argument("--out", type=Path, default=VERSION / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(VERSION) or out == VERSION:
        parser.error("--out must be a subdirectory of this version")
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        result = select(out) if args.stage == "select" else evaluate(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
