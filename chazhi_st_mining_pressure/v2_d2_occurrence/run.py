"""Select on earlier validation dates, then score the frozen D−2 report comparison."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits


VERSION = Path(__file__).resolve().parent
PROJECT = VERSION.parent
sys.path.insert(0, str(PROJECT))
from evaluation import metrics, paired_bootstrap
from run_experiment import fit, make_features, predict, read_days


START = "2020-02-24"
TRAIN_END = "2021-12-30"
VALIDATION_START = "2022-01-01"
VALIDATION_END = "2022-12-30"
OVERLAP_START = "2023-01-01"
REFIT_END = "2024-01-17"
OVERLAP_END = "2024-01-18"
FINAL_START = "2024-01-19"
FINAL_END = "2024-04-20"
THRESHOLD_J = 10_000
LAG = 2
PENALTIES = (0.01, 0.1, 1.0, 10.0)
PRIMARY = ("history_pressure_availability", "history_pressure_values")
CONTRASTS = (PRIMARY, ("history", PRIMARY[0]), ("history", PRIMARY[1]))
TRACKED = (
    VERSION / "实验协议.md",
    Path(__file__).resolve(),
    PROJECT / "run_experiment.py",
    PROJECT / "evaluation.py",
    PROJECT / "extract_daily.py",
    PROJECT / "daily_reports.csv",
    PROJECT / "daily_report_audit.json",
    PROJECT / "daily_report_field_audit.md",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fingerprints():
    audit = json.loads((PROJECT / "daily_report_audit.json").read_text(encoding="utf-8"))
    workbook = (PROJECT / audit["source_workbook"]).resolve()
    workbook_hash = sha256(workbook)
    if workbook_hash != audit["source_sha256"]:
        raise ValueError("Raw workbook differs from audited workbook")
    return {
        **{file.relative_to(PROJECT).as_posix(): sha256(file) for file in TRACKED},
        workbook.relative_to(PROJECT.parent).as_posix(): workbook_hash,
    }


def save_json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def report_frame(end):
    source = read_days(PROJECT / "daily_reports.csv").loc[:end].copy()
    calendar = pd.date_range(source.index.min(), end, name="date")
    if not source.index.equals(calendar):
        raise ValueError("Report extraction must preserve the complete calendar")
    source["y_any"] = source["report_max_energy_j"].ge(THRESHOLD_J).where(source["report_max_energy_j"].notna())
    stored = source["report_energy_ge_10000j"]
    pd.testing.assert_series_equal(source["y_any"].astype(float), stored.astype(float), check_names=False)
    # The shared feature builder expects catalog columns. This report task
    # leaves them empty and does not select any catalog-based feature.
    source[["n_ab", "n_cd", "energy_max_j"]] = np.nan
    return source


def inputs(frame):
    x, groups = make_features(frame, LAG)
    history = groups["production"] + groups["cumulative_advance"] + groups["report_history"]
    availability = groups["pressure_on_change_availability"]
    values = groups["pressure_on_change"]
    columns = {
        "history": history,
        PRIMARY[0]: history + availability,
        PRIMARY[1]: history + availability + values,
    }
    return x, columns, availability, values


def labelled(frame, start, end):
    return frame.loc[start:end, "y_any"].dropna().astype(int)


def probability(x, train, dates, c):
    model = fit(x.loc[train.index], train, "occurrence", c)
    return predict(model, x.loc[dates], "occurrence")


def select(out):
    lock = out / "selection.json"
    if lock.exists():
        raise FileExistsError(f"Selection already frozen in {lock}")
    frame = report_frame(VALIDATION_END)
    x, columns, _, _ = inputs(frame)
    train = labelled(frame, START, TRAIN_END)
    valid = labelled(frame, VALIDATION_START, VALIDATION_END)
    matrix = x[columns[PRIMARY[0]]]
    scores = []
    for c in PENALTIES:
        p = probability(matrix, train, valid.index, c)
        scores.append({"C": c, "validation_brier": float(((valid - p) ** 2).mean())})
    winner = min(scores, key=lambda row: (row["validation_brier"], row["C"]))
    result = {
        "frozen_inputs": source_fingerprints(),
        "selection_model": PRIMARY[0],
        "common_C": winner["C"],
        "grid": scores,
        "train_days": len(train),
        "train_positives": int(train.sum()),
        "validation_days": len(valid),
        "validation_positives": int(valid.sum()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    save_json(lock, result)
    return result


def build_predictions(frame, x, columns, c):
    development = labelled(frame, START, TRAIN_END)
    refit = labelled(frame, START, REFIT_END)
    windows = (
        ("validation", VALIDATION_START, VALIDATION_END, development),
        ("overlap_exploration", OVERLAP_START, OVERLAP_END, development),
        ("report_93", FINAL_START, FINAL_END, refit),
    )
    rows = []
    for period, start, end, train in windows:
        actual = labelled(frame, start, end)
        assert train.index.max() <= actual.index.min() - pd.Timedelta(days=LAG)
        for model, features in columns.items():
            rows.append(pd.DataFrame({
                "date": actual.index,
                "target": "report",
                "period": period,
                "model": model,
                "y_any": actual.to_numpy(),
                "p_any": probability(x[features], train, actual.index, c),
                "report_total_count": frame.loc[actual.index, "report_total_count"].to_numpy(),
                "target_source_row": frame.loc[actual.index, "source_rows"].to_numpy(),
            }))
    return pd.concat(rows, ignore_index=True)


def spans(dates, max_gap):
    if len(dates) == 0:
        return []
    starts = np.r_[True, np.diff(dates.to_numpy(dtype="datetime64[D]")).astype(int) > max_gap]
    return [(group[0], group[-1]) for group in np.split(dates, np.flatnonzero(starts)[1:])]


def deletion_checks(frame, predictions):
    window = frame.loc[FINAL_START:FINAL_END]
    activity = window.index[window["report_total_count"].gt(0)]
    exceedance = window.index[window["y_any"].eq(1)]
    episodes = [("full", None, None)]
    for rule, dates, gap in (("total_activity", activity, 1), ("exceedance_cluster", exceedance, 2)):
        episodes.extend((rule, first, last) for first, last in spans(dates, gap))
    losses = predictions.assign(brier=(predictions["p_any"] - predictions["y_any"]).pow(2))
    series = losses.pivot(index="date", columns="model", values="brier")
    actual = window.loc[series.index, "y_any"].astype(int)
    rows = []
    for kind, first, last in episodes:
        drop = (series.index >= first) & (series.index <= last) if first is not None else np.zeros(len(series), bool)
        remaining = series.loc[~drop]
        y = actual.loc[remaining.index]
        for baseline, candidate in CONTRASTS:
            rows.append({
                "rule": kind,
                "removed_start": first,
                "removed_end": last,
                "removed_days": int(drop.sum()),
                "removed_positives": int(actual.loc[drop].sum()),
                "remaining_days": len(y),
                "remaining_positives": int(y.sum()),
                "baseline": baseline,
                "candidate": candidate,
                "brier_baseline": remaining[baseline].mean(),
                "brier_candidate": remaining[candidate].mean(),
                "delta_brier": (remaining[candidate] - remaining[baseline]).mean(),
            })
    return pd.DataFrame(rows)


def verify_timing(frame, x, columns):
    requested = columns[PRIMARY[1]]
    for date in pd.to_datetime([VALIDATION_START, OVERLAP_START, FINAL_START, "2024-02-26"]):
        changed = frame.copy()
        changed.loc[date - pd.Timedelta(days=1):, changed.select_dtypes("number").columns] = 99
        altered, _, _, _ = inputs(changed)
        pd.testing.assert_series_equal(x.loc[date, requested], altered.loc[date, requested])


def evaluate(out):
    lock = out / "selection.json"
    choice = json.loads(lock.read_text(encoding="utf-8"))
    if choice["frozen_inputs"] != source_fingerprints():
        raise ValueError("Protocol, code or input differs from frozen selection")
    if (out / "checks.json").exists():
        raise FileExistsError(f"Evaluation already recorded in {out}")
    frame = report_frame(FINAL_END)
    x, columns, availability, values = inputs(frame)
    if columns[PRIMARY[1]][:len(columns[PRIMARY[0]])] != columns[PRIMARY[0]]:
        raise ValueError("Pressure-value model must contain the exact primary baseline features")
    verify_timing(frame, x, columns)
    forecasts = build_predictions(frame, x, columns, choice["common_C"])
    final = forecasts[forecasts["period"].eq("report_93")]
    assert final.groupby("model")["y_any"].agg(["size", "sum"]).eq([93, 8]).all().all()
    intervals = pd.concat([
        paired_bootstrap(forecasts, baseline, candidate, block_days=block_days, n_boot=2000, seed=20261121)
        for baseline, candidate in CONTRASTS for block_days in (7, 14)
    ]).query("period != 'all'").reset_index(drop=True)
    deletion = deletion_checks(frame, final)
    primary_ci = intervals.query(
        "baseline == @PRIMARY[0] and candidate == @PRIMARY[1] and period == 'report_93' and metric == 'brier'"
    )
    primary_deletion = deletion.query(
        "baseline == @PRIMARY[0] and candidate == @PRIMARY[1] and rule != 'full'"
    )
    retained = primary_deletion[
        primary_deletion["remaining_positives"].between(1, primary_deletion["remaining_days"] - 1)
    ]
    status = np.select(
        [forecasts["report_total_count"].eq(0), forecasts["report_total_count"].gt(0)],
        ["total_zero", "total_active"], default="total_missing"
    )
    activity_metrics = metrics(forecasts.assign(period=forecasts["period"] + "/" + status))
    audited = x.loc[FINAL_START:FINAL_END, availability + values].copy()
    audited.insert(0, "latest_eligible_source_rows", frame["source_rows"].shift(LAG).reindex(audited.index))
    audited.insert(0, "latest_eligible_input_date", audited.index - pd.Timedelta(days=LAG))
    tables = {
        "daily_predictions": forecasts,
        "metrics": metrics(forecasts).query("period != 'all'"),
        "metrics_total_activity": activity_metrics.query("period != 'all'"),
        "paired_intervals": intervals,
        "deletion_sensitivity": deletion,
        "report_93_pressure_inputs": audited.reset_index(),
        "model_features": pd.DataFrame(
            [(model, feature) for model, features in columns.items() for feature in features],
            columns=["model", "feature"],
        ),
    }
    hashes = {}
    for name, table in tables.items():
        path = out / f"{name}.csv"
        temporary = path.with_suffix(".tmp")
        table.to_csv(temporary, index=False, encoding="utf-8-sig", float_format="%.17g")
        temporary.replace(path)
        hashes[path.name] = sha256(path)
    assert len(primary_ci) == 2 and len(retained) > 0
    result = {
        "selection_sha256": sha256(lock),
        "common_C": choice["common_C"],
        "fit_days": len(labelled(frame, START, REFIT_END)),
        "report_days": 93,
        "report_positives": 8,
        "tested_activity_periods": int(primary_deletion["rule"].eq("total_activity").sum()),
        "tested_exceedance_periods": int(primary_deletion["rule"].eq("exceedance_cluster").sum()),
        "main_criterion_met": bool(
            primary_ci["ci_high"].lt(0).all() and primary_ci["delta"].lt(0).all()
            and retained["delta_brier"].lt(0).all()
        ),
        "feature_timing_perturbation_passed": True,
        "results_sha256": hashes,
    }
    save_json(out / "checks.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("--out", type=Path, default=VERSION / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(VERSION) or out == VERSION:
        parser.error("--out must be a subdirectory of the version directory")
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        result = select(out) if args.stage == "select" else evaluate(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
