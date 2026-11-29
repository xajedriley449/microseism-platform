"""Lock early/March choices, then replay 1208 KJ743 same-point forecasts."""

import argparse
import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pressure_scores_v4 import pressure_metrics, pressure_pairs
from sensor_state import CHANNELS, SCENARIOS, Record, available_on, episodes, predict_segment

VERSION = Path(__file__).resolve().parent
PROJECT = VERSION.parent
SILA = PROJECT.parent / "chazhi_1208_new6"
sys.path.insert(0, str(PROJECT))
from evaluation import metrics, paired_bootstrap
from run_experiment import fit, predict

TRAIN_END = pd.Timestamp("2023-02-27")
FIT_VERSION_END = pd.Timestamp("2023-02-28")
MARCH_START, SELECT_END, MARCH_END = pd.to_datetime(["2023-03-01", "2023-03-30", "2023-03-31"])
HOLD_START, HOLD_END = pd.to_datetime(["2023-04-01", "2023-07-31"])
TAU = (7, 30, 90)
VARIANCE_RATIOS = (0.01, 0.1, 1.0)
C_GRID = (0.01, 0.1, 1.0, 10.0)
PRIMARY = SCENARIOS[0]
MODES = ("open_loop", "assimilated", "persistence")
PRESSURE_CONTRASTS = (("open_loop", "assimilated"), ("persistence", "assimilated"), ("open_loop", "persistence"))
SOS_CONTRASTS = (
    ("history_masks", "assimilated"), ("open_loop", "assimilated"),
    ("persistence", "assimilated"), ("history_masks", "persistence"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint():
    files = [
        *(VERSION / name for name in (
            "实验协议.md", "sensor_state.py", "run.py", "pressure_scores_v4.py",
            "extract_sensor_rows.py", "sensor_observations.csv",
        )),
        PROJECT / "evaluation.py",
        PROJECT / "run_experiment.py",
        SILA / "data/source/daily_catalog.csv",
        SILA / "data/source/events_local.csv",
        SILA / "config/spatial_pilot.json",
        SILA / "data/raw/monitoring/sos_observation_calendar.csv",
    ]
    return {file.relative_to(PROJECT.parent).as_posix(): sha(file) for file in files}


def load_catalog(end):
    daily = pd.read_csv(SILA / "data/source/daily_catalog.csv", parse_dates=["date"]).set_index("date")
    protocol = json.loads((SILA / "config/spatial_pilot.json").read_text(encoding="utf-8"))
    events_path = SILA / "data/source/events_local.csv"
    if protocol["sources"]["events_local.csv"] != sha(events_path):
        raise ValueError("1208 catalog source differs from the configured XYZ cohort")
    events = pd.read_csv(events_path, usecols=["timestamp", "energy_j", "local_x_m", "local_y_m", "z_m"])
    inside = np.ones(len(events), dtype=bool)
    for column, (lo, hi) in zip(["local_x_m", "local_y_m", "z_m"], protocol["grid"]["bounds_xyz_m"]):
        inside &= events[column].between(lo, hi)
    if not inside.all():
        raise ValueError("Daily 1208 counts need re-onboarding for the stated domain")
    t = pd.to_datetime(events["timestamp"], utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    count = events["energy_j"].ge(10_000).groupby(t.dt.normalize()).sum().reindex(daily.index, fill_value=0)
    known = daily["n_cd"].notna()
    np.testing.assert_array_equal(count[known], daily.loc[known, "n_cd"])
    if not daily.index.equals(pd.date_range(daily.index.min(), daily.index.max(), name="date")):
        raise ValueError("Unexpected gaps in the 1208 catalog calendar")
    return daily.loc[:end]


def load_records(end):
    sensor = pd.read_csv(VERSION / "sensor_observations.csv", dtype=str, keep_default_na=False)
    sensor["date"] = pd.to_datetime(sensor["date"], errors="raise")
    sensor = sensor[sensor["date"].le(end)].copy()
    sensor["channel"] = sensor["lane"] + "/" + sensor["depth"]
    sensor = sensor[sensor["channel"].isin(CHANNELS)]
    version = pd.to_datetime(sensor["latest_metadata_utc"], errors="coerce", utc=True)
    local = version.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    sensor["version_local"] = local.where(local.ge(sensor["date"] + pd.Timedelta(days=1)))
    records = {ch: [] for ch in CHANNELS}
    for (channel, date), frame in sensor.groupby(["channel", "date"], sort=True):
        row = frame.iloc[0]
        identity = ""
        if len(frame) == 1 and row.identity_status == "explicit" and row.sensor_id and row.group_id:
            identity = f"{channel}/{row.group_id}/{row.sensor_id}"
        value = float(row.pressure_mpa) if identity and row.pressure_mpa else None
        version_time = frame["version_local"].max()
        records[channel].append(Record(
            date, identity, value, row.raw_row, None if pd.isna(version_time) else version_time,
            row.source_path, row.body_element, row.table_row,
        ))
    return records


def estimate_drifts(records):
    drifts = {}
    for channel, rows in records.items():
        eligible = [
            row for row in rows
            if row.date <= TRAIN_END and row.version_local is not None and row.version_local <= FIT_VERSION_END
        ]
        changes = []
        for row, _, repeat, earlier in episodes(eligible):
            if len(earlier) > 1 and earlier[-1].date == row.date and not repeat:
                changes.append(row.pressure - earlier[0].pressure)
        drifts[channel] = {"n_training_changes": len(changes),
                           "equilibrium_offset_mpa": float(np.median(changes)) if len(changes) >= 12 else 0.0}
    return drifts


def match_observation(issue, segment, raw_by_date):
    if issue not in raw_by_date:
        return "no_target_table_row", None
    target, target_start, repeated, _ = raw_by_date[issue]
    if not target.key:
        return "ambiguous_target_identity", target
    same_period = all(
        raw_by_date[reading.date][1] == target_start for reading in segment
    )
    if target.key != segment[-1].key or not same_period:
        return "target_sensor_changed_or_segment_broken", target
    if target.pressure is None:
        return "no_target_mpa", target
    if repeated:
        return "target_repeat", target
    return "matched", target


def make_issues(records, dates, scenarios):
    rows = []
    for channel, archive in records.items():
        raw_index = {entry[0].date: entry for entry in episodes(archive)}
        for scenario in scenarios:
            for issue in dates:
                status, latest = available_on(archive, issue, scenario)
                row = {
                    "date": issue, "scenario": scenario, "channel": channel, "issue_status": status,
                    "score_status": "not_issued", "y_mpa": np.nan, "recent_age_days": np.nan,
                    "latest_key": "", "history_rows": 0, "segment": (),
                }
                if latest is not None:
                    current, _, _, retained = latest
                    row["latest_key"] = current.key
                    row["history_rows"] = len(retained)
                    row["latest_identity_date"] = current.date
                    if retained:
                        row["recent_age_days"] = (issue - retained[-1].date).days
                if status == "issued":
                    row["segment"] = retained
                    row["anchor_date"] = retained[0].date
                    row["anchor_mpa"] = retained[0].pressure
                    row["last_reading_date"] = retained[-1].date
                    row["last_version_local"] = retained[-1].version_local
                    row["last_source_path"] = retained[-1].source
                    row["last_source_table_element"] = retained[-1].element
                    row["last_source_table_row"] = retained[-1].source_row
                    score, target = match_observation(issue, retained, raw_index)
                    row["score_status"] = score
                    if target is not None:
                        row["target_key"] = target.key
                        row["target_source_path"] = target.source
                        row["target_source_table_element"] = target.element
                        row["target_source_table_row"] = target.source_row
                    if score == "matched":
                        row["y_mpa"] = target.pressure
                rows.append(row)
    return pd.DataFrame(rows)


def forecast_issues(issues, drift, tau, q):
    out = issues.copy()
    forecasts = []
    for item in out.itertuples(index=False):
        if item.issue_status == "issued":
            forecasts.append(predict_segment(
                item.segment, item.date, drift[item.channel]["equilibrium_offset_mpa"], tau, q
            ))
        else:
            forecasts.append(dict.fromkeys(MODES, np.nan))
    return out.join(pd.DataFrame(forecasts, index=out.index))


def event_features(catalog, issue_data):
    y = catalog["n_cd"].gt(0).where(catalog["n_cd"].notna() & catalog["sos_matches_cd"].eq(True)).astype(float)
    pressure = issue_data[issue_data["scenario"].eq(PRIMARY)].copy()
    pressure["issued"] = pressure["issue_status"].eq("issued").astype(float)
    for mode in MODES:
        pressure[mode] = pressure[mode] - pressure["anchor_mpa"]
    wide = pressure.pivot(index="date", columns="channel",
                          values=["issued", "history_rows", "recent_age_days", *MODES])
    idx = catalog.index
    base = {}
    for label, series in (("ab", catalog["n_a"] + catalog["n_b"]), ("cd", catalog["n_cd"])):
        delayed = np.log1p(series.shift(2))
        base[f"{label}_recent"] = delayed
        for width in (3, 9):
            base[f"{label}_mean{width}"] = delayed.rolling(width, min_periods=1).mean()
            base[f"{label}_observed{width}"] = delayed.notna().rolling(width, min_periods=1).sum()
    base = pd.DataFrame(base, index=idx)
    for variable in ("issued", "history_rows", "recent_age_days"):
        for channel in CHANNELS:
            base[f"{channel}/{variable}"] = wide[(variable, channel)]
    features = {"history_masks": base}
    for name in MODES:
        values = wide[name].rename(columns=lambda channel: f"{channel}/deviation_mpa")
        features[name] = base.join(values)
    return y.where(wide["issued"].eq(1).any(axis=1).reindex(idx, fill_value=False)), features


def event_counts(y):
    return {"days": int(y.count()), "positive": int(y.sum()), "negative": int(y.count() - y.sum())}


def enough(count, n, each):
    return count["days"] >= n and min(count["positive"], count["negative"]) >= each


def select_event(y, features):
    train = y.loc[:TRAIN_END].dropna()
    march = y.loc[MARCH_START:SELECT_END].dropna()
    counts = {"train": event_counts(train), "selection": event_counts(march)}
    if not (enough(counts["train"], 60, 10) and enough(counts["selection"], 12, 4)):
        return {"counts": counts, "C": None, "grid": []}
    x = features["persistence"]
    grid = []
    for c in C_GRID:
        p = predict(fit(x.loc[train.index], train, "occurrence", c), x.loc[march.index], "occurrence")
        grid.append({"C": c, "brier": float(np.mean((p - march) ** 2))})
    return {"counts": counts, "C": min(grid, key=lambda row: row["brier"])["C"], "grid": grid}


def select(out):
    path = out / "selection.json"
    if path.exists():
        raise FileExistsError(path)
    inputs = fingerprint()
    catalog = load_catalog(SELECT_END)
    records = load_records(SELECT_END)
    drifts = estimate_drifts(records)
    dates = catalog.index
    issues = make_issues(records, dates, [PRIMARY])
    validation = issues[issues["date"].between(MARCH_START, SELECT_END) & issues["score_status"].eq("matched")]
    grid = []
    for tau in TAU:
        for ratio in VARIANCE_RATIOS:
            modeled = forecast_issues(validation, drifts, tau, ratio) if not validation.empty else None
            mae = float((modeled["assimilated"] - modeled["y_mpa"]).abs().mean()) if modeled is not None else None
            grid.append({"tau_days": tau, "Q_over_R": ratio, "mae": mae})
    best = min(grid, key=lambda row: row["mae"]) if len(validation) >= 8 else {
        "tau_days": 30, "Q_over_R": 0.1, "mae": None,
    }
    predicted = forecast_issues(issues, drifts, best["tau_days"], best["Q_over_R"])
    y, features = event_features(catalog, predicted)
    result = {
        "input_sha256": inputs, "drifts": drifts, "pressure": best, "pressure_validation_grid": grid,
        "pressure_selection_sensor_days": len(validation), "default_used": len(validation) < 8,
        "occurrence": select_event(y, features),
    }
    save_json(path, result)
    return result


def pressure_table(issues):
    pressure = issues[issues["date"].ge(MARCH_START)].drop(columns="segment")
    pressure = pressure.assign(period=np.where(pressure["date"].le(MARCH_END), "validation", "holdout"))
    scores = pressure.melt(
        id_vars=["date", "period", "scenario", "channel", "y_mpa"],
        value_vars=list(MODES), var_name="model", value_name="p_mpa",
    )
    admitted = pressure[pressure["score_status"].eq("matched")]
    common = (
        admitted.groupby(["date", "channel"])["scenario"].nunique().eq(len(SCENARIOS))
        .rename("common").reset_index()
    )
    shared = scores.merge(common, on=["date", "channel"], how="left")
    shared = shared[shared["common"].eq(True)].drop(columns="common")
    shared["scenario"] = shared["scenario"] + "_common"
    return pressure, pd.concat([scores, shared], ignore_index=True)


def event_scores(catalog, issues, locked):
    y, x = event_features(catalog, issues)
    train = y.loc[:TRAIN_END].dropna()
    val = y.loc[MARCH_START:MARCH_END].dropna()
    holdout = y.loc[HOLD_START:HOLD_END].dropna()
    counts = {"train": event_counts(train), "selection": event_counts(val.loc[:SELECT_END]),
              "validation": event_counts(val), "holdout": event_counts(holdout)}
    if locked["counts"] != {key: counts[key] for key in ("train", "selection")}:
        raise ValueError("SOS training or validation cohort changed since lock")
    c = locked["C"]
    if c is None or not enough(counts["holdout"], 40, 10):
        return counts, None
    rows = []
    for model, values in x.items():
        fitted = fit(values.loc[train.index], train, "occurrence", c)
        for period, real in (("validation", val), ("holdout", holdout)):
            rows.append(pd.DataFrame({
                "target": "sos_1208", "date": real.index, "period": period, "model": model,
                "y_any": real.to_numpy(), "p_any": predict(fitted, values.loc[real.index], "occurrence"),
            }))
    return counts, pd.concat(rows, ignore_index=True)


def timing_test(records, issues, drift, tau, q):
    dates = pd.to_datetime(["2023-03-01", "2023-04-01", "2023-05-23", "2023-07-01", "2023-07-31"])
    for item in issues[issues["date"].isin(dates)].itertuples(index=False):
        cutoff = item.date - timedelta(days=2)
        deadline = item.date - timedelta(days=1) if item.scenario == PRIMARY else item.date
        truncated = [
            record for record in records[item.channel]
            if record.date <= cutoff and (item.scenario == "date_only" or
                (record.version_local is not None and record.version_local <= deadline))
        ]
        status, latest = available_on(truncated, item.date, item.scenario)
        assert status == item.issue_status
        if status == "issued":
            assert latest[3] == item.segment
            for name, value in predict_segment(
                latest[3], item.date, drift[item.channel]["equilibrium_offset_mpa"], tau, q
            ).items():
                assert getattr(item, name) == value


def evaluate(out):
    marker = out / "checks.json"
    if marker.exists():
        raise FileExistsError(marker)
    selection = out / "selection.json"
    lock = json.loads(selection.read_text(encoding="utf-8"))
    if lock["input_sha256"] != fingerprint():
        raise ValueError("Protocol, source or implementation changed after lock")
    catalog = load_catalog(HOLD_END)
    records = load_records(HOLD_END)
    drifts = lock["drifts"]
    tau, q = lock["pressure"]["tau_days"], lock["pressure"]["Q_over_R"]
    issues = make_issues(records, catalog.index, SCENARIOS)
    issues = forecast_issues(issues, drifts, tau, q)
    timing_test(records, issues, drifts, tau, q)
    pressure, scores = pressure_table(issues)
    event_denominators, sos = event_scores(catalog, issues, lock["occurrence"])
    table = {
        "pressure_issues": pressure,
        "pressure_metrics": pressure_metrics(scores),
        "pressure_paired": pressure_pairs(scores, PRESSURE_CONTRASTS),
        "pressure_support": pressure.groupby(["period", "scenario", "issue_status", "score_status"])
            .size().rename("sensor_days").reset_index(),
        "sos_support": pd.DataFrame.from_dict(event_denominators, orient="index")
            .rename_axis("period").reset_index(),
    }
    if sos is not None:
        table["sos_predictions"] = sos
        table["sos_metrics"] = metrics(sos).query("period != 'all'")
        table["sos_paired"] = pd.concat([
            paired_bootstrap(sos, a, b, block_days=length, n_boot=2000, seed=20261121)
            for a, b in SOS_CONTRASTS for length in (7, 14)
        ], ignore_index=True).query("period != 'all'")
    hashes = {}
    for name, data in table.items():
        path = out / f"{name}.csv"
        temporary = path.with_suffix(".tmp")
        data.to_csv(temporary, index=False, encoding="utf-8-sig", float_format="%.17g")
        temporary.replace(path)
        hashes[path.name] = sha(path)
    result = {"selection_sha256": sha(selection), "results_sha256": hashes,
              "pressure_channel_issues": len(pressure), "sos_supplement_scored": sos is not None,
              "sos_denominators": event_denominators, "truncation_checks_passed": True}
    save_json(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("--out", type=Path, default=VERSION / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == VERSION or not out.is_relative_to(VERSION):
        parser.error("--out must be a subdirectory of this version")
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        result = select(out) if args.stage == "select" else evaluate(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
