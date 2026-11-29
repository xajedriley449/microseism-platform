"""Audit Zhaolou event versions and run a daily count transfer experiment."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "all_data"
XLS = DATA / "backup" / "7304工作面 2024-06-19-0-00-00至2025-12-22-0-00-00.xls"
PROGRESS = DATA / "backup" / "7304工作面进尺数据统计表2025.12.22.xlsx"
OLD = DATA / "backup" / "7304_20240716-20250111_old.csv"
ORIGIN_M = np.array([20400000, 3915000, -900])
BLAST_TEXT = r"爆破|放炮|炮震|压裂"
HISTORY_DAYS = 7
CALIBRATION_DAYS = 30
FEATURES = ["log_count_lag1", "log_count_prev7"]


def normalize(raw, *, old=False):
    xyz_columns = ["X[矿图]", "Y[矿图]", "Z[m]"] if old else ["X[m]", "Y[m]", "Z[m]"]
    time = pd.to_datetime(raw["日期"] + " " + raw["时间"], format="mixed")
    xyz = raw[xyz_columns].apply(pd.to_numeric, errors="raise")
    energy = pd.to_numeric(raw["能量(J)" if old else "能量[J]"], errors="raise")
    position = raw["震源位置" if old else "位置"]
    if old:
        blast = raw["是否爆破事件"].map({"是": "yes", "否": "no"}).fillna("unknown")
    else:
        explicit = (position + " " + raw["备注"]).str.contains(BLAST_TEXT, regex=True)
        blast = np.where(explicit, "yes", "unknown")
    result = pd.DataFrame(
        {
            "timestamp": time,
            "energy_j": energy,
            "position": position,
            "blast_status": blast,
        }
    )
    result[["raw_x_m", "raw_y_m", "raw_z_m"]] = xyz.to_numpy()
    if not np.isfinite(result[["raw_x_m", "raw_y_m", "raw_z_m", "energy_j"]]).all().all():
        raise ValueError("Non-finite coordinate or energy in event catalogue")
    if result.energy_j.le(0).any():
        raise ValueError("Non-positive catalogue energy")
    return result


def read_csv(path, *, old=False):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="gb18030")
    normalized = normalize(raw, old=old)
    if old:
        normalized["revision_state"] = raw["状态"]
        normalized["system"] = raw["系统"]
    return normalized, raw


def read_progress():
    names = [
        "date",
        "daily_track_m",
        "daily_transport_m",
        "daily_mean_m",
        "cumulative_track_m",
        "cumulative_transport_m",
        "cumulative_mean_m",
    ]
    progress = pd.read_excel(PROGRESS, header=None, skiprows=2, names=names, engine="openpyxl")
    progress["date"] = pd.to_datetime(progress.date, unit="D", origin="1899-12-30")
    if progress.date.diff().dropna().ne(pd.Timedelta(days=1)).any():
        raise ValueError("Nonconsecutive dates in 7304 progress table")
    return progress.set_index("date")


def audit_workbook(main, raw):
    # The .xls starts with a raw BIFF2 stream, so use an explicit reader.
    workbook = xlrd.open_workbook(XLS, encoding_override="gb18030")
    sheet = workbook.sheet_by_index(0)
    xls_raw = pd.DataFrame(
        (sheet.row_values(row) for row in range(1, sheet.nrows)), columns=sheet.row_values(0)
    )
    xls = normalize(xls_raw)
    if not main.timestamp.equals(xls.timestamp):
        raise ValueError("The 7304 spreadsheet and current CSV event timestamps disagree")
    if not main[["raw_x_m", "raw_y_m", "raw_z_m"]].equals(xls[["raw_x_m", "raw_y_m", "raw_z_m"]]):
        raise ValueError("The 7304 spreadsheet and current CSV coordinates disagree")
    if not main.blast_status.equals(xls.blast_status):
        raise ValueError("The 7304 spreadsheet and CSV disagree on explicit blast flags")
    report = {
        "rows": len(xls),
        "timestamps_and_xyz_equal_in_row_order": True,
        "same_blast_flags_in_row_order": True,
        "max_absolute_energy_rounding_j": float((main.energy_j - xls.energy_j).abs().max()),
        "roadway_text_diff_rows": int(raw.巷道.ne(xls_raw.巷道).sum()),
        "roadway_explicit_sign_lost_in_csv_rows": int(
            (xls_raw.巷道.str.match(r"^\+") & ~raw.巷道.str.match(r"^\+")).sum()
        ),
    }
    return report, xls_raw


def audit_old(main, old):
    ranking = {"修正后": 2, "正常": 1, "被修正": 0}
    old_unique = (
        old.assign(revision_rank=old.revision_state.map(ranking))
        .sort_values("revision_rank", ascending=False, kind="stable")
        .drop_duplicates("timestamp")
    )
    current_overlap = main[main.timestamp.between(old.timestamp.min(), old.timestamp.max())]
    merged = current_overlap.merge(
        old_unique, on="timestamp", how="outer", indicator=True,
        suffixes=("_current", "_old"), validate="one_to_one",
    )
    matched = merged.loc[merged._merge.eq("both")].copy()
    xyz_current = matched[["raw_x_m_current", "raw_y_m_current", "raw_z_m_current"]].to_numpy()
    xyz_old = matched[["raw_x_m_old", "raw_y_m_old", "raw_z_m_old"]].to_numpy()
    difference_m = np.linalg.norm(xyz_current - xyz_old, axis=1)
    matched["coordinate_difference_m"] = difference_m
    fractional_energy_error = abs(matched.energy_j_current - matched.energy_j_old) / matched.energy_j_current
    conflicts = matched.loc[
        matched.blast_status_current.eq("yes") & matched.blast_status_old.eq("no")
    ]
    merged.loc[merged._merge.ne("both")].sort_values("timestamp").to_csv(
        HERE / "7304_overlap_unmatched.csv", index=False, float_format="%.12g"
    )
    conflicts.to_csv(HERE / "7304_blast_conflicts.csv", index=False)
    return {
        "interval_first_timestamp": old.timestamp.min().isoformat(),
        "interval_last_timestamp": old.timestamp.max().isoformat(),
        "old_raw_rows": len(old),
        "old_unique_timestamps": len(old_unique),
        "duplicate_old_rows": len(old) - len(old_unique),
        "old_revision_counts": old.revision_state.value_counts().to_dict(),
        "old_blast_counts": old.blast_status.value_counts().to_dict(),
        "old_system_counts": old.system.value_counts().to_dict(),
        "matched_unique_timestamps": len(matched),
        "only_current": int(merged._merge.eq("left_only").sum()),
        "only_old": int(merged._merge.eq("right_only").sum()),
        "matched_max_coordinate_difference_m": float(difference_m.max()),
        "matched_median_fractional_energy_difference": float(fractional_energy_error.median()),
        "matched_max_fractional_energy_difference": float(fractional_energy_error.max()),
        "explicit_blast_conflicts": [
            {
                "timestamp": row.timestamp.isoformat(),
                "energy_j_current": row.energy_j_current,
                "energy_j_old": row.energy_j_old,
            }
            for row in conflicts.itertuples()
        ],
    }


def make_catalogue(face, events, raw, roadway_text):
    if events.timestamp.duplicated().any():
        raise ValueError(f"Duplicate timestamps in current catalogue {face}")
    result = events.copy()
    result["catalogue"] = face
    result["face_prefix_match"] = events.position.str.match(face + r"(?!\d)")
    result["use_for_daily_counts"] = result.face_prefix_match & events.blast_status.ne("yes")
    result[["local_x_m", "local_y_m", "local_z_m"]] = (
        events[["raw_x_m", "raw_y_m", "raw_z_m"]].to_numpy() - ORIGIN_M
    )
    result["log10_energy_j"] = np.log10(result.energy_j)
    position_direction = result.position.str.extract(r"(面前|面后)\s*([+-]?\d+(?:\.\d+)?)")
    explicit_position = pd.to_numeric(position_direction[1]).abs() * position_direction[0].map(
        {"面前": 1.0, "面后": -1.0}
    )
    explicit_roadway = pd.to_numeric(roadway_text.where(roadway_text.str.fullmatch(r"[+-]\d+(?:\.\d+)?")))
    result["candidate_signed_face_distance_m"] = explicit_position.fillna(explicit_roadway)
    result["candidate_face_distance_basis"] = np.select(
        [explicit_position.notna(), explicit_roadway.notna()],
        ["explicit_face_direction", "explicit_roadway_sign"],
        default="unknown",
    )
    result["raw_note"] = raw.备注
    return result


def daily_counts(events, progress=None):
    times = events.timestamp.dt.normalize()
    start, end = times.min(), times.max()
    calendar = pd.date_range(start, end, name="date")
    candidates = events[events.use_for_daily_counts]
    selected = {
        "catalogue_total": events,
        "main_unmarked_total": candidates,
        "main_unmarked_lt100j": candidates[candidates.energy_j.lt(100)],
        "main_unmarked_100_lt1000j": candidates[candidates.energy_j.between(100, 1000, inclusive="left")],
        "main_unmarked_ge1000j": candidates[candidates.energy_j.ge(1000)],
        "main_unmarked_ge10000j": candidates[candidates.energy_j.ge(10000)],
    }
    day = pd.DataFrame(
        {
            name: rows.groupby(rows.timestamp.dt.normalize()).size().reindex(calendar, fill_value=0)
            for name, rows in selected.items()
        }
    )
    if progress is not None:
        day = day.join(progress)
    return day


def face_summary(events, day):
    energy = events.energy_j
    xyz = events[["local_x_m", "local_y_m", "local_z_m"]]
    blank_days = day.catalogue_total.eq(0)
    summary = {
        "first": events.timestamp.min().isoformat(),
        "last": events.timestamp.max().isoformat(),
        "rows": len(events),
        "main_face_prefix": int(events.face_prefix_match.sum()),
        "excluded_explicit_blast_rows": int(events.blast_status.eq("yes").sum()),
        "energy_lt100j_all_rows": int(energy.lt(100).sum()),
        "energy_quantiles_j_all_rows": energy.quantile([0, .01, .1, .5, .9, .99, 1]).to_dict(),
        "local_axis_limits_m_all_rows": {column: [xyz[column].min(), xyz[column].max()] for column in xyz},
        "candidate_signed_face_distance_bases": events.candidate_face_distance_basis.value_counts().to_dict(),
        "calendar_days": len(day),
        "catalogue_blank_days": [index.date().isoformat() for index in day.index[blank_days]],
        "daily_count_column_totals": day.filter(regex=r"^(catalogue|main_)").sum().to_dict(),
    }
    if "daily_mean_m" in day:
        summary |= {
            "progress_available_days_in_catalogue_period": int(day.daily_mean_m.notna().sum()),
            "blank_days_with_positive_progress": int((blank_days & day.daily_mean_m.gt(0)).sum()),
            "blank_days_with_zero_progress": int((blank_days & day.daily_mean_m.eq(0)).sum()),
            "blank_days_with_missing_progress": int((blank_days & day.daily_mean_m.isna()).sum()),
            "last_cumulative_mean_m": float(day.cumulative_mean_m.dropna().iloc[-1]),
        }
    return summary


def feature_frame(day, outcome):
    # Leave the two catalogue boundary days outside training and evaluation.
    data = day.iloc[1:-1].copy()
    prior = data[outcome].shift(1)
    data["prev7_mean"] = prior.rolling(HISTORY_DAYS).mean()
    data["log_count_lag1"] = np.log1p(prior)
    data["log_count_prev7"] = np.log1p(data.prev7_mean)
    records_present = data.catalogue_total.gt(0)
    data["coverage_sensitivity"] = records_present & records_present.shift(1).rolling(HISTORY_DAYS).min().eq(1)
    return data.dropna(subset=FEATURES)


def model_fit(train, outcome):
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
    return model.fit(train[FEATURES], train[outcome])


def checkpoint(model):
    scale, model_fit_result = model.steps[0][1], model.steps[1][1]
    return {
        "scaler_mean": scale.mean_.tolist(),
        "scaler_scale": scale.scale_.tolist(),
        "intercept": float(model_fit_result.intercept_),
        "coef": model_fit_result.coef_.tolist(),
    }


def date_range_info(frame):
    return {"start": frame.index.min().date().isoformat(), "end": frame.index.max().date().isoformat(), "n_days": len(frame)}


def fit_predict(source_day, target_day, outcome):
    source = feature_frame(source_day, outcome)
    target = feature_frame(target_day, outcome)
    split = target_day.index[len(target_day) // 2]
    train = target.loc[target.index < split]
    test = target.loc[target.index >= split]
    calibration = train.iloc[:CALIBRATION_DAYS]
    frozen = model_fit(source, outcome)
    local = model_fit(train, outcome)
    factor = calibration[outcome].sum() / frozen.predict(calibration[FEATURES]).sum()

    predictions = test[[outcome, "catalogue_total", "coverage_sensitivity"]].copy()
    predictions = predictions.rename(columns={outcome: "observed"})
    predictions["historical_7d_mean"] = test.prev7_mean
    predictions["target_train_mean"] = train[outcome].mean()
    predictions["target_retrain"] = local.predict(test[FEATURES])
    predictions["source_frozen"] = frozen.predict(test[FEATURES])
    predictions["source_with_target_30d_intercept"] = predictions.source_frozen * factor
    predictions.insert(0, "outcome", outcome)

    return predictions, {
        "feature_names": FEATURES,
        "history_days": HISTORY_DAYS,
        "source_fit": date_range_info(source),
        "local_fit": date_range_info(train),
        "target_calibration": date_range_info(calibration),
        "evaluation": date_range_info(test),
        "frozen_params": checkpoint(frozen),
        "local_params": checkpoint(local),
        "calibration_multiplier": float(factor),
    }


def evaluation_samples(frame):
    return {
        "all_holdout_calendar_days": frame,
        "catalogue_events_on_day_and_prior_7_days": frame[frame.coverage_sensitivity],
    }


def evaluate(predictions):
    forecast_columns = [
        "historical_7d_mean", "target_train_mean", "target_retrain",
        "source_frozen", "source_with_target_30d_intercept",
    ]
    rows = []
    for outcome, frame in predictions.groupby("outcome", sort=False):
        for scope, data in evaluation_samples(frame).items():
            for forecast in forecast_columns:
                actual, estimate = data.observed, data[forecast]
                err = estimate - actual
                rows.append(
                    {
                        "outcome": outcome,
                        "eval_scope": scope,
                        "model": forecast,
                        "n_days": len(data),
                        "observed_count": int(actual.sum()),
                        "observed_mean": float(actual.mean()),
                        "predicted_mean": float(estimate.mean()),
                        "mean_signed_error": float(err.mean()),
                        "mae": float(err.abs().mean()),
                        "rmse": float(np.sqrt(err.pow(2).mean())),
                        "mean_poisson_deviance": float(mean_poisson_deviance(actual, estimate.clip(lower=1e-6))),
                    }
                )
    return pd.DataFrame(rows)


def paired_uncertainty(predictions):
    # Keep calendar blocks intact when the coverage sensitivity omits dates.
    block_days = 14
    bootstrap_repetitions = 4000
    seed = 73047303
    calendar = pd.date_range(predictions.index.min(), predictions.index.max())
    block_index = pd.Series(np.arange(len(calendar)) // block_days, index=calendar)
    block_count = int(block_index.max()) + 1
    if block_count < 2:
        raise ValueError("At least two calendar blocks are required")
    rng = np.random.default_rng(seed)
    draws = rng.integers(block_count, size=(bootstrap_repetitions, block_count))
    block_weights = np.stack([np.bincount(draw, minlength=block_count) for draw in draws])
    comparisons = [
        ("source_frozen", "historical_7d_mean"),
        ("source_with_target_30d_intercept", "source_frozen"),
        ("source_with_target_30d_intercept", "target_retrain"),
    ]

    rows = []
    for outcome, frame in predictions.groupby("outcome", sort=False):
        for scope, data in evaluation_samples(frame).items():
            blocks = block_index.loc[data.index].to_numpy()
            count = np.bincount(blocks, minlength=block_count)
            sampled_count = block_weights @ count
            valid_draws = sampled_count > 0
            actual = data.observed.to_numpy()
            for model, reference in comparisons:
                model_estimate, reference_estimate = data[model].to_numpy(), data[reference].to_numpy()
                model_abs_error = np.abs(model_estimate - actual)
                reference_abs_error = np.abs(reference_estimate - actual)
                # Observed-only terms of Poisson deviance cancel in the paired difference.
                mu_model, mu_ref = model_estimate.clip(min=1e-6), reference_estimate.clip(min=1e-6)
                paired_delta = {
                    "mae": model_abs_error - reference_abs_error,
                    "mean_poisson_deviance": 2 * (mu_model - mu_ref + actual * np.log(mu_ref / mu_model)),
                }
                for metric, delta in paired_delta.items():
                    total = np.bincount(blocks, weights=delta, minlength=block_count)
                    samples = (block_weights[valid_draws] @ total) / sampled_count[valid_draws]
                    lower, upper = np.quantile(samples, [0.025, 0.975])
                    rows.append(
                        {
                            "outcome": outcome,
                            "eval_scope": scope,
                            "metric": metric,
                            "model": model,
                            "reference": reference,
                            "n_days": len(data),
                            "calendar_block_days": block_days,
                            "n_calendar_blocks": block_count,
                            "n_nonempty_blocks": int(np.count_nonzero(count)),
                            "bootstrap_repetitions": bootstrap_repetitions,
                            "valid_bootstrap_repetitions": int(valid_draws.sum()),
                            "rng_seed": seed,
                            "estimate_model_minus_reference": float(delta.mean()),
                            "percentile_95_low": float(lower),
                            "percentile_95_high": float(upper),
                        }
                    )
    return pd.DataFrame(rows)



def main():
    p7303, p7304 = DATA / "7303_all.csv", DATA / "7304_all.csv"
    csv03, raw03 = read_csv(p7303)
    csv04, raw04 = read_csv(p7304)
    old04, _ = read_csv(OLD, old=True)
    xls_report, xls_raw04 = audit_workbook(csv04, raw04)
    overlap_report = audit_old(csv04, old04)
    e03 = make_catalogue("7303", csv03, raw03, raw03.巷道)
    e04 = make_catalogue("7304", csv04, raw04, xls_raw04.巷道)
    progress = read_progress()
    d03, d04 = daily_counts(e03), daily_counts(e04, progress)

    pd.concat([e03, e04], ignore_index=True).to_csv(
        HERE / "events_local_m.csv", index=False, float_format="%.12g"
    )
    daily = pd.concat({"7303": d03, "7304": d04}, names=["face"])
    daily.to_csv(HERE / "daily_activity.csv", float_format="%.12g")
    report = {
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [p7303, p7304, XLS, PROGRESS, OLD]},
        "origin_m_raw_xyz": ORIGIN_M.tolist(),
        "7304_current_workbook_vs_csv": xls_report,
        "7304_current_vs_old": overlap_report,
        "7303": face_summary(e03, d03),
        "7304": face_summary(e04, d04),
        "7304_progress_dates_missing_daily_mean": [
            date.date().isoformat() for date in progress.index[progress.daily_mean_m.isna()]
        ],
    }
    (HERE / "data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    experiments = {}
    runs = []
    for outcome in ["main_unmarked_100_lt1000j", "main_unmarked_total"]:
        pred, metadata = fit_predict(d03, d04, outcome)
        runs.append(pred)
        experiments[outcome] = metadata
    (HERE / "model_parameters.json").write_text(json.dumps(experiments, indent=2) + "\n", encoding="utf-8")
    predictions = pd.concat(runs)
    predictions.to_csv(HERE / "target_predictions.csv")
    metrics = evaluate(predictions)
    metrics.to_csv(HERE / "transfer_metrics.csv", index=False)
    paired_uncertainty(predictions).to_csv(HERE / "transfer_paired_uncertainty.csv", index=False)
    print(metrics[["outcome", "eval_scope", "model", "n_days", "mae", "mean_poisson_deviance"]].to_string(index=False))


if __name__ == "__main__":
    main()

