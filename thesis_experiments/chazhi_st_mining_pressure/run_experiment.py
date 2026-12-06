"""Run the matched catalog and daily-report next-day backtests."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import gammaln, logsumexp, xlogy
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluation import metrics, paired_bootstrap


ROOT = Path(__file__).resolve().parent
START = "2020-02-24"
TRAIN_END = "2021-12-30"
VALIDATION_END = "2022-12-30"
CATALOG_END = "2024-01-18"
REPORT_REFIT_END = "2024-01-17"
REPORT_START = "2024-01-19"
REPORT_END = "2024-04-20"
THRESHOLD_J = 10_000
C_GRID = (0.01, 0.1, 1.0, 10.0)
ALPHA_GRID = (1.0, 0.1, 0.01, 0.001)
PRESSURE = ("stress_max_mpa", "stress_pos_m", "drill_max_kg_per_m", "drill_depth_m", "drill_pos_m")
REPORT_HISTORY = ("report_max_energy_j", "report_total_count")
CATALOG_HISTORY = ("n_ab", "n_cd", "energy_max_j")
PRODUCTION = ("report_advance_m",)
CUMULATIVE_ADVANCE = ("report_cumulative_m",)
EPS = 1e-12


def read_days(path):
    days = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    if not days.index.is_unique:
        raise ValueError(f"Duplicate dates in {path}")
    return days.sort_index()


def load_data():
    catalog = read_days(ROOT / "catalog_daily.csv")
    report = read_days(ROOT / "daily_reports.csv")
    calendar = pd.DataFrame(index=pd.date_range(report.index.min(), REPORT_END, name="date"))
    frame = calendar.join(catalog[list(CATALOG_HISTORY)]).join(report)
    numeric = CATALOG_HISTORY + PRESSURE + REPORT_HISTORY + PRODUCTION + CUMULATIVE_ADVANCE
    optional = ("relief_documented", "roof_avg_mpa", "roof_max_avg_mpa")
    for col in numeric + tuple(col for col in optional if col in frame):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame["catalog_any"] = frame["n_cd"].gt(0).where(frame["n_cd"].notna()).astype(float)
    frame["report_any"] = pd.to_numeric(frame["report_energy_ge_10000j"], errors="raise")
    observed_energy = frame["report_max_energy_j"].notna()
    assert frame.loc[observed_energy, "report_any"].eq(
        frame.loc[observed_energy, "report_max_energy_j"].ge(THRESHOLD_J)
    ).all()
    assert catalog.loc["2022", "n_cd"].agg(["size", "sum"]).tolist() == [365, 36]
    assert catalog.loc["2023-01-01":CATALOG_END, "n_cd"].agg(["size", "sum"]).tolist() == [383, 139]
    assert frame.loc[REPORT_START:REPORT_END].shape[0] == 93
    assert not (frame[list(CATALOG_HISTORY + REPORT_HISTORY + PRODUCTION)] < 0).any().any()
    assert frame.loc[REPORT_START:REPORT_END, "report_any"].agg(["count", "sum"]).tolist() == [93, 8]
    return frame


def make_features(frame, lag):
    """Shift onto the target-date axis before deriving any feature."""
    x = pd.DataFrame(index=frame.index)
    groups = {}
    for group, names in (
        ("production", PRODUCTION),
        ("cumulative_advance", CUMULATIVE_ADVANCE),
        ("catalog_history", CATALOG_HISTORY),
        ("report_history", REPORT_HISTORY),
    ):
        columns = []
        for col in names:
            previous = np.log1p(frame[col].shift(lag))
            summaries = {
                "recent": previous,
                "mean3": previous.rolling(3, min_periods=1).mean(),
                "mean9": previous.rolling(9, min_periods=1).mean(),
            }
            if group in ("catalog_history", "report_history"):
                summaries["ewma60"] = previous.ewm(
                    alpha=1 - np.exp(-1 / 60), adjust=False, ignore_na=False
                ).mean()
            if group != "catalog_history":
                summaries["recent_observed"] = previous.notna().astype(float)
                summaries["observed9"] = previous.notna().rolling(9, min_periods=1).sum()
            for name, values in summaries.items():
                column = f"{col}_{name}"
                x[column] = values
                columns.append(column)
        groups[group] = columns

    changed_fields = []
    frame = frame.copy()
    for names in (PRESSURE[:2], PRESSURE[2:]):
        readings = frame[list(names)]
        same = readings.notna().all(axis=1) & readings.eq(readings.shift(1)).all(axis=1)
        for name in names:
            changed = f"{name}_on_change"
            frame[changed] = frame[name].where(~same)
            changed_fields.append(changed)
    for group, names in (
        ("pressure", PRESSURE),
        ("pressure_on_change", changed_fields),
        ("roof", ("roof_avg_mpa", "roof_max_avg_mpa")),
        ("relief", ("relief_documented",)),
    ):
        values, availability = [], []
        for col in names:
            if col not in frame:
                continue
            previous = frame[col].shift(lag)
            x[f"{col}_recent"] = previous
            x[f"{col}_mean7"] = previous.rolling(7, min_periods=1).mean()
            x[f"{col}_recent_observed"] = previous.notna().astype(float)
            x[f"{col}_observed7"] = previous.notna().rolling(7, min_periods=1).sum()
            values.extend([f"{col}_recent", f"{col}_mean7"])
            availability.extend([f"{col}_recent_observed", f"{col}_observed7"])
        groups[group] = values
        groups[f"{group}_availability"] = availability
    return x, groups


def verify_feature_timing(frame, x, lag):
    for date in ("2022-01-01", "2023-01-01", REPORT_START, "2024-02-26"):
        first_unavailable = pd.Timestamp(date) - pd.Timedelta(days=lag - 1)
        changed = frame.copy()
        numeric = changed.select_dtypes(include="number").columns
        changed.loc[first_unavailable:, numeric] = 99
        recomputed, _ = make_features(changed, lag)
        pd.testing.assert_series_equal(recomputed.loc[date], x.loc[date])


def model_features(groups, target):
    prod = groups["production"]
    hist = prod + groups["catalog_history" if target == "catalog" else "report_history"]
    avail = groups["pressure_availability"]
    pressure = groups["pressure"]
    cumulative = hist + groups["cumulative_advance"]
    variants = {
        "climatology": [],
        "production": prod,
        "history": hist,
        "history_pressure_availability": hist + avail,
        "history_pressure": hist + avail + pressure,
        "history_pressure_on_change": hist + groups["pressure_on_change_availability"] + groups["pressure_on_change"],
        "history_cumulative_advance": cumulative,
        "history_cumulative_advance_pressure": cumulative + avail + pressure,
    }
    if target == "catalog":
        both = hist + groups["report_history"]
        variants |= {
            "history_plus_report_history": both,
            "history_plus_report_and_pressure": both + avail + pressure,
        }
    for group in ("roof", "relief"):
        if groups[group]:
            variants[f"history_pressure_plus_{group}"] = hist + avail + pressure + groups[group] + groups[
                f"{group}_availability"
            ]
    return variants


def fit(x, y, kind, penalty):
    if x.shape[1] == 0 or y.nunique() == 1:
        return float(y.mean())
    estimator = (
        LogisticRegression(C=penalty, max_iter=1000, solver="lbfgs")
        if kind == "occurrence"
        else PoissonRegressor(alpha=penalty, max_iter=1000, tol=1e-8)
    )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), estimator
    ).fit(x, y)


def predict(model, x, kind):
    if isinstance(model, float):
        return np.full(len(x), model)
    if kind == "occurrence":
        return model.predict_proba(x)[:, 1]
    return model.predict(x)


def poisson_nll(y, mu):
    return mu - xlogy(y, np.maximum(mu, EPS)) + gammaln(y + 1)


def select_penalty(x, y, train_dates, validation_dates, kind, base):
    y_train, y_val = y.loc[train_dates], y.loc[validation_dates].to_numpy()
    candidates = C_GRID if kind == "occurrence" else ALPHA_GRID
    selected = []
    for penalty in candidates[:1] if x.shape[1] == 0 else candidates:
        model = fit(x.loc[train_dates], y_train, kind, penalty)
        estimated = predict(model, x.loc[validation_dates], kind)
        losses = (y_val - estimated) ** 2 if kind == "occurrence" else poisson_nll(y_val, estimated)
        selected.append((penalty, float(np.mean(losses)), model))
    best = min(selected, key=lambda result: result[1])
    scores = [
        {**base, "component": kind, "penalty": penalty, "validation_score": score,
         "selected": penalty == best[0], "n_train": len(train_dates), "n_tune": len(validation_dates)}
        for penalty, score, _ in selected
    ]
    return best[0], best[2], scores


def make_predictions(frame, x, dates, target, variant, period, name, occurrence, count=None, count_x=None):
    rows = pd.DataFrame(index=dates)
    rows["target"] = target
    rows["model"] = name
    rows["variant"] = variant
    rows["period"] = period
    rows["y_any"] = frame.loc[dates, f"{target}_any"]
    rows["p_any"] = np.clip(predict(occurrence, x.loc[dates], "occurrence"), EPS, 1 - EPS)
    rows["y_count"] = np.nan
    rows["mu"] = np.nan
    rows["count_nll"] = np.nan
    if count is not None:
        rows["y_count"] = frame.loc[dates, "n_cd"]
        count_features = x if count_x is None else count_x
        lam = np.maximum(predict(count, count_features.loc[dates], "positive_excess"), EPS)
        p = rows["p_any"]
        rows["mu"] = p * (1 + lam)
        rows["count_nll"] = np.where(
            rows["y_any"].eq(1),
            -np.log(p) + poisson_nll(np.maximum(rows["y_count"] - 1, 0), lam),
            -np.log1p(-p),
        )
    return rows.reset_index()


def run_models(frame, lag):
    x, groups = make_features(frame, lag)
    verify_feature_timing(frame, x, lag)
    predictions, fit_log, features = [], [], []
    variant = f"lag{lag}"
    for target in ("catalog", "report"):
        y = frame[f"{target}_any"]
        labeled = y.loc[START:].dropna().index
        train = labeled[labeled <= TRAIN_END]
        validation = labeled[(labeled >= "2022-01-01") & (labeled <= "2022-12-31")]
        tune = validation[validation <= VALIDATION_END]
        evaluation = labeled[(labeled >= "2023-01-01") & (labeled <= CATALOG_END)]
        refit = labeled[labeled <= REPORT_REFIT_END]
        final = labeled[(labeled >= REPORT_START) & (labeled <= REPORT_END)]
        feature_sets = model_features(groups, target)
        fitted = {}
        for name, columns in feature_sets.items():
            base = {"target": target, "variant": variant, "model": name}
            model_x = x[columns]
            features.extend({**base, "feature": col} for col in columns)
            c, occurrence, scores = select_penalty(model_x, y, train, tune, "occurrence", base)
            fit_log.extend(scores)
            windows = {"validation": validation}
            count = None
            if target == "catalog":
                positive_train = train[y.loc[train].eq(1)]
                positive_tune = tune[y.loc[tune].eq(1)]
                _, count, scores = select_penalty(
                    model_x, frame["n_cd"] - 1, positive_train, positive_tune, "positive_excess", base
                )
                fit_log.extend(scores)
                windows["evaluation"] = evaluation
                fitted[name] = (occurrence, count)
            else:
                windows["overlap_evaluation"] = evaluation
            for period, dates in windows.items():
                predictions.append(
                    make_predictions(frame, model_x, dates, target, variant, period, name, occurrence, count)
                )
            if target == "report":
                refitted = fit(model_x.loc[refit], y.loc[refit], "occurrence", c)
                fit_log.append({
                    **base, "component": "report_93_refit", "penalty": c, "validation_score": np.nan,
                    "selected": True, "n_train": len(refit), "n_tune": 0,
                })
                predictions.append(
                    make_predictions(frame, model_x, final, target, variant, "report_93", name, refitted)
                )
        if target == "catalog":
            for name, occurrence_name, count_name in (
                ("pressure_in_occurrence_only", "history_pressure", "history"),
                ("pressure_in_positive_count_only", "history", "history_pressure"),
            ):
                for period, dates in (("validation", validation), ("evaluation", evaluation)):
                    predictions.append(make_predictions(
                        frame, x[feature_sets[occurrence_name]], dates, target, variant, period, name,
                        fitted[occurrence_name][0], fitted[count_name][1], x[feature_sets[count_name]],
                    ))
    return predictions, fit_log, features


def archived_baselines(frame):
    source = pd.read_csv(ROOT / "catalog_frozen_predictions.csv", parse_dates=["date"])
    source = source[source["split"].isin(["validation", "evaluation"])].copy()
    source = source[source["method"].isin(["history9", "HM"])]
    reference = frame["n_cd"].reindex(source["date"]).to_numpy()
    np.testing.assert_array_equal(reference, source["y"])
    rows = []
    for (date, period, method), group in source.groupby(["date", "split", "method"]):
        assert len(group) == {"history9": 1, "HM": 3}[method]
        y = int(group["y"].iat[0])
        rows.append({
            "date": date, "target": "catalog", "period": period, "variant": "archived", "model": method,
            "y_count": y, "y_any": int(y > 0), "mu": group["mu"].mean(),
            "p_any": group["occurrence_probability"].mean(),
            "count_nll": -logsumexp(-group["poisson_nll"]) + np.log(len(group)),
        })
    return pd.DataFrame(rows)


def paired_results(predictions):
    pairs = [
        ("production", "history", None),
        ("history", "history_pressure_availability", None),
        ("history", "history_pressure", None),
        ("history_pressure_availability", "history_pressure", None),
        ("history", "history_pressure_on_change", None),
        ("history_pressure", "history_pressure_on_change", None),
        ("history_cumulative_advance", "history_cumulative_advance_pressure", None),
        ("production", "history_pressure", "report"),
        ("history", "history_plus_report_history", "catalog"),
        ("history_plus_report_history", "history_plus_report_and_pressure", "catalog"),
        ("history", "pressure_in_occurrence_only", "catalog"),
        ("history", "pressure_in_positive_count_only", "catalog"),
    ]
    scores = []
    for reference, candidate, target in pairs:
        subset = predictions[predictions["model"].isin([reference, candidate])]
        if target is not None:
            subset = subset[subset["target"].eq(target)]
        for length in (7, 14):
            scores.append(paired_bootstrap(subset, reference, candidate, block_days=length))
    catalog = predictions[predictions["target"].eq("catalog")]
    for reference in ("history9", "HM"):
        archived = catalog[catalog["model"].eq(reference)]
        for variant in ("lag1", "lag2"):
            candidate = "history_pressure"
            fitted = catalog[catalog["variant"].eq(variant) & catalog["model"].eq(candidate)]
            comparison = pd.concat([archived.assign(variant=variant), fitted], ignore_index=True)
            for length in (7, 14):
                scores.append(paired_bootstrap(comparison, reference, candidate, block_days=length))
    return pd.concat(scores, ignore_index=True)


def export(out, frame, predictions, fit_log, features):
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.concat(predictions, ignore_index=True).sort_values(["target", "period", "variant", "model", "date"])
    if pred.duplicated(["target", "variant", "model", "date"]).any():
        raise ValueError("Duplicated model/date predictions")
    pred["production_status"] = frame["production_opinion_raw"].reindex(pred["date"]).to_numpy()
    pred["production_status"] = pred["production_status"].fillna("未填报")
    quarter = pred["date"].dt.to_period("Q").astype(str)
    quarter_metrics = metrics(pred.assign(period=pred["period"] + "/" + quarter)).query("period != 'all'")
    production_metrics = metrics(pred.assign(period=pred["period"] + "/" + pred["production_status"])).query(
        "period != 'all'"
    )
    report_pred = pred[pred["target"].eq("report")].copy()
    total = frame["report_total_count"].reindex(report_pred["date"])
    report_activity = np.select(
        [total.eq(0), total.gt(0)], ["reported_total_zero", "reported_total_positive"], default="total_missing"
    )
    report_activity_metrics = metrics(report_pred.assign(period=report_pred["period"] + "/" + report_activity))
    final_report = report_pred[report_pred["period"].eq("report_93")]
    cluster_dates = final_report["date"].between("2024-02-23", "2024-02-28")
    cluster_sensitivity = metrics(final_report.loc[~cluster_dates].assign(period="exclude_2024-02-23_to_28"))
    overlap = frame.loc[:CATALOG_END, ["catalog_any", "report_any", "energy_max_j", "report_max_energy_j"]].dropna(
        subset=["catalog_any", "report_any"]
    )
    overlap["same_binary_outcome"] = overlap["catalog_any"].eq(overlap["report_any"])
    checks = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [ROOT / "catalog_daily.csv", ROOT / "daily_reports.csv",
                         ROOT / "catalog_frozen_predictions.csv"]
        },
        "calendar_93": len(frame.loc[REPORT_START:REPORT_END]),
        "labelled_93": int(frame.loc[REPORT_START:REPORT_END, "report_any"].count()),
        "positive_93": int(frame.loc[REPORT_START:REPORT_END, "report_any"].sum()),
        "overlap_jointly_labelled": len(overlap),
        "overlap_binary_agreement": int(overlap["same_binary_outcome"].sum()),
        "feature_future_perturbation_passed": True,
    }
    tables = {
        "predictions": pred, "metrics": metrics(pred), "metrics_quarter": quarter_metrics,
        "metrics_production_status": production_metrics, "paired_intervals": paired_results(pred),
        "metrics_report_activity": report_activity_metrics.query("period != 'all'"),
        "report_cluster_sensitivity": cluster_sensitivity.query("period != 'all' and stratum == 'all'"),
        "fit_log": pd.DataFrame(fit_log), "feature_sets": pd.DataFrame(features),
        "catalog_report_label_check": overlap.reset_index(),
    }
    with TemporaryDirectory(dir=out, prefix=".staging-") as staging:
        staged = Path(staging)
        for name, table in tables.items():
            table.to_csv(staged / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
        checks["result_sha256"] = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sorted(staged.glob("*.csv"))
        }
        (staged / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for file in checks["result_sha256"]:
            (staged / file).replace(out / file)
        (staged / "checks.json").replace(out / "checks.json")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        parser.error("--out must be inside the experiment directory")
    frame = load_data()
    predictions, fit_log, features = [archived_baselines(frame)], [], []
    with threadpool_limits(limits=1):
        for lag in (1, 2):
            daily_preds, daily_log, daily_features = run_models(frame, lag)
            predictions.extend(daily_preds)
            fit_log.extend(daily_log)
            features.extend(daily_features)
    print(json.dumps(export(out, frame, predictions, fit_log, features), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
