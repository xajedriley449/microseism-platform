"""Run the bounded CPU count heads for the 6306 and 1208 historical replay."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.special import gammaln
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SITE_6306 = ROOT.parent / "chazhi_6306_new6"
SITE_1208 = ROOT.parent / "chazhi_1208_new6"
OUT = ROOT / "results/statistical_forecast_v4"
sys.dont_write_bytecode = True
sys.path[:0] = [str(SITE_6306 / "scripts"), str(SITE_1208 / "src")]

import run_new6_kde_matched_ablation as kde
from spatial_pilot_data import load_spatial_pilot

CATALOG_6306 = SITE_6306 / "data/source/events_local.csv"
REPORTS_6306 = SITE_6306 / "data/reference/production_daily.csv"
PILOT_ROOT = SITE_1208 / "results/new6_spatial_pilot_v1"
LEDGER_1208 = SITE_1208 / "data/source/daily_catalog.csv"
COUNTS_REFERENCE_6306 = SITE_6306 / "results/new6_count_field_integration_v1/daily_predictions.csv"
SPLITS_6306 = {
    "train": ("2020-02-14", "2021-12-31"),
    "validation": ("2022-01-01", "2022-12-31"),
    "evaluation": ("2023-01-01", "2024-01-18"),
}
SPLITS = ("train", "validation", "evaluation")
METHODS = ("train_mean", "history9", "poisson", "hgb")
WINDOWS = (1, 3, 9)
HGB_CONFIGS = ((7, 15), (15, 30))
LOWER_MU = 0.01
FIXED_HGB = {"loss": "poisson", "learning_rate": 0.05, "max_iter": 120, "early_stopping": False,
             "l2_regularization": 1.0, "random_state": 0}
FEATURES = tuple(
    column for width in WINDOWS for column in
    (f"ab_mean_{width}d", f"cd_mean_{width}d", f"known_{width}d")
) + ("coverage_event_day_fraction", "daily_advance_d2_m", "net_advance_d9_d2_m",
     "daily_advance_missing", "net_advance_missing")


@dataclass(frozen=True)
class SiteData:
    observations: dict
    raw_events: Counter
    report_zeros: set
    labels: dict
    reports: dict
    cohort_checks: dict


def date_range(start, end):
    start, end = map(date.fromisoformat, (start, end))
    return [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]


def lagged(day, lag):
    return (day - timedelta(days=lag)).isoformat()


def nonnegative(raw):
    if not raw:
        return None
    value = float(raw)
    return value if math.isfinite(value) and value >= 0 else None


def read_6306():
    rows = kde.read_csv(CATALOG_6306)
    axes = kde.domain_axes(kde.DOMAIN)[::-1]
    observations = {day: [0, 0] for day in date_range(SPLITS_6306["train"][0], SPLITS_6306["evaluation"][1])}
    raw_events = Counter()
    eval_cd_keys = set()
    for row in rows:
        timestamp = datetime.fromisoformat(row["timestamp"])
        day = timestamp.date().isoformat()
        if timestamp.utcoffset() != timedelta(hours=8) or day not in observations:
            raise ValueError(f"6306 event has unexpected timestamp: {row['timestamp']}")
        raw_events[day] += 1
        coords = tuple(float(row[key]) for key in ("z_m", "local_y_m", "local_x_m"))
        if kde.cell_indices(coords, axes) is None:
            continue
        is_cd = float(row["energy_j"]) >= 10000
        if is_cd != (int(row["energy_band"]) >= 2):
            raise ValueError(f"Energy and band disagree: {row['event_id']}")
        observations[day][is_cd] += 1
        if is_cd and day >= SPLITS_6306["validation"][0]:
            eval_cd_keys.add((day, row["source_row"], row["event_id"], coords))
    assert (min(raw_events), max(raw_events)) == (SPLITS_6306["train"][0], SPLITS_6306["evaluation"][1])
    canonical = {
        (day, row["source_row"], row["event_id"], tuple(map(float, (row["z_m"], row["y_m"], row["x_m"]))))
        for split in SPLITS[1:] for day, records in kde.target_events(split, axes).items() for row in records
    }
    assert eval_cd_keys == canonical
    labels = {
        split: {day: tuple(observations[day]) for day in date_range(*bounds)}
        for split, bounds in SPLITS_6306.items()
    }
    ref_held = {
        (row["split"], row["date"]): int(row["n_cd"])
        for row in kde.read_csv(COUNTS_REFERENCE_6306) if row["split"] in SPLITS[1:]
    }
    assert ref_held == {(split, day): counts[1] for split in SPLITS[1:] for day, counts in labels[split].items()}
    reports = {}
    for row in kde.read_csv(REPORTS_6306):
        day = row["source_day"]
        if day in reports:
            raise ValueError(f"Duplicate 6306 report: {day}")
        reports[day] = (
            nonnegative(row["advance_m"]) if row["advance_valid"] == "1" else None,
            nonnegative(row["cumulative_m"]) if row["chainage_valid"] == "1" else None,
            row["source_rows"],
        )
    return SiteData(observations, raw_events, set(), labels, reports, {
        "matched_canonical_continuous_validation_evaluation_event_keys": len(canonical),
        "matched_heldout_daily_labels_to_6306_count_field_archive": len(ref_held),
        "catalogue_first_date": min(raw_events), "catalogue_last_date": max(raw_events),
        "catalogue_raw_event_rows_all_coordinates_and_bands": len(rows),
        "catalogue_days_without_records_within_full_range": len(observations) - len(raw_events),
    })


def read_1208():
    data = load_spatial_pilot(SITE_1208)
    observations, reports, report_zeros, labels = {}, {}, set(), {}
    raw_events = Counter()
    for row in kde.read_csv(LEDGER_1208):
        day = row["date"]
        event = data.catalog_days[day]
        n = len(event.event_ids)
        if n:
            cd = int(np.count_nonzero(event.bands >= 2))
            observations[day] = (n - cd, cd)
            raw_events[day] = n
        elif row["catalog_status"] == "report_confirmed_zero":
            if not row["sos_report_source"] or row["n_cd"] != "0":
                raise ValueError(f"1208 has incomplete zero-day provenance: {day}")
            report_zeros.add(day)
        daily = nonnegative(row["direct_report_daily_advance_m"])
        cumulative = nonnegative(row["direct_report_cumulative_m"])
        if daily is not None or cumulative is not None:
            if not row["sos_report_source"]:
                raise ValueError(f"1208 has no source for direct report: {day}")
            reports[day] = (daily, cumulative, row["sos_report_source"])
    for split in SPLITS:
        labels[split] = {
            day: (
                len(data.catalog_days[day].event_ids) - data.days[day].n_cd,
                data.days[day].n_cd,
            )
            for day in data.splits[split]
        }
    assert {
        (row["split"], row["date"]): int(row["n_cd"]) for row in kde.read_csv(PILOT_ROOT / "cohort.csv")
    } == {(split, day): counts[1] for split in SPLITS for day, counts in labels[split].items()}
    return SiteData(observations, raw_events, report_zeros, labels, reports, {
        "frozen_spatial_pilot": data.checks,
        "matched_frozen_daily_label_rows": sum(map(len, labels.values())),
        "direct_reports_with_either_daily_or_cumulative_advance": len(reports),
        "raw_nonempty_catalogue_days": len(raw_events),
        "sos_verified_zero_days_in_complete_source_ledger": len(report_zeros),
    })


def features(site, data):
    trace, raw, y, groups = [], [], [], {}
    for split, labels in data.labels.items():
        groups[split] = []
        for day, (_target_ab, target_cd) in labels.items():
            when = date.fromisoformat(day)
            lags = [lagged(when, lag) for lag in range(1, 10)]
            groups[split].append(len(y))
            y.append(target_cd)
            known = [data.observations.get(prior) for prior in lags]
            sos_used = []
            for i, prior in enumerate(lags[1:], start=1):
                if known[i] is None and prior in data.report_zeros:
                    known[i] = (0, 0)
                    sos_used.append(prior)
            available = [counts for counts in known if counts is not None]
            raw_days = sum(bool(data.raw_events[prior]) for prior in lags)
            assert raw_days <= len(available)
            coverage_fraction = raw_days / len(available) if available else np.nan
            audited = {
                "site": site, "split": split, "date": day, "n_cd": target_cd,
                "coverage_proxy_days": raw_days,
                "catalogue_history_unknown_dates": "|".join(prior for prior, value in zip(lags, known, strict=True)
                                                            if value is None),
                "sos_retrospective_zero_used_dates": "|".join(sos_used),
                "sos_d1_zero_not_used": int(lags[0] in data.report_zeros),
            }
            values = []
            for width in WINDOWS:
                window = [counts for counts in known[:width] if counts is not None]
                count = len(window)
                a, c = (sum(row[i] for row in window) for i in range(2))
                values.extend((a / count if count else np.nan, c / count if count else np.nan, count))
                audited.update({f"known_{width}d": count, f"ab_sum_{width}d": a, f"cd_sum_{width}d": c})
            daily, latest_c, latest_source = data.reports.get(lags[1], (None, None, ""))
            _, oldest_c, oldest_source = data.reports.get(lags[8], (None, None, ""))
            difference = latest_c - oldest_c if latest_c is not None and oldest_c is not None else None
            if difference is None:
                status, net = "missing_endpoint", None
            elif difference < -1e-8:
                status, net = "negative_difference", None
            else:
                status, net = "observed", max(0.0, difference)
            values.extend((coverage_fraction, daily, net, int(daily is None), int(net is None)))
            raw.append(values)
            audited.update({
                "report_day_d2": lags[1], "report_source_d2": latest_source,
                "report_day_d9": lags[8], "report_source_d9": oldest_source,
                "chainage_d2_m": latest_c, "chainage_d9_m": oldest_c,
                "signed_net_advance_d9_d2_m": difference, "net_advance_status": status,
            })
            audited.update({name: None if value is None or not math.isfinite(value) else value
                            for name, value in zip(FEATURES, values, strict=True)})
            trace.append(audited)
    return np.asarray(raw, dtype=np.float64), np.asarray(y), groups, trace


def nll(y, mu):
    return mu - y * np.log(mu) + gammaln(y + 1)


def bounded(values, upper):
    if not np.isfinite(values).all():
        raise ValueError("A count head returned nonfinite predictions")
    return np.clip(values, LOWER_MU, upper)


def imputation_values(x, training_labels):
    medians = np.asarray([
        np.median(column[~np.isnan(column)]) if np.any(~np.isnan(column)) else 0.0
        for column in x.T
    ])
    # Zero-known-day windows are treated as missing, so give the mean daily
    # count of that band in the fit interval before exposing the known-day count.
    for j in range(0, 3 * len(WINDOWS), 3):
        medians[j:j + 2] = training_labels.mean(axis=0)
    return medians


def config_candidate(config):
    leaves, min_samples = config
    return HistGradientBoostingRegressor(**FIXED_HGB, max_leaf_nodes=leaves, min_samples_leaf=min_samples)


def select_hgb(site, x, y, band_targets, train_dates):
    n = int(len(x) * 0.8)
    fills = imputation_values(x[:n], band_targets[:n])
    prepared = np.where(np.isnan(x), fills, x)
    upper = max(1, int(y[:n].max()))
    trace = []
    for config in HGB_CONFIGS:
        hgb = config_candidate(config).fit(prepared[:n], y[:n])
        mu = bounded(hgb.predict(prepared[n:]), upper)
        trace.append({
            "site": site, "max_leaf_nodes": config[0], "min_samples_leaf": config[1],
            "inner_fit_start": train_dates[0], "inner_fit_end": train_dates[n - 1],
            "inner_fit_days": n, "inner_validation_start": train_dates[n],
            "inner_validation_end": train_dates[-1], "inner_validation_days": len(x) - n,
            "inner_fit_upper_mu": upper, "inner_validation_full_poisson_nll": float(nll(y[n:], mu).mean()),
        })
    best = min(range(len(trace)), key=lambda i: trace[i]["inner_validation_full_poisson_nll"])
    for i, row in enumerate(trace):
        row["selected"] = i == best
    return HGB_CONFIGS[best], trace, fills


def fit_and_predict(site, data):
    x, y, groups, trace = features(site, data)
    train = groups["train"]
    train_dates = tuple(data.labels["train"])
    band_targets = np.asarray(tuple(data.labels["train"].values()))
    assert np.array_equal(y[train], band_targets[:, 1])
    assert all(train_dates[i] < train_dates[i + 1] for i in range(len(train_dates) - 1))
    best_hgb, inner, inner_fills = select_hgb(site, x[train], y[train], band_targets, train_dates)
    fills = imputation_values(x[train], band_targets)
    means = y[train].mean()
    upper = max(1, int(y[train].max()))
    prepared = np.where(np.isnan(x), fills, x)
    scaler = StandardScaler().fit(prepared[train])
    poisson = PoissonRegressor(alpha=0.1, max_iter=1000)
    poisson.fit(scaler.transform(prepared[train]), y[train])
    if poisson.n_iter_ >= poisson.max_iter:
        raise RuntimeError(f"Poisson regression did not converge for {site}")
    hgb = config_candidate(best_hgb).fit(prepared[train], y[train])

    def predict(idx):
        design = prepared[idx]
        values = (np.full(len(idx), means), design[:, FEATURES.index("cd_mean_9d")],
                  poisson.predict(scaler.transform(design)), hgb.predict(design))
        return {method: bounded(value, upper) for method, value in zip(METHODS, values, strict=True)}

    v_idx = groups["validation"]
    validation = predict(v_idx)
    val_means = {method: float(nll(y[v_idx], predictions).mean()) for method, predictions in validation.items()}
    selection = {
        "selected": min(METHODS, key=val_means.get),
        "simple": min(METHODS[:3], key=val_means.get),
    }
    output = []
    for split, predictions in (("validation", validation), ("evaluation", predict(groups["evaluation"]))):
        idx = groups[split]
        for method, mus in predictions.items():
            for i, mu, score in zip(idx, mus, nll(y[idx], mus), strict=True):
                output.append({
                    "site": site, "split": split, "date": trace[i]["date"], "method": method,
                    "n_cd": int(y[i]), "mu": float(mu), "poisson_nll": float(score),
                    "coverage_proxy_days": trace[i]["coverage_proxy_days"], "p_any": float(-np.expm1(-mu)),
                })
    counters = {}
    for split, idx in groups.items():
        counters[split] = {
            "dates": len(idx), "first_date": trace[idx[0]]["date"], "last_date": trace[idx[-1]]["date"],
            "cd_events": int(y[idx].sum()), "positive_days": int(np.count_nonzero(y[idx])),
            "coverage_proxy_at_least_seven_days": sum(trace[i]["coverage_proxy_days"] >= 7 for i in idx),
            "coverage_proxy_histogram": dict(sorted(Counter(trace[i]["coverage_proxy_days"] for i in idx).items())),
            "history_windows_with_no_known_days": {
                str(width): sum(trace[i][f"known_{width}d"] == 0 for i in idx) for width in WINDOWS
            },
            "history_windows_with_some_missing_days": {
                str(width): sum(trace[i][f"known_{width}d"] < width for i in idx) for width in WINDOWS
            },
            "sos_d1_certified_zero_withheld": sum(trace[i]["sos_d1_zero_not_used"] for i in idx),
            "missing_d2_daily_advance": sum(trace[i]["daily_advance_missing"] for i in idx),
            "d9_to_d2_advance_status": dict(Counter(trace[i]["net_advance_status"] for i in idx)),
        }
    audit = {
        **data.cohort_checks, "split_support": counters, "full_fit_daily_mean_cd": float(means),
        "full_fit_upper_mu": upper, "full_fit_imputation_by_feature": dict(zip(FEATURES, fills.tolist(), strict=True)),
        "inner_fit_imputation_by_feature": dict(zip(FEATURES, inner_fills.tolist(), strict=True)),
        "full_fit_poisson_scaler_mean": dict(zip(FEATURES, scaler.mean_.tolist(), strict=True)),
        "full_fit_poisson_scaler_std_or_one": dict(zip(FEATURES, scaler.scale_.tolist(), strict=True)),
        "poisson_iter": int(poisson.n_iter_), "hgb_selected_leaves_and_min_samples": best_hgb,
        "validation_full_poisson_nll": val_means, "count_head_choices_from_existing_validation_only": selection,
    }
    return output, trace, inner, selection, audit


def main():
    source_paths = (
        Path(__file__), OUT / "实验方案.md", kde.DOMAIN, kde.CANONICAL, CATALOG_6306, REPORTS_6306,
        COUNTS_REFERENCE_6306, Path(kde.__file__), SITE_6306 / "src/spatial_metric_repair.py",
        SITE_1208 / "config/spatial_pilot.json", SITE_1208 / "config/domain.json",
        SITE_1208 / "data/source/events_local.csv", LEDGER_1208, SITE_1208 / "data/source/k47_section_layers.csv",
        SITE_1208 / "src/catalog.py", SITE_1208 / "src/spatial_pilot_data.py", PILOT_ROOT / "cohort.csv",
    )
    hashes = {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in source_paths}
    predictions, audited_features, training = [], [], []
    selection, audits = {}, {}
    with threadpool_limits(limits=1):
        for site, loader in (("6306", read_6306), ("1208", read_1208)):
            scores, trace, inner, selection[site], audits[site] = fit_and_predict(site, loader())
            predictions.extend(scores)
            audited_features.extend(trace)
            training.extend(inner)
    assert hashes == {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in source_paths}
    assert len(predictions) == len(METHODS) * (365 + 383 + 31 + 120)
    assert len({(r["site"], r["split"], r["date"], r["method"]) for r in predictions}) == len(predictions)
    for filename, rows in (
        ("count_predictions.csv", predictions), ("count_features_audit.csv", audited_features),
        ("count_training_selection.csv", training),
    ):
        kde.write_csv(OUT / filename, rows)
    kde.write_json(OUT / "count_selection.json", selection)
    kde.write_json(OUT / "count_audit.json", {
        "status": "completed", "forecast_issue": "D 00:00 Asia/Shanghai",
        "features_in_order": FEATURES, "feature_history_scope": "D−9…D−1 local-domain catalogued counts",
        "history_window_policy": "sum over known days / known days; empty windows use fitted A+B or C+D daily train mean",
        "raw_event_coverage_scope": "any raw catalogue record, any energy or coordinate, D−9…D−1",
        "coverage_fraction": "raw nonempty history days / known history days; no known days uses fitted median",
        "6306_input_known_day_rule": "full calendar within catalogue range; outside range is missing",
        "1208_input_known_day_rule": "nonempty prior catalogue or SOS full-day confirmed zero for D−2 or older",
        "1208_target_rule": "existing historical spatial-pilot cohort confirmed by target-date SOS, used for sample and labels only",
        "d2_advance_policy": "direct D−2 report only, net endpoints D−2 and D−9; negative net difference is missing",
        "report_historical_availability_verified": False,
        "missing_continuous_imputation": "fit medians except empty window history rates use fitted band daily means",
        "hgb_fixed_parameters": FIXED_HGB, "poisson_alpha": 0.1, "lower_mu": LOWER_MU,
        "no_outcome_inputs_no_refit_after_train": True, "source_sha256": hashes, "source_hashes_unchanged": True,
        "fit_device": "CPU, one numerical thread", "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "sites": audits,
    })
    print(f"Wrote {len(predictions)} scored rows to {OUT}")
    for site in selection:
        print(site, selection[site], audits[site]["validation_full_poisson_nll"])


if __name__ == "__main__":
    main()
