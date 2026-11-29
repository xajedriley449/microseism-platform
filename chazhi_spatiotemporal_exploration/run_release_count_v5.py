"""Fit and apply the release-cohort History9 and calibrated Poisson count heads."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime, timedelta
from math import exp, expm1, isclose, lgamma, log, log1p
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
RELEASE = WORKSPACE / "chazhi_st_release_benchmark"
OUT = ROOT / "results/release_statistical_reference_v5"
COMMON_DAYS = RELEASE / "cohorts/days.csv"
COMMON_EVENTS = RELEASE / "cohorts/events.csv"
COMMON_MANIFEST = RELEASE / "cohorts/manifest.json"
ASSISTED_DAYS = RELEASE / "report_assisted_6306/evaluation_days.csv"
ASSISTED_MANIFEST = RELEASE / "report_assisted_6306/audit.json"
PILOT = WORKSPACE / "chazhi_1208_new6"
LEDGER = PILOT / "data/source/daily_catalog.csv"
SOS = PILOT / "data/raw/monitoring/sos_observation_calendar.csv"
PILOT_COHORT = PILOT / "results/new6_spatial_pilot_v1/cohort.csv"
SPLITS = ("train", "validation", "evaluation")
STRICT_SUPPORT = {"6306": ((433, 415), (119, 33), (254, 137)),
                  "1208": ((241, 83), (31, 56), (120, 105))}
METHODS = ("history9", "calibrated_poisson")
ALPHA, LOWER = 0.1, 0.01


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def index(rows, *columns):
    output = {}
    for row in rows:
        key = tuple(row[col] for col in columns)
        if key in output:
            raise ValueError(f"Duplicate {columns} key: {key}")
        output[key] = row
    return output


def prior_dates(day):
    origin = date.fromisoformat(day)
    return [(origin - timedelta(days=i)).isoformat() for i in range(1, 10)]


def audit_common():
    manifest = read_json(COMMON_MANIFEST)
    for path in (COMMON_DAYS, COMMON_EVENTS):
        if manifest["output_sha256"][path.name] != sha256(path):
            raise ValueError(f"{path} differs from the frozen release manifest")
    days = index(read_csv(COMMON_DAYS), "site", "date")
    events = index(read_csv(COMMON_EVENTS), "site", "event_id")
    records, cd, blasts = Counter(), Counter(), Counter()
    for (site, event_id), event in events.items():
        timestamp = datetime.fromisoformat(event["timestamp"])
        key = (site, event["date"])
        high_energy = float(event["energy_j"]) >= 10000
        if (timestamp.date().isoformat() != key[1] or timestamp.utcoffset() != timedelta(hours=8)
                or event["split"] != days[key]["split"] or high_energy != (event["is_cd"] == "1")
                or high_energy != (int(event["energy_band"]) >= 2)):
            raise ValueError(f"Unexpected event time, split or energy for {site}/{event_id}")
        records[key] += 1
        if high_energy:
            cd[key] += 1
            blasts[key] += event["explicit_blast"] == "1"
    for key, row in days.items():
        fields = ("catalog_records", "catalog_cd_records", "catalog_explicit_blast_cd_records")
        if tuple(int(row[field]) for field in fields) != (records[key], cd[key], blasts[key]):
            raise ValueError(f"Common days and events disagree for {key}")
    return days, records, cd, len(events)


def audit_sos(days, records, cd):
    ledger = index(read_csv(LEDGER), "date")
    raw = index(read_csv(SOS), "date")
    assert ledger.keys() == raw.keys() == {(day,) for (site, day) in days if site == "1208"}
    verified_zeros = set()
    for (day,), row in ledger.items():
        sos = raw[day,]
        key = ("1208", day)
        if (int(sos["catalog_count"]), int(sos["catalog_cd_count"])) != (records[key], cd[key]):
            raise ValueError(f"Raw SOS and common catalogue disagree for {day}")
        if row["catalog_status"] == "report_confirmed_zero":
            if (records[key] or row["n_cd"] != "0" or row["sos_report_source"] != sos["source_path"]
                    or not sos["source_path"] or int(sos["number_of_full_day_primary_reports"]) < 1
                    or sos["report_count"] != "0" or sos["report_cd_count"] != "0"
                    or sos["matches_total_count"] != "True" or sos["matches_cd_count"] != "True"):
                raise ValueError(f"Incomplete SOS zero provenance for {day}")
            verified_zeros.add(day)
        common = days[key]
        if common["event_process_strict"] == "1":
            if (common["target_count_basis"] != "sos_cd_reconciled" or common["target_ok"] != "1"
                    or int(common["target_cd_count"]) != cd[key] or int(common["sos_cd_count"]) != cd[key]
                    or int(common["sos_full_day_count"]) < 1 or sos["matches_cd_count"] != "True"
                    or int(sos["report_cd_count"]) != cd[key] or not sos["source_path"]):
                raise ValueError(f"Incomplete SOS target provenance for {day}")
    pilot = index(read_csv(PILOT_COHORT), "split", "date")
    expected = {
        (row["split"], day): cd["1208", day] for (site, day), row in days.items()
        if site == "1208" and row["event_process_strict"] == "1"
    }
    assert {(split, day): int(row["n_cd"]) for (split, day), row in pilot.items()} == expected
    return verified_zeros


def support(rows):
    return len(rows), sum(row["n_observed"] for row in rows)


def day_record(site, cohort, split, day, actual, basis, records, cd, report_zeros=()):
    zeros = set(report_zeros)
    previous = prior_dates(day)
    if not zeros.issubset(previous[1:]) or any(records[site, d] for d in zeros):
        raise ValueError(f"Invalid forecast report-zero inputs for {site}/{day}: {zeros}")
    known = [d for d in previous if records[site, d] or d in zeros]
    count = sum(cd[site, d] for d in known)
    return {
        "site": site, "cohort": cohort, "split": split, "date": day, "n_observed": actual,
        "target_count_basis": basis,
        "history_start": previous[-1], "history_end": previous[0],
        "effective_history_days": len(known), "history_n_cd": count,
        "history_report_zero_dates": "|".join(d for d in previous if d in zeros),
        "history_unknown_dates": "|".join(d for d in previous if d not in known),
    }


def strict_records(site, days, events, cd, sos_zeros):
    output = []
    for split, expected in zip(SPLITS, STRICT_SUPPORT[site], strict=True):
        rows = []
        for (source_site, day), row in sorted(days.items()):
            if source_site != site or row["split"] != split or row["event_process_strict"] != "1":
                continue
            if row["target_ok"] != "1" or int(row["target_cd_count"]) != cd[site, day]:
                raise ValueError(f"Unknown or conflicting target for {site}/{day}")
            previous = prior_dates(day)
            if site == "6306":
                if not all(events[site, d] for d in (day, *previous)):
                    raise ValueError(f"Unexpected strict catalogue blank for {day}")
                cohort, zeros = "strict", set()
            else:
                if any(not events[site, d] and d not in sos_zeros for d in previous):
                    raise ValueError(f"Unexpected unknown day in frozen SOS history for {day}")
                cohort, zeros = "sos", sos_zeros.intersection(previous[1:])
            rows.append(day_record(site, cohort, split, day, cd[site, day], row["target_count_basis"],
                                   events, cd, zeros))
        if support(rows) != expected:
            raise ValueError(f"Unexpected {site}/{split} support: {support(rows)}")
        output.extend(rows)
    return output


def assisted_records(days, records, cd):
    roster = index(read_csv(ASSISTED_DAYS), "date")
    expected = {(day,) for (site, day), row in days.items() if site == "6306" and row["split"] == "evaluation"}
    assert roster.keys() == expected
    output, unissued, unknown, additions = [], [], [], []
    for (day,), row in sorted(roster.items()):
        key = ("6306", day)
        if row["site"] != "6306" or row["old_strict"] != days[key]["event_process_strict"]:
            raise ValueError(f"Assisted and strict rosters disagree for {day}")
        zeros = row["prior_report_zero_dates_D2_to_D9"].split("|") if row["prior_report_zero_dates_D2_to_D9"] else []
        basis = row["target_count_basis"]
        actual = int(row["observed_cd"]) if row["observed_cd"] else None
        if (basis == "unknown" and (actual is not None or records[key])
                or basis == "catalog_activity_proxy" and (actual != cd[key] or not records[key])
                or basis == "raw_report_zero" and (actual != 0 or records[key] or int(row["target_zero_original_row"]) < 1)
                or basis not in ("unknown", "catalog_activity_proxy", "raw_report_zero")):
            raise ValueError(f"Invalid assisted target for {day}")
        record = day_record("6306", "assisted", "evaluation", day, actual, basis, records, cd, zeros)
        issued = record["effective_history_days"] == 9
        scored = issued and actual is not None
        if (len(set(zeros)) != len(zeros) or row["issued_by_prior_history"] != str(int(issued))
                or row["eligible_for_coverage_sensitivity"] != str(int(scored))
                or row["unsupported_prior_dates"] != record["history_unknown_dates"]):
            raise ValueError(f"Assisted input snapshot or enrollment differs for {day}")
        if scored:
            output.append(record)
            if row["old_strict"] == "0":
                additions.append(day)
        elif issued:
            unknown.append(day)
        else:
            unissued.append(day)
    manifest = read_json(ASSISTED_MANIFEST)
    assert support(output) == (313, 139)
    assert len(unknown) + len(output) == manifest["issued_days"]
    assert unknown == manifest["outcomes_unknown_after_issue"] and len(additions) == manifest["additional_days"]
    assert Counter(r["target_count_basis"] for r in output) == manifest["count_bases_on_scored_days"]
    return output, {"issued_days": len(unknown) + len(output), "scored_days": len(output),
                    "strict_days_included": len(output) - len(additions), "added_dates": additions,
                    "added_dates_with_cd": [r["date"] for r in output if r["n_observed"] and r["date"] in additions],
                    "issued_dates_with_unknown_outcomes_excluded": unknown, "unissued_dates": unissued,
                    "target_bases_on_scored_dates": manifest["count_bases_on_scored_days"]}


def raw_history(row, train_mean):
    days = row["effective_history_days"]
    return row["history_n_cd"] / days if days else train_mean


def predict_site(site, base_rows, assisted_rows):
    training = [row for row in base_rows if row["split"] == "train"]
    y = np.asarray([row["n_observed"] for row in training], dtype=float)
    train_mean, upper = float(y.mean()), int(y.max())
    dates = [row["date"] for row in training]
    first_validation = min(row["date"] for row in base_rows if row["split"] == "validation")
    first_evaluation = min(row["date"] for row in base_rows if row["split"] == "evaluation")
    assert dates == sorted(set(dates)) and dates[-1] < first_validation < first_evaluation
    assert all(row["history_end"] < row["date"] for row in (*base_rows, *assisted_rows))
    x = np.asarray([[log1p(raw_history(row, train_mean))] for row in training])
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    calibrator = PoissonRegressor(alpha=ALPHA, max_iter=1000, tol=1e-9).fit(z, y)
    if calibrator.n_iter_ >= calibrator.max_iter:
        raise RuntimeError(f"{site} calibration did not converge")
    fitted = calibrator.predict(z)
    max_gradient = max(abs(float((fitted - y).mean())),
                       abs(float(np.dot(z[:, 0], fitted - y) / len(y) + ALPHA * calibrator.coef_[0])))
    assert max_gradient < 1e-6
    output, groups = [], {}
    for row in (*base_rows, *assisted_rows):
        h9 = raw_history(row, train_mean)
        standardized = (log1p(h9) - scaler.mean_[0]) / scaler.scale_[0]
        calibrated = exp(calibrator.intercept_ + calibrator.coef_[0] * standardized)
        actual = row["n_observed"]
        groups.setdefault((row["cohort"], row["split"]), []).append(row)
        for method, expectation in zip(METHODS, (h9, calibrated), strict=True):
            mu = min(upper, max(LOWER, expectation))
            p_ge1 = -expm1(-mu)
            p_ge2 = p_ge1 - mu * exp(-mu)
            output.append({
                **row, "count_method": method, "mu": mu,
                "history9_raw_mean": h9, "history9_train_mean_fallback": int(row["effective_history_days"] == 0),
                "poisson_nll": mu - actual * log(mu) + lgamma(actual + 1),
                "p_ge1": p_ge1, "p_ge2": p_ge2,
                "brier_ge1": (p_ge1 - (actual >= 1)) ** 2, "brier_ge2": (p_ge2 - (actual >= 2)) ** 2,
            })
    audit_support = {}
    for (cohort, split), rows in groups.items():
        days, events = support(rows)
        grouped_scores = [r for r in output if r["cohort"] == cohort and r["split"] == split]
        nll = {method: float(np.mean([r["poisson_nll"] for r in grouped_scores if r["count_method"] == method]))
               for method in METHODS}
        audit_support[f"{cohort}/{split}"] = {
            "days": days, "events": events, "first_date": rows[0]["date"], "last_date": rows[-1]["date"],
            "positive_days": sum(row["n_observed"] > 0 for row in rows),
            "effective_history_day_histogram": dict(sorted(Counter(row["effective_history_days"] for row in rows).items())),
            "target_days_with_report_zero_history": sum(bool(row["history_report_zero_dates"]) for row in rows),
            "report_zero_occurrences_in_history": sum(len(row["history_report_zero_dates"].split("|"))
                                                      for row in rows if row["history_report_zero_dates"]),
            "mean_count_nll": nll,
        }
    training_digest = hashlib.sha256(
        "".join(f"{row['date']},{row['n_observed']},{row['history_n_cd']},{row['effective_history_days']}\n"
                for row in training).encode("ascii")
    ).hexdigest()
    return output, {
        "training_cohort": training[0]["cohort"], "training_dates": len(training),
        "training_first": dates[0], "training_last": dates[-1],
        "training_target_and_causal_history_digest_sha256": training_digest,
        "training_mean_count_fallback": train_mean, "prediction_upper_bound": upper,
        "standardization_mean": float(scaler.mean_[0]), "standardization_std": float(scaler.scale_[0]),
        "intercept": float(calibrator.intercept_), "standardized_coefficient": float(calibrator.coef_[0]),
        "fit_iterations": int(calibrator.n_iter_), "fit_max_absolute_gradient": max_gradient,
        "support": audit_support,
    }


def main():
    assisted_manifest = read_json(ASSISTED_MANIFEST)
    report_ancestry = {Path(path): digest for path, digest in assisted_manifest["source_sha256"].items()}
    sources = {Path(__file__), OUT / "锁定方案.md", COMMON_DAYS, COMMON_EVENTS, COMMON_MANIFEST,
               ASSISTED_DAYS, ASSISTED_MANIFEST, LEDGER, SOS, PILOT_COHORT, *report_ancestry}
    hashes = {path: sha256(path) for path in sorted(sources)}
    if any(hashes[path] != digest for path, digest in report_ancestry.items()):
        raise ValueError("The original 6306 corroboration files no longer match the assisted manifest")
    for source in (LEDGER, SOS, PILOT_COHORT):
        expected = read_json(COMMON_MANIFEST)["source_sha256"][source.relative_to(WORKSPACE).as_posix()]
        if hashes[source] != expected:
            raise ValueError(f"{source} differs from common manifest provenance")
    days, records, cd, event_rows = audit_common()
    zeros_1208 = audit_sos(days, records, cd)
    assisted, assisted_audit = assisted_records(days, records, cd)
    result, site_audits = [], {}
    with threadpool_limits(limits=1):
        for site in STRICT_SUPPORT:
            base = strict_records(site, days, records, cd, zeros_1208)
            rows, site_audits[site] = predict_site(site, base, assisted if site == "6306" else [])
            result.extend(rows)
    assert len(index(result, "site", "cohort", "split", "date", "count_method")) == 3022
    strict_mu = {
        (row["date"], row["count_method"]): row["mu"] for row in result
        if row["site"] == "6306" and row["cohort"] == "strict" and row["split"] == "evaluation"
    }
    matches = 0
    for row in result:
        k = row["date"], row["count_method"]
        if row["cohort"] == "assisted" and k in strict_mu:
            assert isclose(row["mu"], strict_mu[k], rel_tol=0, abs_tol=0)
            matches += 1
    assert matches == 254 * len(METHODS)
    assert hashes == {path: sha256(path) for path in hashes}
    with (OUT / "count_daily.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    audit = {
        "status": "completed_and_verified", "forecast_issue": "D 00:00 Asia/Shanghai", "compute": "CPU, one numerical thread",
        "sklearn": sklearn.__version__, "strict_sos_labels_only_for_fit": True, "no_updates_after_training": True,
        "assisted_evaluation_uses_strict_fit": True, "assisted_predictions_exactly_match_overlapping_strict_rows": matches,
        "fit_feature": "StandardScaler fit on training log1p(raw History9)",
        "poisson_l2_alpha": ALPHA, "prediction_lower_bound": LOWER, "report_historical_availability_verified": False,
        "history": "D−9…D−1, in-domain catalogue counts. Independently verified zero records only at D−2 or older.",
        "sos_certification_of_target_is_cohort_and_label_only": True,
        "common_calendar_rows_reconciled": len(days), "common_events_reconciled": event_rows,
        "audited_1208_sos_full_day_zero_dates": len(zeros_1208),
        "assisted_6306": assisted_audit, "sites": site_audits,
        "source_sha256": {path.relative_to(WORKSPACE).as_posix(): digest for path, digest in hashes.items()},
        "source_hashes_unchanged": True, "prediction_rows": len(result),
    }
    (OUT / "count_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(result)} count predictions in {OUT}")
    for site, summary in site_audits.items():
        print(site, summary["support"])


if __name__ == "__main__":
    main()
