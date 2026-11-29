"""Verified replay targets and release-time input support for v5."""

from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
PROJECTS = ROOT.parent
RELEASE = PROJECTS / "chazhi_st_release_benchmark"
COHORTS = RELEASE / "cohorts"
STRESS_AUDIT = PROJECTS / "chazhi_st_cross_workface/zero_activity_stress_v3/results/daily_inputs.csv"
STRESS_FIRST = date(2023, 8, 1)
STRESS_LAST = date(2023, 9, 26)
STRESS_TOTAL_DISAGREEMENT = date(2023, 9, 18)
LAG_FIRST, LAG_LAST = 2, 8
HISTORY_DAYS = 9

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v4_energy_attribution"))
try:
    from catalog import C_D_MIN_J, advance_values, read_csv
    from cohorts import build_cohorts, load_report_assisted
finally:
    del sys.path[:2]


def _index(rows):
    indexed = {date.fromisoformat(row["date"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate dates in a replay eligibility source")
    return indexed


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify(path, expected, sources):
    actual = _sha(path)
    if actual != expected:
        raise ValueError(f"Frozen eligibility source changed: {path}")
    sources[path.relative_to(PROJECTS).as_posix()] = actual


def _shared_days(site):
    manifest_path = COHORTS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    shared_path = COHORTS / "days.csv"
    sources = {manifest_path.relative_to(PROJECTS).as_posix(): _sha(manifest_path)}
    _verify(shared_path, manifest["output_sha256"]["days.csv"], sources)
    for name, expected in site.source_hashes.items():
        if expected != manifest["source_sha256"].get(name):
            raise ValueError(f"Site and shared source digests differ: {name}")
        _verify(PROJECTS / name, expected, sources)
    shared = _index([row for row in read_csv(shared_path) if row["site"] == site.name])
    if set(shared) != set(site.dates):
        raise ValueError(f"The shared site calendar differs: {site.name}")
    return shared, manifest, sources


def _detail_rows(site, shared, all_counts, cd_counts):
    for index, day in enumerate(site.dates):
        row = shared[day]
        expected_truth = str(cd_counts[index]) if site.target_ok[index] else ""
        supplied = (row["split"], row["catalog_records"], row["catalog_cd_records"],
                    row["target_cd_count"], row["event_process_strict"], row["observed_proxy"],
                    row["valid_D2_to_D8_advance"])
        expected = (str(site.split[index]), str(all_counts[index]), str(cd_counts[index]), expected_truth,
                    str(int(site.strict[index])), str(int(site.observed[index])),
                    str(int(np.isfinite(site.mining[index]).all())))
        if supplied != expected:
            raise ValueError(f"Shared target, grid catalogue or history masks differ: {site.name}/{day}")


def _stress_windows(site, shared, manifest, sources):
    source = PROJECTS / "chazhi_1208_new6/data"
    daily = _index(read_csv(source / "source/daily_catalog.csv"))
    sos = _index(read_csv(source / "raw/monitoring/sos_observation_calendar.csv"))
    stress_relative = STRESS_AUDIT.relative_to(PROJECTS).as_posix()
    _verify(STRESS_AUDIT, manifest["source_sha256"][stress_relative], sources)
    independent = _index([row for row in read_csv(STRESS_AUDIT) if row["scope"] == "zero_stress"])
    stress = [day for day in site.dates if shared[day]["zero_stress"] == "1"]
    expected_dates = [STRESS_FIRST + timedelta(days=i) for i in range((STRESS_LAST - STRESS_FIRST).days + 1)]
    if stress != expected_dates or set(independent) != set(stress):
        raise ValueError("Expected a 57-day pressure window shared by both frozen sources")
    doubles = [day for day in stress if shared[day]["zero_stress_double_reconciled"] == "1"]
    if set(stress) - set(doubles) != {STRESS_TOTAL_DISAGREEMENT}:
        raise ValueError("Expected the single double-reconciliation disagreement on 2023-09-18")
    advance = advance_values(list(daily.values()), site.name)
    day_indices = {day: index for index, day in enumerate(site.dates)}
    by_day, history_days, advance_days = {}, set(), set()
    for day in stress:
        i = day_indices[day]
        archive, raw, linked, audit = shared[day], sos[day], daily[day], independent[day]
        all_count = int(archive["catalog_records"])
        target_counts = (archive["target_cd_count"], raw["catalog_cd_count"], raw["report_cd_count"],
                         linked["n_cd"], audit["n_cd"], audit["sos_cd_count"])
        docx = raw["source_path"]
        report_count = int(raw["report_count"])
        double = day in doubles
        double_flags = (raw["matches_total_count"], audit["sos_and_catalogue_total_match"])
        if (archive["split"] != "out" or not site.target_ok[i] or target_counts != ("0",) * len(target_counts)
                or raw["matches_cd_count"] != "True" or int(raw["number_of_full_day_primary_reports"]) != 1
                or int(raw["catalog_count"]) != all_count or int(linked["n_catalog"]) != all_count
                or not docx or not (PROJECTS / "all_data/石拉乌素" / docx).is_file()
                or docx != linked["sos_report_source"] or docx != audit["sos_report_source"]
                or double_flags != (str(double), str(double)) or (report_count == all_count) != double
                or {float(raw["report_daily_progress_m"]), float(linked["direct_report_daily_advance_m"]),
                    float(audit["daily_advance_direct_m"])} != {0.0}):
            raise ValueError(f"1208 SOS target/direct-advance audit conflict on {day}")

        historical = [day - timedelta(days=lag) for lag in range(HISTORY_DAYS, 0, -1)]
        if not site.observed[i - HISTORY_DAYS:i].all():
            raise ValueError(f"Unverified pre-issue catalogue history on {day}")
        history_days.update(historical)
        for lag, past in zip(range(HISTORY_DAYS, 0, -1), historical, strict=True):
            state = daily[past]["catalog_status"]
            if (state not in {"catalog_has_records", "report_confirmed_zero"}
                    or audit[f"lag{lag}_date"] != past.isoformat() or audit[f"lag{lag}_status"] != state
                    or int(audit[f"lag{lag}_cd"]) != int(shared[past]["catalog_cd_records"])):
                raise ValueError(f"Archived pre-issue history differs on {day}, lag {lag}")

        lagged = [day - timedelta(days=lag) for lag in range(LAG_FIRST, LAG_LAST + 1)]
        increments = [advance[past] for past in lagged]
        direct = [float(daily[past]["direct_report_daily_advance_m"]) for past in lagged]
        if (increments != direct or not np.isfinite(increments).all()
                or not np.allclose(site.mining[i], [sum(increments[:w]) for w in (1, 3, 7)])):
            raise ValueError(f"Archived D−8 to D−2 increments differ on {day}")
        advance_days.update(lagged)
        by_day[day] = {
            "history_status_D9_D1": "|".join(daily[past]["catalog_status"] for past in historical),
            "advance_dates_D8_D2": "|".join(past.isoformat() for past in reversed(lagged)),
            "advance_inputs_D8_D2": "|".join(str(value) for value in reversed(increments)),
            "target_day_advance_for_coverage_only_m": 0.0, "sos_total": report_count,
            "sos_cd": 0, "sos_source_path": docx, "sos_target_status": raw["status"],
            "double_reconciliation_reason": ("both_catalogue_totals_match" if double else
                                             "catalogue_one_A_event_but_SOS_total_zero_C+D_zero_agrees"),
        }

    boundary = STRESS_LAST + timedelta(days=1)
    if sos[boundary]["status"] != "coverage_unknown" or str(shared[boundary]["target_cd_count"]):
        raise ValueError("The stress window boundary is no longer the first missing 1208 target report")
    by_day[boundary] = {"sos_target_status": "coverage_unknown"}
    if len(history_days) != 65 or len(advance_days) != 63:
        raise ValueError("The stress-window source history/advance union changed")
    return {
        "zero_stress_57": {day.isoformat(): 0 for day in stress},
        "zero_stress_56": {day.isoformat(): 0 for day in doubles},
    }, by_day, {
        "first": STRESS_FIRST.isoformat(), "last": STRESS_LAST.isoformat(),
        "excluded_from_double_only": STRESS_TOTAL_DISAGREEMENT.isoformat(),
        "after_window_first_unknown": boundary.isoformat(),
        "history_source_date_span": [min(history_days).isoformat(), max(history_days).isoformat()],
        "advance_source_date_span": [min(advance_days).isoformat(), max(advance_days).isoformat()],
        "history_source_distinct_days": len(history_days), "advance_source_distinct_days": len(advance_days),
        "issue_input_scope": "Nine complete pre-issue catalogue days and archived direct D−8 through D−2 advances",
        "same_day_zero_advance_is_coverage_only": True,
        "use": "Outcome-defined zero-count stress window; no positive-day or spatial skill estimate",
    }


def load_windows(site):
    """Return window-day C+D truth, audit rows and source hashes, without forecasts."""
    shared, manifest, sources = _shared_days(site)
    day_index = np.floor(site.times).astype(int)
    all_counts = np.bincount(day_index, minlength=len(site.dates))
    cd_counts = np.bincount(day_index[site.energy_j >= C_D_MIN_J], minlength=len(site.dates))
    _detail_rows(site, shared, all_counts, cd_counts)
    common = build_cohorts(site)
    windows = {"common": {site.dates[i].isoformat(): int(cd_counts[i]) for i in np.flatnonzero(common.strict)}}
    report_meta, stress_meta, extra = None, None, {}
    if site.name == "6306":
        report = load_report_assisted(site)
        extra = _index(report.audit_rows)
        windows["report_assisted"] = {row["date"]: row["observed_cd"] for row in report.audit_rows
                                      if row["eligible_for_coverage_sensitivity"]}
        if not np.isfinite(site.mining[report.scored]).all() or len(report.events) != sum(windows["report_assisted"].values()):
            raise ValueError("6306 report-assisted dates lack complete lagged advances or aligned target events")
        report_meta = report.metadata
    elif site.name == "1208":
        stress, extra, stress_meta = _stress_windows(site, shared, manifest, sources)
        windows.update(stress)

    audits = []
    for i, day in enumerate(site.dates):
        if site.split[i] != "evaluation" and day not in extra:
            continue
        key = day.isoformat()
        selected = [name for name, truth in windows.items() if key in truth]
        truth = {windows[name][key] for name in selected}
        if len(truth) > 1:
            raise ValueError(f"Target disagreement across scoring windows on {key}")
        state = extra.get(day, {})
        past_dates = "|".join((day - timedelta(days=lag)).isoformat() for lag in range(HISTORY_DAYS, 0, -1))
        audits.append({
            "site": site.name, "date": key, "day_index": i, "source_split": str(site.split[i]),
            "scoring_windows": "|".join(selected), "known_cd_for_scoring": next(iter(truth)) if truth else "",
            "catalogue_all": int(all_counts[i]), "catalogue_cd": int(cd_counts[i]),
            "target_count_basis": state.get("target_count_basis", shared[day]["target_count_basis"]),
            "history_dates_D9_D1": past_dates, "history_known_under_site_mask": int(site.observed[i-HISTORY_DAYS:i].all()),
            "history_status_D9_D1": state.get("history_status_D9_D1", ""),
            "advance_dates_D8_D2": state.get("advance_dates_D8_D2", "|".join((day - timedelta(days=lag)).isoformat()
                                                                                for lag in range(LAG_LAST, LAG_FIRST - 1, -1))),
            "advance_inputs_D8_D2": state.get("advance_inputs_D8_D2", ""),
            "advance_history_finite": int(np.isfinite(site.mining[i]).all()),
            "target_day_advance_for_coverage_only_m": state.get("target_day_advance_for_coverage_only_m", ""),
            "sos_total": state.get("sos_total", ""), "sos_cd": state.get("sos_cd", ""),
            "sos_source_path": state.get("sos_source_path", ""), "sos_target_status": state.get("sos_target_status", ""),
            "double_reconciliation_reason": state.get("double_reconciliation_reason", ""),
            "report_assisted_issued": state.get("issued_by_prior_history", ""),
            "prior_report_zero_dates_D2_to_D9": state.get("prior_report_zero_dates_D2_to_D9", ""),
            "prior_zero_original_rows_D2_to_D9": state.get("prior_zero_original_rows_D2_to_D9", ""),
            "unsupported_prior_dates": state.get("unsupported_prior_dates", ""),
            "target_original_rows": state.get("target_original_rows", ""),
            "target_original_M": state.get("target_original_M", ""), "target_original_N": state.get("target_original_N", ""),
            "target_original_R": state.get("target_original_R", ""),
        })
    return windows, audits, {
        "site": site.name, "source_sha256": sources, "report_assisted": report_meta, "zero_stress": stress_meta,
        "support": {name: {"days": len(truth), "cd_events": sum(truth.values()),
                           "positive_days": sum(count > 0 for count in truth.values())}
                    for name, truth in windows.items()},
        "event_ingestion_clock_independently_verified": False,
        "report_Dminus2_arrival_clock_independently_verified": False,
    }
