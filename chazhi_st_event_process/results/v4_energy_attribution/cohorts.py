"""Frozen supports and strictly pre-release coverage eligibility for v4."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np

from catalog import known_history


CD_MIN_J = 10_000.0
HISTORY_DAYS = 9
FROZEN_SUPPORT = {"6306": (254, 137, 139), "1208": (120, 105, 105)}
PROJECTS = Path(__file__).resolve().parents[3]
REPORT_BOOK = (PROJECTS / "all_data/东滩/4.23东滩/1.地质和开采技术资料/1.地质和开采技术资料"
               / "1.矿井基本情况、采掘工程平面图/东滩煤矿冲击地压采煤工作面综合日报表 (3).xlsx")
REPORT_MANIFEST = PROJECTS / "chazhi_6306_new6/data/reference/production_source.json"
SHARED_REPORT_AUDIT = PROJECTS / "chazhi_st_release_benchmark/report_assisted_6306/evaluation_days.csv"
REPORT_SHEET = "63上06"
REPORT_ZERO_STATUS = "系统运行正常"


@dataclass(frozen=True)
class Cohorts:
    strict: np.ndarray
    history_only: np.ndarray
    all_positive: np.ndarray
    strict_events: np.ndarray
    history_events: np.ndarray
    all_events: np.ndarray
    audit_rows: list[dict]
    excluded_events: list[dict]
    metadata: dict


@dataclass(frozen=True)
class ReportAssistedCohort:
    issued: np.ndarray
    scored: np.ndarray
    events: np.ndarray
    audit_rows: list[dict]
    metadata: dict


def build_cohorts(site):
    """Return all masks on the site calendar and event indices on the source order.

    The 6306 history-only release rule never conditions on its target-day data.
    A missing target-day catalogue remains unknown even if this rule was met.
    The 1208 site retains its established SOS-reconciled sample for all comparisons.
    """
    n_days = len(site.dates)
    event_day = np.floor(site.times).astype(int)
    cd = site.energy_j >= CD_MIN_J
    catalogue = np.bincount(event_day, minlength=n_days)
    cd_catalogue = np.bincount(event_day[cd], minlength=n_days)
    evaluation = site.split == "evaluation"
    strict = evaluation & site.strict
    legacy = evaluation & site.primary
    legal_history = known_history(site.observed, HISTORY_DAYS)
    if site.name == "6306":
        if not np.array_equal(site.observed, catalogue > 0):
            raise ValueError("6306 history eligibility must use preceding catalogue presence only")
        history = evaluation & legal_history
        expected_strict = history & (catalogue > 0)
        if not np.array_equal(strict, expected_strict):
            raise ValueError("The existing 6306 strict proxy differs from history plus target presence")
    elif site.name == "1208":
        history = strict.copy()
        if not np.array_equal(legacy, strict):
            raise ValueError("The existing 1208 SOS primary and strict masks differ")
    else:
        raise ValueError(f"Unsupported frozen site: {site.name}")

    all_positive = legacy & (cd_catalogue > 0)
    strict_events = np.flatnonzero(cd & strict[event_day])
    history_events = np.flatnonzero(cd & history[event_day])
    all_events = np.flatnonzero(cd & all_positive[event_day])
    expected = FROZEN_SUPPORT[site.name]
    if (int(strict.sum()), len(strict_events), len(all_events)) != expected:
        raise ValueError(f"Frozen evaluation support changed for {site.name}; expected {expected}")

    audits = []
    for index in np.flatnonzero(evaluation):
        missing = [site.dates[i].isoformat() for i in range(max(0, index - HISTORY_DAYS), index)
                   if not site.observed[i]]
        if site.name == "6306":
            evidence = "catalogue_presence_proxy" if catalogue[index] else "coverage_unknown"
            scoreable = bool(catalogue[index])
        else:
            evidence = "sos_cd_reconciled" if site.target_ok[index] else "not_sos_cd_reconciled"
            scoreable = bool(site.target_ok[index])
        audits.append({
            "site": site.name, "date": site.dates[index].isoformat(), "day_index": int(index),
            "prior_9d_eligible": int(legal_history[index]), "prior_9d_missing_dates": ",".join(missing),
            "target_has_catalogue_record": int(catalogue[index] > 0), "target_coverage_evidence": evidence,
            "catalogue_all_records": int(catalogue[index]), "catalogue_cd_records": int(cd_catalogue[index]),
            "cd_count_for_scoring": int(cd_catalogue[index]) if scoreable else "",
            "frozen_v1_primary": int(legacy[index]), "frozen_strict": int(strict[index]),
            "history_only_issue": int(history[index]), "all_positive_issue": int(all_positive[index]),
        })
    audit_by_index = {row["day_index"]: row for row in audits}
    excluded = []
    for index in all_events[~strict[event_day[all_events]]]:
        day = int(event_day[index])
        row = audit_by_index[day]
        excluded.append({
            **row, "event_index": int(index), "event_id": str(site.event_ids[index]),
            "energy_j": float(site.energy_j[index]),
            **{f"i{axis}": int(value) for axis, value in zip("xyz", site.voxels[index], strict=True)},
            "outside_strict_reason": "preceding_catalogue_gap" if not legal_history[day]
            else "target_day_rule",
        })

    metadata = {
        "site": site.name, "strict_days": int(strict.sum()), "strict_events": len(strict_events),
        "strict_positive_days": int((strict & (cd_catalogue > 0)).sum()),
        "history_only_days": int(history.sum()), "history_only_events": len(history_events),
        "history_only_unknown_target_days": [row["date"] for row in audits
                                             if row["history_only_issue"] and row["cd_count_for_scoring"] == ""],
        "all_positive_days": int(all_positive.sum()), "all_positive_events": len(all_events),
        "frozen_v1_primary_days": int(legacy.sum()),
        "coverage_scope": "historical inference under catalogue/SOS coverage proxies",
    }
    return Cohorts(strict, history, all_positive, strict_events, history_events, all_events,
                   audits, excluded, metadata)


def original_report_rows():
    """Read actual saved M/N/R cells and keep repeated dates detectable."""
    from openpyxl import load_workbook

    workbook = load_workbook(REPORT_BOOK, read_only=True, data_only=True)
    reports = defaultdict(list)
    try:
        for index, row in enumerate(workbook[REPORT_SHEET].iter_rows(max_col=18, values_only=True), start=1):
            token = str(row[0]).strip()
            if len(token) != 6 or not token.isascii() or not token.isdecimal():
                continue
            try:
                day = datetime.strptime(token, "%y%m%d").date()
            except ValueError:
                continue
            reports[day].append((index, row[12], row[13], row[17]))
    finally:
        workbook.close()
    return reports


def exact_report_zero(rows):
    if len(rows) == 1:
        index, energy, count, status = rows[0]
        if type(energy) in (int, float) and type(count) in (int, float):
            if energy == count == 0 and status == REPORT_ZERO_STATUS:
                return index
    return ""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_shared_report_rows(rebuilt):
    """Check every shared decision against the source, including unscored days."""
    if not SHARED_REPORT_AUDIT.is_file():
        return False
    with SHARED_REPORT_AUDIT.open(encoding="utf-8-sig", newline="") as stream:
        archived = list(csv.DictReader(stream))
    if len(archived) != len(rebuilt):
        raise ValueError("The shared report-assisted issue calendar differs in length")
    for want, got in zip(archived, rebuilt, strict=True):
        if any(str(got[key]) != value for key, value in want.items()):
            raise ValueError(f"The shared report-assisted issue decisions differ at {got['date']}")
    return True


def load_report_assisted(site):
    """Build a separate 6306 issue audit with D−2 report support for prior blanks.

    A target may be scored only with a catalogue record or an explicit unique
    original report zero. Assume reports for D−2 and earlier were available.
    """
    if site.name != "6306":
        raise ValueError("The original daily report sensitivity is specific to 6306")
    original_sha = sha256(REPORT_BOOK)
    manifest = json.loads(REPORT_MANIFEST.read_text(encoding="utf-8-sig"))
    if manifest["source_sha256"] != original_sha or manifest["sheet"] != REPORT_SHEET:
        raise ValueError("Original report workbook or sheet differs from its frozen manifest")
    reports = original_report_rows()
    event_day = np.floor(site.times).astype(int)
    count_all = np.bincount(event_day, minlength=len(site.dates))
    cd = site.energy_j >= CD_MIN_J
    count_cd = np.bincount(event_day[cd], minlength=len(site.dates))
    zero_rows = [exact_report_zero(reports.get(day, ())) if not count_all[index] else ""
                 for index, day in enumerate(site.dates)]
    issued = np.zeros(len(site.dates), dtype=bool)
    scored = np.zeros(len(site.dates), dtype=bool)
    audits = []
    for index in np.flatnonzero(site.split == "evaluation"):
        supported = []
        supports = []
        unsupported = []
        for lag in range(1, HISTORY_DAYS + 1):
            past = index - lag
            if past >= 0 and count_all[past] > 0:
                continue
            past_date = site.dates[index] - timedelta(days=lag)
            if lag >= 2 and past >= 0 and zero_rows[past]:
                supported.append(past_date.isoformat())
                supports.append(str(zero_rows[past]))
            else:
                unsupported.append(past_date.isoformat())
        day = site.dates[index]
        original = reports.get(day, ())
        basis = "catalog_activity_proxy" if count_all[index] else "raw_report_zero" if zero_rows[index] else "unknown"
        issued[index] = not unsupported
        scored[index] = issued[index] and basis != "unknown"
        audits.append({
            "site": "6306", "date": day.isoformat(), "issued_by_prior_history": int(issued[index]),
            "eligible_for_coverage_sensitivity": int(scored[index]), "old_strict": int(site.strict[index]),
            "observed_cd": int(count_cd[index]) if basis != "unknown" else "", "target_count_basis": basis,
            "target_zero_original_row": zero_rows[index], "prior_report_zero_dates_D2_to_D9": "|".join(supported),
            "unsupported_prior_dates": "|".join(unsupported), "day_index": int(index),
            "prior_zero_original_rows_D2_to_D9": "|".join(supports),
            "target_original_rows": "|".join(str(row[0]) for row in original),
            "target_original_M": original[0][1] if len(original) == 1 else "",
            "target_original_N": original[0][2] if len(original) == 1 else "",
            "target_original_R": original[0][3] if len(original) == 1 else "",
        })
    events = np.flatnonzero(cd & scored[event_day])
    added = scored & ~site.strict
    support = int(issued.sum()), int(scored.sum()), len(events), int(added.sum()), int(count_cd[added].sum())
    if support != (314, 313, 139, 59, 2) or int((issued & ~scored).sum()) != 1:
        raise ValueError(f"Unexpected frozen report-assisted support: {support}")
    shared_verified = verify_shared_report_rows(audits)
    sources = {REPORT_BOOK.as_posix(): original_sha, REPORT_MANIFEST.as_posix(): sha256(REPORT_MANIFEST)}
    if shared_verified:
        sources[SHARED_REPORT_AUDIT.as_posix()] = sha256(SHARED_REPORT_AUDIT)
    return ReportAssistedCohort(issued, scored, events, audits, {
        "issued_days": support[0], "scored_days": support[1], "cd_events": support[2],
        "added_scored_days": support[3], "added_cd_events": support[4],
        "unknown_after_issue": [row["date"] for row in audits if row["issued_by_prior_history"]
                                and not row["eligible_for_coverage_sensitivity"]],
        "count_bases_on_scored_days": dict(Counter(row["target_count_basis"] for row in audits
                                                   if row["eligible_for_coverage_sensitivity"])),
        "shared_audit_verified": shared_verified, "source_sha256": sources,
        "report_sheet": REPORT_SHEET, "report_zero_rule": "one original date row; exact numeric M=N=0 and R normal",
        "scope": "historical coverage sensitivity; D−2 availability is an assumption",
    })
