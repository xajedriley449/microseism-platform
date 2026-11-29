"""Audit a report-assisted sensitivity cohort without filling unsupported zero days."""

import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
DAY_FILE = HERE / "cohorts/days.csv"
REPORT_FILE = HERE.parent / "chazhi_st_mining_pressure/daily_reports.csv"
OUT = HERE / "report_assisted_6306"


def read_days(path, site=None):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = {}
        for row in csv.DictReader(source):
            if site is not None and row["site"] != site:
                continue
            day = date.fromisoformat(row["date"])
            if day in rows:
                raise ValueError(f"Duplicate date {day} in {path}")
            rows[day] = row
        return rows


def verify_report_zeros(report_rows, catalog):
    selected = {day: int(row["source_row"]) for day, row in report_rows.items()
                if day in catalog and catalog[day]["catalog_records"] == "0"
                and row["source_row_count"] == "1" and row["source_date_resolution"] == "as_reported"
                and row["report_total_count"] == "0" and row["report_max_energy_j"] == "0"
                and row["monitor_status_raw"] == "系统运行正常"}
    books = {(report_rows[d]["source_workbook"], report_rows[d]["source_sheet"]) for d in selected}
    if len(books) != 1:
        raise ValueError("Expected one consistent original daily report sheet for the zero audit")
    relative, sheet = next(iter(books))
    raw_path = (REPORT_FILE.parent / relative).resolve(strict=True)
    report = load_workbook(raw_path, read_only=True, data_only=True)
    try:
        values = list(report[sheet].iter_rows(min_row=1, max_row=max(selected.values()), max_col=18, values_only=True))
        for day, index in selected.items():
            row = values[index - 1]
            if str(row[0]).strip() != day.strftime("%y%m%d") or tuple(row[k] for k in (12, 13, 17)) != (0, 0, "系统运行正常"):
                raise ValueError(f"Original report conflict for {day}, row {index}")
    finally:
        report.close()
    return selected, raw_path


def export_days(catalog, report_zeros):
    for day in sorted(catalog):
        source = catalog[day]
        if source["split"] != "evaluation":
            continue
        supported = []
        unsupported = []
        for lag in range(1, 10):
            past = day - timedelta(days=lag)
            if int(catalog.get(past, {}).get("catalog_records", 0)) > 0:
                continue
            if lag >= 2 and past in report_zeros:
                supported.append(past.isoformat())
            else:
                unsupported.append(past.isoformat())
        basis = ("raw_report_zero" if day in report_zeros else
                 "catalog_activity_proxy" if source["catalog_records"] != "0" else "unknown")
        yield {
            "site": "6306",
            "date": day.isoformat(),
            "issued_by_prior_history": int(not unsupported),
            "eligible_for_coverage_sensitivity": int(not unsupported and basis != "unknown"),
            "old_strict": source["event_process_strict"],
            "observed_cd": source["catalog_cd_records"] if basis != "unknown" else "",
            "target_count_basis": basis,
            "target_zero_original_row": report_zeros.get(day, ""),
            "prior_report_zero_dates_D2_to_D9": "|".join(supported),
            "unsupported_prior_dates": "|".join(unsupported),
        }


def main():
    catalog = read_days(DAY_FILE, site="6306")
    report_zeros, raw_path = verify_report_zeros(read_days(REPORT_FILE), catalog)
    rows = list(export_days(catalog, report_zeros))
    scored = [row for row in rows if row["eligible_for_coverage_sensitivity"]]
    added = [row for row in scored if row["old_strict"] == "0"]
    OUT.mkdir(exist_ok=True)
    with (OUT / "evaluation_days.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "historical sensitivity under assumed D-2 production report availability",
        "calendar_days": len(rows),
        "issued_days": sum(row["issued_by_prior_history"] for row in rows),
        "scored_days": len(scored),
        "scored_cd_events": sum(int(row["observed_cd"]) for row in scored),
        "original_strict_days": sum(row["old_strict"] == "1" for row in rows),
        "additional_days": len(added),
        "additional_cd_events": sum(int(row["observed_cd"]) for row in added),
        "additional_positive_days": [row for row in added if row["observed_cd"] != "0"],
        "outcomes_unknown_after_issue": [row["date"] for row in rows if row["issued_by_prior_history"]
                                         and row["target_count_basis"] == "unknown"],
        "count_bases_on_scored_days": {basis: sum(row["target_count_basis"] == basis for row in scored)
                                       for basis in ("raw_report_zero", "catalog_activity_proxy")},
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (raw_path, REPORT_FILE, DAY_FILE)},
    }
    (OUT / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(scored)} historical scoring days, {summary['scored_cd_events']} high-energy events")


if __name__ == "__main__":
    main()
