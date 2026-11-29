"""Audit observations beyond the compared windows without loading model scores."""

import csv
from collections import Counter
from datetime import date, timedelta
import hashlib
from io import BytesIO
import json
from math import isclose
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORKSPACE = PROJECT.parent
RAW = WORKSPACE / "all_data"
MINE_1208 = WORKSPACE / "chazhi_1208_new6"
MINE_6306 = WORKSPACE / "chazhi_6306_new6"
START_1208 = date(2023, 8, 1)
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def counts_by_month(rows):
    grouped = {}
    for row in rows:
        month = row["date"][:7]
        total = grouped.setdefault(month, Counter())
        total.update({k: v for k, v in row.items() if k != "date"})
    return grouped


def day_offsets(day, lags):
    return [str(day - timedelta(days=lag)) for lag in lags]


def audit_1208(ledger_path, report_path, events_path, domain_path):
    ledger = {r["date"]: r for r in csv_rows(ledger_path)}
    reports = {r["date"]: r for r in csv_rows(report_path)}
    assert ledger.keys() == reports.keys()
    domain = read_json(domain_path)
    x0, x1, y0, y1 = domain["catalog_preview_xy"]["bounds_xy_m"]
    rows = [r for r in csv_rows(events_path) if r["timestamp"][:10] >= str(START_1208)]
    bands_by_day = {}
    for row in rows:
        x, y = map(float, (row["local_x_m"], row["local_y_m"]))
        assert x0 <= x <= x1 and y0 <= y <= y1
        expected = sum(float(row["energy_j"]) >= t for t in (1000, 10000, 100000))
        assert expected == int(row["energy_band"])
        counts = bands_by_day.setdefault(row["timestamp"][:10], Counter())
        counts.update([expected])

    known = {d for d, r in ledger.items() if r["n_cd"] and r["catalog_status"] in {
        "catalog_has_records", "report_confirmed_zero"
    }}
    lag_advance = {d for d, r in ledger.items() if r["direct_report_daily_advance_m"] or (
        r["daily_advance_m"] and r["advance_step_mismatch"] != "1"
    )}
    details = []
    for day, row in ledger.items():
        if day < str(START_1208):
            continue
        report = reports[day]
        assert row["sos_matches_cd"] == report["matches_cd_count"]
        full_report = int(report["number_of_full_day_primary_reports"]) > 0
        confirmed = full_report and row["sos_matches_cd"] == "True"
        known_window = set(day_offsets(date.fromisoformat(day), range(1, 10))) <= known
        available_advance = set(day_offsets(date.fromisoformat(day), range(2, 9))) <= lag_advance
        bands = bands_by_day.get(day, Counter())
        cd = bands[2] + bands[3]
        assert sum(bands.values()) == int(row["n_catalog"])
        if day in known:
            assert cd == int(row["n_cd"])
        if confirmed:
            assert int(report["report_cd_count"]) == cd
        details.append({
            "date": day,
            "calendar_days": 1,
            "catalogue_record_days": int(bool(bands)),
            "catalogue_events_a": bands[0], "catalogue_events_b": bands[1],
            "catalogue_events_c": bands[2], "catalogue_events_d": bands[3],
            "full_day_report_days": int(full_report),
            "matching_cd_report_days": int(confirmed),
            "matching_total_and_cd_report_days": int(confirmed and report["matches_total_count"] == "True"),
            "nine_day_history_available_days": int(known_window),
            "lagged_advance_days": int(available_advance),
            "original_cohort_rules_days": int(day in known and confirmed and known_window and available_advance),
            "cohort_cd_events": cd if day in known and confirmed and known_window and available_advance else 0,
            "confirmed_zero_all_events_days": int(row["catalog_status"] == "report_confirmed_zero"),
            "blank_target_unknown_days": int(row["catalog_status"] == "no_catalog_record_target_unknown"),
        })
    eligible = [r["date"] for r in details if r["original_cohort_rules_days"]]
    assert eligible == [str(START_1208 + timedelta(days=i)) for i in range(57)]
    total = Counter()
    for month in counts_by_month(details).values():
        total.update(month)
    assert total["cohort_cd_events"] == 0
    assert total["catalogue_events_a"] + total["catalogue_events_b"] == 57
    return {
        "by_month": counts_by_month(details),
        "totals": total,
        "confirmed_date_first": eligible[0],
        "confirmed_date_last": eligible[-1],
        "last_catalogue_timestamp": rows[-1]["timestamp"],
    }


def workbook_records(handle):
    book = openpyxl.load_workbook(handle, read_only=True, data_only=True)
    try:
        sheet = book["Sheet1"] if "Sheet1" in book.sheetnames else book.worksheets[0]
        data = sheet.iter_rows(min_col=1, max_col=6, values_only=True)
        assert next(data) == ("Data", "CZAS", "X", "Y", "Z", "ENERGIA")
        return [row for row in data if row[0] is not None]
    finally:
        book.close()


def workbook_extent(path):
    with path.open("rb") as handle:
        times = [(r[0].date(), r[1]) for r in workbook_records(handle)]
    first, last = min(times), max(times)
    return {
        "workbook": str(path),
        "data_rows": len(times),
        "first_record": f"{first[0]} {first[1]}",
        "last_record": f"{last[0]} {last[1]}",
        "sha256": sha256(path),
    }


def read_workface_sections(path):
    with ZipFile(path) as archive:
        doc = ElementTree.fromstring(archive.read("word/document.xml"))
    paragraphs = [
        "".join(node.text or "" for node in p.findall(".//w:t", WORD_NS))
        for p in doc.findall(".//w:p", WORD_NS)
    ]
    return [re.sub(r"\s+", "", p) for p in paragraphs if "1208" in p and "日分析报告" in p]


def report_breakpoint(latest_reports):
    by_date = {}
    for path in sorted(latest_reports.rglob("*.docx")):
        match = re.search(r"防冲监测日分析报告(\d{1,2})\.(\d{1,2})\s*$", path.stem)
        if not match:
            continue
        month, day = map(int, match.groups())
        if (month, day) < (9, 26) or (month == 12 and path.relative_to(latest_reports).parts[0] == "1月"):
            continue
        date_key = str(date(2023, month, day))
        by_date.setdefault(date_key, []).append({
            "source": str(path), "target_section_headings": read_workface_sections(path),
        })
    assert any(item["target_section_headings"] for item in by_date["2023-09-26"])
    assert any("03,08面删除" in item["source"] for item in by_date["2023-09-27"])
    assert all(not r["target_section_headings"] for day, rows in by_date.items() if day > "2023-09-26" for r in rows)
    checked = {r["source"]: sha256(Path(r["source"])) for rs in by_date.values() for r in rs}
    return {
        "distinct_document_dates_at_or_after_2023_09_26": len(by_date),
        "distinct_document_dates_after_2023_09_26": len(by_date) - 1,
        "last_document_date_examined": max(by_date),
        "samples": {d: by_date[d] for d in ("2023-09-26", "2023-09-27", "2023-09-28", max(by_date))},
    }, checked


def audit_6306(domain_path, events_path, old_daily_path, old_event_index_path):
    domain = read_json(domain_path)
    raw = csv_rows(events_path)
    # Rebuild the stated rectangular domain from continuous coordinates.
    values = ("local_x_m", "local_y_m", "z_m")
    in_scope = [
        r for r in raw if all(domain[f"{axis}_min_m"] <= float(r[key]) <= domain[f"{axis}_max_m"]
                              for axis, key in zip("xyz", values, strict=True))
    ]
    raw_tail = [r for r in raw if r["timestamp"][:10] >= str(START_1208)]
    in_scope_tail = [r for r in in_scope if r["timestamp"][:10] >= str(START_1208)]
    tail_cd_events = {r["event_id"] for r in in_scope_tail if float(r["energy_j"]) >= 10000}
    old_event_keys = {
        r["event_id"] for r in csv_rows(old_event_index_path)
        if r["split"] == "evaluation" and r["date"] >= str(START_1208)
    }
    assert tail_cd_events == old_event_keys
    counts = Counter(r["timestamp"][:10] for r in in_scope_tail)
    energies = Counter((r["timestamp"][:10], int(r["energy_band"])) for r in in_scope_tail)
    assert {
        "n_cd", "split", "monitoring_complete", "method", "date"
    } <= set(csv_rows(old_daily_path)[0])
    # The previous catalogue-completeness labels and split are enough here.
    # No predictions or model metric values are used from this table.
    old_days = {
        r["date"]: (r["split"], r["monitoring_complete"])
        for r in csv_rows(old_daily_path) if r["method"] == "history9" and r["date"] >= str(START_1208)
    }
    end = date.fromisoformat(domain["calendar"][-1])
    day_keys = [str(START_1208 + timedelta(days=i)) for i in range((end - START_1208).days + 1)]
    assert set(day_keys) == set(old_days) and len(day_keys) == 171
    result = []
    for d in day_keys:
        result.append({
            "date": d,
            "calendar_days": 1,
            "catalogue_record_days": int(counts[d] > 0),
            "catalogue_events": counts[d],
            "catalogue_events_c": energies[d, 2],
            "catalogue_events_d": energies[d, 3],
            "old_evaluation_days": int(old_days[d][0] == "evaluation"),
            "monitoring_pending_days": int(old_days[d][1] == "pending"),
        })
    return {
        "by_month": counts_by_month(result),
        "last_catalogue_timestamp": max(r["timestamp"] for r in raw),
        "in_domain_event_rows_all_dates": len(in_scope),
        "tail_catalogue_rows_before_domain_filter": len(raw_tail),
        "tail_catalogue_rows_in_domain": len(in_scope_tail),
        "previously_evaluated_tail_c_d_event_keys": len(tail_cd_events),
        "first_old_evaluation_tail_date": day_keys[0],
        "last_old_evaluation_tail_date": day_keys[-1],
    }


def archive_inventory(path, face_tokens):
    with ZipFile(path) as archive:
        members = [
            {"name": info.filename, "size": info.file_size, "zip_crc32": f"{info.CRC:08x}"}
            for info in archive.infolist()
            if Path(info.filename).suffix.lower() in {".csv", ".xls", ".xlsx"}
            and any(token in Path(info.filename).name.lower() for token in face_tokens)
        ]
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "named_catalogue_candidates": members,
    }


def verify_6306_archive_content(inventory, originals):
    by_name = {path.name: path for path in originals}
    with ZipFile(inventory["path"]) as archive:
        for member in inventory["named_catalogue_candidates"]:
            original = by_name[Path(member["name"]).name]
            data = archive.read(member["name"])
            copy = workbook_records(BytesIO(data))
            with original.open("rb") as handle:
                records = workbook_records(handle)
            assert len(copy) == len(records)
            assert all(r[:5] == c[:5] for r, c in zip(records, copy, strict=True))
            assert all(isclose(r[5], c[5], rel_tol=1e-9, abs_tol=1e-6)
                       for r, c in zip(records, copy, strict=True))
            member.update({
                "same_dates_times_xyz_in_row_order": True,
                "energy_rounding_difference_rows": sum(r[5] != c[5] for r, c in zip(records, copy, strict=True)),
                "sha256": hashlib.sha256(data).hexdigest(),
                "last_event_date": str(max(row[0].date() for row in copy)),
            })


def main():
    ledger = MINE_1208 / "data/source/daily_catalog.csv"
    reports = MINE_1208 / "data/raw/monitoring/sos_observation_calendar.csv"
    events_1208 = MINE_1208 / "data/source/events_local.csv"
    domain_1208 = MINE_1208 / "config/domain.json"
    past_protocol = MINE_1208 / "config/spatial_pilot.json"
    display_excerpt = MINE_1208 / "README_中文.md"
    assert read_json(past_protocol)["splits"]["evaluation"] == ["2023-04-01", "2023-07-31"]
    assert "截至 2023 年 11 月 9 日的 7,437 条目录事件" in display_excerpt.read_text(encoding="utf-8")
    workbooks_1208 = sorted((MINE_1208 / "data/raw/events").glob("*至2023-11-22.xls"))
    workbooks_6306 = sorted((RAW / "东滩").glob("6306工作面*.xls"))
    assert len(workbooks_1208) == 1 and len(workbooks_6306) == 2
    raw_1208 = [workbook_extent(p) for p in workbooks_1208]
    raw_6306 = [workbook_extent(p) for p in workbooks_6306]
    raw_backup_1208 = (
        WORKSPACE / "chazhi_6306_new6/data/external/shilawusu_1208/raw" / workbooks_1208[0].name
    )
    assert sha256(raw_backup_1208) == raw_1208[0]["sha256"]
    events_6306 = MINE_6306 / "data/source/events_local.csv"
    domain_6306 = MINE_6306 / "config/domain.json"
    old_daily = MINE_6306 / "results/new6_count_field_integration_v1/daily_predictions.csv"
    old_event_index = MINE_6306 / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
    production_6306 = MINE_6306 / "data/reference/production_source.json"
    docx, docx_hashes = report_breakpoint(RAW / "石拉乌素/日报/最新综合日报表/2023")
    comparison_1203 = sorted((RAW / "石拉乌素/生产资料").glob("*面微震统计表*.xls"))
    zhaolou = PROJECT / "zhaolou/data_audit.json"
    z = read_json(zhaolou)
    archive_1208 = archive_inventory(RAW / "backup/石拉乌素.zip", ("1203", "1208"))
    archive_6306 = archive_inventory(RAW / "backup/东滩.zip", ("6306", "63上06"))
    verify_6306_archive_content(archive_6306, workbooks_6306)
    inputs = [
        ledger, reports, events_1208, domain_1208, past_protocol, display_excerpt,
        *workbooks_1208, raw_backup_1208, *workbooks_6306, events_6306, domain_6306,
        old_daily, old_event_index, production_6306, zhaolou, *comparison_1203,
    ]
    out = {
        "status": "historical_availability_only_no_independent_positive_cd_xy_window",
        "calendar_timezone": "Asia/Shanghai",
        "models_fit_or_scored": 0,
        "1208": {
            **audit_1208(ledger, reports, events_1208, domain_1208), "report_archive_breakpoint": docx,
            "raw_event_workbooks": raw_1208, "raw_copy_sha256_equal": True,
        },
        "6306": {
            **audit_6306(domain_6306, events_6306, old_daily, old_event_index), "raw_event_workbooks": raw_6306,
            "production_source_account": read_json(production_6306)["excluded_fields"],
        },
        "zhaolou_existing_catalogue_bounds": {face: {
            "first": z[face]["first"], "last": z[face]["last"],
            "previously_audited_cd_records": z[face]["daily_count_column_totals"]["main_unmarked_ge10000j"],
        } for face in ("7303", "7304")},
        "backup_archive_directory_entries": [archive_1208, archive_6306],
        "input_paths_sha256": {**{str(p): sha256(p) for p in inputs}, **docx_hashes},
    }
    (HERE / "independent_availability.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("1208: 57 report-matched later days, all with zero C+D.")
    print("6306: 171 later days and all 57 C+D keys already used in existing evaluation.")


if __name__ == "__main__":
    main()
