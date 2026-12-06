"""Copy verified 1208 sources and stage a separate, traceable advance candidate."""

from collections import Counter
import csv
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from shutil import copyfile


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
ORIGINAL = WORKSPACE / "all_data/石拉乌素"
AUDIT = WORKSPACE / "shilawusu_1208/intake_v1"
PACKAGE = PROJECT / "data/external/shilawusu_1208"
CANONICAL_6306 = PROJECT / "data/source/events_local.csv"
INTAKE_FILES = ("events_intake.csv", "advance_intake.csv", "advance_report_candidates.csv", "audit.json", "advance_report_audit.json")
ADVANCE = "生产资料/1208面微震统计表 (带进尺).xls"
LATEST = "最新综合日报表"
MAP = "石拉乌素煤矿2023年2月份采掘工程平面图 （1：5000）.dwg"
SUPPORT = {
    MAP: "workface geometry source",
    "生产资料/1208综放工作面作业规程10.1.docx": "1208 workface engineering context",
    "生产资料/石拉乌素煤矿顶板预裂卸压台账(最终版)(3).xls": "optional event-type audit only",
    "地质资料/2 石拉乌素煤矿地层综合柱状图.dwg": "minewide stratigraphic reference",
    "地质资料/20年4月井上下对照图10000.dwg": "minewide plan reference",
    "地质资料/石拉乌素建矿地质报告.doc": "minewide geological source",
    "地质资料/石拉乌素煤矿地应力实测报告(终稿).doc": "minewide geology and stress reference",
    "地质资料/石拉乌素煤矿矿震事件图平剖图（南翼+北翼）2.9(1).dwg": "ambient engineering reference drawing",
    "地质资料/石拉乌素柱状s-n.rar": "borehole and columnar source archive",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, content):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def stage_file(source, destination, expected, role):
    if not destination.resolve().is_relative_to(PACKAGE.resolve()):
        raise ValueError(f"Destination escapes the 1208 package: {destination}")
    digest = sha(source)
    if expected and digest != expected:
        raise ValueError(f"Audited source differs from current copy: {source}")
    if destination.exists():
        if sha(destination) != digest:
            raise ValueError(f"Staged file has different contents: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        copyfile(source, temporary)
        if sha(temporary) != digest:
            raise ValueError(f"Copy verification failed: {source}")
        temporary.replace(destination)
    return {"source": source.relative_to(WORKSPACE).as_posix(),
            "copy": destination.relative_to(PACKAGE).as_posix(), "sha256": digest, "role": role}


def advance_candidate(advance_rows, reports, overlap):
    latest = overlap["variant_summary"][LATEST]
    assert latest["overlap_both_equal_dates"] == overlap["overlap_dates"] == 9
    assert latest["tail_covered_dates"] == latest["tail_numeric_complete_dates"] == overlap["tail_dates"] == 33
    tail = [row for row in reports if row["variant"] == LATEST]
    by_date = {row["data_date"]: row for row in tail}
    missing = {row["date"] for row in advance_rows if row["advance_status"] != "both_numeric"}
    assert len(by_date) == len(tail) == 33 and by_date.keys() == missing
    rows = []
    for original in advance_rows:
        day = original["date"]
        if day in by_date:
            report = by_date[day]
            assert report["daily_advance_m"] and report["cumulative_advance_m"]
            row = {"source_kind": "daily_report_candidate", "report_date": report["report_date"],
                   "source_workbook": report["source_workbook"], "sheet": report["sheet"],
                   "source_row": report["source_row"], "daily_advance_m": report["daily_advance_m"],
                   "cumulative_advance_m": report["cumulative_advance_m"]}
        else:
            row = {"source_kind": "advance_workbook", "report_date": "", "source_workbook": ADVANCE,
                   "sheet": "汇总表（推进与次数）", "source_row": original["source_xls_row"],
                   "daily_advance_m": original["daily_advance_reported_m"],
                   "cumulative_advance_m": original["advance_position_reported_m"]}
        residual = ""
        mismatch = ""
        if rows:
            assert date.fromisoformat(day) - date.fromisoformat(rows[-1]["date"]) == timedelta(days=1)
            residual = Decimal(row["cumulative_advance_m"]) - Decimal(rows[-1]["cumulative_advance_m"]) - Decimal(row["daily_advance_m"])
            mismatch = int(abs(residual) > Decimal("0.05"))
        rows.append({"date": day, **row, "position_step_minus_daily_advance_m": residual, "step_mismatch": mismatch})
    assert len(rows) == 423
    assert next(item for item in rows if item["date"] == "2023-02-10")["step_mismatch"] == 0
    return rows


def main():
    canonical_before = sha(CANONICAL_6306)
    initial = read_json(AUDIT / "audit.json")
    reports = read_json(AUDIT / "advance_report_audit.json")
    audited = {**initial["source_sha256"], **reports["source_sha256"]}
    inputs = sorted(audited.keys() | SUPPORT.keys())
    manifest = []
    for name in inputs:
        source = (ORIGINAL / name).resolve()
        if not source.is_relative_to(ORIGINAL.resolve()):
            raise ValueError(f"Invalid raw source: {source}")
        role = SUPPORT.get(name, "audited production source" if "/" in name else "audited event catalog source")
        manifest.append(stage_file(source, PACKAGE / "raw" / name, audited.get(name), role))
    assert sha(ORIGINAL / MAP) == sha(ORIGINAL / "生产资料" / MAP)
    for name in INTAKE_FILES:
        manifest.append(stage_file(AUDIT / name, PACKAGE / "intake" / name, None, "prior 1208 intake output"))

    intake = PACKAGE / "intake"
    daily = advance_candidate(read_csv(intake / "advance_intake.csv"), read_csv(intake / "advance_report_candidates.csv"), reports)
    assert all((PACKAGE / "raw" / row["source_workbook"]).is_file() for row in daily)
    events = read_csv(intake / "events_intake.csv")
    assert len(events) == initial["events"]["merged_rows"] == 3764
    target = intake / "production_daily_candidate.csv"
    write_csv(target, daily)
    assert sha(CANONICAL_6306) == canonical_before
    write_json(PACKAGE / "source_manifest.json", {"scope": "separate 1208 intake for Chapter 5", "files": manifest,
               "same_dwg_second_location": f"all_data/石拉乌素/生产资料/{MAP}",
               "full_report_archives": "original trees retained under all_data; audited XLSX sources copied",
               "advance_candidate": {"path": target.relative_to(PACKAGE).as_posix(), "sha256": sha(target),
                   "rows": len(daily), "source_days": dict(Counter(row["source_kind"] for row in daily)),
                   "step_mismatches": dict(Counter(row["source_kind"] for row in daily if row["step_mismatch"] == 1)),
                   "status": "provisional series before coordinate and availability registration"},
               "catalog_policy": "unchanged raw catalog intake; event_type_hint for audit only",
               "dongtan_canonical_sha256_unchanged": canonical_before,
               "prior_intake_scripts": ["shilawusu_1208/build_intake.py", "shilawusu_1208/extract_advance_reports.py"]})
    print(f"Staged {len(manifest)} verified files, {len(events)} catalog events, and {len(daily)} advance candidate days.")


if __name__ == "__main__":
    main()
