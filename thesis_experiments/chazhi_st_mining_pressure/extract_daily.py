"""Extract original Dongtan 63上06 daily report values and source coordinates."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string


ROOT = Path(__file__).resolve().parent
SOURCE = Path(
    "../all_data/东滩/4.23东滩/1.地质和开采技术资料/1.地质和开采技术资料/"
    "1.矿井基本情况、采掘工程平面图/东滩煤矿冲击地压采煤工作面综合日报表 (3).xlsx"
)
SHEET = "63上06"
CONFIRM_START = date(2024, 1, 19)
CONFIRM_END = date(2024, 4, 20)
ENERGY_THRESHOLD_J = 10_000
DATE_CORRECTIONS = {
    (192, "220216"): date(2020, 8, 16),
    (461, "210511"): date(2021, 5, 12),
}

FIELDS = {
    "A": "date_raw",
    "B": "workface_raw",
    "D": "report_advance_raw",
    "M": "report_max_energy_raw",
    "N": "report_total_count_raw",
    "O": "intervention_stress_raw",
    "P": "stress_max_raw",
    "Q": "stress_pos_raw",
    "R": "monitor_status_raw",
    "S": "drill_max_raw",
    "T": "drill_depth_raw",
    "U": "drill_pos_raw",
    "V": "drill_conclusion_raw",
    "W": "roof_pressure_raw",
    "X": "intervention_relief_raw",
    "Y": "intervention_warning_raw",
    "Z": "production_opinion_raw",
    "E": "report_cumulative_raw",
}
NUMERIC_FIELDS = {
    "report_advance_raw": "report_advance_m",
    "report_cumulative_raw": "report_cumulative_m",
    "report_max_energy_raw": "report_max_energy_j",
    "report_total_count_raw": "report_total_count",
    "stress_max_raw": "stress_max_mpa",
    "stress_pos_raw": "stress_pos_m",
    "drill_max_raw": "drill_max_kg_per_m",
    "drill_depth_raw": "drill_depth_m",
    "drill_pos_raw": "drill_pos_m",
}
REFERENCE_FIELDS = (
    "report_advance_m", "report_cumulative_m",
    "report_max_energy_j", "report_total_count", "stress_max_mpa", "stress_pos_m",
    "drill_max_kg_per_m", "drill_depth_m", "drill_pos_m", "drill_conclusion_raw",
    "roof_avg_mpa", "roof_max_avg_mpa", "intervention_relief_raw", "relief_documented",
    "intervention_stress_raw", "intervention_warning_raw", "monitor_status_raw",
)


def parse_date(source_row, value):
    raw = str(value)
    correction = DATE_CORRECTIONS.get((source_row, raw))
    if correction is not None:
        return correction, "date_typo_corroborated_by_chronology_and_catalog_max"
    if re.fullmatch(r"20009\d{2}", raw):
        return datetime.strptime("2009" + raw[-2:], "%y%m%d").date(), "extra_zero_2020_09"
    if re.fullmatch(r"21030\d{2}", raw):
        return datetime.strptime("2103" + raw[-2:], "%y%m%d").date(), "extra_zero_2021_03_day"
    if re.fullmatch(r"\d{6}", raw):
        return datetime.strptime(raw, "%y%m%d").date(), "as_reported"
    raise ValueError(f"Unrecognized date {value!r} at {SHEET}!A{source_row}")


def normalize_number(value, unit=""):
    if value is None:
        return None
    if isinstance(value, (float, int)):
        if math.isfinite(value):
            return value
    if unit and isinstance(value, str) and value.endswith(unit):
        return float(value.removesuffix(unit))
    raise ValueError(f"Unrecognized numeric value {value!r}")


def roof_fields(raw):
    if raw is None:
        return None, None, "blank"
    avg, max_avg = map(float, str(raw).split("/"))
    if 25 <= avg <= 30 and 37 <= max_avg <= 41:
        return avg, max_avg, "mpa_scale_as_reported"
    return None, None, "scale_unverified"


def relief_fields(raw):
    if raw is None:
        return None, None, None, "blank"
    if raw == "无":
        return 0, 0, 0, "none_explicit"
    if raw == 0:
        return None, None, None, "numeric_zero_unspecified"
    match = re.fullmatch(r"\s*(\d+)\s*个\s*(\d+(?:\.\d+)?)\s*[m米]\s*", str(raw))
    if match is None:
        return None, None, None, "unparsed"
    return 1, int(match[1]), float(match[2]), "quantity_and_meters_as_reported"


def row_values(row):
    return {name: row[column_index_from_string(col) - 1] for col, name in FIELDS.items()}


def calendar_days(start, end):
    return (start + timedelta(days=i) for i in range((end - start).days + 1))


def put_record(day, candidates, formulas):
    source_row = candidates[0][0] if candidates else None
    entries = [row_values(row) for _, row, _ in candidates]
    if entries and any(entry != entries[0] for entry in entries):
        raise ValueError(f"Conflicting report fields on {day}, rows {[r[0] for r in candidates]}")
    raw = entries[0] if entries else dict.fromkeys(FIELDS.values())
    rows = [n for n, _, _ in candidates]
    result = {
        "date": day.isoformat(),
        "is_93day_report_eval": int(CONFIRM_START <= day <= CONFIRM_END),
        "source_workbook": SOURCE.as_posix(),
        "source_sheet": SHEET,
        "source_row": source_row,
        "source_rows": "|".join(map(str, rows)),
        "source_row_count": len(rows),
        "source_date_resolution": candidates[0][2] if candidates else "no_report_row",
        "source_cell_span": "|".join(f"A{r}:Z{r}" for r in rows),
        "source_repeat_date_flag": int(len(rows) > 1),
    }
    for col, name in FIELDS.items():
        result[name] = raw[name]
        result[f"{name}_cell"] = "|".join(f"{col}{r}" for r in rows)
        if name in NUMERIC_FIELDS:
            unit = "米" if col == "U" else ""
            result[NUMERIC_FIELDS[name]] = normalize_number(raw[name], unit)

    result["source_formula_cells"] = "|".join(
        f"{col}{r}" for r in rows for col in FIELDS if f"{col}{r}" in formulas
    )
    energy = result["report_max_energy_j"]
    count = result["report_total_count"]
    result["report_energy_ge_10000j"] = None if energy is None else int(energy >= ENERGY_THRESHOLD_J)
    result["report_count_energy_status"] = (
        "both_blank" if energy is None and count is None else
        "energy_blank" if energy is None else
        "count_blank" if count is None else
        "zero_nonzero_mismatch" if bool(energy) != bool(count) else "both_recorded"
    )
    result["roof_avg_mpa"], result["roof_max_avg_mpa"], result["roof_pressure_status"] = (
        roof_fields(raw["roof_pressure_raw"])
    )
    relief = relief_fields(raw["intervention_relief_raw"])
    result["relief_documented"], result["relief_num_items"], result["relief_reported_m"], result["relief_status"] = relief
    return result


def repeat_runs(records, fields):
    previous = None
    length = 0
    longest = (0, None, None, None)
    repeated_days = 0
    for record in records:
        values = tuple(record[field] for field in fields)
        if any(value is None for value in values):
            previous = None
            length = 0
            continue
        if values == previous:
            length += 1
            repeated_days += 1
        else:
            length = 1
            begin = record["date"]
        if length > longest[0]:
            longest = (length, begin, record["date"], values)
        previous = values
    return {
        "repeated_previous_calendar_days": repeated_days,
        "longest_run_days": longest[0], "start": longest[1], "end": longest[2], "values": longest[3],
    }


def summarize(records):
    selected = [r for r in records if r["is_93day_report_eval"]]
    periods = {"all": records, "report_eval_93": selected}
    for y in range(2020, 2025):
        periods[str(y)] = [r for r in records if r["date"].startswith(str(y))]
    stats = {}
    for name, rows in periods.items():
        stats[name] = {
            "calendar_days": len(rows),
            "known_by_field": {key: sum(r[key] is not None for r in rows) for key in REFERENCE_FIELDS},
            "report_energy_positives_ge_10000j": sum(r["report_energy_ge_10000j"] == 1 for r in rows),
            "report_energy_eq_10000j": sum(r["report_max_energy_j"] == ENERGY_THRESHOLD_J for r in rows),
            "report_zero_total_days": sum(r["report_total_count"] == 0 for r in rows),
            "report_energy_count_status": Counter(r["report_count_energy_status"] for r in rows),
            "roof_pressure_status": Counter(r["roof_pressure_status"] for r in rows),
            "relief_status": Counter(r["relief_status"] for r in rows),
            "repeated_values": {
                "stress_pair": repeat_runs(rows, ("stress_max_mpa", "stress_pos_m")),
                "drill_tuple": repeat_runs(rows, ("drill_max_kg_per_m", "drill_depth_m", "drill_pos_m")),
                "roof_raw": repeat_runs(rows, ("roof_pressure_raw",)),
                "energy_count_pair": repeat_runs(rows, ("report_max_energy_j", "report_total_count")),
                "relief_raw": repeat_runs(rows, ("intervention_relief_raw",)),
            },
        }
    return stats


def main():
    workbook_path = ROOT / SOURCE
    values_book = load_workbook(workbook_path, read_only=True, data_only=True)
    formula_book = load_workbook(workbook_path, read_only=True, data_only=False)
    sheet = values_book[SHEET]
    headers = list(sheet.iter_rows(min_row=2, max_row=3, values_only=True))
    for col, row, token in [(13, 3, "件能量"), (14, 3, "总次数"), (16, 3, "（MPa）"),
                            (17, 3, "（m）"), (19, 3, "（kg/m）"), (23, 2, "来压情况"),
                            (24, 2, "卸压工程施工情况"), (25, 2, "预警及处置情况")]:
        if token not in headers[row - 2][col - 1].replace("\n", ""):
            raise ValueError(f"Unexpected report header in row {row}, column {col}")
    grouped = defaultdict(list)
    for source_row, row in enumerate(sheet.iter_rows(min_row=5, values_only=True), 5):
        day, resolution = parse_date(source_row, row[0])
        grouped[day].append((source_row, row, resolution))
    formulas = {
        cell.coordinate for row in formula_book[SHEET].iter_rows(min_row=5)
        for cell in row if cell.data_type == "f"
    }
    records = [put_record(day, grouped.get(day, ()), formulas) for day in calendar_days(min(grouped), max(grouped))]
    eval_rows = [r for r in records if r["is_93day_report_eval"]]
    assert len(eval_rows) == 93 and all(r["report_energy_ge_10000j"] is not None for r in eval_rows)
    assert [r["source_row"] for r in eval_rows] == list(range(1443, 1536))

    with (ROOT / "daily_reports.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    audit = {
        "source_workbook": SOURCE.as_posix(),
        "source_sha256": hashlib.sha256(workbook_path.read_bytes()).hexdigest(),
        "sheet": SHEET,
        "row_count": sum(len(rows) for rows in grouped.values()),
        "source_excel_columns": FIELDS,
        "first_date": records[0]["date"], "last_date": records[-1]["date"],
        "missing_report_days": [r["date"] for r in records if r["source_row_count"] == 0],
        "duplicate_source_days": {r["date"]: r["source_rows"] for r in records if r["source_row_count"] > 1},
        "noncanonical_date_rows": Counter(r["source_date_resolution"] for r in records),
        "cached_source_formulas_by_field": {
            FIELDS[col]: sum(re.fullmatch(fr"{col}\d+", cell) is not None for cell in formulas) for col in FIELDS
        },
        "publication_time_verified": False,
        "report_observation_window_verified": False,
        "workbook_last_modified": values_book.properties.modified.isoformat(),
        "periods": summarize(records),
    }
    values_book.close()
    formula_book.close()
    (ROOT / "daily_report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(records)} dates, {len(grouped)} with source rows, {len(eval_rows)} report-evaluation dates.")


if __name__ == "__main__":
    main()
