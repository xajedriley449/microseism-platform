"""Inventory raw 1208 report evidence without fitting or scoring a forecast."""

import csv
import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
SIBLINGS = HERE.parent.parent
RAW = SIBLINGS / "all_data" / "石拉乌素"
PROJECT = SIBLINGS / "chazhi_1208_new6"
SOS = PROJECT / "data/raw/monitoring/sos_observation_calendar.csv"
CATALOG = PROJECT / "data/source/daily_catalog.csv"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MODIFIED = "{http://purl.org/dc/terms/}modified"
HEAD = re.compile(r"^(?:1208|221上08).{0,20}工作面日分析报告$")
OTHER_HEAD = re.compile(r"^(?:\d|[一二三四五六七八九]).{0,40}(?:工作面|顺槽|系统巷|盘区).{0,12}日分析报告$")
REPORT_DATE = re.compile(r"时间[:：]?(\d{4})年(\d{1,2})月(\d{1,2})日")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def text(element):
    return "".join(node.text or "" for node in element.iter(W + "t")).strip()


def compact(value):
    return re.sub(r"\s", "", value)


def numeric_cells(table, column, report_element, start_row):
    readings = []
    for row_index, cells in enumerate(table[start_row - 1:], start_row):
        if len(cells) > column and NUMBER.fullmatch(cells[column]):
            readings.append((report_element, row_index, column + 1, float(cells[column])))
    return readings


def report_values(path, day):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with ZipFile(stream) as archive:
            body = ElementTree.fromstring(archive.read("word/document.xml")).find(W + "body")
            metadata = ElementTree.fromstring(archive.read("docProps/core.xml"))
    blocks = [(compact(text(block)), block) for block in body]
    heads = [i for i, (value, block) in enumerate(blocks) if block.tag == W + "p" and HEAD.fullmatch(value)]
    if len(heads) != 1:
        raise ValueError(f"Ambiguous 1208 report heading {path}")
    head = heads[0]
    named_days = {
        date(int(year), int(month), int(day)).isoformat()
        for value, block in blocks[:head]
        if block.tag == W + "p" and len(value) < 60
        for year, month, day in REPORT_DATE.findall(value)
    }
    if day not in named_days:
        raise ValueError(f"Report body lacks the indexed observation date {day} in {path}")
    end = next(
        (index for index in range(head + 1, len(blocks))
         if blocks[index][1].tag == W + "p" and OTHER_HEAD.fullmatch(blocks[index][0])),
        len(blocks),
    )
    pressure_tables, pressure_prose, drill_readings, stress_rows = [], [], [], []
    drill_schema = False
    for index, (value, block) in enumerate(blocks[head:end], head + 1):
        if block.tag == W + "p" and "应力" in value:
            pressure_prose.extend((index, float(x)) for x in re.findall(r"(\d+(?:\.\d+)?)MPa", value, re.I))
        if block.tag != W + "tbl":
            continue
        table = [[text(cell) for cell in row.findall(W + "tc")] for row in block.findall(W + "tr")]
        if not table:
            continue
        header = list(map(compact, table[0]))
        columns = [pos for pos, field in enumerate(header) if re.search(r"最大值[（(]MPa", field, re.I)]
        if columns:
            parsed = numeric_cells(table, columns[0], index, start_row=2)
            pressure_tables.extend(parsed)
            stress_rows.extend(table[row - 1] for _, row, _, _ in parsed)
        if len(table) > 1 and any("最大煤粉量" in value for value in header):
            columns = [
                pos for pos, field in enumerate(map(compact, table[1]))
                if re.search(r"煤粉量[（(]kg/m", field, re.I)
            ]
            if columns:
                drill_schema = True
                drill_readings.extend(numeric_cells(table, columns[0], index, start_row=3))
    return {
        "sha256": digest,
        "modified_utc_metadata": metadata.findtext(MODIFIED, ""),
        "report_date_matched": True,
        "section_body_element": head + 1,
        "n_table_pressure": len(pressure_tables),
        "n_prose_pressure": len(pressure_prose),
        "drill_unit_header": drill_schema,
        "n_drill": len(drill_readings),
        "table_pressure_elements_row_col_mpa": json.dumps(pressure_tables, ensure_ascii=False),
        "prose_pressure_elements_mpa": json.dumps(pressure_prose, ensure_ascii=False),
        "drill_elements_row_col_kg_m": json.dumps(drill_readings, ensure_ascii=False),
        "raw_numeric_stress_rows": json.dumps(stress_rows, ensure_ascii=False),
    }


def inventory():
    days = csv_rows(CATALOG)
    sos = {row["date"]: row for row in csv_rows(SOS)}
    rows = []
    indexed = {}
    for day in days:
        key = day["date"]
        prior_day = (date.fromisoformat(key) - timedelta(days=1)).isoformat()
        cutoff = (date.fromisoformat(key) - timedelta(days=2)).isoformat()
        source = sos[key]
        path = RAW / source["source_path"]
        readings = report_values(path, key) if path.suffix.lower() == ".docx" else {}
        raw = readings.get("raw_numeric_stress_rows", "[]")
        repeated = raw != "[]" and raw == indexed.get(prior_day, {}).get("raw_numeric_stress_rows")
        old = indexed.get(cutoff, {})
        record = {
            "date": key,
            "source_path": source["source_path"] if readings else "",
            "sos_status": source["status"],
            "sos_matches_cd": day["sos_matches_cd"],
            "catalog_cd": day["n_cd"],
            "strict_cd_target": day["sos_matches_cd"] == "True" and bool(day["n_cd"]),
            "d_minus_2_date": cutoff,
            "d_minus_2_numeric_pressure": bool(old.get("n_table_pressure", 0) or old.get("n_prose_pressure", 0)),
            "d_minus_2_numeric_drill": bool(old.get("n_drill", 0)),
            "numeric_stress_rows_equal_preceding_day": repeated,
            **readings,
        }
        indexed[key] = record
        rows.append(record)
    return rows


def main():
    if Path.cwd() != HERE.parent:
        raise ValueError("Run from the dedicated mining-pressure directory")
    rows = inventory()
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "1208原始报告观测索引.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    strict = [r for r in rows if r["strict_cd_target"]]
    result = {
        "days": len(rows),
        "docx_date_matched": sum(bool(r.get("report_date_matched")) for r in rows),
        "table_pressure_days": sum(bool(r.get("n_table_pressure")) for r in rows),
        "prose_pressure_days": sum(bool(r.get("n_prose_pressure")) for r in rows),
        "numeric_drill_days": sum(bool(r.get("n_drill")) for r in rows),
        "literal_repeated_table_rows_days": sum(r["numeric_stress_rows_equal_preceding_day"] for r in rows),
        "strict_cd_targets": len(strict),
        "strict_cd_targets_with_d_minus_2_pressure": sum(r["d_minus_2_numeric_pressure"] for r in strict),
        "strict_cd_targets_with_d_minus_2_drill": sum(r["d_minus_2_numeric_drill"] for r in strict),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
