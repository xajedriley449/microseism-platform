"""Extract raw KJ743 table rows, preserving identity and archive provenance."""

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

VERSION = Path(__file__).resolve().parent
PROJECT = VERSION.parent
sys.path.insert(0, str(PROJECT / "v3_loading_assimilation"))
from audit_1208 import HEAD, OTHER_HEAD, RAW, REPORT_DATE, SOS, W, compact, text

CREATED = "{http://purl.org/dc/terms/}created"
MODIFIED = "{http://purl.org/dc/terms/}modified"
NUMBER = re.compile(r"\d+(?:\.\d+)?")
OBSERVATION_SPAN = re.compile(r"时间[:：]?\d{4}年\d{1,2}月\d{1,2}日.{0,20}")
LANES = {"1208辅运巷": "辅运巷", "1208胶运巷": "胶运巷"}
DEPTHS = {"浅基点", "深基点"}
HEADERS = {
    ("巷道名称", "位置", "距面前(组)", "编号(#)", "最大值(MPa)", "距工作面(m)"),
    ("巷道名称", "位置", "距面前组数", "编号(#)", "最大值(MPa)", "距工作面(m)"),
    ("巷道名称", "名称", "工作面面前组数", "编号(#)", "最大值(MPa)", "距工作(m)"),
}
FIELDS = (
    "date", "lane", "depth", "sensor_id", "group_id", "identity_status", "identity_issue",
    "pressure_mpa", "distance_m", "lane_from_vmerge", "raw_row", "raw_cells", "source_path",
    "source_sha256", "body_element", "table_row", "pressure_col", "created_utc", "modified_utc",
    "latest_metadata_utc", "observation_window_text",
)


def normalize(value):
    return unicodedata.normalize("NFKC", compact(value))


def numeric(value):
    return float(value) if NUMBER.fullmatch(value) else None


def metadata_stamp(value):
    if not value or "T" not in value:
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp.astimezone(UTC) if stamp.tzinfo is not None else None


def merge_status(cell):
    node = cell.find(f"./{W}tcPr/{W}vMerge")
    return None if node is None else node.get(W + "val", "continue")


def rows_from_table(table, shared, element):
    rows = table.findall(W + "tr")
    if not rows:
        return []
    header = tuple(normalize(text(cell)) for cell in rows[0].findall(W + "tc"))
    if "最大值(MPa)" not in header:
        return []
    exact_schema = header in HEADERS
    pressure_index = header.index("最大值(MPa)")
    result = []
    previous_merge_lane = ""
    for line_number, row in enumerate(rows[1:], 2):
        cells = row.findall(W + "tc")
        raw = [text(cell) for cell in cells]
        if not raw or normalize(raw[0]) == "说明":
            previous_merge_lane = ""
            continue
        values = [normalize(value) for value in raw]
        padded = (values + [""] * 6)[:6]
        cell_lane, depth, group_id, sensor_id, _, distance = padded
        merge = merge_status(cells[0])
        literal_lane = LANES.get(cell_lane, "")
        merged_lane = previous_merge_lane if not cell_lane and merge == "continue" else ""
        lane = literal_lane or merged_lane
        previous_merge_lane = (
            literal_lane if merge == "restart" and depth == "浅基点" else ""
        )
        pressure_value = values[pressure_index] if pressure_index < len(values) else ""
        pressure = numeric(pressure_value)
        distance_m = numeric(distance)
        issues = []
        if not exact_schema or len(cells) != 6:
            issues.append("unexpected_table_columns")
        if not lane or (merged_lane and depth != "深基点"):
            issues.append("unresolved_lane")
        if depth not in DEPTHS:
            issues.append("unresolved_depth")
        if not re.fullmatch(r"\d+", sensor_id):
            issues.append("unresolved_sensor_id")
        if not re.fullmatch(r"第\d+组", group_id):
            issues.append("unresolved_group_id")
        normalized_row = [
            lane, depth, group_id, sensor_id, pressure if pressure is not None else pressure_value,
            distance_m if distance_m is not None else distance,
        ]
        result.append({
            **shared, "lane": lane, "depth": depth, "sensor_id": sensor_id, "group_id": group_id,
            "identity_status": "ambiguous" if issues else "explicit", "identity_issue": ";".join(issues),
            "pressure_mpa": pressure, "distance_m": distance_m, "lane_from_vmerge": bool(merged_lane),
            "raw_row": json.dumps(normalized_row, ensure_ascii=False, separators=(",", ":")),
            "raw_cells": json.dumps(raw, ensure_ascii=False, separators=(",", ":")),
            "body_element": element, "table_row": line_number, "pressure_col": pressure_index + 1,
        })
    return result


def extract_report(date, relative_path):
    path = (RAW / relative_path).resolve()
    if not path.is_relative_to(RAW.resolve()):
        raise ValueError(f"Unexpected report location {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with ZipFile(stream) as archive:
            body = ElementTree.fromstring(archive.read("word/document.xml")).find(W + "body")
            core = ElementTree.fromstring(archive.read("docProps/core.xml"))
    blocks = list(body)
    headings = [
        idx for idx, block in enumerate(blocks)
        if block.tag == W + "p" and HEAD.fullmatch(compact(text(block)))
    ]
    if len(headings) != 1:
        raise ValueError(f"Unexpected 1208 section count for {date}: {path}")
    start = headings[0]
    named_spans = [
        obs
        for block in blocks[:start] if block.tag == W + "p"
        for obs in OBSERVATION_SPAN.findall(compact(text(block)))
        if date in {
            f"{int(year):04d}-{int(month):02d}-{int(day):02d}" for year, month, day in REPORT_DATE.findall(obs)
        }
    ]
    if not named_spans:
        raise ValueError(f"No matching observation date {date} in {path}")
    created, modified = core.findtext(CREATED, ""), core.findtext(MODIFIED, "")
    valid = [stamp for value in (created, modified) if (stamp := metadata_stamp(value)) is not None]
    shared = {
        "date": date, "source_path": relative_path, "source_sha256": digest, "created_utc": created,
        "modified_utc": modified, "latest_metadata_utc": max(valid).isoformat() if valid else "",
        "observation_window_text": " | ".join(dict.fromkeys(named_spans)),
    }
    result = []
    in_stress = False
    for index, block in enumerate(blocks[start + 1:], start + 2):
        if block.tag == W + "p":
            value = compact(text(block))
            if OTHER_HEAD.fullmatch(value):
                break
            if "KJ743" in value and "应力" in value:
                in_stress = True
            elif any(label in value for label in ("钻屑检测情况", "KJ551", "防冲工程施工情况")):
                in_stress = False
        elif in_stress and block.tag == W + "tbl":
            result.extend(rows_from_table(block, shared, index))
    counts = Counter((row["lane"], row["depth"]) for row in result if row["identity_status"] == "explicit")
    for row in result:
        if counts[row["lane"], row["depth"]] > 1:
            row["identity_status"] = "ambiguous"
            row["identity_issue"] = ";".join(filter(None, [row["identity_issue"], "multiple_rows_in_channel"]))
    return result


def main():
    with SOS.open(encoding="utf-8-sig", newline="") as stream:
        sources = list(csv.DictReader(stream))
    if len({row["date"] for row in sources}) != len(sources):
        raise ValueError("Duplicate SOS calendar date")
    observations = [
        row for source in sources if Path(source["source_path"]).suffix.lower() == ".docx"
        for row in extract_report(source["date"], source["source_path"])
    ]
    output = VERSION / "sensor_observations.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(observations)
    print(json.dumps({
        "calendar_days": len(sources), "table_days": len({row["date"] for row in observations}),
        "table_rows": len(observations), "identity_counts": Counter(row["identity_status"] for row in observations),
        "numeric_pressure_rows": sum(row["pressure_mpa"] is not None for row in observations),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
