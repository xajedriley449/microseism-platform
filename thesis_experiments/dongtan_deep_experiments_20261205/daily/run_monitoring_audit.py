"""Audit 6306 observation coverage using the retained movement ledger and report."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRESSURE = ROOT / "chazhi_st_mining_pressure"
sys.path.insert(0, str(PRESSURE))
from run_experiment import read_days


LEDGER = (ROOT / "all_data" / "东滩" / "4.23东滩" / "5.微震监测系统" / "各类微震数据、底图"
          / "微震测站移动记录2024.3.19.xlsx")
REPORT = PRESSURE / "daily_reports.csv"
CATALOG = PRESSURE / "catalog_daily.csv"
PROJECT = ROOT / "chazhi_6306_new6" / "data" / "source" / "project.json"
MOVEMENT_KEY = ["station", "date", "x_world_m", "y_world_m", "z_recorded_m"]
DATE_WINDOWS = {"train_period": ("2020-02-24", "2021-12-31"),
                "validation_period": ("2022-01-01", "2022-12-31"),
                "main_followout": ("2023-01-01", "2024-01-18"),
                "all_catalog_report_overlap": ("2020-02-14", "2024-01-18")}


def filed_date(value, epoch):
    if isinstance(value, (int, float)):
        value = from_excel(value, epoch)
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def history(path):
    with ZipFile(path) as archive:
        core = ElementTree.fromstring(archive.read("docProps/core.xml"))
        timestamps = {node.tag.rsplit("}", 1)[-1]: node.text for node in core
                      if node.tag.rsplit("}", 1)[-1] in ("created", "modified")}
    workbook = load_workbook(path, read_only=True, data_only=True)
    rows = []
    try:
        # Two sheets repeat historical records. The independent device-use sheet
        # lists procurement/use years separately from movement dates and XYZ.
        sheets = (workbook.worksheets[0], workbook["Sheet1"])
        for sheet in sheets:
            station = None
            for source_row, values in enumerate(sheet.iter_rows(values_only=True), 1):
                if source_row == 3:
                    assert tuple(values[3:6]) == ("X", "Y", "Z")
                _, station_cell, day, x, y, z, label = values[:7]
                if station_cell is not None:
                    station = str(station_cell).strip()
                if not isinstance(label, str) or not re.search(r"(?:6306|63上06)(?:轨顺|运顺)", label):
                    continue
                movement_date = filed_date(day, workbook.epoch)
                if movement_date is None or not all(isinstance(val, (float, int)) for val in (x, y, z)):
                    raise ValueError(f"Missing movement date or coordinates in {sheet.title}:{source_row}")
                if station is None or not re.fullmatch(r"\d+#", station):
                    raise ValueError(f"Missing station context in {sheet.title}:{source_row}")
                rows.append({"sheet": sheet.title, "row": source_row, "station": station, "date": movement_date.isoformat(),
                             "x_world_m": x, "y_world_m": y, "z_recorded_m": z, "location_label": label})
    finally:
        workbook.close()
    observed = pd.DataFrame(rows)
    merged = (observed.groupby(MOVEMENT_KEY, dropna=False, sort=False)
              .agg(source_rows=("row", "size"), location_labels=("location_label", lambda val: " | ".join(dict.fromkeys(val))))
              .reset_index().sort_values(["date", "station", "x_world_m"]))
    transform = json.loads(PROJECT.read_text(encoding="utf-8"))["transform"]
    ang = np.deg2rad(transform["clockwise_degrees"])
    matrix = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    merged[["x_local_m", "y_local_m"]] = (merged[["x_world_m", "y_world_m"]].to_numpy()
                                         - transform["origin_world_xy_m"]) @ matrix.T
    return observed, merged, timestamps


def day_comparison(movements):
    catalog = read_days(CATALOG)[["n_a", "n_b", "n_cd", "n_total", "energy_max_j", "monitoring_complete"]]
    report = read_days(REPORT)[["source_rows", "report_max_energy_raw_cell", "monitor_status_raw",
                                "report_total_count", "report_max_energy_j"]]
    calendar = catalog.join(report, how="left", validate="one_to_one")
    raw_status = calendar["monitor_status_raw"].fillna("").astype(str).str.strip()
    calendar["report_normal_status"] = raw_status.str.contains("正常", regex=False) & ~raw_status.str.contains("不正常", regex=False)
    calendar["report_status_recorded"] = raw_status.ne("")
    calendar["catalog_empty"] = calendar["n_total"].eq(0)
    calendar["catalog_cd"] = calendar["n_cd"].gt(0)
    calendar["report_cd"] = calendar["report_max_energy_j"].ge(10000).where(calendar["report_max_energy_j"].notna())
    dates = pd.DatetimeIndex(pd.to_datetime(movements["date"]).unique()).sort_values()
    calendar["known_movement_on_day"] = calendar.index.isin(dates)
    delta = calendar.index.to_numpy(dtype="datetime64[D]")[:, None] - dates.to_numpy(dtype="datetime64[D]")[None, :]
    calendar["nearest_logged_movement_days"] = np.abs(delta.astype(int)).min(axis=1)
    # Only past movement records participate in the as-of window.
    calendar["logged_movement_in_dminus8_to_dminus2"] = ((delta >= np.timedelta64(2, "D"))
                                                         & (delta <= np.timedelta64(8, "D"))).any(axis=1)
    return calendar, dates


def cohort_stats(name, selected):
    count = len(selected)
    paired = selected.loc[selected["report_cd"].notna()]
    raw_statuses = selected["monitor_status_raw"].dropna().astype(str).str.strip()
    values = {"cohort": name, "days": count,
              "report_monitor_recorded_days": int(selected["report_status_recorded"].sum()),
              "report_normal_days": int(selected["report_normal_status"].sum()),
              "catalog_empty_days": int(selected["catalog_empty"].sum()),
              "catalog_empty_despite_normal_report_days": int((selected["catalog_empty"] & selected["report_normal_status"]).sum()),
              "catalog_empty_but_report_total_positive_days": int((selected["catalog_empty"] & selected["report_total_count"].gt(0)).sum()),
              "both_threshold_labels_available_days": len(paired),
              "catalog_cd_days": int(selected["catalog_cd"].sum()),
              "report_cd_days": int(paired["report_cd"].sum()),
              "report_cd_only_days": int((~paired["catalog_cd"] & paired["report_cd"].astype(bool)).sum()),
              "catalog_cd_only_days": int((paired["catalog_cd"] & ~paired["report_cd"].astype(bool)).sum()),
              "same_day_both_cd_days": int((paired["catalog_cd"] & paired["report_cd"].astype(bool)).sum()),
              "distinct_movement_days_in_period": int(selected["known_movement_on_day"].sum()),
              "days_with_known_d2_to_d8_move": int(selected["logged_movement_in_dminus8_to_dminus2"].sum())}
    assert len(paired) == (values["report_cd_only_days"] + values["catalog_cd_only_days"]
                          + values["same_day_both_cd_days"] + int((~paired["catalog_cd"] & ~paired["report_cd"].astype(bool)).sum()))
    return values, dict(Counter(raw_statuses))


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def run():
    output = HERE / "monitoring"
    output.mkdir(exist_ok=True)
    raw, moves, timestamps = history(LEDGER)
    daily, dates = day_comparison(moves)
    stats = [cohort_stats(label, daily.loc[first:last]) for label, (first, last) in DATE_WINDOWS.items()]
    stats.extend(cohort_stats(label, daily.loc[selector]) for label, selector in (
        ("within_7d_descriptive", daily["nearest_logged_movement_days"].le(7)),
        ("outside_7d_descriptive", daily["nearest_logged_movement_days"].gt(7)),
    ))
    main = next(row for row, _ in stats if row["cohort"] == "main_followout")
    assert main["days"] == 383 and main["catalog_empty_days"] == 59
    assert main["same_day_both_cd_days"] + main["catalog_cd_only_days"] <= main["catalog_cd_days"]
    for file, table in (("ledger_source_rows", raw), ("merged_movements", moves), ("coverage_summary", pd.DataFrame([row for row, _ in stats]))):
        table.to_csv(output / f"{file}.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(output / "calendar_comparison.csv", encoding="utf-8-sig")
    receipt = {"source_sha256": {str(path.relative_to(ROOT)): fingerprint(path)
                                  for path in (LEDGER, REPORT, CATALOG, PROJECT, Path(__file__))},
               "workbook_timestamps": timestamps, "ledger_counts_by_sheet": raw.groupby("sheet").size().to_dict(),
               "distinct_station_date_xyz_rows": len(moves), "distinct_movement_dates": len(dates),
               "stations_observed": sorted(moves["station"].unique()),
               "last_explicit_6306_move_date": dates.max().date().isoformat(),
               "report_status_counts_by_cohort": {row["cohort"]: counts for row, counts in stats},
               "declared_catalog_complete_days": int(daily["monitoring_complete"].eq("yes").sum()),
               "interpretation": "Ledger names identify recorded 6306 moves. The report/workbook do not provide full daily active-station, threshold or coverage records. The disagreement comparison uses report and catalog targets of potentially different areas and instruments. No day is relabelled and no station coverage is assumed."}
    (output / "source_and_checks.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_rows": len(raw), "movement_rows": len(moves), "days_with_moves": len(dates), "main": main}, ensure_ascii=False))


if __name__ == "__main__":
    run()
