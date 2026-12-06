"""Independently reconcile Dongtan catalogue and daily-report evidence for Chapters 2 and 3."""
from collections import Counter
from datetime import date, datetime
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
MINE = WORKSPACE / "all_data" / "东滩"
PROJECT = WORKSPACE / "chazhi_6306_new6"
DOMAIN = json.loads((PROJECT / "config/domain.json").read_text(encoding="utf-8"))
TRANSFORM = json.loads((PROJECT / "data/source/project.json").read_text(encoding="utf-8"))["transform"]
WINDOWS = {
    "training_calendar": ("2020-02-14", "2021-12-31"),
    "validation": ("2022-01-01", "2022-12-31"),
    "main_followout": ("2023-01-01", "2024-01-18"),
    "extension": ("2024-01-19", "2024-04-20")
}
KEY = ["timestamp", "world_x_m", "world_y_m", "z_m", "energy_j"]


def read_export(path):
    data = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
    data = data.rename(columns={"X": "world_x_m", "Y": "world_y_m", "Z": "z_m", "ENERGIA": "energy_j"})
    data["timestamp"] = pd.to_datetime(data["Data"].astype(str) + " " + data["CZAS"].astype(str))
    data["source_row"] = np.arange(2, len(data) + 2)
    return data


def exact_domain(data):
    data = data.copy()
    world = data[["world_x_m", "world_y_m"]].to_numpy()
    angle = np.deg2rad(TRANSFORM["clockwise_degrees"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    data[["local_x_m", "local_y_m"]] = (world - TRANSFORM["origin_world_xy_m"]) @ rotation
    data["day"] = data["timestamp"].dt.normalize()
    data["domain"] = (
        data.local_x_m.between(DOMAIN["x_min_m"], DOMAIN["x_max_m"])
        & data.local_y_m.between(DOMAIN["y_min_m"], DOMAIN["y_max_m"])
        & data.z_m.between(DOMAIN["z_min_m"], DOMAIN["z_max_m"])
    )
    data["cd"] = data.energy_j.ge(10_000)
    data["d"] = data.energy_j.ge(100_000)
    return data


def keys(data):
    norm = data[KEY].copy()
    norm["timestamp"] = pd.to_datetime(norm["timestamp"]).dt.tz_localize(None)
    for col in ("world_x_m", "world_y_m", "z_m", "energy_j"):
        norm[col] = norm[col].round(6)
    return set(norm.itertuples(index=False, name=None))


def per_phase(events, start, stop):
    calendar = pd.date_range(start, stop)
    work = events.loc[events.domain & events.day.isin(calendar)].copy()
    daily = work.groupby("day").agg(events=("cd", "size"), cd=("cd", "sum"), d=("d", "sum"))
    daily = daily.reindex(calendar, fill_value=0)
    return {
        "days": len(calendar),
        "catalogue_events": len(work),
        "CD": int(work.cd.sum()),
        "D": int(work.d.sum()),
        "CD_days": int(daily.cd.gt(0).sum()),
        "AB_only_days": int((daily.events.gt(0) & daily.cd.eq(0)).sum()),
        "no_domain_record_days": int(daily.events.eq(0).sum()),
        "under_100J_rows": int(work.energy_j.lt(100).sum())
    }


def read_main_report():
    path = next(MINE.rglob("东滩煤矿冲击地压采煤工作面综合日报表 (3).xlsx"))
    w = load_workbook(path, read_only=True, data_only=True)
    sheet = w["63上06"]
    rows = []
    for i, r in enumerate(sheet.values, 1):
        if i < 5:
            continue
        raw_day = str(r[0])
        if not re.fullmatch(r"(23|24)\d{4}", raw_day):
            continue
        day = pd.to_datetime(raw_day, format="%y%m%d")
        if pd.Timestamp("2023-01-01") <= day <= pd.Timestamp("2024-04-20"):
            rows.append((i, day, r[3], r[4], r[12], r[13], r[17]))
    w.close()
    frame = pd.DataFrame(rows, columns=["row", "day", "advance_m_raw", "cumulative_m_raw",
                                         "max_energy_j", "report_count", "status"])
    return frame


def movement_rows():
    path = next(MINE.rglob("微震测站移动记录2024.3.19.xlsx"))
    w = load_workbook(path, read_only=True, data_only=True)
    result = []
    for s in (w.worksheets[0], w["Sheet1"]):
        station = ""
        for vals in s.values:
            _, number, value, x, y, z, label = vals[:7]
            station = str(number).strip() if number is not None else station
            if not isinstance(label, str) or not re.search(r"(6306|63上06)(轨顺|运顺)", label):
                continue
            if isinstance(value, (int, float)):
                value = from_excel(value, w.epoch)
            assert isinstance(value, (datetime, date))
            result.append((station, pd.Timestamp(value).normalize(), x, y, z))
    w.close()
    unique = set(result)
    return {"source_rows": len(result), "unique_movements": len(unique),
            "stations": len({r[0] for r in unique}), "unique_dates": len({r[1] for r in unique}),
            "last_movement": str(max(r[1] for r in unique).date())}


def workbook_gnss():
    archive = Path("D:/Backup/xwechat_files/wxid_6ulvwxffy86j22_a347/msg/file/2026-12/数据.rar")
    member = "数据/2022.7.16至2023.10.23地表沉降数据.xlsx"
    with TemporaryDirectory(prefix="dongtan-gnss-reconciliation-") as scratch:
        subprocess.run(["tar.exe", "-xf", str(archive), "-C", scratch],
                       stdin=subprocess.DEVNULL, check=True, timeout=50)
        payload = (Path(scratch) / member).read_bytes()
    sheet = load_workbook(BytesIO(payload), read_only=True, data_only=True)
    lengths = {}
    dates = []
    for s in sheet:
        all_rows = iter(s.values)
        assert next(all_rows) == ("时间", "沉降位移", "沉降速度")
        vals = list(all_rows)
        lengths[s.title] = len(vals)
        dates.extend(pd.to_datetime([r[0] for r in vals], errors="coerce").dropna())
    sheet.close()
    return {"stations": lengths, "rows": sum(lengths.values()), "first": str(min(dates)),
            "last": str(max(dates)), "workbook_sha256": sha256(payload).hexdigest()}


def independent_catalogues():
    path = WORKSPACE / "dongtan_followup_20261204/transfer/intake.py"
    spec = importlib.util.spec_from_file_location("source_historical_biff_parser", path)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    source = pd.concat([parser.biff_catalogue(path) for path in parser.CATALOGUES], ignore_index=True)
    source["timestamp"] = pd.to_datetime(source.day_text + " " + source.time_text, errors="coerce")
    source["day"] = source.timestamp.dt.normalize()
    results = {}
    for face, limits in parser.WINDOWS.items():
        tag = source.place.fillna("") + " " + source.remark.fillna("")
        subset = source.loc[source.day.between(*limits) & source.energy_j.gt(0)
                            & tag.str.contains(f"{face}|63上{face[-2:]}", regex=True)].dropna(subset=KEY)
        subset = subset.drop_duplicates(KEY)
        results[face] = {"date_selection": list(limits),
                         "actual_dates": [str(subset.day.min().date()), str(subset.day.max().date())],
                         "events": len(subset), "C": int(subset.energy_j.between(10000, 100000, inclusive="left").sum()),
                         "D": int(subset.energy_j.ge(100000).sum())}
    return results


def main():
    early = read_export(next(MINE.glob("6306工作面2020-02-11*.xls")))
    autumn = read_export(next(MINE.glob("6306工作面2023-10-01*.xls")))
    source = read_export(MINE / "6306_all.csv")
    raw = pd.concat([early.loc[early.timestamp.lt("2023-10-01")], autumn], ignore_index=True)
    original = exact_domain(source.drop_duplicates(KEY))
    frozen = pd.read_csv(PROJECT / "data/source/events_local.csv")
    frozen["timestamp"] = pd.to_datetime(frozen["timestamp"])
    assert keys(source) == keys(raw) == keys(frozen)
    assert len(raw) == len(source) == 14_158 and len(original) == len(frozen) == 14_156
    original_ordered = original.sort_values(KEY)
    frozen_ordered = frozen.sort_values(KEY)
    registration_error = max(float(np.abs(original_ordered[col].to_numpy()
                                          - frozen_ordered[col].to_numpy()).max())
                             for col in ("local_x_m", "local_y_m"))
    assert registration_error < 1e-6, registration_error
    all_late = exact_domain(read_export(next(MINE.glob("6306工作面2022-02-10*.xls"))))
    extension = all_late.loc[all_late.day.between(*WINDOWS["extension"])]
    older_overlap = original.loc[original.day.ge(all_late.day.min())]
    export_overlap = all_late.loc[all_late.day.le(original.day.max())]
    missing_in_new = set(keys(older_overlap)) - keys(export_overlap)
    all_events = pd.concat([original, extension], ignore_index=True)
    phase = {name: per_phase(all_events, *period) for name, period in WINDOWS.items()}
    calendar = pd.date_range(*WINDOWS["main_followout"], name="day")
    cd_exact = original.loc[original.domain & original.cd].groupby("day").size()
    support59 = cd_exact.reindex(pd.date_range("2020-02-14", "2024-01-18"), fill_value=0).shift(2, fill_value=0).rolling(59).sum()
    validation_targets = original.loc[original.domain & original.cd & original.day.between(*WINDOWS["validation"])]
    report = read_main_report()
    main_report = report.loc[report.day.isin(calendar)].copy()
    assert len(main_report) == len(calendar) and main_report.day.is_unique
    main_report["domain_cd_count"] = main_report.day.map(cd_exact).fillna(0).astype(int)
    main_report["domain_count"] = main_report.day.map(original.loc[original.domain].groupby("day").size()).fillna(0).astype(int)
    main_report["domain_max_j"] = main_report.day.map(original.loc[original.domain].groupby("day").energy_j.max())
    main_report["all_csv_max_j"] = main_report.day.map(original.groupby("day").energy_j.max())
    main_report["same_cd_label"] = main_report.max_energy_j.ge(10_000).eq(main_report.domain_cd_count.gt(0))
    main_report.to_csv(HERE / "main_calendar_source_reconciliation.csv", index=False)
    archive = all_late.loc[all_late.day.gt(WINDOWS["extension"][1])].copy()
    archive_cd = archive.loc[archive.domain & archive.cd]
    archive_d = archive_cd.loc[archive_cd.d]
    external = WORKSPACE / "dongtan_validation_optimization_20261205/independent/results"
    target = pd.read_csv(external / "matched_targets.csv")
    scores = pd.read_csv(external / "event_scores.csv", parse_dates=["day", "asof_day"])
    assert keys(archive_cd) == keys(target)
    assert (scores.day - scores.asof_day).eq(pd.Timedelta(days=2)).all()
    assert keys(archive_cd).isdisjoint(keys(all_events))
    archive_key = archive_cd["day"]
    timeline = pd.date_range("2024-04-21", archive.day.max())
    production = pd.read_csv(PROJECT / "data/reference/production_daily.csv", parse_dates=["source_day"])
    asof = archive_key - pd.Timedelta(days=2)
    assert not asof.isin(production.loc[production.chainage_valid.eq(1), "source_day"]).any()
    archive_counts = scores.groupby("model")[["xyz_nll", "hit1", "hit5"]].agg({"xyz_nll": "mean", "hit1": "sum", "hit5": "sum"})
    archive_counts.to_csv(HERE / "external_model_score_reaggregation.csv")
    late_table = pd.read_csv(WORKSPACE / "dongtan_followup_20261204/late_6306/results/event_geometry_audit.csv")
    phase["training_calendar"]["complete_history_CD"] = int(all_events.loc[
        all_events.domain & all_events.cd & all_events.day.between("2020-02-24", "2021-12-31")].shape[0])
    phase["training_calendar"]["complete_history_CD_days"] = int(all_events.loc[
        all_events.domain & all_events.cd & all_events.day.between("2020-02-24", "2021-12-31")].day.nunique())
    phase["validation"]["CD_with_fewer_than_five_CD_D60_to_D2"] = int(validation_targets.day.map(support59).lt(5).sum())
    info = {
        "original_raw": {"two_excel_counts": [len(early), len(autumn)],
                         "old_discarded_overlap_rows": int(early.timestamp.ge("2023-10-01").sum()),
                         "merged_rows": len(raw), "duplicate_rows": len(raw) - len(original),
                         "verified_local_csv_rows": len(frozen), "exact_rows": int(original.domain.sum()),
                         "archived_flag_rows": int(frozen.in_study_domain.sum()),
                         "max_fixed_xy_discrepancy_m": registration_error,
                         "overlap_records_missing_from_new_export": len(missing_in_new),
                         "overlap_CD_missing_from_new_export": sum(row[-1] >= 10_000 for row in missing_in_new)},
        "phase": phase,
        "main_reports": {"rows": len(main_report), "consecutive_days": pd.DatetimeIndex(main_report.day).equals(calendar),
                         "normal_status": int(main_report.status.eq("系统运行正常").sum()),
                         "CD_labels_agree": int(main_report.same_cd_label.sum()),
                         "raw_report_main_available": len(main_report),
                         "raw_report_through": str(report.day.max().date()),
                         "positive_count_on_exact_blank_day": int((main_report.domain_count.eq(0) & main_report.report_count.gt(0)).sum())},
        "after_april_20": {"calendar_days_in_export_span": len(timeline), "listed_days": archive.day.nunique(),
                           "domain_listed_days": archive.loc[archive.domain, "day"].nunique(),
                           "raw_rows": len(archive), "exact_rows": int(archive.domain.sum()),
                           "CD": len(archive_cd), "D": len(archive_d), "CD_days": int(archive_key.nunique()),
                           "CD_by_year": dict(Counter(map(str, archive_key.dt.year))),
                           "first_CD": str(archive_key.min().date()), "last_CD": str(archive_key.max().date()),
                           "last_source_date": str(archive.day.max().date()),
                           "has_valid_D2_chainage_target": int(asof.isin(production.loc[production.chainage_valid.eq(1), "source_day"]).sum()),
                           "D_timestamp_matches_engineering_archive": int(archive_d.timestamp.isin(pd.to_datetime(late_table.timestamp)).sum()),
                           "frozen_scored_rows": len(scores)},
        "movement_ledger": movement_rows(),
        "historical_faces": independent_catalogues(),
        "GNSS": workbook_gnss()
    }
    (HERE / "source_reconciliation.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

