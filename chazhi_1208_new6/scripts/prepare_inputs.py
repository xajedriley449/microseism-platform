"""Freeze the Stone 1208 source snapshot and materialize the 6306-style inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from catalog import (CANONICAL_FIELDS, EARLY_CATALOG, ROOT, SUPPLEMENT, days_between, read_csv,
                     read_json, read_sources, registered_events, sha256)


PACKAGE = ROOT.parent / "chazhi_6306_new6/data/external/shilawusu_1208"
RAW_FILES = {
    "intake/events_intake.csv": EARLY_CATALOG,
    "intake/audit.json": "data/raw/events/intake_audit.json",
    "raw/1208工作面 2022-01-16-0-00-00至2023-01-16-0-00-00.xls": "data/raw/events/1208工作面 2022-01-16-0-00-00至2023-01-16-0-00-00.xls",
    "raw/1208工作面2022-09-01至2023-03-15.xlsx": "data/raw/events/1208工作面2022-09-01至2023-03-15.xlsx",
    "raw/1208工作面2023-03-01至2023-11-22.xls": SUPPLEMENT,
    "registration/cad_registration.json": "data/raw/geometry/cad_registration_original.json",
    "geometry/monitoring_coordinate_evidence.json": "data/raw/geometry/monitoring_coordinate_evidence.json",
    "geometry/1208_mine_map_dxf.zip": "data/raw/geometry/1208_mine_map_dxf.zip",
    "raw/石拉乌素煤矿2023年2月份采掘工程平面图 （1：5000）.dwg": "data/raw/geometry/1208_mine_map.dwg",
    "intake/production_daily_candidate.csv": "data/raw/production/production_daily_candidate.csv",
    "intake/advance_report_audit.json": "data/raw/production/advance_report_audit.json",
    "raw/生产资料/1208面微震统计表 (带进尺).xls": "data/raw/production/1208面微震统计表 (带进尺).xls",
    "geology/K47_section_layers.csv": "data/raw/geology/K47_section_layers.csv",
    "geology/K47_section_extraction.json": "data/raw/geology/K47_section_extraction.json",
    "geology/geology_inventory.json": "data/raw/geology/geology_inventory.json",
    "raw/地质资料/石拉乌素煤矿矿震事件图平剖图（南翼+北翼）2.9(1).dwg": "data/raw/geology/1208_seismic_plan_section.dwg",
    "registration/1208_continuation_cad_overlay.png": "data/reference/figures/1208_continuation_cad_overlay.png",
    "geology/K47_B-B剖面_岩性局部图.png": "data/reference/figures/K47_B-B剖面_岩性局部图.png",
}
RAW_MANIFEST = ROOT / "data/raw/manifest.json"
SOURCE = ROOT / "data/source"
OBSERVATIONS = "data/raw/monitoring/sos_observation_calendar.csv"


def dump(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def stage(package, observations):
    snapshots = []
    sources = [(package / relative, staged) for relative, staged in RAW_FILES.items()]
    sources.append((observations, OBSERVATIONS))
    for original, staged in sources:
        target = ROOT / staged
        digest = sha256(original)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        if sha256(target) != digest:
            raise ValueError(f"The staged source differs from the supplied snapshot: {staged}")
        item = {"file": staged, "sha256": digest, "source": str(original)}
        if staged == OBSERVATIONS:
            item["role"] = "逐日 SOS 日报抽取冻结件，行内 source_path 和表号指向原件"
            item["reference_root"] = str(ROOT.parent / "all_data/石拉乌素")
        snapshots.append(item)
    dump(RAW_MANIFEST, snapshots)


def materialize_calendar(events, domain, advance, observations):
    counts = defaultdict(Counter)
    for row in events:
        counts[row["timestamp"][:10]][row["energy_band"]] += 1
    production = {row["date"]: row for row in advance}
    daily_reports = {row["date"]: row for row in observations}
    if len(daily_reports) != len(observations):
        raise ValueError("The daily SOS report audit contains duplicate dates")
    calendar = []
    for day in days_between(*domain["calendar"]):
        today = counts.get(day)
        evidence = production.get(day, {})
        report = daily_reports[day]
        catalogue_count = sum(today.values()) if today else 0
        assert int(report["catalog_count"]) == catalogue_count
        assert int(report["catalog_cd_count"]) == (today[2] + today[3] if today else 0)
        zero = report["status"] == "corroborated_zero"
        if zero:
            assert not today and report["report_count"] == report["report_cd_count"] == "0"
        status = "catalog_has_records" if today else "report_confirmed_zero" if zero else "no_catalog_record_target_unknown"
        row = {"date": day, "catalog_status": status, "n_catalog": sum(today.values()) if today else 0,
               "sos_report_status": report["status"], "sos_full_day_report_count": report["number_of_full_day_primary_reports"],
               "sos_report_events": report["report_count"], "sos_report_cd_events": report["report_cd_count"],
               "sos_matches_cd": report["matches_cd_count"], "sos_report_source": report["source_path"],
               "direct_report_daily_advance_m": report["report_daily_progress_m"],
               "direct_report_cumulative_m": report["report_cumulative_m"],
               "daily_advance_m": evidence.get("daily_advance_m"), "cumulative_advance_m": evidence.get("cumulative_advance_m"),
               "advance_step_mismatch": evidence.get("step_mismatch"), "advance_report_source": evidence.get("source_workbook")}
        row.update({f"n_{level}": today[index] if today else 0 if zero else None for index, level in enumerate("abcd")})
        row["n_cd"] = today[2] + today[3] if today else 0 if zero else None
        calendar.append(row)
    assert sum(row["n_catalog"] for row in calendar) == len(events)
    return calendar


def count_xy(events, domain):
    box = domain["catalog_preview_xy"]
    xmin, xmax, ymin, ymax = box["bounds_xy_m"]
    nx, ny = box["shape_xy"]
    x_edges, y_edges = np.linspace(xmin, xmax, nx + 1), np.linspace(ymin, ymax, ny + 1)
    np.testing.assert_allclose(np.diff(x_edges), domain["xy_cell_m"])
    np.testing.assert_allclose(np.diff(y_edges), domain["xy_cell_m"])
    band = np.array([row["energy_band"] for row in events])
    xy = np.array([[float(row["local_x_m"]), float(row["local_y_m"])] for row in events])
    slices = []
    for level in range(4):
        selected = xy[band == level]
        array, _, _ = np.histogram2d(selected[:, 1], selected[:, 0], bins=(y_edges, x_edges))
        slices.append(array.astype(np.uint32))
    counts = np.array(slices)
    np.testing.assert_array_equal(counts.sum((1, 2)), np.bincount(band, minlength=4))
    output = ROOT / "reports/data_preparation/xy_catalog_counts_5m.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, counts_abcd_yx=counts, x_edges_m=x_edges, y_edges_m=y_edges)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-from", type=Path, help="Freeze the initial snapshot from the existing 1208 package")
    parser.add_argument("--monitoring-evidence", type=Path, help="Daily SOS report audit CSV for first staging")
    args = parser.parse_args()
    if args.stage_from is not None or args.monitoring_evidence is not None or not RAW_MANIFEST.is_file():
        observations = args.monitoring_evidence or ROOT / OBSERVATIONS
        stage((args.stage_from or PACKAGE).resolve(), observations.resolve())
    raw = read_json(RAW_MANIFEST)
    for row in raw:
        if sha256(ROOT / row["file"]) != row["sha256"]:
            raise ValueError(f"Source snapshot has changed: {row['file']}")
    domain = read_json(ROOT / "config/domain.json")
    transform = read_json(ROOT / "data/raw/geometry/cad_registration_original.json")
    original, continuation, reconciliation = read_sources(ROOT / EARLY_CATALOG, ROOT / SUPPLEMENT)
    assert reconciliation == {"original_rows": 3764, "continued_rows": 3673,
                              "verified_overlap_rows": 512, "identical_continuation_rows_merged": 6}
    events = registered_events(original, continuation, transform, domain["energy_edges_j"])
    event_counts = Counter(row["energy_band"] for row in events)
    assert [event_counts[i] for i in range(4)] == [4129, 3010, 295, 3]
    write_csv(SOURCE / "events_local.csv", CANONICAL_FIELDS, events)
    advance = read_csv(ROOT / "data/raw/production/production_daily_candidate.csv")
    observations = read_csv(ROOT / OBSERVATIONS)
    write_csv(SOURCE / "reports_raw.csv", list(advance[0]), advance)
    production = {"source": "data/raw/production/production_daily_candidate.csv", "role": "reported_chainage_candidate",
                  "calendar": [advance[0]["date"], advance[-1]["date"]], "rows": len(advance),
                  "step_mismatch_count": sum(row["step_mismatch"] == "1" for row in advance),
                  "direct_daily_report_source": OBSERVATIONS,
                  "direct_daily_report_rows_with_advance": sum(row["report_daily_progress_m"] != "" for row in observations),
                  "direct_daily_report_latest_advance_date": max(row["date"] for row in observations if row["report_daily_progress_m"] != ""),
                  "mapped_advance_origin": None, "target_day_feature_status": "pending"}
    dump(SOURCE / "production_source.json", production)
    shutil.copyfile(ROOT / "data/raw/geology/K47_section_layers.csv", SOURCE / "k47_section_layers.csv")
    geology = read_json(ROOT / "data/raw/geology/K47_section_extraction.json")
    assert geology["profile_csv_sha256"] == sha256(SOURCE / "k47_section_layers.csv")
    dump(SOURCE / "geology_summary.json", {"site": "K47", "status": geology["status"], "intervals": geology["outlined_intervals"],
                                           "section_elevation_range_m": geology["section_elevation_range_m"],
                                           "evidence_counts": geology["status_counts"], "sos_vertical_tie": None})
    dump(SOURCE / "cad_registration.json", {"status": transform["status"], "catalog_to_cad": transform["catalog_to_cad"],
                                            "cad_to_workface": transform["cad_to_workface"], "control_checks": transform["control_checks"],
                                            "source_dwg": "data/raw/geometry/1208_mine_map.dwg", "event_count": len(events),
                                            "z_policy": transform["z_policy"], "reconciliation": reconciliation})
    calendar = materialize_calendar(events, domain, advance, observations)
    write_csv(SOURCE / "daily_catalog.csv", list(calendar[0]), calendar)
    grid = count_xy(events, domain)
    report = {"events": len(events), "counts_abcd": [event_counts[i] for i in range(4)], "calendar_days": len(calendar),
              "catalog_record_days": sum(row["catalog_status"] == "catalog_has_records" for row in calendar),
              "report_confirmed_zero_days": sum(row["catalog_status"] == "report_confirmed_zero" for row in calendar),
              "unresolved_target_days": sum(row["n_cd"] is None for row in calendar),
              "sos_report_status_counts": dict(Counter(row["sos_report_status"] for row in calendar)),
              "c_plus_d_event_days": sum((row["n_cd"] or 0) > 0 for row in calendar),
              "reconciliation": reconciliation, "xy_count_file": grid.relative_to(ROOT).as_posix(),
              "xy_count_total": len(events), "formal_xyz_domain_status": "pending", "sos_z_datum_status": "pending"}
    dump(ROOT / "reports/data_preparation/numeric_checks.json", report)
    fields = ["events_local.csv", "daily_catalog.csv", "cad_registration.json", "reports_raw.csv",
              "production_source.json", "k47_section_layers.csv", "geology_summary.json"]
    dump(SOURCE / "manifest.json", [{"file": name, "sha256": sha256(SOURCE / name)} for name in fields])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
