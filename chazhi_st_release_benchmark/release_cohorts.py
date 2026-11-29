"""Export the existing two-mine historical replay keys and monitoring evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
EVENT_PROCESS = WORKSPACE / "chazhi_st_event_process"
OUTPUT = HERE / "cohorts"
STRESS_AUDIT = (
    WORKSPACE / "chazhi_st_cross_workface/zero_activity_stress_v3/results/daily_inputs.csv"
)
FROZEN_DAYS = EVENT_PROCESS / "results/v1/cohort.csv"
FROZEN_EVENT_SCORES = EVENT_PROCESS / "results/v1/event_scores.csv"

# The loader is owned by the event-process project. Do not write cache files there.
sys.dont_write_bytecode = True
sys.path.insert(0, str(EVENT_PROCESS))
from catalog import C_D_MIN_J, load_site, read_csv  # noqa: E402


def unique_index(rows, *columns):
    indexed = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in indexed:
            raise ValueError(f"Duplicate {columns} key: {key}")
        indexed[key] = row
    return indexed


def checked_stress_rows():
    rows = [row for row in read_csv(STRESS_AUDIT) if row["scope"] == "zero_stress"]
    index = unique_index(rows, "date")
    start = date(2023, 8, 1)
    expected = {(str(start + timedelta(days=offset)),) for offset in range(57)}
    if set(index) != expected or any(
        int(row["n_cd"]) != 0 or int(row["sos_cd_count"]) != 0
        or int(row["report_count"]) < 1 or not row["sos_report_source"]
        or float(row["daily_advance_direct_m"]) != 0
        for row in rows
    ):
        raise ValueError("1208 zero-advance cohort differs from the frozen audit")
    discrepant = {row["date"] for row in rows if row["sos_and_catalogue_total_match"] != "True"}
    if discrepant != {"2023-09-18"}:
        raise ValueError(f"Unexpected dates with total-catalogue disagreement: {discrepant}")
    return index


def site_rows(site, stress_index):
    source = WORKSPACE / f"chazhi_{site.name}_new6"
    canonical = unique_index(read_csv(source / "data/source/events_local.csv"), "event_id")
    sos = (
        unique_index(read_csv(source / "data/raw/monitoring/sos_observation_calendar.csv"), "date")
        if site.name == "1208" else {}
    )
    event_days = np.floor(site.times).astype(int)
    is_cd = site.energy_j >= C_D_MIN_J
    all_counts = np.bincount(event_days, minlength=len(site.dates))
    cd_counts = np.bincount(event_days[is_cd], minlength=len(site.dates))
    blast_cd_counts = np.bincount(event_days[is_cd & site.explicit_blast], minlength=len(site.dates))
    full_advance = np.isfinite(site.mining).all(axis=1)
    day_rows = []
    for index, calendar_day in enumerate(site.dates):
        day = str(calendar_day)
        recorded = int(all_counts[index])
        cd_count = int(cd_counts[index])
        target_ok = bool(site.target_ok[index])
        report = sos.get((day,))
        stress = stress_index.get((day,)) if report is not None else None
        if target_ok and report is not None and (
            report["matches_cd_count"] != "True"
            or int(report["number_of_full_day_primary_reports"]) < 1
            or int(report["report_cd_count"]) != cd_count
        ):
            raise ValueError(f"1208 target day lacks agreeing full-day counts: {day}")
        if stress is not None and (
            cd_count != 0 or not target_ok or site.split[index] != "out"
            or not site.observed[index - 9:index].all() or not full_advance[index]
        ):
            raise ValueError(f"Stress day does not match canonical eligibility: {day}")

        if report is not None:
            basis = "sos_cd_reconciled" if target_ok else "unreconciled_sos_target"
        elif target_ok:
            basis = "in_domain_event_proxy"
        else:
            basis = "unverified_long_blank" if site.long_blank[index] else "unverified_short_blank"
        day_rows.append({
            "site": site.name,
            "date": day,
            "split": str(site.split[index]),
            "catalog_records": recorded,
            "catalog_cd_records": cd_count,
            "catalog_explicit_blast_cd_records": int(blast_cd_counts[index]),
            "target_cd_count": cd_count if target_ok else "",
            "target_count_basis": basis,
            "observed_proxy": int(site.observed[index]),
            "target_ok": int(target_ok),
            "event_process_primary": int(site.primary[index]),
            "event_process_strict": int(site.strict[index]),
            "valid_D2_to_D8_advance": int(full_advance[index]),
            "sos_full_day_count": "" if report is None else report["number_of_full_day_primary_reports"],
            "sos_cd_count": "" if report is None else report["report_cd_count"],
            "zero_stress": int(stress is not None),
            "zero_stress_double_reconciled": int(
                stress is not None and stress["sos_and_catalogue_total_match"] == "True"
            ),
        })

    event_rows = []
    for index, key_string in enumerate(site.event_ids):
        event_id = str(key_string)
        event = canonical[(event_id,)]
        day_row = day_rows[event_days[index]]
        if event["timestamp"][:10] != day_row["date"]:
            raise ValueError(f"Day mismatch in event {site.name}/{event_id}")
        ix, iy, iz = map(int, site.voxels[index])
        event_rows.append({
            "site": site.name,
            "date": day_row["date"],
            "split": day_row["split"],
            "event_id": event_id,
            "source_row": event["source_row"],
            "timestamp": event["timestamp"],
            "energy_j": event["energy_j"],
            "energy_band": event["energy_band"],
            "is_cd": int(is_cd[index]),
            "explicit_blast": int(site.explicit_blast[index]),
            "ix": ix,
            "iy": iy,
            "iz": iz,
        })
    return day_rows, event_rows


def verify_frozen_replay(days, events):
    old_dates = unique_index(read_csv(FROZEN_DAYS), "site", "date")
    new_dates = unique_index(days, "site", "date")
    if old_dates.keys() != new_dates.keys():
        raise ValueError("Date keys differ from the archived event-process cohort")
    fields = {
        "split": "split",
        "observed_proxy": "observed_proxy",
        "target_ok": "target_ok",
        "primary": "event_process_primary",
        "strict": "event_process_strict",
        "n_catalog": "catalog_records",
        "n_cd": "catalog_cd_records",
        "n_explicit_blast_cd": "catalog_explicit_blast_cd_records",
    }
    for key, old in old_dates.items():
        if any(old[name] != str(new_dates[key][field]) for name, field in fields.items()):
            raise ValueError(f"Date flags differ from the archived cohort on {key}")
    scoring_events = []
    for event in events:
        if event["is_cd"] != 1 or event["split"] not in {"validation", "evaluation"}:
            continue
        day = new_dates[(event["site"], event["date"])]
        scoring_events.extend(
            dict(event, cohort=cohort)
            for cohort in ("primary", "strict")
            if day[f"event_process_{cohort}"]
        )
    keys = ("site", "date", "split", "cohort", "event_id")
    expected = unique_index(scoring_events, *keys)
    archived = unique_index(
        (row for row in read_csv(FROZEN_EVENT_SCORES)
         if row["method"] == "static" and row["cohort"] in {"primary", "strict"}),
        *keys,
    )
    if expected.keys() != archived.keys():
        raise ValueError("Event keys differ from the archived event-process score keys")
    for key, old in archived.items():
        if any(int(old[axis]) != expected[key][axis] for axis in ("ix", "iy", "iz")):
            raise ValueError(f"Voxel key differs from the archived replay on {key}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    stress = checked_stress_rows()
    days, events = [], []
    manifest = {"sites": {}, "source_sha256": {}}
    for name in ("6306", "1208"):
        site = load_site(name)
        site_days, site_events = site_rows(site, stress)
        days.extend(site_days)
        events.extend(site_events)
        manifest["sites"][name] = site.meta
        manifest["source_sha256"].update(site.source_hashes)
    verify_frozen_replay(days, events)
    for path in [EVENT_PROCESS / "catalog.py", FROZEN_DAYS, FROZEN_EVENT_SCORES, STRESS_AUDIT]:
        manifest["source_sha256"][path.relative_to(WORKSPACE).as_posix()] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "days.csv", days)
    write_csv(OUTPUT / "events.csv", events)
    manifest["output_sha256"] = {
        name: hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest()
        for name in ("days.csv", "events.csv")
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(days)} date keys, {len(events)} event records, and {len(stress)} stress days.")


if __name__ == "__main__":
    main()
