"""Audit issue-available fault-front geometry and seven-day advance support."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString

from fixed_protocol import SOURCE, primary_event_mask, threshold_for
from faces import load_all
from geometry_data import REPORT_LAG_DAYS, load_geometry


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "combination_design"
ENGINEERING = HERE.parent / "chazhi_environment_contribution" / "inputs"
REGISTERED_FRONT_SOURCES = {
    "7303": ("7303_front_snapshots.csv", "observation_date", "_m", 55),
    "7304": ("7304_front_registration.csv", "date", "", 7),
}
FAULT_NEAR_M = 150.0
FAST_ADVANCE_7D_M = 14.0
PANEL_LATE_FRACTION = 0.50
GUARD_DAYS = 7
FAULT_TARGET = "7304"
FAULT_HELD_CELL = "far_rapid"
STAGE_TARGET = "7304"
STAGE_DONORS = ("6306", "1208")
STAGE_HELD_CELL = "late_rapid"
FAULT_CELLS = ("far_slow", "far_rapid", "near_slow", "near_rapid")
STAGE_CELLS = ("early_slow", "early_rapid", "late_slow", "late_rapid")
MIN_FAULT_TRAIN_CELL_DAYS = 10
MIN_FAULT_TEST_CELL_DAYS = 10
BLOCK_DAYS = 14


def fault_segments_at_issue(site, issue_day, geometry=None):
    """Finite CAD traces visible by D−2. Later reference CAD is never returned."""
    geometry = load_geometry(site) if geometry is None else geometry
    cutoff = np.datetime64(issue_day, "D") - np.timedelta64(REPORT_LAG_DAYS, "D")
    if geometry.dated_available_from and cutoff >= np.datetime64(geometry.dated_available_from, "D"):
        return geometry.overlays["dated_fault_segments"]
    return geometry.overlays["fault_segments"]


def face_segments(site):
    """Use actual paired survey endpoints where available, otherwise the D−2 proxy."""
    ends = np.stack((np.column_stack((site.face_x, site.y_center - site.y_width / 2)),
                     np.column_stack((site.face_x, site.y_center + site.y_width / 2))), axis=1)
    if site.name not in REGISTERED_FRONT_SOURCES:
        return ends
    frames = json.loads((SOURCE / "zhaolou_frames.json").read_text(encoding="utf-8"))
    frame = frames[site.name]
    filename, date_column, suffix, max_age = REGISTERED_FRONT_SOURCES[site.name]
    records = pd.read_csv(ENGINEERING / filename, dtype={date_column: str})
    if site.name == "7304":
        records = records.loc[records[date_column].ne("2025-03-15")]
    axes = [f"{side}_{axis}{suffix}" for side in ("track", "transport") for axis in "xy"]
    positions = records[axes].to_numpy().reshape(-1, 2, 2)
    positions = (positions - frame["origin_cad_xy"]) @ np.asarray(frame["local_axes_cad_columns"])
    source_days = records[date_column].to_numpy(dtype="datetime64[D]")
    issue = np.asarray(site.dates, dtype="datetime64[D]")
    cutoff = issue - np.timedelta64(REPORT_LAG_DAYS, "D")
    candidate = np.searchsorted(source_days, cutoff, side="right") - 1
    index = np.maximum(candidate, 0)
    age = (issue - source_days[index]) / np.timedelta64(1, "D")
    present = (candidate >= 0) & (age <= max_age)
    np.testing.assert_array_equal(present, np.isfinite(site.face_x))
    np.testing.assert_allclose(positions[index[present], :, 0].mean(axis=1), site.face_x[present], atol=1e-7)
    ends[present] = positions[index[present]]
    return ends


def daily_covariates(site):
    """One row per day; event counts are audit labels and do not determine state bins."""
    geometry = load_geometry(site)
    issue = np.asarray(site.dates, dtype="datetime64[D]")
    observed = face_segments(site)
    fronts = np.isfinite(observed).all(axis=(1, 2)) & (site.y_width > 0)
    cutoff = issue - np.timedelta64(REPORT_LAG_DAYS, "D")
    raw_distance = np.full(len(issue), np.nan)
    fault_source = np.full(len(issue), "none", dtype=object)
    dated = np.full(len(issue), False)
    if geometry.dated_available_from:
        dated = cutoff >= np.datetime64(geometry.dated_available_from, "D")
    for mask, key, origin in ((~dated, "fault_segments", "base_cad"),
                              (dated, "dated_fault_segments", "dated_cad")):
        lines = geometry.overlays.get(key, ())
        if not len(lines):
            continue
        fault_source[mask] = origin
        faults = MultiLineString(lines.tolist())
        use = mask & fronts
        raw_distance[use] = [LineString(front).distance(faults) for front in observed[use]]
    advance = np.asarray(site.advance[:, 2], dtype=float)
    advance = np.where(np.isfinite(advance) & (advance >= 0), advance, np.nan)
    events = np.bincount(site.event_day[primary_event_mask(site)], minlength=len(issue))
    x0, x1 = site.panel_bounds[:2]
    if x1 <= x0:
        raise ValueError(f"Nonpositive engineering chainage range for {site.name}")
    progress = np.where(fronts, (site.face_x - x0) / (x1 - x0), np.nan)
    frame = pd.DataFrame({"site": site.name, "date": pd.to_datetime(issue).strftime("%Y-%m-%d"),
                         "day": np.arange(len(issue)), "eligible": site.eligible,
                         "threshold_j": threshold_for(site), "events": events,
                         "front_known": fronts, "fault_map_source": fault_source,
                         "fault_known": np.isfinite(raw_distance), "fault_distance_m": raw_distance,
                         "advance_known": np.isfinite(advance), "lagged_advance_7d_m": advance,
                         "panel_progress": progress,
                         "calendar_block_14d": (issue - issue[0]).astype("timedelta64[D]").astype(int) // BLOCK_DAYS,
                         "front_x1": observed[:, 0, 0], "front_y1": observed[:, 0, 1],
                         "front_x2": observed[:, 1, 0], "front_y2": observed[:, 1, 1]})
    frame["rapid"] = pd.Series(advance >= FAST_ADVANCE_7D_M).where(frame.advance_known).astype("boolean")
    frame["near_fault"] = pd.Series(raw_distance <= FAULT_NEAR_M).where(frame.fault_known).astype("boolean")
    frame["late_panel"] = pd.Series(progress >= PANEL_LATE_FRACTION).where(fronts).astype("boolean")
    speed = pd.Series(np.where(advance >= FAST_ADVANCE_7D_M, "rapid", "slow")).where(frame.advance_known)
    fault_band = pd.Series(np.where(raw_distance <= FAULT_NEAR_M, "near", "far")).where(frame.fault_known)
    stage = pd.Series(np.where(progress >= PANEL_LATE_FRACTION, "late", "early")).where(fronts)
    frame["fault_cell"] = fault_band.str.cat(speed, sep="_")
    frame["stage_cell"] = stage.str.cat(speed, sep="_")
    return frame


def fault_cut_candidates(frame):
    """Reproduce the runner's outcome-blind cutoff on the frozen eligible calendar."""
    engineering = frame.loc[frame.site.eq(FAULT_TARGET) & frame.eligible & frame.fault_cell.notna()]
    rows = []
    for start in engineering.date:
        cutoff = str(np.datetime64(start, "D") - np.timedelta64(GUARD_DAYS, "D"))
        training = engineering.loc[engineering.date.lt(cutoff)]
        test = engineering.loc[engineering.date.ge(start) & engineering.fault_cell.eq(FAULT_HELD_CELL)]
        embargo = engineering.date.ge(cutoff) & engineering.date.lt(start)
        cell_days = training.fault_cell.value_counts().reindex(FAULT_CELLS, fill_value=0)
        supported = cell_days.min() >= MIN_FAULT_TRAIN_CELL_DAYS and len(test) >= MIN_FAULT_TEST_CELL_DAYS
        rows.append({"test_start": start, "training_exclusive_cutoff": cutoff, "embargo_calendar_days": GUARD_DAYS,
                     "embargo_eligible_days": int(embargo.sum()),
                     **{f"train_engineering_days_{cell}": int(cell_days[cell]) for cell in FAULT_CELLS},
                     "test_engineering_days_held_cell": int(len(test)),
                     "test_engineering_blocks_held_cell": int(test.calendar_block_14d.nunique()),
                     "passes_support": bool(supported)})
    table = pd.DataFrame(rows)
    feasible = table.loc[table.passes_support, "test_start"]
    if feasible.empty:
        raise ValueError("No prospective fault split met the engineering support rule")
    date = feasible.iloc[0]
    table["selected"] = table.test_start.eq(date)
    return date, table


def study_splits(frame, fault_test_start):
    """Common test dates, switching the held cell off in the withheld training arm."""
    fault = frame.loc[frame.site.eq(FAULT_TARGET) & frame.eligible & frame.fault_cell.notna()]
    earlier = fault.date.iloc[int(0.7 * len(fault))]
    schedules = []
    for protocol, test_start in (("forward_7304", fault_test_start), ("forward_7304_70pct", earlier)):
        cutoff = str(np.datetime64(test_start, "D") - np.timedelta64(GUARD_DAYS, "D"))
        fit = fault.date.lt(cutoff)
        test = fault.date.ge(test_start)
        observed_cell = fault.fault_cell.eq(FAULT_HELD_CELL)
        seen = bool((fit & observed_cell).any())
        schedules.append(fault.assign(
            experiment="fault_advance_7304_forward", protocol=protocol, condition=fault.fault_cell,
            test_start=test_start, training_exclusive_cutoff=cutoff, embargo=~fit & ~test,
            train_seen=fit & seen, train_withheld=fit & seen & ~observed_cell,
            train_naturally_unseen=fit & (not seen), test=test, test_withheld_cell=test & observed_cell))

    stage_faces = (*STAGE_DONORS, STAGE_TARGET)
    stage = frame.loc[frame.site.isin(stage_faces) & frame.eligible & frame.stage_cell.notna()]
    stage_test = stage.site.eq(STAGE_TARGET)
    stage_start = stage.loc[stage_test, "date"].min()
    cutoff = str(np.datetime64(stage_start, "D") - np.timedelta64(GUARD_DAYS, "D"))
    stage_fit = stage.site.isin(STAGE_DONORS) & stage.date.lt(cutoff)
    stage = stage.assign(experiment="progress_advance_cross_face", protocol="earlier_source_faces",
                         condition=stage.stage_cell, test_start=stage_start,
                         training_exclusive_cutoff=cutoff, embargo=~stage_fit & ~stage_test,
                         train_seen=stage_fit, test=stage_test, train_naturally_unseen=False)
    stage["train_withheld"] = stage.train_seen & stage.condition.ne(STAGE_HELD_CELL)
    stage["test_withheld_cell"] = stage.test & stage.condition.eq(STAGE_HELD_CELL)

    columns = ["experiment", "protocol", "site", "date", "day", "threshold_j", "condition", "test_start",
               "training_exclusive_cutoff", "embargo", "train_seen", "train_withheld", "train_naturally_unseen",
               "test", "test_withheld_cell", "calendar_block_14d", "events"]
    return pd.concat([schedule[columns] for schedule in [*schedules, stage]], ignore_index=True)


def counts(frame):
    return {"days": len(frame), "events": int(frame.events.sum()),
            "calendar_blocks_14d": int(frame.calendar_block_14d.nunique()),
            "event_blocks_14d": int(frame.loc[frame.events.gt(0), "calendar_block_14d"].nunique()),
            "first": frame.date.min(), "last": frame.date.max()}


def availability(frame):
    rows = []
    for face, full in frame.groupby("site", sort=False):
        cohort = full.loc[full.eligible]
        cohorts = {"eligible": cohort, "front_known": cohort.loc[cohort.front_known],
                   "fault_and_front_known": cohort.loc[cohort.fault_known],
                   "advance_known": cohort.loc[cohort.advance_known],
                   "fault_and_advance_known": cohort.loc[cohort.fault_cell.notna()],
                   "progress_and_advance_known": cohort.loc[cohort.stage_cell.notna()]}
        rows.extend({"site": face, "threshold_j": threshold_for(face), "scope": scope, **counts(sample),
                     "fault_distance_min_m": sample.fault_distance_m.min(),
                     "fault_distance_max_m": sample.fault_distance_m.max(),
                     "panel_progress_min": sample.panel_progress.min(), "panel_progress_max": sample.panel_progress.max(),
                     "advance_7d_min_m": sample.lagged_advance_7d_m.min(),
                     "advance_7d_max_m": sample.lagged_advance_7d_m.max()}
                    for scope, sample in cohorts.items())
    return pd.DataFrame(rows)


def cell_support(frame, splits):
    all_rows = []
    split_rows = []
    designs = {"fault_advance_7304_forward": ("fault_cell", FAULT_CELLS),
               "progress_advance_cross_face": ("stage_cell", STAGE_CELLS)}
    for experiment, (column, cells) in designs.items():
        eligible = frame.loc[frame.eligible]
        for site, cohort in eligible.groupby("site", sort=False):
            for cell in cells:
                all_rows.append({"experiment": experiment, "site": site, "threshold_j": threshold_for(site),
                                 "condition": cell, **counts(cohort.loc[cohort[column].eq(cell)])})
        design = splits.loc[splits.experiment.eq(experiment)]
        for (protocol, site), cohort in design.groupby(["protocol", "site"], sort=False):
            for phase in ("train_seen", "train_withheld", "train_naturally_unseen", "test", "embargo"):
                for cell in cells:
                    selected = cohort.loc[cohort[phase] & cohort.condition.eq(cell)]
                    split_rows.append({"experiment": experiment, "protocol": protocol, "site": site,
                                       "threshold_j": threshold_for(site),
                                       "comparison_phase": phase, "condition": cell, **counts(selected)})
    return pd.DataFrame(all_rows), pd.DataFrame(split_rows)


def main():
    inputs = load_all()
    frame = pd.concat([daily_covariates(site) for site in inputs.values()], ignore_index=True)
    cut, candidates = fault_cut_candidates(frame)
    splits = study_splits(frame, cut)
    all_support, split_support = cell_support(frame, splits)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {"daily_covariates": frame, "availability_by_face": availability(frame),
              "fault_cut_candidates": candidates, "study_splits": splits,
              "cell_support": all_support, "split_cell_support": split_support}
    for key, table in tables.items():
        table.to_csv(OUTPUT / f"{key}.csv", index=False)

    sources = {}
    for site in inputs.values():
        geom = load_geometry(site)
        sources[site.name] = {"base_fault_segments": len(geom.overlays["fault_segments"]),
                              "dated_fault_segments": len(geom.overlays.get("dated_fault_segments", ())),
                              "dated_available_from": geom.dated_available_from,
                              "front": site.provenance.get("front_inputs", site.provenance.get("geometry", {})),
                              "stated_geometry_evidence": geom.provenance.get("dated", geom.provenance.get("base")),
                              "first_catalogue_date": str(site.dates[0]), "last_catalogue_date": str(site.dates[-1])}
    protocol = {
        "threshold_j": {site: threshold_for(site) for site in inputs},
        "issue_time": "D−2 for both engineering fronts and maps. The 7-day advance sums D−8 through D−2. Map release and report delivery dates are approximated from the available archives.",
        "fault_definition": {"near_maximum_m": FAULT_NEAR_M, "distance": "Exact Euclidean separation between the finite D−2 working-face segment and the nearest admitted finite CAD fault trace. For 7304/7303 use contemporaneous pair endpoints; 1208 uses orthogonal D−2 chainage proxy with cross-track endpoints from the registered CAD cut. Archive publication dates gate layers. Distances refer to mapped fault traces in the audited archive only."},
        "progress_definition": {"late_minimum_design_fraction": PANEL_LATE_FRACTION, "formula": "(front x − x0)/(x1 − x0), using the existing engineering-registered design/support bounds. 7304 x1 is a CAD common-roadway support endpoint and has no demonstrated identity with the final stop line."},
        "advance_definition": {"rapid_minimum_m_in_7d": FAST_ADVANCE_7D_M, "qualification": "7-day total ≥14 m corresponds to 2 m/day. The slow category can include zero measured advance. Operational stop and restart classifications require a separate dated ledger."},
        "missingness": "Missing reports, fronts, absent qualifying fault survey or unusable advance remain missing. A dated fault drawing with a large measured separation counts as far. Without a qualifying map, proximity is unknown.",
        "fault_main": {"design": "Date-forward study within 7304 only, with no cross-face claim for fault proximity.",
                       "protocol": "forward_7304", "target": FAULT_TARGET, "withheld_cell": FAULT_HELD_CELL,
                       "test_start": cut, "training_exclusive_cutoff": str(np.datetime64(cut, "D") - np.timedelta64(GUARD_DAYS, "D")),
                       "earlier_time_embargo_days": GUARD_DAYS,
                       "calendar_dates": "Search the frozen issue calendar eligible for scoring with dated mapped faults, a finite front and valid seven-day advance. Use no threshold event counts or model outcomes to select the date.",
                       "support_rule": "Use the earliest issue date that leaves at least ten eligible engineering days in each of the four training cells before the embargo and ten future far × rapid dates starting on that issue."},
        "fault_earlier_sensitivity": {"protocol": "forward_7304_70pct", "earlier_time_embargo_days": GUARD_DAYS,
                                      "test_start": str(splits.loc[splits.protocol.eq("forward_7304_70pct"), "test_start"].iloc[0]),
                                      "training_exclusive_cutoff": str(splits.loc[splits.protocol.eq("forward_7304_70pct"), "training_exclusive_cutoff"].iloc[0]),
                                      "support_rule": "Use the issue at index floor(0.7 × cohort length) of the sorted eligible joint engineering calendar. For the designated far × rapid comparison, no training dates are in this cell, so this sensitivity assesses natural support shift without a matched seen arm."},
        "genuine_cross_face_fallback": {"design": "Common panel stage and lagged advance. The two completed donors end before the independent outer target begins. Compare with and without source occurrences of late-fast on identical later late-fast target issues.",
                                        "protocol": "earlier_source_faces", "target": STAGE_TARGET, "donors": STAGE_DONORS,
                                        "withheld_cell": STAGE_HELD_CELL, "earlier_time_embargo_days": GUARD_DAYS,
                                        "test_start": str(splits.loc[splits.protocol.eq("earlier_source_faces"), "test_start"].iloc[0]),
                                        "training_exclusive_cutoff": str(splits.loc[splits.protocol.eq("earlier_source_faces"), "training_exclusive_cutoff"].iloc[0]),
                                        "qualification": "Pilot only. The late × rapid target dates span few independent event blocks and lie just above the registered half-corridor point. The 1208 source only covers later progress. Joint support is incomplete across faces."},
        "fault_cross_face_limitation": "The 1208 and 7304 distances to mapped faults have disjoint absolute metre ranges. A prediction between these faces is extrapolation on marginal distance and does not isolate unseen feature combinations. 6306 fault trace geometry is post-period, and 7303 lacks comparable daily advance.",
        "review_cautions": "Near/far state changes with progress and map coverage. Held-cell comparisons evaluate forecasting performance under this design. A causal effect cannot be inferred. The existing event-catalogue eligibility mask defines the evaluation calendar for the date search. Threshold event counts are used exclusively for support reporting.",
        "sources": sources,
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Fault test start {cut}; stage donors {', '.join(STAGE_DONORS)} -> {STAGE_TARGET}")
    print(split_support.loc[split_support.days.gt(0), ["experiment", "site", "comparison_phase", "condition", "days", "events", "event_blocks_14d"]].to_string(index=False))


if __name__ == "__main__":
    main()
