"""Issue-available engineering scenarios for the four-face transfer audit."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString

from combination_design import face_segments
from fixed_protocol import primary_event_mask, threshold_for
from faces import load_all
from geometry_data import DISTANCE_SCALE_M, REPORT_LAG_DAYS, load_geometry
from two_window_design import BLOCK_DAYS, EMBARGO_DAYS, SPEED_THRESHOLD_M_DAY, STATES, window_covariates


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "engineering_scenarios" / "design"
OPERATIONS_6306 = HERE.parent / "chazhi_st_mining_pressure" / "daily_reports.csv"
MINE = {"6306": "dongtan", "1208": "shilawusu", "7303": "zhaolou", "7304": "zhaolou"}
NEAR_FAULT_M = 150.0
NEAR_GOAF_M = 150.0
NEAR_FRONT_M = 100.0
SHIFT_M_DAY = 0.5
SPEED_STATES = ("zero", "slow", "rapid", "missing")
STAGE_STATES = ("first_third", "middle_third", "last_third", "outside_design", "missing")
STOP_OPINIONS = ("停止生产", "未生产", "停产检修", "矿井检修", "放假停产", "停采")
SCENARIO_STATES = {
    "base": ("all",), "front_state": ("known", "missing"),
    "front_age_state": ("d2_to_d7", "d8_plus", "missing"),
    "stage_state": STAGE_STATES, "stage_half_state": ("first_half", "second_half", "outside_design", "missing"),
    "day_speed_state": SPEED_STATES, "early_speed_state": SPEED_STATES, "late_speed_state": SPEED_STATES,
    "week_speed_state": SPEED_STATES, "window_state": (*STATES, "missing"),
    "shift_state": ("decelerating", "stable", "accelerating", "missing"),
    "zero_transition_state": ("zero_both", "zero_to_positive", "positive_to_zero", "positive_both", "missing"),
    "operations_state": ("logged_stop", "logged_active", "conflict", "missing"),
    "fault_state": ("near", "far", "missing"), "goaf_state": ("near", "far", "missing"),
}
JOINT_SCENARIOS = {
    "stage_speed_state": ("stage_state", STAGE_STATES[:3], "week_speed_state", SPEED_STATES[:3]),
    "stage_window_state": ("stage_half_state", ("first_half", "second_half"), "window_state", STATES),
    "fault_speed_state": ("fault_state", ("near", "far"), "week_speed_state", SPEED_STATES[:3]),
    "goaf_speed_state": ("goaf_state", ("near", "far"), "week_speed_state", SPEED_STATES[:3]),
}
SCENARIO_STATES.update({key: (*(f"{a}:{b}" for a in left for b in right), "missing")
                        for key, (_, left, _, right) in JOINT_SCENARIOS.items()})


def _speed_state(rate):
    return np.select((~np.isfinite(rate), rate == 0, rate < SPEED_THRESHOLD_M_DAY),
                     ("missing", "zero", "slow"), default="rapid")


def _operations(site, dates, rate):
    """Use D−2 explicitly logged 6306 operation words and independently recorded advance."""
    state = np.full(len(dates), "missing", dtype="<U13")
    opinion = np.full(len(dates), "", dtype=object)
    source_date = np.full(len(dates), "", dtype=object)
    if site.name != "6306":
        return state, opinion, source_date
    log = pd.read_csv(OPERATIONS_6306, usecols=["date", "production_opinion_raw", "report_advance_m",
                                             "source_date_resolution", "source_row_count"],
                      dtype={"date": str, "production_opinion_raw": str}).set_index("date", verify_integrity=True)
    report_dates = (dates - np.timedelta64(REPORT_LAG_DAYS, "D")).astype(str)
    rows = log.reindex(report_dates)
    direct = rows.source_date_resolution.eq("as_reported") & rows.source_row_count.eq(1)
    raw_opinion = rows.production_opinion_raw.where(direct).fillna("").str.strip().to_numpy()
    report_rate = rows.report_advance_m.to_numpy(dtype=float)
    explicit_stop = np.isin(raw_opinion, STOP_OPINIONS)
    explicit_active = raw_opinion == "正常生产"
    both_known = np.isfinite(rate) & np.isfinite(report_rate)
    consistent = both_known & np.isclose(rate, report_rate, rtol=0, atol=1e-8)
    stopped = explicit_stop & consistent & (rate == 0)
    active = explicit_active & consistent & (rate > 0)
    conflict = both_known & ((explicit_stop & ~stopped) | (explicit_active & ~active))
    state[stopped], state[active], state[conflict] = "logged_stop", "logged_active", "conflict"
    present = raw_opinion != ""
    opinion[present], source_date[present] = raw_opinion[present], report_dates[present]
    return state, opinion, source_date


def _layer_distances(dates, ends, fronts, geometry, kind):
    """Minimum finite D−2 front-to-line distance from admitted native CAD."""
    result = np.full(len(dates), np.nan)
    origin = np.full(len(dates), "missing", dtype="<U10")
    dated = np.zeros(len(dates), dtype=bool)
    if geometry.dated_available_from:
        cutoff = dates - np.timedelta64(REPORT_LAG_DAYS, "D")
        dated = cutoff >= np.datetime64(geometry.dated_available_from, "D")
    for mask, prefix, label in ((~dated, "", "base_cad"), (dated, "dated_", "dated_cad")):
        segments = geometry.overlays.get(f"{prefix}{kind}_segments", ())
        if not len(segments):
            continue
        origin[mask] = label
        mapped = MultiLineString(segments.tolist())
        selected = mask & fronts
        result[selected] = [LineString(front).distance(mapped) for front in ends[selected]]
    return result, origin


def scenario_table(site):
    """Exactly one row per issue. Contains engineering predictors and no event labels."""
    table = window_covariates(site)
    geometry = load_geometry(site)
    ends = face_segments(site)
    issue = np.asarray(site.dates, dtype="datetime64[D]")
    front = table.front_known.to_numpy()
    geometry_age = np.asarray(getattr(site, "front_age", np.full(len(table), REPORT_LAG_DAYS)), dtype=float)
    front_age = np.where(front & np.isfinite(geometry_age), geometry_age, np.nan)
    first, last, low, high = site.panel_bounds
    progress = np.where(front, (site.face_x - first) / (last - first), np.nan)
    outside = (progress < 0) | (progress > 1)
    day = np.asarray(site.advance[:, 0], dtype=float)
    day = np.where(np.isfinite(day) & (day >= 0), np.round(day, 9), np.nan)
    early, late = (table[key].to_numpy() for key in ("early_rate_m_day", "late_rate_m_day"))
    week = np.round((early * 4 + late * 3) / 7, 9)
    shift = np.round(late - early, 9)
    fault, fault_src = _layer_distances(issue, ends, front, geometry, "fault")
    goaf, goaf_src = _layer_distances(issue, ends, front, geometry, "goaf")
    operations, operation_opinion, operation_source_date = _operations(site, issue, day)
    table = table.assign(
        mine=MINE[site.name], base="all", front_age_days=front_age, panel_progress=progress,
        day_rate_m_day=day, week_rate_m_day=week, shift_rate_m_day=shift,
        front_width_m=np.where(front, np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), np.nan),
        design_width_m=high - low, design_length_m=last - first,
        front_x1=ends[:, 0, 0], front_y1=ends[:, 0, 1], front_x2=ends[:, 1, 0], front_y2=ends[:, 1, 1],
        front_state=np.where(front, "known", "missing"),
        front_age_state=np.select((~np.isfinite(front_age), front_age <= 7), ("missing", "d2_to_d7"), default="d8_plus"),
        stage_state=np.select((~front, outside, progress < 1 / 3, progress < 2 / 3),
                              ("missing", "outside_design", "first_third", "middle_third"), default="last_third"),
        stage_half_state=np.select((~front, outside, progress < 0.5),
                                   ("missing", "outside_design", "first_half"), default="second_half"),
        day_speed_state=_speed_state(day), early_speed_state=_speed_state(early), late_speed_state=_speed_state(late),
        week_speed_state=_speed_state(week), window_state=table.state,
        shift_state=np.select((~np.isfinite(shift), shift <= -SHIFT_M_DAY, shift >= SHIFT_M_DAY),
                              ("missing", "decelerating", "accelerating"), default="stable"),
        zero_transition_state=np.select((~np.isfinite(shift), (early == 0) & (late == 0), early == 0, late == 0),
                                        ("missing", "zero_both", "zero_to_positive", "positive_to_zero"), default="positive_both"),
        operations_state=operations, operations_opinion=operation_opinion, operations_source_date=operation_source_date,
        fault_map_source=fault_src, fault_distance_m=fault, fault_known=np.isfinite(fault),
        fault_state=np.select((~np.isfinite(fault), fault <= NEAR_FAULT_M), ("missing", "near"), default="far"),
        goaf_map_source=goaf_src, goaf_distance_m=goaf, goaf_known=np.isfinite(goaf),
        goaf_state=np.select((~np.isfinite(goaf), goaf <= NEAR_GOAF_M), ("missing", "near"), default="far"),
        strata_known=False,
    )
    for key, (left, left_states, right, right_states) in JOINT_SCENARIOS.items():
        known = table[left].isin(left_states) & table[right].isin(right_states)
        table[key] = table[left].str.cat(table[right], sep=":").where(known, "missing")
    return table


def scenario_masks(table):
    """Eligible scenario masks keyed by (family, state); includes empty categories for auditing."""
    eligible = table.eligible.to_numpy(dtype=bool)
    return {(family, state): eligible & table[family].eq(state).to_numpy()
            for family, states in SCENARIO_STATES.items() for state in states}


def pick_case_days(table, family, state, count=1):
    """Pick evenly spaced observed engineering issues without seismic or score selection."""
    if state not in SCENARIO_STATES[family] or count < 1:
        raise ValueError(f"Invalid case request: {family}/{state}, count={count}")
    days = table.loc[table.eligible & table[family].eq(state), "day"].to_numpy(dtype=int)
    if len(days) <= count:
        return tuple(days.tolist())
    if count == 1:
        return (int(days[len(days) // 2]),)
    return tuple(days[np.rint(np.linspace(0, len(days) - 1, count)).astype(int)].tolist())


def spatial_zones(site, day, table=None, geometry=None):
    """Physical XY masks for one issue, independent of labels or probability predictions."""
    table = scenario_table(site) if table is None else table
    geometry = load_geometry(site) if geometry is None else geometry
    row = table.iloc[day]
    raster = geometry.raster(row.date)
    inside = raster[geometry.channels.index("panel_inside")].astype(bool)
    result = {"inside_design_panel": inside, "outside_design_panel": ~inside}
    for name, distance in (("fault", NEAR_FAULT_M), ("goaf", NEAR_GOAF_M)):
        known = raster[geometry.channels.index(f"{name}_available")].any()
        if known:
            result[f"near_mapped_{name}"] = raster[geometry.channels.index(f"{name}_distance")] <= distance / DISTANCE_SCALE_M
    if not row.front_known:
        return result
    low, high = sorted(((row.front_x1, row.front_y1), (row.front_x2, row.front_y2)), key=lambda point: point[1])
    low, high = np.asarray(low), np.asarray(high)
    vector = high - low
    length = np.linalg.norm(vector)
    x_grid, y_grid = np.meshgrid(*[(edge[:-1] + edge[1:]) / 2 for edge in site.edges], indexing="ij")
    dx, dy = x_grid - low[0], y_grid - low[1]
    fraction = (dx * vector[0] + dy * vector[1]) / length**2
    perpendicular = (dx * vector[1] - dy * vector[0]) / length
    clipped = fraction.clip(0, 1)
    front_dist = np.hypot(dx - vector[0] * clipped, dy - vector[1] * clipped)
    result.update(ahead_of_front=perpendicular >= 0, behind_front=perpendicular < 0,
                  low_y_side=fraction < 0, high_y_side=fraction > 1,
                  within_front_width=(fraction >= 0) & (fraction <= 1), near_finite_front=front_dist <= NEAR_FRONT_M)
    return result


SIMILARITY_AXES = {
    "front_age_state": (("front_age_days", 2),),
    "stage_state": (("panel_progress", .10),), "stage_half_state": (("panel_progress", .10),),
    "day_speed_state": (("day_rate_m_day", .25),), "early_speed_state": (("early_rate_m_day", .25),),
    "late_speed_state": (("late_rate_m_day", .25),), "week_speed_state": (("week_rate_m_day", .25),),
    "window_state": (("early_rate_m_day", .25), ("late_rate_m_day", .25)),
    "shift_state": (("shift_rate_m_day", .25),),
    "zero_transition_state": (("early_rate_m_day", .25), ("late_rate_m_day", .25)),
    "fault_state": (("fault_distance_m", 50),), "goaf_state": (("goaf_distance_m", 50),),
    "stage_speed_state": (("panel_progress", .10), ("week_rate_m_day", .25)),
    "stage_window_state": (("panel_progress", .10), ("early_rate_m_day", .25), ("late_rate_m_day", .25)),
    "fault_speed_state": (("fault_distance_m", 50), ("week_rate_m_day", .25)),
    "goaf_speed_state": (("goaf_distance_m", 50), ("week_rate_m_day", .25)),
}


def _event_counts(site):
    primary = primary_event_mask(site)
    return np.bincount(site.event_day[primary], minlength=len(site.dates))


def _calendar_stats(frame):
    if frame.empty:
        return {"days": 0, "events": 0, "event_days": 0, "event_blocks_14d": 0, "first": "", "last": ""}
    origin = pd.Timestamp(frame.date.iloc[0])
    positive = frame.events.gt(0)
    block = (pd.to_datetime(frame.loc[positive, "date"]) - origin).dt.days // BLOCK_DAYS
    return {"days": len(frame), "events": int(frame.events.sum()), "event_days": int(positive.sum()),
            "event_blocks_14d": int(block.nunique()), "first": str(frame.date.iloc[0]), "last": str(frame.date.iloc[-1])}


def _joint_support(target, source, family):
    axes = SIMILARITY_AXES.get(family)
    if not axes:
        return None, None
    cols, widths = zip(*axes, strict=True)
    target_values = target[list(cols)].to_numpy(dtype=float)
    if not len(target_values) or not np.isfinite(target_values).all():
        return None, None
    same_geometry = np.zeros(len(target), dtype=bool)
    if not source.empty:
        source_values = source[list(cols)].to_numpy(dtype=float)
        complete = np.isfinite(source_values).all(axis=1)
        if complete.any():
            standardized = cKDTree(source_values[complete] / widths)
            same_geometry = standardized.query(target_values / widths, p=np.inf)[0] <= 1 + 1e-9
    return int(same_geometry.sum()), int(target.events.to_numpy()[same_geometry].sum())


def _opportunities(tables):
    rows = []
    for target, table in tables.items():
        eligible = table.loc[table.eligible]
        donors = pd.concat([source.loc[source.eligible] for name, source in tables.items() if name != target],
                           ignore_index=True)
        cutoff = str(np.datetime64(eligible.date.iloc[0], "D") - np.timedelta64(EMBARGO_DAYS, "D"))
        for protocol, train in (("whole_face_loo", donors), ("earlier_donor_diagnostic", donors.loc[donors.date.lt(cutoff)])):
            for family, states in SCENARIO_STATES.items():
                for state in states:
                    tested = eligible.loc[eligible[family].eq(state)]
                    source = train.loc[train[family].eq(state)]
                    target_stats = _calendar_stats(tested)
                    source_groups = [_calendar_stats(part) for _, part in source.groupby("site", sort=False)]
                    source_counts = {key: sum(group[key] for group in source_groups)
                                     for key in ("days", "events", "event_days", "event_blocks_14d")}
                    near_days, near_events = _joint_support(tested, source, family)
                    if not target_stats["days"]:
                        status = "no_target_issues"
                    elif not target_stats["events"]:
                        status = "count_only_no_target_events"
                    elif target_stats["events"] < 10 or target_stats["event_blocks_14d"] < 4:
                        status = "sparse_target_location"
                    elif not source_counts["days"]:
                        status = "no_same_state_donor"
                    elif not source_counts["events"]:
                        status = "same_state_donor_without_events"
                    elif near_days == 0:
                        status = "disjoint_continuous_support"
                    else:
                        status = "scorable_target_location"
                    rows.append({"target": target, "target_mine": MINE[target], "protocol": protocol,
                                 "family": family, "state": state, "threshold_j": threshold_for(target),
                                 "target_location_status": status,
                                 "earlier_exclusive_cutoff": cutoff if protocol != "whole_face_loo" else "",
                                 "all_donor_faces": ",".join(sorted(train.site.unique())),
                                 "same_state_donor_faces": ",".join(sorted(source.site.unique())),
                                 "same_state_donor_mines": ",".join(sorted(source.mine.unique())),
                                 "same_state_other_mine_faces": source.loc[source.mine.ne(MINE[target]), "site"].nunique(),
                                 "same_state_donor_face_count": source.site.nunique(),
                                 "target_joint_near_donor_days": near_days, "target_joint_near_donor_events": near_events,
                                 **{f"target_{key}": value for key, value in target_stats.items()},
                                 **{f"same_state_donor_{key}": value for key, value in source_counts.items()}})
    return pd.DataFrame(rows)


def _spatial_support(site, table):
    """Count outcome support in physical zones after the geometry masks are fixed."""
    geometry = load_geometry(site)
    front_zones = ["ahead_of_front", "behind_front", "low_y_side", "high_y_side", "within_front_width", "near_finite_front"]
    valid = {name: table.front_known.to_numpy() for name in front_zones}
    for kind in ("fault", "goaf"):
        valid[f"near_mapped_{kind}"] = table[f"{kind}_map_source"].ne("missing").to_numpy()
    valid.update({zone: table.base.eq("all").to_numpy() for zone in ("inside_design_panel", "outside_design_panel")})
    primary = primary_event_mask(site) & table.eligible.to_numpy()[site.event_day]
    label_days, label_cells = site.event_day[primary], site.event_cells[primary, :2]
    zonal_events = {zone: np.zeros(len(table), dtype=int) for zone in valid}
    for day in np.unique(label_days):
        ix, iy = label_cells[label_days == day].T
        for zone, grid in spatial_zones(site, int(day), table, geometry).items():
            zonal_events[zone][day] = np.count_nonzero(grid[ix, iy])
    rows = []
    for zone, mask in valid.items():
        zone_days = table.loc[table.eligible & mask, ["date"]].assign(events=zonal_events[zone][table.eligible & mask])
        rows.append({"site": site.name, "zone": zone, "threshold_j": threshold_for(site), **_calendar_stats(zone_days)})
    return rows


def main():
    sites = load_all()
    tables = {name: scenario_table(site).assign(events=_event_counts(site)) for name, site in sites.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    support = _opportunities(tables)
    zone_rows, records, case_dates = [], [], {}
    for name, site in sites.items():
        table = tables[name]
        case_dates[name] = {}
        zone_rows.extend(_spatial_support(site, table))
        for (family, state), mask in scenario_masks(table).items():
            records.append({"site": name, "mine": MINE[name], "threshold_j": threshold_for(site),
                            "family": family, "state": state, **_calendar_stats(table.loc[mask])})
            days = pick_case_days(table, family, state)
            case_dates[name].setdefault(family, {})[state] = [str(site.dates[day]) for day in days]
    outputs = {"daily_engineering_scenarios": pd.concat(tables.values(), ignore_index=True),
               "scenario_support": pd.DataFrame(records), "transfer_opportunities": support,
               "spatial_zone_support": pd.DataFrame(zone_rows)}
    for name, table in outputs.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    (OUTPUT / "case_dates.json").write_text(json.dumps(case_dates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    contract = {
        "scope": "Observed-engineering replay of full held workfaces. Predictors do not consume target event positions, energies, histories, or model-generated events. Existing catalogue eligibility determines the scoring denominator. The table's events column is appended solely for auditing in this CLI and is absent from scenario_table().",
        "folds": "Whole-face leave-one-out uses all eligible dates from the other three source workfaces. The earlier-donor diagnostic gates source dates strictly before first eligible target issue minus seven days. It is a support audit and may have fewer than three donors. Whole-face date overlap and the ZhaoLou shared mine prevent interpreting the four folds as four prospectively independent mines.",
        "mines": MINE, "threshold_j": {site: threshold_for(site) for site in sites},
        "front": "Retain the engineering D−2 proxy or the latest time-qualified survey endpoints. 7303 ages can exceed seven days and are identified separately. For 6306/1208 the two-day age is a date convention for the underlying D−2 reports; delivery times are unverified.",
        "progress": "Relative mean front X normalized by nominal engineering support limits; thirds and halves are common across sites. 7304 support end is not a confirmed stop line. Outside-range values are reported. This stage geometry does not depend on target event bounds.",
        "advance": "Use exact D−2 observation, early D−8..D−5 and late D−4..D−2 nonoverlapping mean windows, and their seven-day aggregate. Slow means positive and <2 m/day for individual speed states. The legacy four-cell window_state groups zero with slow and is accompanied by explicit zero_transition_state. A change of at least ±0.5 m/day defines accelerating or decelerating.",
        "operations": "Only 6306 D−2 production-opinion text from originally dated single-row audit records, matched to the reported D−2 advance, supplies explicit operation states. Local words are archived faithfully. Logged_stop requires an explicit stop/maintenance or no-production phrase and measured zero; logged_active requires normal production with positive measured advance. Conflicts are reported and excluded from either claim. Availability assumes a two-day reporting lag. Other faces have no equivalent verified status feed in this cohort.",
        "faults": "Nearest finite distance from the dated front to an admitted CAD fault line. Near is ≤150 m. 6306 2024-04 reference-only traces are excluded throughout; 1208 fault map is dated from 2023-03-01, with first eligible issue use 2023-03-03. ZhaoLou 7303/7304 use the dated July 2023 engineering plan, not later drawings. Coverage is to mapped lines only and does not establish absence of faults in missing CAD.",
        "near_goaf": "Dated perimeter of adjacent 1206A on 1208 only, first issue use 2023-03-03. The 150 m threshold describes the finite-front distance to the mapped goaf boundary. Post-period 6306 polygons and undocumented ZhaoLou outlines are outside this design.",
        "strata": "The common field is horizontal XY with registered road and panel support. Local boreholes, 3-upper-coal floor-contour linework and engineering reports exist, but no time-qualified common aligned seam/roof/lithology volume is verified for the four-face experiment. Strata coverage is explicitly false; no thickness, depth or common Z covariate is fabricated.",
        "zones": "Native XY cells on each face, geometric low/high sides relative to paired front support, positive local X ahead, and 100 m Euclidean range of the finite segment. Also includes CAD panel support and conditionally available 150 m buffers around dated mapped fault/goaf linework. Zones can overlap across families and are conditional reporting zones, not decisions to mine or stop.",
        "support": "Target location support needs at least ten events in four event-bearing 14-day blocks anchored to the earliest selected cohort issue. A zero-event cohort can inform occurrence scoring. Where numerical axes exist, donor engineering overlap is a one-neighbor diagnostic within all stated tolerances simultaneously and never filters the score cohort. A single-face or single-vintage state is labeled accordingly and is not evidence of an interaction that generalizes across faces.",
        "continuous_support_tolerances": SIMILARITY_AXES,
        "case_selection": "Chronological median of eligible observed engineering dates within each scenario, independent of event occurrence and model score. Empty states receive no case.",
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} face/scenario audits and {len(support)} transfer-audit rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
