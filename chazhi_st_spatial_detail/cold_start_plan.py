"""Source-derived cold-start advance paths with fixed engineering target geometry."""

from contextlib import contextmanager
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString

from fixed_protocol import SOURCE, threshold_for
from geometry_data import CHANNELS, Geometry, _geometry_rasters, _grid_points, _ring_segments, _segments
from geometry_data import SOURCE as CAD_MANIFEST
from temporal_design import ENGINEERING_DAYS, REPORT_LAG, _daily_advances, engineering_history, load_all


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
OUTPUT = HERE / "next_experiments" / "cold_start" / "plans"
CELL_M = 5.0
BUFFER_M = 300.0
POST_TERMINAL_DAYS = 30
PAUSE_DAYS = 14
PAUSE_FRACTION = .5
SPEED_QUANTILES = (.20, .50, .80)
PACE_KEYS = ("slower", "nominal", "faster", "stop_resume")
STRICT_GUARD_DAYS = 14


@dataclass(frozen=True)
class TargetSpec:
    name: str
    threshold_j: int
    archive_first: str
    archive_last: str
    launch_date: str
    launch_evidence: str
    strict_anchor: str | None
    strict_before: str | None
    strict_evidence: str
    cut: np.ndarray
    stop: np.ndarray
    panel_bounds: tuple
    edges: tuple
    geometry: Geometry

    @property
    def length_m(self):
        return float(self.stop[:, 0].mean() - self.cut[:, 0].mean())

    @property
    def launch_anchor(self):
        return self.launch_date


@dataclass(frozen=True)
class ColdStartPlan:
    name: str
    spec: TargetSpec
    site: SimpleNamespace
    geometry: Geometry
    table: pd.DataFrame
    ends: np.ndarray
    history: np.ndarray
    schedule: pd.DataFrame
    rate_m_day: float
    finish_date: str
    rate_support: dict


def _grid(minimum, maximum):
    low = np.floor((minimum - BUFFER_M) / CELL_M) * CELL_M
    high = np.ceil((maximum + BUFFER_M) / CELL_M) * CELL_M
    return np.arange(low, high + CELL_M, CELL_M)


def _target_geometry(name, cut, stop, source_note, preperiod_cad):
    panel = np.stack((cut[0], stop[0], stop[1], cut[1]))
    edges = tuple(_grid(lo, hi) for lo, hi in zip(panel.min(axis=0), panel.max(axis=0), strict=True))
    base = json.loads(CAD_MANIFEST.read_text(encoding="utf-8")).get(name, {}).get("base", {}) if preperiod_cad else {}
    road = _segments(base.get("road", np.stack((cut, stop), axis=1)))
    fault, goaf = (_segments(base.get(layer, ())) for layer in ("fault", "goaf"))
    points, shape = _grid_points(edges)
    features = _geometry_rasters(points, shape, panel, road, fault, goaf)
    provenance = {"geometry_role": "fixed source-independent design-scale XY corridor",
                  "source": source_note, "direction": "positive local X from nominated cut to the model terminal line",
                  "mapped_strata": "missing",
                  "admitted_preperiod_native_cad": bool(preperiod_cad),
                  "post_launch_geometry_updates": False,
                  "grid": f"{CELL_M:g} m cells over the design envelope padded {BUFFER_M:g} m in each direction",
                  "world_coordinates": "unregistered design-relative XY" if name == "6307" else "same native engineering-local axes as the fixed historical catalogue, on independent grid extents"}
    overlays = {"road_segments": road, "fault_segments": fault, "goaf_segments": goaf,
                "outline_segments": _ring_segments(panel)}
    return edges, Geometry(features, CHANNELS, provenance, overlays)


def _rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x0, y1]], dtype=float), np.array([[x1, y0], [x1, y1]], dtype=float)


def make_target_spec(site, *, launch_date=None):
    """Freeze a historical pseudo target using only its name and study calendar."""
    name = str(site.name)
    first, last = str(site.dates[0]), str(site.dates[-1])
    launch = first
    launch_note = "Study-calendar origin is used as the engineering-scenario cut-clock convention; the extraction launch date was not established by an independent approved plan. First scored day need not be the actual cut day."
    archive_cad = False
    if name == "6306":
        cut, stop = _rect(0, 1456.3, 0, 266.2)
        strict_anchor = "2020-02-14"
        strict_evidence = "Earliest current coal-face study/production-anchor calendar convention. No earlier comparative donor archives exist."
        geometry_note = "Nominal 1456.3 m planned extent and 266.2 m centerline spacing from dated 2021-FC-007, compatible with the engineering-local cutting origin. No retrospective 2024 detailed geometry or historic realized front used. The engineering source archive is post study origin."
    elif name == "1208":
        path = WORKSPACE / "chazhi_6306_new6" / "data" / "external" / "shilawusu_1208" / "geometry" / "cad_local_frame_candidate.json"
        cut = np.asarray(json.loads(path.read_text(encoding="utf-8-sig"))["south_cut_candidate_local_endpoints_m"], dtype=float)
        cut = cut[np.argsort(cut[:, 1])]
        stop = cut + [3240., 0.]
        launch = "2019-12-16"
        launch_note = "The archived operating regulation states formal retreat in December 2019; its day is unknown. Day 16 is a predeclared mid-month convention, with no tuning to realized advance."
        strict_anchor = "2019-12-01"
        strict_evidence = "Lower date bound of the documented formal-retreat month (2019-12), stricter than the launch mid-month convention. No earlier donor archives exist."
        geometry_note = "Nominal 3240 m advance and approximately 289 m width in the operating regulation; use the independently registered design cut endpoints (288.66 m across). The later 2023 fault/goaf and roadway overlays are not admitted to the cold-start freeze."
    elif name in {"7303", "7304"}:
        frame = json.loads((SOURCE / "zhaolou_frames.json").read_text(encoding="utf-8"))[name]
        cut, stop = _rect(*frame["panel_bounds"])
        archive_cad = name == "7304"
        if archive_cad:
            strict_anchor = "2024-06-19"
            strict_evidence = "Engineering near-start registration calendar anchor, used only as a training date cap with margin; verified signed exact launch is unavailable. No realized positions or rates enter the plan."
            geometry_note = "July 2023 pre-period mine plan with native confirmed roadway/fault traces and local direction from engineering control points. The approximate 1347.12 m common roadway extent is the model terminal, not a verified physical stop line."
        else:
            strict_anchor = "2022-05-09"
            strict_evidence = "Earliest day of the 2022-05-09 to 2022-05-25 cut-breakthrough period documented on slide 14 of 7303工作面冲击风险分析及规律总结.pptx. This is a conservative pre-extraction engineering bound for source admission."
            launch = "2022-06-01"
            launch_note = "Use June 1, 2022 as a fixed nearby month boundary after the May 9–25 cut-breakthrough period and before confirmed autumn retreat. The exact opening date is unknown. No actual advance, chainage or event observation calibrates this clock."
            geometry_note = "Approximate design-scale cut and terminal envelope from rigidly registered geological CAD, with no time-varying widths and no later dated fault or survey updates. The recovered detail is not demonstrated to be the engineering snapshot at launch."
    else:
        raise ValueError(f"Unrecognized cold-start target {name}")
    if launch_date is not None:
        launch = str(np.datetime64(launch_date, "D"))
        launch_note = "Explicit analyst-provided engineering scenario launch. Held-out advance and events are unavailable to the launch rule."
    return _make_spec(name, threshold_for(name), first, last, launch, launch_note, cut, stop, geometry_note, archive_cad,
                      strict_anchor, strict_evidence)


def _make_spec(name, threshold, first, last, launch, launch_note, cut, stop, geometry_note, archive_cad,
               strict_anchor=None, strict_evidence=""):
    edges, geometry = _target_geometry(name, cut, stop, geometry_note, archive_cad)
    panel = np.vstack((cut, stop))
    bounds = (float(cut[:, 0].mean()), float(stop[:, 0].mean()), float(panel[:, 1].min()), float(panel[:, 1].max()))
    if bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
        raise ValueError(f"Degenerate plan geometry: {name}")
    strict_before = None if strict_anchor is None else str(np.datetime64(strict_anchor, "D") - np.timedelta64(STRICT_GUARD_DAYS, "D"))
    return TargetSpec(name, threshold, first, last, launch, launch_note, strict_anchor, strict_before, strict_evidence,
                      cut, stop, bounds, edges, geometry)


def make_6307_spec():
    """Optional 6307 design example using the verified 2024 drawings and no event ledger."""
    path = WORKSPACE / "chazhi_st_multiworkface_relative" / "6307_plan_geometry.json"
    geometry = json.loads(path.read_text(encoding="utf-8"))
    boundary = np.asarray(geometry["vertices_local_xy_m"], dtype=float)
    cut = boundary[geometry["cutline_vertex_indices"]]
    stop = boundary[geometry["stopline_vertex_indices"]]
    origin = geometry["plan_month_begin"] + "-01"
    plan_limit = str(np.datetime64(geometry["plan_month_end"], "M") + np.timedelta64(1, "M")) + "-01"
    plan_limit = str(np.datetime64(plan_limit, "D") - np.timedelta64(1, "D"))
    return _make_spec("6307", 10000, origin, plan_limit, origin,
                      "Beginning of the first month of the archived 2024 succession-plan interval is a day-level coordinate convention. No detailed daily plan or actual launch is verified; draw lead time as elapsed scenario days.",
                      cut, stop,
                      f"Use the 2024 succession plan's verified closed CAD 3C270 and exact plan-local opening/terminal endpoints, as documented in {path.relative_to(WORKSPACE).as_posix()}. Plan is not tied by survey to a microseismic coordinate reference, and differs from 2021 nominal dimensions. No mapped fault, goaf or strata covariate is admitted by this illustration. The published month interval does not set scenario rates.",
                      False)


def _duty_row(daily, selected):
    known = selected & np.isfinite(daily) & (daily >= 0)
    positive = int((known & (daily > 0)).sum())
    measured = int(known.sum())
    return {"days": int(selected.sum()), "known_daily_advance_days": measured,
            "measured_nonzero_days": positive, "measured_zero_days": measured - positive,
            "unknown_daily_advance_days": int(selected.sum()) - measured,
            "nonzero_share_among_measured": positive / measured if measured else None}


def _calendar_duty(site, daily, allowed):
    issue_idx = np.flatnonzero(allowed)
    result = {"selected_source_issues": _duty_row(daily, allowed)}
    if not len(issue_idx):
        return result
    reports = np.asarray(site.dates, dtype="datetime64[D]") - np.timedelta64(REPORT_LAG, "D")
    start, end = reports[issue_idx[[0, -1]]]
    span = (reports >= start) & (reports <= end)
    relative = (reports - start).astype(int) / max(int((end - start).astype(int)), 1)
    weekend = pd.DatetimeIndex(reports).dayofweek >= 5
    result.update({"first_report_date": str(start), "last_report_date": str(end),
                   "continuous_source_calendar": _duty_row(daily, span),
                   "elapsed_calendar_first_third": _duty_row(daily, span & (relative < 1 / 3)),
                   "elapsed_calendar_middle_third": _duty_row(daily, span & (relative >= 1 / 3) & (relative < 2 / 3)),
                   "elapsed_calendar_last_third": _duty_row(daily, span & (relative >= 2 / 3)),
                   "weekday_report_dates": _duty_row(daily, span & ~weekend),
                   "weekend_report_dates": _duty_row(daily, span & weekend)})
    return result


def source_paces(donors, source_masks=None):
    """Equal-weight donor-face empirical positive pace quantiles; never a target statistic."""
    rates, weights, by_face = [], [], {}
    for site in donors:
        allowed = np.asarray(site.eligible if source_masks is None else source_masks[site.name], dtype=bool)
        daily = engineering_history(site)[:, -1]
        selected = allowed & np.isfinite(daily) & (daily > 0) & (daily <= 4.0)
        values = np.sort(daily[selected])
        by_face[site.name] = {"positive_supported_issue_days": int(len(values)),
                              "observed_zero_lagged_day": int((allowed & (daily == 0)).sum()),
                              "out_of_design_range_issue_days": int((allowed & (daily > 4)).sum()),
                              "date_first": str(site.dates[np.flatnonzero(selected)[0]]) if len(values) else None,
                              "date_last": str(site.dates[np.flatnonzero(selected)[-1]]) if len(values) else None,
                              "calendar_advance_audit": _calendar_duty(site, daily, allowed)}
        if len(values):
            rates.append(values)
            weights.append(np.full(len(values), 1 / len(values)))
    if not rates:
        raise ValueError("No donor has admissible engineering pace observations")
    candidates = np.round(np.concatenate(rates), 8)
    order = np.argsort(candidates, kind="stable")
    distribution = np.cumsum(np.concatenate(weights)[order]) / len(rates)
    estimates = candidates[order][np.searchsorted(distribution, SPEED_QUANTILES)]
    unique = np.unique(candidates)
    if estimates[0] >= estimates[1] and (unique < estimates[1]).any():
        estimates[0] = unique[unique < estimates[1]][-1]
    if estimates[2] <= estimates[1] and (unique > estimates[1]).any():
        estimates[2] = unique[unique > estimates[1]][0]
    return {"slower": float(estimates[0]), "nominal": float(estimates[1]), "faster": float(estimates[2]),
            "stop_resume": float(estimates[1])}, by_face


def _schedule_parameters(spec, rates):
    parameters = {}
    for name, rate in rates.items():
        pause = PAUSE_DAYS if name == "stop_resume" else 0
        prefix_m = spec.length_m * PAUSE_FRACTION if pause else spec.length_m
        prefix = int(np.ceil(prefix_m / rate))
        suffix = int(np.ceil((spec.length_m - prefix_m) / rate))
        parameters[name] = (rate, pause, prefix_m, prefix, suffix)
    return parameters


def _cumulative(relative_day, params, length):
    rate, pause, prefix_m, prefix, _ = params
    elapsed = np.maximum(relative_day + 1, 0)
    first = np.minimum(elapsed * rate, prefix_m)
    follow = np.maximum(elapsed - prefix - pause, 0) * rate
    return np.round(np.minimum(first + follow, length), 9)


def _daily(relative_day, params, length):
    return np.round(_cumulative(relative_day, params, length) - _cumulative(relative_day - 1, params, length), 9)


def _front(spec, progress):
    return spec.cut[None] + progress[:, None, None] * (spec.stop - spec.cut)[None]


def _near_line(ends, segments):
    if not len(segments):
        return np.full(len(ends), np.nan)
    lines = MultiLineString(segments.tolist())
    return np.array([LineString(pair).distance(lines) for pair in ends])


def _build_one(spec, name, params, dates, source_support):
    clock = (dates - np.datetime64(spec.launch_date, "D")).astype(int)
    rate, pause, _, prefix, suffix = params
    completion_day = prefix + pause + suffix - 1
    finish_date = str(np.datetime64(spec.launch_date, "D") + np.timedelta64(completion_day, "D"))
    length = spec.length_m
    planned = _cumulative(clock, params, length)
    known = _cumulative(clock - REPORT_LAG, params, length)
    ends = _front(spec, known / length)
    planned_ends = _front(spec, planned / length)
    advance = _daily(clock, params, length)
    lags = np.arange(REPORT_LAG + ENGINEERING_DAYS - 1, REPORT_LAG - 1, -1)
    history = _daily(clock[:, None] - lags[None], params, length)
    summaries = np.column_stack([history[:, -size:].sum(axis=1) for size in (1, 3, 7)])
    x = ends[:, :, 0].mean(1)
    y = ends[:, :, 1].mean(1)
    width = np.ptp(ends[:, :, 1], axis=1)
    front_length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    prelaunch = clock < 0
    planned_pause = (clock >= prefix) & (clock < prefix + pause)
    resumed = (pause > 0) & (clock == prefix + pause)
    completed = planned >= length - 1e-8
    stage = np.select((prelaunch, planned_pause, resumed, clock > completion_day, completed, clock == 0),
                      ("before_launch", "planned_pause", "planned_resume", "after_model_terminal", "reaches_model_terminal", "launch"),
                      default="planned_advance")
    issue_dates = dates.astype(str)
    schedule = pd.DataFrame({"site": spec.name, "scenario": name, "date": issue_dates, "target_day": clock,
                             "phase": stage, "advance_m": advance, "chainage_m": planned,
                             "front_x": planned_ends[:, :, 0].mean(1), "completed": completed,
                             "planned_end_fraction": planned / length, "input_front_x_d2_m": x,
                             "input_chainage_d2_m": known, "input_date_d2": (dates - np.timedelta64(REPORT_LAG, "D")).astype(str),
                             "target_horizon": np.select((clock < 0, clock <= 90, clock <= 365),
                                                         ("before_launch", "d0_to_d90", "d91_to_d365"), default="d366_plus")})
    early_rate = history[:, -7:-3].mean(1)
    late_rate = history[:, -3:].mean(1)
    fault, goaf = (_near_line(ends, spec.geometry.overlays[f"{key}_segments"]) for key in ("fault", "goaf"))
    table = schedule.assign(day=np.arange(len(clock)), panel_progress=known / length, front_known=True,
                            eligible=True, windows_known=True, front_age_days=float(REPORT_LAG),
                            day_rate_m_day=history[:, -1], early_rate_m_day=early_rate, late_rate_m_day=late_rate,
                            week_rate_m_day=history[:, -7:].mean(1), shift_rate_m_day=late_rate - early_rate,
                            front_x1=ends[:, 0, 0], front_y1=ends[:, 0, 1], front_x2=ends[:, 1, 0], front_y2=ends[:, 1, 1],
                            front_width_m=front_length, fault_distance_m=fault, goaf_distance_m=goaf,
                            fault_map_source=np.where(np.isfinite(fault), "base_cad", "missing"),
                            goaf_map_source=np.where(np.isfinite(goaf), "base_cad", "missing"),
                            operations_state="missing", strata_known=False)
    site = SimpleNamespace(name=spec.name, dates=issue_dates, edges=spec.edges, panel_bounds=spec.panel_bounds,
                           face_x=x, y_center=y, y_width=width, advance=summaries,
                           front_age=np.full(len(clock), float(REPORT_LAG)), eligible=np.ones(len(clock), dtype=bool),
                           threshold_j=spec.threshold_j)
    return ColdStartPlan(name, spec, site, spec.geometry, table, ends, history, schedule, rate, finish_date, source_support)


def build_plans(target_spec, donors, source_masks=None):
    """Run four matched exogenous engineering schedules. Target outcomes are never read."""
    if any(site.name == target_spec.name for site in donors):
        raise ValueError("Target faces cannot contribute the scenario pace")
    paces, support = source_paces(donors, source_masks)
    parameters = _schedule_parameters(target_spec, paces)
    launch = np.datetime64(target_spec.launch_date, "D")
    first = min(launch, np.datetime64(target_spec.archive_first, "D")) - np.timedelta64(REPORT_LAG, "D")
    end_delay = max(prefix + pause + suffix - 1 for _, pause, _, prefix, suffix in parameters.values())
    end = max(launch + np.timedelta64(end_delay + POST_TERMINAL_DAYS, "D"), np.datetime64(target_spec.archive_last, "D"))
    dates = np.arange(first, end + np.timedelta64(1, "D"), dtype="datetime64[D]")
    return {name: _build_one(target_spec, name, args, dates, support) for name, args in parameters.items()}


def build_6307_plans(donors, source_masks=None):
    return build_plans(make_6307_spec(), donors, source_masks)


def build_calendar_plan(target_spec, donors, source_masks=None):
    """One independent smooth sensitivity, at the donor median calendar mean pace."""
    if any(site.name == target_spec.name for site in donors):
        raise ValueError("Target faces cannot contribute the calendar pace")
    supports = {}
    rates = []
    for site in donors:
        raw = _daily_advances(site).sort_index()
        reports = raw.index.to_numpy(dtype="datetime64[D]")
        issue_dates = reports + np.timedelta64(REPORT_LAG, "D")
        allowed = np.ones(len(raw), dtype=bool)
        exclusive = None
        if source_masks is not None:
            admitted = np.asarray(source_masks[site.name], dtype=bool)
            if not admitted.any():
                allowed[:] = False
            elif target_spec.strict_before is not None:
                exclusive = target_spec.strict_before
                allowed = issue_dates < np.datetime64(exclusive, "D")
            else:
                archive = np.asarray(site.dates, dtype="datetime64[D]")[admitted]
                exclusive = str(archive[-1] + np.timedelta64(1, "D"))
                allowed = (issue_dates >= archive[0]) & (issue_dates < np.datetime64(exclusive, "D"))
        values = raw.to_numpy(dtype=float)
        known = allowed & np.isfinite(values) & (values >= 0) & (values <= 4.0)
        sample = values[known]
        bounds = reports[known]
        first = str(bounds[0]) if len(bounds) else None
        last = str(bounds[-1]) if len(bounds) else None
        span = int((bounds[-1] - bounds[0]).astype(int)) + 1 if len(bounds) else 0
        pace = float(sample.mean()) if len(sample) >= 28 else None
        supports[site.name] = {"source_issue_cutoff_exclusive": exclusive, "first_measured_report_day": first,
                              "last_measured_report_day": last, "continuous_report_span_days": span,
                              "admitted_measured_days": len(sample), "measured_zero_days": int((sample == 0).sum()),
                              "measured_nonzero_days": int((sample > 0).sum()),
                              "unmeasured_or_outside_range_days_within_span": span - len(sample),
                              "calendar_mean_m_per_day": pace, "minimum_measured_days": 28}
        if pace is not None:
            rates.append(pace)
    if not rates or np.median(rates) <= 0:
        raise ValueError("No positive donor calendar pace under the declared availability and support rules")
    pace = float(np.median(rates))
    name = "calendar_duty"
    params = _schedule_parameters(target_spec, {name: pace})[name]
    launch = np.datetime64(target_spec.launch_date, "D")
    first = min(launch, np.datetime64(target_spec.archive_first, "D")) - np.timedelta64(REPORT_LAG, "D")
    terminal = launch + np.timedelta64(params[1] + params[3] + params[4] - 1, "D")
    last = max(terminal + np.timedelta64(POST_TERMINAL_DAYS, "D"), np.datetime64(target_spec.archive_last, "D"))
    dates = np.arange(first, last + np.timedelta64(1, "D"), dtype="datetime64[D]")
    return _build_one(target_spec, name, params, dates, supports)


@contextmanager
def use_plan_geometry(plan):
    """Bind an engineering-only grid to the existing spatial scene for this construction."""
    with patch("spatial_net.load_geometry", return_value=plan.geometry):
        yield


def write_plan_artifacts(plans, destination):
    """Save deterministic schedules, fixed geometry, and the rate/date evidence."""
    destination.mkdir(parents=True, exist_ok=True)
    first = next(iter(plans.values()))
    spec = first.spec
    data = pd.concat((plan.table for plan in plans.values()), ignore_index=True)
    with np.errstate(invalid="ignore"):
        data.to_csv(destination / "daily_plan.csv", index=False)
    np.savez_compressed(destination / "plan_geometry.npz", site=spec.name, x_edges=spec.edges[0], y_edges=spec.edges[1],
                        cut=spec.cut, stop=spec.stop, threshold_j=spec.threshold_j, **spec.geometry.overlays)
    for name, plan in plans.items():
        np.savez_compressed(destination / f"{name}_inputs.npz", dates=plan.site.dates, target_day=plan.schedule.target_day.to_numpy(),
                            planned_advance_m=plan.schedule.advance_m.to_numpy(), report_lag_days=REPORT_LAG,
                            daily_engineering_history_m=plan.history, input_front_segments=plan.ends,
                            cumulative_planned_advance_m=plan.schedule.chainage_m.to_numpy())
    selected = {name: {"pace_m_per_active_day": plan.rate_m_day, "model_terminal_date": plan.finish_date,
                       "pause_days": int(plan.schedule.phase.eq("planned_pause").sum()),
                       "first_model_issue": str(plan.site.dates[0]), "last_model_issue": str(plan.site.dates[-1])}
                for name, plan in plans.items()}
    metadata = {"site": spec.name, "target_threshold_j": spec.threshold_j,
                "nominal_centerline_length_m": spec.length_m, "launch_clock": spec.launch_anchor,
                "launch_evidence": spec.launch_evidence, "strict_anchor": spec.strict_anchor,
                "strict_source_cutoff_exclusive": spec.strict_before, "strict_source_anchor_evidence": spec.strict_evidence,
                "origin_and_support": spec.geometry.provenance, "donor_rate_pool_by_face": first.rate_support,
                "pace_calibration": ("median across donor means of original measured calendar days, with measured zeros included"
                                     if first.name == "calendar_duty" else "equal-donor weighted quantiles of observed positive daily pace"),
                "scenarios": selected}
    (destination / "plan.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def _chronological_masks(spec, candidates):
    return {key: np.asarray(site.eligible) & (np.asarray(site.dates, dtype=str) < spec.strict_before)
            for key, site in candidates.items() if spec.strict_before is not None and key != spec.name}


def main(output, include_6307, include_calendar=False):
    sites = load_all()
    result, sensitivity, unavailable = {}, {}, {}
    for site in sites.values():
        spec = make_target_spec(site)
        references = {key: value for key, value in sites.items() if key != site.name}
        fold = build_plans(spec, tuple(references.values()))
        result[f"whole_face/{site.name}"] = write_plan_artifacts(fold, output / "whole_face" / site.name)
        if include_calendar:
            plan = build_calendar_plan(spec, tuple(references.values()))
            key = f"whole_face/{site.name}"
            sensitivity[key] = write_plan_artifacts({plan.name: plan}, output / "calendar_sensitivity" / key)
        masks = _chronological_masks(spec, references)
        admitted = tuple(references[key] for key, allowed in masks.items() if allowed.any())
        if admitted:
            fold = build_plans(spec, admitted, masks)
            result[f"strict_prelaunch/{site.name}"] = write_plan_artifacts(fold, output / "strict_prelaunch" / site.name)
            if include_calendar:
                plan = build_calendar_plan(spec, admitted, masks)
                key = f"strict_prelaunch/{site.name}"
                sensitivity[key] = write_plan_artifacts({plan.name: plan}, output / "calendar_sensitivity" / key)
        else:
            unavailable[site.name] = {"strict_anchor": spec.strict_anchor, "exclusive_cutoff": spec.strict_before,
                                      "reason": "No admitted other-face source date before this protected anchor."}
    if include_6307:
        fold = build_6307_plans(tuple(sites.values()))
        result["unvalidated_design_example/6307"] = write_plan_artifacts(fold, output / "unvalidated_design_example" / "6307")
    protocol = {"role": "Engineering plan generation only. No held-face observed advance, actual cut trajectory, event catalogue values or target-derived thresholds enter a trajectory; actual test labels and later engineering audits belong to evaluation.",
                "time": "Use relative day zero at each fixed predeclared dated plan origin. Display elapsed plan days when unregistered or synthetic. D−2 supplies both the model's forecast-front position and the newest daily advance slot; pre-retreat scheduled advance is zero. Raw planned end-of-day position is a separate timeline field.",
                "pace": "Take equal-weight donor-face empirical 20th, 50th and 80th percentiles of available positive D−2 daily advance, bounded by a predeclared 4 m/day pace range, within the appropriate donor masks. Untied nearest observed alternatives replace tied pace quartiles when supported. These are hypothetical constant active-day paces, not target plans or safety limits. There is no imposed weekly roster.",
                "donor_calendar": "The per-donor audit reports measured nonzero share among known daily advances for eligible source issues and for all realized report dates spanning those issue bounds. Continuous calendar diagnostics also give weekday/weekend rates and three equal elapsed-calendar stages. Archive missing days stay unknown. These diagnostics are not user-supplied duty schedules and do not modify the trajectories.",
                "calendar_sensitivity": "Separate uniform-calendar-pace history. Calculate each donor mean from all original measured reports in [0,4] m/day, zero included, with at least 28 known report days. Under strict chronology, report date plus two must be strictly before the protected cutoff. Exclude unavailable reports, then take the median across donor means. The model traverses the same frozen geometry continuously at that calendar-equivalent mean through the model terminal; this does not recover an archival work roster.",
                "pause": "Add 14 consecutive planned zero-advance days at exactly halfway along the nominal centerline, with subsequent return to nominal pace and no claim of measured shutdown. The categorical logged-operations model field is unavailable for every scenario.",
                "horizon": "Use the common calendar through the latest scenario model terminal plus 30 days, or archived scoring end if later. Report D0–D90, D91–D365 and D366+. Post-terminal zero advance is an engineering extension and does not force risk to zero. Model support beyond observed stage and horizon remains limited.",
                "domain": "Construct a new 5 m engineering-local grid around the frozen nominal bounds plus a fixed 300 m buffer. Neither held event bounds nor a held realized mining position sets the domain. Source nominal geometry can be reconstructed from archived engineering designs; only 7304 has admitted pre-period native trace detail. Unknown fault/goaf/strata fields stay missing.",
                "strict": "Use the declared pre-launch engineering anchor minus fourteen calendar days as an exclusive source cutoff. For 1208 the known opening month is earlier than available donor archives. The more general retrospective archived evaluation-date cutoff does not establish launch-time eligibility.",
                "planned_splits": sorted(result), "calendar_sensitivity_splits": sorted(sensitivity),
                "strict_unavailable": unavailable}
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, value in result.items():
        print(key, value["launch_clock"], {name: item["pace_m_per_active_day"] for name, item in value["scenarios"].items()}, flush=True)
    for key, value in sensitivity.items():
        print(f"calendar_sensitivity/{key}", value["scenarios"]["calendar_duty"]["pace_m_per_active_day"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--include-6307", action="store_true", help="Include a separate unvalidated nominal-design scenario")
    parser.add_argument("--include-calendar", action="store_true", help="Export the separate donor calendar-mean schedule controls")
    options = parser.parse_args()
    main(options.output, options.include_6307, options.include_calendar)
