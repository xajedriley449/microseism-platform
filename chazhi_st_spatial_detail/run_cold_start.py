"""Freeze a full engineering-only forecast, then replay an unseen workface's catalogue."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from cold_start_plan import build_plans, make_target_spec
from run_engineering_additive import SpatialGrid, load_all
from combination_design import face_segments
from engineering_scenarios import scenario_table
from evaluate import Evaluator
from fixed_protocol import primary_event_mask, threshold_for
from geometry_data import Geometry
from run_temporal_engineering import source_shape
from scenario_occurrence import hurdle_cell_probability, log_loss, occurrence_options
from scenario_rate import RATE_NAMES, observed_counts, poisson_nll, rate_options, scenario_columns, train_rates


OUTPUT = Path(__file__).resolve().parent / "next_experiments" / "cold_start_6307"
STATIC, MIX, FRONT, ORACLE = "static_layout", "plan_mix", "observed_front", "observed_engineering"
PLAN_ARMS = {"plan_nominal": "nominal", "plan_slow": "slower", "plan_fast": "faster", "plan_stop": "stop_resume"}
MIX_WEIGHTS = np.array([.5, 1 / 6, 1 / 6, 1 / 6])
NOMINAL, STOP = "plan_nominal", "plan_stop"
PLAN_MODELS = (STATIC, *PLAN_ARMS, MIX)


class ForecastGrid(SpatialGrid):
    """SpatialGrid's feature map with an engineering packet and no catalogue attributes."""

    def __init__(self, site, ends, geometry):
        self.site, self.ends, self.geometry = site, ends, geometry
        self.dates = np.asarray(site.dates, dtype=str)
        self.centers = tuple((edge[:-1] + edge[1:]) / 2 for edge in site.edges)
        self.area = np.multiply.outer(*(np.diff(edge) for edge in site.edges))
        self.log_area = np.log(self.area.ravel())
        left, right = site.panel_bounds[:2]
        self.progress = np.clip((site.face_x - left) / (right - left), 0., 1.)
        self.initialize_window_features(site)


def state_packet(site, ends, advance):
    return SimpleNamespace(name=site.name, dates=site.dates, edges=site.edges, panel_bounds=site.panel_bounds,
                           eligible=np.ones(len(ends), dtype=bool), face_x=ends[:, :, 0].mean(axis=1),
                           y_center=ends[:, :, 1].mean(axis=1), y_width=np.ptp(ends[:, :, 1], axis=1), advance=advance)


class CountFit:
    """Pick source-transfer count laws before looking at a target forecast or evaluation."""

    def __init__(self, donors, masks, tables):
        xs = [scenario_columns(tables[site.name])[masks[site.name]] for site in donors]
        ys = [observed_counts(site)[masks[site.name]] for site in donors]
        self.x, self.y = np.concatenate(xs), np.concatenate(ys)
        self.poisson = train_rates(self.x, self.y)
        positive = self.y > 0
        self.tail = train_rates(self.x[positive], self.y[positive] - 1)
        errors = []
        for index in range(len(donors)) if len(donors) > 1 else ():
            other_x = np.concatenate([x for position, x in enumerate(xs) if position != index])
            other_y = np.concatenate([y for position, y in enumerate(ys) if position != index])
            test_x, test_y = xs[index], ys[index]
            test_positive = test_y > 0
            inner_rate = rate_options(train_rates(other_x, other_y), test_x)
            other_positive = other_y > 0
            if other_positive.any() and (~other_positive).any():
                inner_any = occurrence_options(other_x, other_positive, test_x)
            else:
                smoothed = (int(other_positive.sum()) + .5) / (len(other_y) + 1.)
                inner_any = dict.fromkeys(RATE_NAMES, np.full(len(test_x), smoothed))
            tail_scores = None
            if other_positive.any() and test_positive.any():
                inner_tail = rate_options(train_rates(other_x[other_positive], other_y[other_positive] - 1), test_x[test_positive])
                tail_scores = {name: float(poisson_nll(inner_tail[name], test_y[test_positive] - 1).mean()) for name in RATE_NAMES}
            errors.append({"donor": donors[index].name,
                           "poisson": {name: float(poisson_nll(inner_rate[name], test_y).mean()) for name in RATE_NAMES},
                           "hurdle_any": {name: float(log_loss(inner_any[name], test_positive).mean()) for name in RATE_NAMES},
                           "hurdle_tail": tail_scores})
        self.chosen = {}
        for part in ("poisson", "hurdle_any", "hurdle_tail"):
            scored = [row[part] for row in errors if row[part] is not None]
            self.chosen[part] = min(RATE_NAMES, key=lambda name: np.mean([row[name] for row in scored])) if scored else "constant"
        self.audit = {"chosen_by_part": self.chosen, "inner_donor_losses": errors,
                      "source_days": len(self.y), "source_positive_days": int(positive.sum()), "source_events": int(self.y.sum())}

    def predict(self, table, static=False):
        x = scenario_columns(table)
        mean, positive = rate_options(self.poisson, x), occurrence_options(self.x, self.y > 0, x)
        tail = rate_options(self.tail, x)
        picks = ["constant"] * 3 if static else [self.chosen[key] for key in ("poisson", "hurdle_any", "hurdle_tail")]
        return {"mean": mean[picks[0]], "any": positive[picks[1]], "tail": tail[picks[2]],
                "engineering_mean": mean["engineering"], "engineering_any": positive["engineering"]}


def rows_for(grid, schedule, rates, arm, start):
    return pd.DataFrame({"site": grid.site.name, "date": grid.dates, "arm": arm,
                         "lead_day": (grid.dates.astype("datetime64[D]") - np.datetime64(start, "D")).astype(int) + 1,
                         "planned_front_x_m": grid.site.face_x, "planned_day_front_x_m": schedule.front_x,
                         "panel_progress": schedule.get("panel_progress", grid.progress), "planned_advance_m": schedule.advance_m,
                         "lagged_advance_1d_m": grid.site.advance[:, 0], "lagged_advance_7d_m": grid.site.advance[:, 2],
                         "phase": schedule.phase, "completed": schedule.completed, "expected_count": rates["mean"],
                         "prob_any_cd": -np.expm1(-rates["mean"]), "hurdle_prob_any": rates["any"],
                         "hurdle_positive_extra": rates["tail"], "hurdle_expected_count": rates["any"] * (1 + rates["tail"]),
                         "unshrunk_engineering_mean": rates["engineering_mean"], "unshrunk_engineering_any": rates["engineering_any"]})


def freeze_forecasts(spec, donors, masks, source_tables, beta, folder):
    """This function accepts only the engineering target specification and donor records."""
    plans = build_plans(spec, donors, source_masks=masks)
    count_fit = CountFit(donors, masks, source_tables)
    grids, rates, tables = {}, {}, {}
    for arm, key in PLAN_ARMS.items():
        plan = plans[key]
        grids[arm] = ForecastGrid(plan.site, plan.ends, plan.geometry)
        rates[arm] = count_fit.predict(plan.table)
        tables[arm] = rows_for(grids[arm], plan.table, rates[arm], arm, spec.launch_date)
    nominal = plans[PLAN_ARMS[NOMINAL]]
    missing = state_packet(nominal.site, np.full_like(nominal.ends, np.nan), np.full_like(nominal.site.advance, np.nan))
    grids[STATIC] = ForecastGrid(missing, np.full_like(nominal.ends, np.nan), nominal.geometry)
    rates[STATIC] = count_fit.predict(nominal.table, static=True)
    rates[STATIC]["engineering_mean"] = rates[STATIC]["mean"]
    rates[STATIC]["engineering_any"] = rates[STATIC]["any"]
    tables[STATIC] = rows_for(grids[STATIC], nominal.table, rates[STATIC], STATIC, spec.launch_date)
    tables[STATIC][["panel_progress", "planned_day_front_x_m", "planned_advance_m"]] = np.nan
    tables[STATIC]["phase"] = "static"
    mixture = tables[NOMINAL].copy()
    mixture["arm"] = MIX
    mixture["phase"] = "schedule_mixture"
    mixture[["planned_front_x_m", "planned_day_front_x_m", "planned_advance_m", "lagged_advance_1d_m", "lagged_advance_7d_m", "hurdle_positive_extra"]] = np.nan
    for key in ("expected_count", "prob_any_cd", "hurdle_prob_any", "hurdle_expected_count", "unshrunk_engineering_mean", "unshrunk_engineering_any"):
        mixture[key] = np.stack([tables[arm][key] for arm in PLAN_ARMS], axis=1) @ MIX_WEIGHTS
    for table in tables.values():
        table["nominal_progress"] = nominal.table.panel_progress
    mixture["nominal_progress"] = nominal.table.panel_progress
    tables[MIX] = mixture
    minimal = {"site": np.asarray(spec.name), "launch": np.asarray(spec.launch_date),
               "dates": nominal.site.dates, "x_edges": spec.edges[0], "y_edges": spec.edges[1], "beta": beta,
               "threshold_j": np.asarray(spec.threshold_j), "panel_bounds": np.asarray(spec.panel_bounds),
               "static_raster": spec.geometry.static, **spec.geometry.overlays, "mix_weights": MIX_WEIGHTS}
    for arm in (STATIC, *PLAN_ARMS):
        minimal[f"{arm}_ends"] = grids[arm].ends
        minimal[f"{arm}_advance"] = grids[arm].site.advance
        for key, values in rates[arm].items():
            minimal[f"{arm}_{key}"] = values
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "frozen_forecast.npz", **minimal)
    pd.concat(tables.values(), ignore_index=True).to_csv(folder / "frozen_plan_daily.csv", index=False)
    pd.concat([plan.schedule for plan in plans.values()], ignore_index=True).to_csv(folder / "kinematic_schedules.csv", index=False)
    return grids, rates, tables, count_fit, plans


def in_cell(values, edge):
    return np.clip(np.searchsorted(edge, values, side="right") - 1, 0, len(edge) - 2)


def score_packet(site, edges):
    x, y = (edge[[0, -1]] for edge in edges)
    inside = ((site.event_xy[:, 0] >= x[0]) & (site.event_xy[:, 0] <= x[1]) &
              (site.event_xy[:, 1] >= y[0]) & (site.event_xy[:, 1] <= y[1]))
    xy = site.event_xy[inside]
    cells = np.column_stack([in_cell(values, edge) for values, edge in zip(xy.T, edges, strict=True)])
    packet = SimpleNamespace(name=site.name, dates=site.dates, eligible=site.eligible, edges=edges, event_xy=xy, event_cells=cells,
                             event_day=site.event_day[inside], event_energy=site.event_energy[inside], event_id=site.event_id[inside])
    dropped = primary_event_mask(site) & site.eligible[site.event_day] & ~inside
    return packet, int(dropped.sum())


def fixed_geometry_distances(site, observed, geometry):
    from shapely.geometry import LineString, MultiLineString

    clean = site.copy()
    valid = np.isfinite(observed).all(axis=(1, 2))
    for kind in ("fault", "goaf"):
        values = np.full(len(observed), np.nan)
        segments = geometry.overlays[f"{kind}_segments"]
        if len(segments):
            mapped = MultiLineString(segments.tolist())
            values[valid] = [LineString(front).distance(mapped) for front in observed[valid]]
        clean[f"{kind}_distance_m"] = values
    return clean


def attach_observed(site, nominal, count_fit):
    """Evaluation-only reference. Replace the scheduled engineering state, keeping static map support."""
    all_dates = nominal.site.dates
    raw_index = pd.Index(site.dates).get_indexer(all_dates)
    present = raw_index >= 0
    front = np.full_like(nominal.ends, np.nan)
    front[present] = face_segments(site)[raw_index[present]]
    advance = np.full_like(nominal.site.advance, np.nan)
    advance[present] = site.advance[raw_index[present]]
    indices = np.flatnonzero(present)
    table = scenario_table(site).set_index("date").reindex(all_dates).reset_index().rename(columns={"index": "date"})
    table["date"] = all_dates
    table["advance_m"] = np.nan
    table["front_x"] = front[:, :, 0].mean(axis=1)
    table["phase"] = "observed_engineering"
    table["completed"] = False
    table = fixed_geometry_distances(table, front, nominal.geometry)
    oracle = ForecastGrid(state_packet(nominal.site, front, advance), front, nominal.geometry)
    oracle_rate = count_fit.predict(table)
    # In this reference only the measured front replaces the planned line. The rate is held fixed.
    direct_front = ForecastGrid(state_packet(nominal.site, front, nominal.site.advance), front, nominal.geometry)
    return {FRONT: direct_front, ORACLE: oracle}, {ORACLE: oracle_rate}, front, raw_index, indices, table


def mixed_mass(fields, means):
    weights = MIX_WEIGHTS * np.asarray(means)
    weights /= weights.sum()
    return sum(weight * fields[arm] for arm, weight in zip(PLAN_ARMS, weights, strict=True)).astype(np.float32)


def score_case(folder, index, packet, raw, front, tables, grids, rates, fields):
    nominal = grids[NOMINAL]
    active = (packet.event_day == raw) & primary_event_mask(packet) if raw >= 0 and packet.eligible[raw] else np.zeros(len(packet.event_day), bool)
    line = nominal.ends[index]
    payload = {"site": np.asarray(packet.name), "date": np.asarray(nominal.dates[index]),
               "threshold_j": np.asarray(threshold_for(packet)), "x_edges": packet.edges[0], "y_edges": packet.edges[1],
               "observed_xy": packet.event_xy[active], "observed_front_segments": front[index:index + 1],
               "observation_eligible": np.asarray(raw >= 0 and packet.eligible[raw]), "front_segments": line[None],
               "face_x": np.asarray(line[:, 0].mean()), "face_y_bounds": np.sort(line[:, 1]), **nominal.geometry.overlays}
    for arm, mass in fields.items():
        mu = tables[arm].expected_count.iat[index]
        if arm == MIX:
            probability = sum(weight * -np.expm1(-tables[key].expected_count.iat[index] * fields[key])
                              for key, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True))
            hurdle = sum(weight * hurdle_cell_probability(rates[key]["any"][index], rates[key]["tail"][index], fields[key])
                         for key, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True))
        else:
            probability = -np.expm1(-mu * mass)
            hurdle = hurdle_cell_probability(rates[arm]["any"][index], rates[arm]["tail"][index], mass)
        payload.update({f"{arm}_xy": mass, f"{arm}_expected_count": np.asarray(mu),
                        f"{arm}_prob_any": np.asarray(tables[arm].prob_any_cd.iat[index]),
                        f"{arm}_prob_any_xy": probability, f"{arm}_hurdle_prob_any_xy": hurdle,
                        f"{arm}_front_segments": grids[arm].ends[index:index + 1] if arm in grids else np.empty((0, 2, 2))})
    np.savez_compressed(folder / f"{nominal.dates[index]}.npz", **payload)


def case_indices(dates, nominal, stop, eligible, archive_indices):
    lead = np.flatnonzero(nominal.target_day.isin((0, 29, 89, 179, 364, 729)).to_numpy())
    eligible_days = np.flatnonzero(eligible)
    calendar = eligible_days[np.rint(np.linspace(0, 1, 7) * (len(eligible_days) - 1)).astype(int)] if len(eligible_days) else []
    pause = np.flatnonzero(stop.phase.eq("planned_pause").to_numpy())
    resume = np.flatnonzero(stop.phase.eq("planned_resume").to_numpy())
    thermal = np.r_[pause[:1] - 2, pause[len(pause)//2:len(pause)//2+1], pause[-1:], resume, resume + 7]
    terminal = np.flatnonzero(nominal.phase.eq("reaches_model_terminal").to_numpy())
    bounds = np.r_[archive_indices[:1], archive_indices[-1:]]
    indices = np.r_[lead, calendar, thermal, terminal, bounds].astype(int)
    return set(indices[(indices >= 0) & (indices < len(dates))])


def evaluate_fold(site, spec, beta, frozen, folder):
    grids, rates, tables, count_fit, plans = frozen
    nominal = plans[PLAN_ARMS[NOMINAL]]
    dates = nominal.site.dates
    observed_grids, observed_rates, front, raw_index, archive_indices, table = attach_observed(site, nominal, count_fit)
    grids.update(observed_grids)
    rates.update(observed_rates)
    rates[FRONT] = rates[NOMINAL]
    for arm in (FRONT, ORACLE):
        tables[arm] = rows_for(grids[arm], table, rates[arm], arm, spec.launch_date)
        tables[arm]["nominal_progress"] = nominal.table.panel_progress
    packet, dropped = score_packet(site, spec.edges)
    eligible = (raw_index >= 0) & packet.eligible[np.maximum(0, raw_index)]
    observed_front = np.isfinite(front).all(axis=(1, 2))
    truth = observed_counts(packet)[np.maximum(0, raw_index)]
    observed_xy = front[:, :, 0].mean(axis=1)
    matched = eligible & observed_front
    for arm, daily in tables.items():
        daily["observed_count"] = np.where(eligible, truth, np.nan)
        daily["score_eligible"] = eligible
        daily["match_observed_front"] = matched
        daily["actual_front_x_m"] = observed_xy
        daily["actual_full_advance"] = np.isfinite(grids[ORACLE].site.advance).all(axis=1)
        daily["front_abs_error_m"] = (daily.planned_front_x_m - observed_xy).abs()
        if arm in (FRONT, ORACLE):
            daily.loc[~matched, ["observed_count", "expected_count", "prob_any_cd", "hurdle_prob_any", "hurdle_expected_count"]] = np.nan
        mu = daily.expected_count.to_numpy()
        positive = truth > 0
        if arm == MIX:
            components = [np.log(weight) - poisson_nll(np.asarray(rates[key]["mean"]), truth)
                          for key, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True)]
            nll = -logsumexp(components, axis=0)
            hurdle_components = [np.log(weight) - log_loss(rates[key]["any"], positive)
                                 - np.where(positive, poisson_nll(rates[key]["tail"], (truth - 1).clip(min=0)), 0)
                                 for key, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True)]
            hurdle_nll = -logsumexp(hurdle_components, axis=0)
        else:
            nll = poisson_nll(mu, truth)
            hurdle_nll = log_loss(rates[arm]["any"], positive) + np.where(positive, poisson_nll(rates[arm]["tail"], (truth - 1).clip(min=0)), 0)
        mask = matched if arm in (FRONT, ORACLE) else eligible
        daily["count_nll_exact"] = np.where(mask, nll, np.nan)
        daily["hurdle_count_nll_exact"] = np.where(mask, hurdle_nll, np.nan)
        daily["any_brier_exact"] = np.where(mask, (daily.prob_any_cd - positive) ** 2, np.nan)
        daily["hurdle_any_brier"] = np.where(mask, (daily.hurdle_prob_any - positive) ** 2, np.nan)
    evaluator = Evaluator(folder, spec.threshold_j)
    examples = case_indices(dates, nominal.schedule, plans[PLAN_ARMS[STOP]].schedule, eligible, archive_indices)
    cases = folder / "cases"
    cases.mkdir(exist_ok=True)
    # Cumulative expected event intensity is valid by linearity of expectation; no assumptions about inter-day independence.
    horizon_limits = (30, 90, 180, 365)
    totals = {arm: np.zeros((len(horizon_limits), *grids[NOMINAL].area.shape), np.float64) for arm in PLAN_MODELS}
    static_mass = grids[STATIC].mass(beta, 0)
    for index in sorted(set(np.flatnonzero(eligible | nominal.schedule.target_day.between(0, 364).to_numpy())) | examples):
        fields = {STATIC: static_mass, **{arm: grids[arm].mass(beta, index) for arm in PLAN_ARMS}}
        fields[MIX] = mixed_mass(fields, [rates[arm]["mean"][index] for arm in PLAN_ARMS])
        if matched[index]:
            fields.update({arm: grids[arm].mass(beta, index) for arm in (FRONT, ORACLE)})
        for arm, mass in fields.items():
            mu = float(tables[arm].expected_count.iat[index])
            if eligible[index] and arm in PLAN_MODELS:
                evaluator.score(packet, raw_index[index], arm, mass, mu, cohort="all_eligible")
            if matched[index]:
                evaluator.score(packet, raw_index[index], arm, mass, mu, cohort="matched_front")
            if arm in totals:
                for h, limit in enumerate(horizon_limits):
                    if 0 <= nominal.schedule.target_day.iat[index] < limit:
                        totals[arm][h] += mu * mass
        if index in examples:
            score_case(cases, index, packet, raw_index[index], front, tables, grids, rates, fields)
    result = evaluator.finish(reference=NOMINAL)
    pd.concat(tables.values(), ignore_index=True).to_csv(folder / "forecast_daily.csv", index=False)
    with np.load(folder / "frozen_forecast.npz", allow_pickle=False) as frozen_archive:
        expected_dates = frozen_archive["dates"]
    assert np.array_equal(expected_dates, dates)
    np.savez_compressed(folder / "cumulative_expected_count.npz", horizon_days=np.asarray(horizon_limits),
                        x_edges=spec.edges[0], y_edges=spec.edges[1], **{arm: value.astype(np.float32) for arm, value in totals.items()})
    return result, {"eligible_days": int(eligible.sum()), "matched_front_days": int(matched.sum()),
                    "events_in_engineering_grid": int(truth[eligible].sum()), "eligible_events_outside_new_grid": dropped,
                    "case_dates": dates[sorted(examples)].tolist()}


def masks_for(sites, spec, protocol):
    return {name: site.eligible & (site.dates < spec.strict_before) if protocol == "strict_forward" else site.eligible.copy()
            for name, site in sites.items() if name != spec.name}


def fit_and_replay(sites, protocol, name, spec, folder):
    all_masks = masks_for(sites, spec, protocol)
    masks = {key: mask for key, mask in all_masks.items() if mask.any()}
    if not masks:
        return None, {"site": name, "initial_date": spec.launch_date, "exclusive_cutoff": spec.strict_before,
                      "status": "no_eligible_earlier_source"}
    donors = [sites[key] for key in masks]
    grids = {site.name: SpatialGrid(site) for site in donors}
    source_tables = {site.name: scenario_table(site) for site in donors}
    beta, shape = source_shape(SimpleNamespace(donors=tuple(masks), train_masks=masks, target=name), grids)
    frozen = freeze_forecasts(spec, donors, masks, source_tables, beta, folder)
    rates_manifest, plans = frozen[-2:]
    metadata = {"site": name, "protocol": protocol, "threshold_j": spec.threshold_j, "launch_anchor": spec.launch_date,
                "strict_evidence": spec.strict_evidence, "exclusive_cutoff": spec.strict_before if protocol == "strict_forward" else None,
                "launch_clock_note": spec.launch_evidence, "geometry": spec.geometry.provenance, "shape_fit": shape,
                "count_fit": rates_manifest.audit, "scenario_weights": dict(zip(PLAN_ARMS, MIX_WEIGHTS.tolist(), strict=True)),
                "sources": {site.name: {"days": int(masks[site.name].sum()), "first": str(site.dates[masks[site.name]][0]),
                                        "last": str(site.dates[masks[site.name]][-1])} for site in donors},
                "planned_scenarios": {key: {"pace_m_day": plan.rate_m_day, "finish": plan.finish_date}
                                      for key, plan in plans.items()},
                "shape_conditioning": "Frozen static engineering geometry. Planned D−2 advance or held-out measured D−2 front in evaluation-only references. Targets enter scoring and overlays; no simulated or measured target seismicity in any predictor.",
                "mixture_scoring": "Evaluator count scores for the mixture use its matched-mean Poisson. forecast_daily has the exact component mixture NLL and occurrence Brier. Location mass is normalized mixture expected intensity.",
                "score_scope": "Available archive, with no validation of unknown days, counterfactual seismicity, future strata or full-course field probabilities."}
    (folder / "freeze_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result, diagnostics = evaluate_fold(sites[name], spec, beta, frozen, folder)
    (folder / "replay_manifest.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    return result, {"site": name, "status": "scored", **diagnostics}


def export_day(archive, date, destination):
    """Recreate a fixed-plan daily probability field without initializing any observed workface catalogue."""
    with np.load(archive, allow_pickle=False) as data:
        selected = np.flatnonzero(data["dates"] == date)
        if len(selected) != 1:
            raise ValueError(f"Requested date {date} outside the frozen simulation calendar")
        row = int(selected[0])
        overlays = {key: data[key] for key in ("outline_segments", "road_segments", "fault_segments", "goaf_segments")}
        site = SimpleNamespace(name=str(data["site"]), dates=data["dates"][row:row + 1],
                               panel_bounds=tuple(data["panel_bounds"]), edges=(data["x_edges"], data["y_edges"]))
        geometry = Geometry(data["static_raster"], (), {}, overlays)
        beta = data["beta"]
        fields, means = {}, {}
        payload = {"site": data["site"], "date": np.asarray(date), "threshold_j": data["threshold_j"],
                   "x_edges": site.edges[0], "y_edges": site.edges[1], **overlays}
        for arm in (STATIC, *PLAN_ARMS):
            ends = data[f"{arm}_ends"][row:row + 1]
            advance = data[f"{arm}_advance"][row:row + 1]
            grid = ForecastGrid(state_packet(site, ends, advance), ends, geometry)
            mass = grid.mass(beta, 0)
            mu, p, nu = (float(data[f"{arm}_{key}"][row]) for key in ("mean", "any", "tail"))
            fields[arm], means[arm] = mass, mu
            payload.update({f"{arm}_xy": mass, f"{arm}_expected_count": np.asarray(mu),
                            f"{arm}_front_segments": ends, f"{arm}_prob_any_xy": -np.expm1(-mu * mass),
                            f"{arm}_hurdle_prob_any_xy": hurdle_cell_probability(p, nu, mass)})
        payload.update({f"{MIX}_xy": mixed_mass(fields, [means[arm] for arm in PLAN_ARMS]),
                        f"{MIX}_expected_count": np.asarray(sum(weight * means[arm] for arm, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True)))})
        for quantity in ("prob_any_xy", "hurdle_prob_any_xy"):
            payload[f"{MIX}_{quantity}"] = sum(weight * payload[f"{arm}_{quantity}"]
                                                for arm, weight in zip(PLAN_ARMS, MIX_WEIGHTS, strict=True))
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **payload)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--target", nargs="+", choices=("6306", "1208", "7303", "7304"))
    parser.add_argument("--protocol", nargs="+", choices=("whole_face", "strict_forward"), default=("whole_face", "strict_forward"))
    parser.add_argument("--export-archive", type=Path)
    parser.add_argument("--export-date")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.export_archive:
        if not args.export_date or args.destination is None:
            parser.error("--export-date and --destination are required with --export-archive")
        export_day(args.export_archive, args.export_date, args.destination)
        return
    sites = load_all()
    for protocol in args.protocol:
        support = []
        for name in args.target or sites:
            spec = make_target_spec(sites[name])
            print(f"{protocol} {name} started; nominal launch {spec.launch_date}", flush=True)
            _, record = fit_and_replay(sites, protocol, name, spec, args.output / protocol / name)
            print(f"{protocol} {name} {record['status']}", flush=True)
            support.append(record)
        scope = args.output / protocol
        scope.mkdir(parents=True, exist_ok=True)
        summary_path = scope / "support.csv"
        current = pd.DataFrame(support).drop(columns="case_dates", errors="ignore")
        if summary_path.is_file():
            previous = pd.read_csv(summary_path, dtype={"site": str})
            current = pd.concat([previous, current], ignore_index=True).drop_duplicates("site", keep="last")
        current.sort_values("site").to_csv(summary_path, index=False)
        summaries = [pd.read_csv(path, dtype={"site": str}) for path in sorted(scope.glob("*/summary.csv"))]
        if summaries:
            pd.concat(summaries, ignore_index=True).to_csv(scope / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
