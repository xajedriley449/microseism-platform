"""A missing-aware log-linear point-process shape for four held-out workfaces."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_combination import (Design, HPD_LEVELS, QUADRATURE_STRIDE, calibration,
                             load_all)
from evaluate import Evaluator
from fixed_protocol import threshold_for
from geometry_data import CHANNELS, REPORT_LAG_DAYS
from report_plots import morphology
from run_loo import CASES
from two_window_design import window_covariates


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "engineering_scenarios" / "additive"
MODEL = "loglinear_additive"
FLOOR = .025
BASE_RIDGE = .008
CONTEXT_RIDGE = .035
FEATURES = (
    "panel_x", "panel_x_square", "panel_y", "panel_y_square", "inside_panel", "cross_track_overrun",
    "near_road", "road_layer_available_times_inside_panel",
    "near_fault", "fault_layer_available_times_inside_panel",
    "near_goaf", "goaf_layer_available_times_inside_panel",
    "ahead_distance", "behind_distance", "near_finite_front", "near_front_tip", "front_available_times_inside_panel",
    "progress_times_near_front", "progress_times_ahead_distance", "progress_times_behind_distance",
    "early_rate_times_near_front", "early_rate_times_behind_distance",
    "late_rate_times_near_front", "late_rate_times_ahead_distance",
    "missing_early_rate_times_near_front", "missing_late_rate_times_near_front",
)


class SpatialGrid(Design):
    """Build fields only from the issue-available engineering state and cell geometry."""

    def __init__(self, site):
        super().__init__(site)
        self.initialize_window_features(site)

    def initialize_window_features(self, site):
        windows = window_covariates(site)
        # The recent window can be known independently of the earlier window.
        recent_sum = np.asarray(site.advance[:, 1])
        recent = np.where(np.isfinite(recent_sum) & (recent_sum >= 0), recent_sum / 3, np.nan)
        self.has_window = np.isfinite(np.column_stack((windows.early_rate_m_day, recent)))
        self.window_rates = np.column_stack((windows.early_rate_m_day, recent))
        speed = np.where(self.has_window, self.window_rates, 0.)
        self.rate_scale = np.clip(np.log1p(speed) / np.log(3.), 0, 2.5)
        self.front_known = np.isfinite(self.ends).all(axis=(1, 2))
        self.channels = {name: index for index, name in enumerate(CHANNELS)}

    def spatial_features(self, day, selection, window_rates=None):
        x, y = np.broadcast_arrays(self.centers[0][selection[0]], self.centers[1][selection[1]])
        left, right, low, high = self.site.panel_bounds
        panel_x = (2 * (x - left) / (right - left) - 1).clip(-2, 2)
        panel_y = ((2 * y - low - high) / (high - low)).clip(-3, 3)
        raster = self.geometry.raster(self.dates[day])
        inside = raster[self.channels["panel_inside"]][selection]
        feature = [panel_x, panel_x**2, panel_y, panel_y**2, inside, np.maximum(np.abs(panel_y) - 1, 0)]
        for layer in ("road", "fault", "goaf"):
            known = raster[self.channels[f"{layer}_available"]][selection]
            near = known * np.square(1 - raster[self.channels[f"{layer}_distance"]][selection])
            feature.extend((near, known * inside))
        front_seen = self.front_known[day]
        if front_seen:
            start, end = self.ends[day]
            vector = end - start
            length = np.linalg.norm(vector)
            if length <= 1e-6:
                raise ValueError(f"Degenerate registered front on {self.site.name} {self.dates[day]}")
            normal = np.array([vector[1], -vector[0]]) / length
            normal = normal if normal[0] >= 0 else -normal
            dx, dy = x - start[0], y - start[1]
            signed = dx * normal[0] + dy * normal[1]
            fraction = np.clip((dx * vector[0] + dy * vector[1]) / length**2, 0., 1.)
            distance = np.hypot(dx - fraction * vector[0], dy - fraction * vector[1])
            ahead, behind = (np.clip(signed / 300, 0, 4), np.clip(-signed / 300, 0, 4))
            nearby = np.exp(-distance / 120)
            tip_distance = np.minimum(np.hypot(dx, dy), np.hypot(x - end[0], y - end[1]))
            tip = np.exp(-tip_distance / 55)
            progress = 2 * self.progress[day] - 1
        else:
            ahead = behind = nearby = tip = np.zeros_like(x)
            progress = 0.
        if window_rates is None:
            early, late = self.rate_scale[day]
            has_early, has_late = self.has_window[day]
        else:
            rates = np.asarray(window_rates, dtype=float)
            if rates.shape != (2,) or np.isinf(rates).any() or (rates < 0).any():
                raise ValueError("Pass exactly two nonnegative rates, or NaN for an unavailable rate")
            has_early, has_late = np.isfinite(rates)
            early, late = np.clip(np.log1p(np.nan_to_num(rates, nan=0.)) / np.log(3.), 0, 2.5)
        feature.extend((ahead, behind, nearby, tip, inside * front_seen,
                        progress * nearby, progress * ahead, progress * behind,
                        early * nearby, early * behind, late * nearby, late * ahead,
                        nearby * (not has_early), nearby * (not has_late)))
        return np.stack(feature, axis=-1).reshape(x.size, len(FEATURES)).astype(np.float32)

    def mass(self, beta, day, window_rates=None):
        linear = self.spatial_features(day, self.full_index, window_rates=window_rates) @ beta.astype(np.float32) + self.log_area
        mass = np.exp(linear - logsumexp(linear)).reshape(self.area.shape)
        return ((1 - FLOOR) * mass + FLOOR * self.area / self.area.sum()).astype(np.float32)


class DonorBatch:
    """A deterministic integration grid and exact native-cell features at training events."""

    def __init__(self, grid, kept):
        positive = np.flatnonzero(kept & (grid.tallies > 0))
        self.counts = grid.tallies[positive]
        self.quad = np.empty((len(positive), len(grid.qlog_area), len(FEATURES)), dtype=np.float32)
        sources = []
        for index, day in enumerate(positive):
            self.quad[index] = grid.spatial_features(day, grid.qindex)
            cells = grid.event_cells[grid.event_day == day]
            sources.append(grid.spatial_features(day, tuple(cells.T)))
        self.events = np.concatenate(sources) if sources else np.empty((0, len(FEATURES)), dtype=np.float32)
        self.event_rows = np.repeat(np.arange(len(positive)), self.counts)
        self.area = grid.qlog_area
        self.background_log_density = np.log(FLOOR / grid.area.sum())


def fit(donors):
    batches = [DonorBatch(grid, grid.site.eligible) for grid in donors]
    events = sum(int(batch.counts.sum()) for batch in batches)
    if not events:
        raise ValueError("No primary event records on the source workfaces")
    penalties = np.full(len(FEATURES), BASE_RIDGE)
    penalties[17:] = CONTEXT_RIDGE

    def objective(beta):
        loss = 0.
        gradient = np.zeros(len(beta))
        weights = beta.astype(np.float32)
        for batch in batches:
            if not len(batch.counts):
                continue
            linear = batch.quad @ weights + batch.area[None]
            normalizer = logsumexp(linear, axis=1)
            event_log_density = np.log1p(-FLOOR) + batch.events @ weights - normalizer[batch.event_rows]
            mixture = np.logaddexp(event_log_density, batch.background_log_density)
            responsibility = np.exp(event_log_density - mixture)
            effective = np.bincount(batch.event_rows, weights=responsibility, minlength=len(batch.counts))
            probabilities = effective[:, None] * np.exp(linear - normalizer[:, None])
            loss -= float(mixture.sum(dtype=np.float64))
            gradient += np.einsum("nk,nkd->d", probabilities.astype(np.float32), batch.quad, dtype=np.float32) - responsibility @ batch.events
        return loss / events + .5 * (penalties @ beta**2), gradient / events + penalties * beta

    result = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B",
                      options={"ftol": 2e-7, "gtol": 2e-4, "maxiter": 125})
    gradient = float(np.linalg.norm(result.jac, ord=np.inf))
    if not result.success and gradient > .003:
        raise RuntimeError(f"Spatial optimization failed: {result.message} ({gradient:g})")
    return result.x, {"source_events": events, "training_objective": float(result.fun),
                      "iterations": int(result.nit), "gradient_infinity_norm": gradient}


def case_days(target, table):
    from engineering_scenarios import SCENARIO_STATES, pick_case_days

    eligible = np.flatnonzero(target.site.eligible)
    quartiles = eligible[np.rint(np.array([.25, .5, .75]) * (len(eligible) - 1)).astype(int)]
    fixed = np.flatnonzero((target.dates == CASES[target.site.name]) & target.site.eligible)
    first_event = eligible[target.tallies[eligible] > 0][:1]
    families = ("front_age_state", "stage_state", "window_state", "operations_state", "fault_state", "goaf_state")
    scenario_examples = [day for family in families for state in SCENARIO_STATES[family]
                         for day in pick_case_days(table, family, state)]
    return np.unique(np.r_[quartiles, fixed, first_event, scenario_examples]).astype(int)


def source_details(grids):
    result = {}
    for grid in grids:
        site = grid.site
        days = np.flatnonzero(site.eligible)
        available = {layer: sum(bool(grid.geometry.raster(grid.dates[day])[grid.channels[f"{layer}_available"], 0, 0])
                                for day in days) for layer in ("road", "fault", "goaf")}
        result[site.name] = {"threshold_j": threshold_for(site), "days": len(days),
                             "events": int(grid.tallies[days].sum()), "first": grid.dates[days[0]], "last": grid.dates[days[-1]],
                             "front_known_days": int(grid.front_known[days].sum()),
                             "prior_window_known_days": int(grid.has_window[days, 0].sum()),
                             "recent_window_known_days": int(grid.has_window[days, 1].sum()),
                             "geometry_map_known_days": available, "geometry_provenance": grid.geometry.provenance}
    return result


def save_shape(output, target, donors):
    output.mkdir(parents=True, exist_ok=True)
    beta, fit_stats = fit(donors)
    shape = {"target": target.site.name, "threshold_j": threshold_for(target.site), "donors": source_details(donors),
             "shape_features": FEATURES, "coefficients": beta.tolist(), "regularization_main": BASE_RIDGE,
             "regularization_temporal_context": CONTEXT_RIDGE, "background_uniform_mass": FLOOR,
             "training_quadrature_5m_cells_per_axis": QUADRATURE_STRIDE, "fit": fit_stats}
    (output / "shape_fit.json").write_text(json.dumps(shape, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Fit spatial shape with {fit_stats['source_events']} source events | held out {target.site.name}", flush=True)
    return shape


def run(output, target, donors, tables, shape):
    from scenario_rate import forecast_rates

    output.mkdir(parents=True, exist_ok=True)
    examples = set(case_days(target, tables[target.site.name]))
    (output / "cases").mkdir(exist_ok=True)
    beta = np.asarray(shape["coefficients"])
    rates = forecast_rates(target.site, [grid.site for grid in donors], tables=tables)
    expected = rates.expected
    days = np.flatnonzero(target.site.eligible)
    samples = set(days[np.rint(np.linspace(0, len(days) - 1, 25)).astype(int)])
    evaluator = Evaluator(output, threshold_for(target.site))
    shapes, calibration_days = [], []
    fields = np.lib.format.open_memmap(output / f"daily_{MODEL}.npy", mode="w+", dtype=np.float32,
                                      shape=(len(days), *target.area.shape))
    for index, day in enumerate(days):
        mass = target.mass(beta, day)
        fields[index] = mass
        mu = float(expected[day])
        evaluator.score(target.site, day, MODEL, mass, mu)
        observed = target.event_cells[target.event_day == day]
        covered = calibration(observed, mass, target.area)
        calibration_days.append({"site": target.site.name, "date": target.dates[day], "model": MODEL,
                                 "events": len(observed), **{f"hpd_{int(level * 100)}_covered": count
                                                             for level, count in zip(HPD_LEVELS, covered, strict=True)}})
        if day in samples or day in examples:
            shapes.append({"site": target.site.name, "date": target.dates[day], "model": MODEL,
                           "season_sample": day in samples, **morphology(mass, *target.site.edges)})
        if day in examples:
            record = target.case(day, "progress")
            app_date = target.geometry.dated_available_from
            cutoff = np.datetime64(target.dates[day], "D") - np.timedelta64(REPORT_LAG_DAYS, "D")
            use_dated = app_date and cutoff >= np.datetime64(app_date, "D")
            for key in ("outline_segments", "road_segments", "goaf_segments"):
                selected = f"dated_{key}" if use_dated and f"dated_{key}" in target.geometry.overlays else key
                record[key] = target.geometry.overlays[selected]
            record.update({"experiment": np.asarray("engineering_scenarios"), "model": np.asarray(MODEL),
                           "prior_rate_m_day": np.asarray(target.window_rates[day, 0]),
                           "recent_rate_m_day": np.asarray(target.window_rates[day, 1]),
                           f"{MODEL}_xy": mass, f"{MODEL}_expected_count": np.asarray(mu),
                           f"{MODEL}_prob_any_xy": -np.expm1(-mu * mass)})
            np.savez_compressed(output / "cases" / f"{target.dates[day]}.npz", **record)
    fields.flush()
    del fields
    np.savez_compressed(output / "daily_index.npz", dates=target.dates[days].astype(str), x_edges=target.site.edges[0],
                        y_edges=target.site.edges[1], threshold_j=np.asarray(threshold_for(target.site)), expected_count=expected[days])
    summary = evaluator.finish(reference=MODEL)
    pd.DataFrame(shapes).to_csv(output / "morphology_sample.csv", index=False)
    pd.DataFrame(calibration_days).to_csv(output / "daily_calibration.csv", index=False)
    (output / "fits.json").write_text(json.dumps({**shape, "donors": source_details(donors),
        "target_scope": source_details([target])[target.site.name],
        "count_model": rates.manifest, "input_policy": "Issue-dated engineering geometry and D−2 lagged windows only. Training events enter the source likelihood. No prior events or predicted event sequences are fed to the target.",
        "split_policy": "Whole-face leave-out. The outer target is excluded from both count and shape training, regardless of calendar dates.",
        "cases": target.dates[sorted(examples)].tolist()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Held out {target.site.name}: {len(days)} scored daily fields, {int(target.tallies[days].sum())} events.", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--targets", nargs="+", choices=("6306", "1208", "7303", "7304"), default=("6306", "1208", "7303", "7304"))
    parser.add_argument("--fit-only", action="store_true", help="Build the source-only spatial checkpoints")
    parser.add_argument("--reuse-shape", action="store_true", help="Reuse the per-fold source-only spatial checkpoints")
    args = parser.parse_args()
    packets = {name: SpatialGrid(site) for name, site in load_all().items()}
    if not args.fit_only:
        from engineering_scenarios import scenario_table
        tables = {name: scenario_table(grid.site) for name, grid in packets.items()}
    summaries = []
    for name in args.targets:
        target, output = packets[name], args.output / name
        donors = [grid for other, grid in packets.items() if other != name]
        shape = (json.loads((output / "shape_fit.json").read_text(encoding="utf-8")) if args.reuse_shape
                 else save_shape(output, target, donors))
        if not args.fit_only:
            summaries.append(run(output, target, donors, tables, shape))
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
