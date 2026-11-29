"""Frozen-donor engineering forecasts with optional, issue-cutoff catalogue history."""

from argparse import ArgumentParser
from copy import copy
from functools import cached_property
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_engineering_additive import FLOOR, QUADRATURE_STRIDE, SpatialGrid, fit, load_all
from engineering_scenarios import scenario_table
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator, compare
from fixed_protocol import threshold_for
from report_plots import morphology
from run_combination import HPD_LEVELS, calibration
from run_loo import CASES
from scenario_rate import forecast_rates, poisson_nll, rate_options, scenario_columns, train_rates
from temporal_design import MIN_AB_J, event_history, history_indices, history_table, pick_case_days, strict_plans, whole_face_plans


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "temporal_increment" / "history"
WINDOWS = (slice(0, 4), slice(4, 7))
SHAPE_GROUPS = {"history_low": (0, 2), "history_primary": (1, 3), "history_shape": (0, 1, 2, 3)}
SIGMA_M = 65.
SHAPE_RIDGE = .025
COUNT_RIDGE = .075
COEFFICIENT_LIMIT = 2.5
ARMS = ("engineering_shape", "history_low", "history_primary", "history_shape", "history_rate", "history_all")


class HistoryGrid(SpatialGrid):
    """Coarse native-space kernels for each actual, known prior catalogue day."""

    def __init__(self, site):
        super().__init__(site)
        self.history = np.asarray(event_history(site), dtype=np.float64)
        self.antecedent = np.asarray(history_indices(site), dtype=int)
        if self.history.shape != (len(site.dates), 7, 2) or self.antecedent.shape != self.history.shape[:2]:
            raise ValueError(f"Unexpected H7 data shape for {site.name}")
        self.known = np.isfinite(self.history)
        if np.any(self.known & (self.antecedent[..., None] < 0)) or np.any(self.history[self.known] < 0):
            raise ValueError(f"Invalid issue-cutoff catalogue history for {site.name}")
        dates = self.dates.astype("datetime64[D]")
        elapsed = (dates[:, None] - dates[self.antecedent.clip(min=0)]).astype(int)
        if np.any(self.known & ((elapsed < 2) | (elapsed > 8))[..., None]):
            raise ValueError(f"History extends beyond D−8 through D−2 on {site.name}")
        self.qcenters = tuple(axis[index.ravel()] for axis, index in zip(self.centers, self.qindex, strict=True))
        self.qshape = tuple(len(axis) for axis in self.qcenters)
        self.q_coordinates = tuple(np.interp(axis, coarse, np.arange(len(coarse)))
                                   for axis, coarse in zip(self.centers, self.qcenters, strict=True))
        self.kernels = {}
        self.ready = self.known.all(axis=(1, 2))
        self.any_known = self.known.any(axis=(1, 2))
        self.rate_inputs = self._rate_inputs()
        energy = self.site.event_energy
        cutoff = threshold_for(self.site)
        self.catalogue_groups = ((energy >= MIN_AB_J) & (energy < cutoff), energy >= cutoff)
        records = np.column_stack([np.bincount(self.site.event_day[group], minlength=len(self.dates))
                                   for group in self.catalogue_groups])
        np.testing.assert_array_equal(records[self.antecedent.clip(min=0)][self.known], self.history[self.known],
                                      err_msg=f"Catalogue spatial marks disagree with observable windows for {site.name}")

    def _rate_inputs(self):
        values = []
        for window in WINDOWS:
            history = self.history[:, window]
            known = np.isfinite(history).sum(axis=1)
            rates = np.nansum(history, axis=1) / np.maximum(known, 1)
            values.extend((np.log1p(rates).clip(0, 3), known / history.shape[1]))
        return np.column_stack(values)

    def _kernel(self, day, band):
        key = (int(day), int(band))
        if key in self.kernels:
            return self.kernels[key]
        event_xy = self.site.event_xy[(self.site.event_day == day) & self.catalogue_groups[band]]
        hist = np.zeros(self.qshape, dtype=np.float32)
        if len(event_xy):
            offsets = [np.interp(values, axis, np.arange(len(axis)))
                       for values, axis in zip(event_xy.T, self.qcenters, strict=True)]
            base = np.floor(offsets).astype(int)
            fraction = offsets - base
            for x_shift, y_shift in ((0, 0), (0, 1), (1, 0), (1, 1)):
                x = np.minimum(base[0] + x_shift, self.qshape[0] - 1)
                y = np.minimum(base[1] + y_shift, self.qshape[1] - 1)
                wx = fraction[0] if x_shift else 1 - fraction[0]
                wy = fraction[1] if y_shift else 1 - fraction[1]
                np.add.at(hist, (x, y), wx * wy)
            pitch = np.array([np.median(np.diff(axis)) for axis in self.qcenters])
            sigma = SIGMA_M / pitch
            hist = gaussian_filter(hist, sigma=sigma, mode="constant") * (2 * np.pi * sigma.prod())
        self.kernels[key] = hist
        return hist

    def history_features(self, day):
        columns = []
        for window in WINDOWS:
            for band in (0, 1):
                known = self.known[day, window, band]
                history = self.antecedent[day, window][known]
                if len(history):
                    density = sum(self._kernel(past, band) for past in history) / len(history)
                    columns.append(np.log1p(density).clip(0, 3))
                else:
                    columns.append(np.zeros(self.qshape, dtype=np.float32))
        return np.stack(columns, axis=-1)

    def event_features(self, features, cells):
        x, y = cells.T
        coordinates = np.array([self.q_coordinates[0][x], self.q_coordinates[1][y]])
        return np.column_stack([map_coordinates(column, coordinates, order=1, prefilter=False)
                                for column in np.moveaxis(features, -1, 0)])

    @cached_property
    def fine_coordinates(self):
        return np.meshgrid(*self.q_coordinates, indexing="ij")

    def adjust_field(self, base, features, coefficients, columns):
        correction = features[..., columns] @ coefficients.astype(np.float32)
        if not np.any(correction):
            return base
        delta = map_coordinates(correction, self.fine_coordinates, order=1, prefilter=False)
        adjusted = base.astype(np.float64) * np.exp(delta - delta.max())
        return (adjusted / adjusted.sum()).astype(np.float32)

    def past_observations(self, day):
        result = {}
        for band, name in enumerate(("low", "primary")):
            observed = self.antecedent[day, self.known[day, :, band]]
            keep = np.isin(self.site.event_day, observed) & self.catalogue_groups[band]
            result[f"past_{name}_xy"] = self.site.event_xy[keep]
            result[f"past_{name}_dates"] = self.dates[self.site.event_day[keep]].astype(str)
        return result


class SpatialBatch:
    def __init__(self, grid, mask, engineering_beta):
        days = np.flatnonzero(mask & grid.any_known & (grid.tallies > 0))
        self.counts = grid.tallies[days]
        self.design = np.empty((len(days), len(grid.qlog_area), 4), dtype=np.float32)
        self.log_base = np.empty((len(days), len(grid.qlog_area)), dtype=np.float32)
        events = np.zeros(4, dtype=np.float64)
        uniform = np.exp(grid.qlog_area.astype(float)) / grid.area.sum()
        for index, day in enumerate(days):
            features = grid.history_features(day)
            self.design[index] = features.reshape(-1, 4)
            base = grid.spatial_features(day, grid.qindex) @ engineering_beta.astype(np.float32) + grid.qlog_area
            prior = np.exp(base - logsumexp(base))
            self.log_base[index] = np.log((1 - FLOOR) * prior + FLOOR * uniform)
            rows = grid.event_cells[grid.event_day == day]
            events += grid.event_features(features, rows).sum(axis=0, dtype=np.float64)
        self.events = events


def fit_shape(donors, masks, beta):
    batches = [SpatialBatch(grid, masks[grid.site.name], beta) for grid in donors]
    total = sum(int(batch.counts.sum()) for batch in batches)
    if total == 0:
        raise ValueError("No source-only history windows overlap scored target events in training")
    fits = {}
    for name, columns in SHAPE_GROUPS.items():
        blocks = [(batch.design[:, :, columns].astype(np.float64), batch.log_base.astype(np.float64), batch.counts,
                   batch.events[list(columns)])
                  for batch in batches if len(batch.counts)]

        def objective(coefficients):
            loss = 0.
            gradient = np.zeros(len(columns))
            for design, baseline, counts, events in blocks:
                linear = baseline + design @ coefficients
                normalizer = logsumexp(linear, axis=1)
                probabilities = np.exp(linear - normalizer[:, None]) * counts[:, None]
                loss += counts @ normalizer - events @ coefficients
                gradient += np.einsum("nk,nkd->d", probabilities, design) - events
            return loss / total + .5 * SHAPE_RIDGE * (coefficients @ coefficients), gradient / total + SHAPE_RIDGE * coefficients

        solved = minimize(objective, np.zeros(len(columns)), jac=True, method="L-BFGS-B",
                          bounds=[(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)] * len(columns),
                          options={"ftol": 1e-9, "gtol": 5e-5, "maxls": 40})
        if not solved.success:
            raise RuntimeError(f"Source-only spatial history fit failed for {name}: {solved.message}")
        fits[name] = solved.x
    return fits, total


def fit_rate_residual(features, counts, base_mu):
    def objective(beta):
        residual = features @ beta
        expected = base_mu * np.exp(residual)
        return ((expected - counts * residual).mean() + .5 * COUNT_RIDGE * (beta @ beta),
                features.T @ (expected - counts) / len(counts) + COUNT_RIDGE * beta)

    solved = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                      bounds=[(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)] * features.shape[1], options={"ftol": 1e-11})
    if not solved.success:
        raise RuntimeError(f"Source-only history rate fit failed: {solved.message}")
    return solved.x


def rate_inputs(donors, masks, tables):
    engineering_x = [scenario_columns(tables[grid.site.name])[masks[grid.site.name]] for grid in donors]
    history_x = [grid.rate_inputs[masks[grid.site.name]] for grid in donors]
    observed = [grid.tallies[masks[grid.site.name]] for grid in donors]
    return tuple(map(np.concatenate, (engineering_x, history_x, observed)))


def fit_rate(donors, target, masks, tables):
    values, features, counts = rate_inputs(donors, masks, tables)
    engineering = train_rates(values, counts)
    base_mu = rate_options(engineering, values)["engineering"]
    pure_target = rate_options(engineering, scenario_columns(tables[target.site.name]))["engineering"]
    residual = fit_rate_residual(features, counts, base_mu)
    updated = pure_target * np.exp(target.rate_inputs @ residual)
    return pure_target, updated, residual, engineering


def count_robustness(plan, grids, tables):
    target = grids[plan.target]
    donors = [grids[name] for name in plan.donors]
    values, past, counts = rate_inputs(donors, plan.train_masks, tables)
    if len(donors) == 1:
        variant = "single_donor_pooled_constant"
        pooled = max(float(counts.mean()), .01)
        source_expected = np.full(len(counts), pooled)
        expected = np.full(len(target.dates), pooled)
    else:
        fit_sites = [fixed_training_grid(grid, plan.train_masks[grid.site.name]).site for grid in donors]
        selected = forecast_rates(target.site, fit_sites, tables=tables)
        variant = selected.manifest["chosen_variant"]
        expected = selected.expected
        source_fit = train_rates(values, counts)
        source_expected = rate_options(source_fit, values)[variant]
    weights = fit_rate_residual(past, counts, source_expected)
    with_history = expected * np.exp(target.rate_inputs @ weights)
    assert np.array_equal(expected[~target.any_known], with_history[~target.any_known])
    rows = []
    for cohort, mask in (("all_eligible", plan.target_mask), ("h7_full", plan.target_mask & target.ready)):
        dates = target.dates[mask].astype("datetime64[D]")
        observed = target.tallies[mask]
        before, after = expected[mask], with_history[mask]
        blocks = ((dates - dates[0]).astype(int) // BLOCK_LENGTH)
        block_count = int(blocks[-1]) + 1
        sample = np.random.default_rng(BOOTSTRAP_SEED).integers(block_count, size=(BOOTSTRAP_DRAWS, block_count))
        before_any, after_any = -np.expm1(-before), -np.expm1(-after)
        scores = {"count_nll": (poisson_nll(before, observed), poisson_nll(after, observed)),
                  "count_brier": ((before_any - (observed > 0))**2, (after_any - (observed > 0))**2)}
        for metric, (base, history) in scores.items():
            pairing = compare("engineering_count", "history_count", metric, pd.Series(base), pd.Series(history), blocks, sample)
            rows.append({"protocol": plan.protocol, "site": plan.target, "cohort": cohort, "variant": variant,
                         "threshold_j": threshold_for(plan.target), "test_days": len(dates), "events": int(observed.sum()),
                         "total_expected_engineering": before.sum(), "total_expected_history": after.sum(),
                         "engineering_score": base.mean(), "history_score": history.mean(), **pairing})
    return rows


def fixed_training_grid(grid, mask):
    copied = copy(grid)
    copied.site = SimpleNamespace(**{**vars(grid.site), "eligible": mask})
    return copied


def examples(target, days):
    support = days[target.ready[days]]
    references = np.flatnonzero((target.dates == CASES[target.site.name]) & np.isin(np.arange(len(target.dates)), days))
    quartiles = days[np.rint(np.array([.25, .50, .75]) * (len(days) - 1)).astype(int)]
    if len(support):
        chosen = support[np.rint(np.array([0., .5, 1.]) * (len(support) - 1)).astype(int)]
        observed = support[target.tallies[support] > 0][:1]
    else:
        chosen = observed = np.array([], dtype=int)
    design_cases = np.asarray(pick_case_days(history_table(target.site)), dtype=int)
    return set(np.r_[references, quartiles, chosen, observed, design_cases].tolist()).intersection(days)


def eligible_support(target, days):
    full = target.ready[days]
    partial = target.any_known[days] & ~full
    return {"all_eligible": days, "h7_full": days[full], "h7_partial": days[partial], "h7_none": days[~target.any_known[days]]}


def plot_packet(target, day):
    packet = target.case(day, "progress")
    packet.update(target.past_observations(day))
    packet.update({"history_dates": (np.datetime64(target.dates[day]) - np.arange(8, 1, -1) * np.timedelta64(1, "D")).astype(str),
                   "history_counts": target.history[day], "h7_full": np.asarray(target.ready[day]),
                   "h7_any": np.asarray(target.any_known[day])})
    return packet


def scoring(output, target, plan, beta, shape_fits, rate_base, rate_history):
    days = np.flatnonzero(plan.target_mask)
    cases = examples(target, days)
    case_folder = output / "cases"
    case_folder.mkdir(parents=True, exist_ok=True)
    cohorts = {name: set(days) for name, days in eligible_support(target, days).items() if len(days)}
    evaluators = {name: Evaluator(output / name, threshold_for(target.site)) for name in cohorts}
    shape_days = set(days[np.rint(np.linspace(0, len(days) - 1, 25)).astype(int)]) | cases
    calibration_rows, shape_rows = [], []
    for day in days:
        selected = [name for name, dates in cohorts.items() if day in dates]
        base = target.mass(beta, day)
        engineering_rate, history_rate = float(rate_base[day]), float(rate_history[day])
        location = {"engineering_shape": base, "history_rate": base}
        if target.any_known[day]:
            features = target.history_features(day)
            for arm, indices in SHAPE_GROUPS.items():
                location[arm] = target.adjust_field(base, features, shape_fits[arm], indices)
        else:
            location.update(dict.fromkeys(SHAPE_GROUPS, base))
            if history_rate != engineering_rate:
                raise AssertionError("Catalogue-rate residual must vanish when all history is unavailable")
        location["history_all"] = location["history_shape"]
        packet = plot_packet(target, day) if day in cases else None
        cells = target.event_cells[target.event_day == day]
        measured = {}
        for arm in ARMS:
            mass = location[arm]
            mu = history_rate if arm in ("history_rate", "history_all") else engineering_rate
            for cohort in selected:
                evaluators[cohort].score(target.site, day, arm, mass, mu, cohort=cohort)
            if id(mass) not in measured:
                measured[id(mass)] = calibration(cells, mass, target.area)
            row = {"date": target.dates[day], "model": arm, "events": len(cells),
                   **{f"hpd_{int(level * 100)}_covered": count for level, count in zip(HPD_LEVELS, measured[id(mass)], strict=True)}}
            calibration_rows.append({**row, "h7_full": bool(target.ready[day]), "h7_any": bool(target.any_known[day])})
            if day in shape_days:
                shape_rows.append({"site": target.site.name, "date": target.dates[day], "model": arm,
                                   "h7_full": bool(target.ready[day]), **morphology(mass, *target.site.edges)})
            if packet is not None:
                packet[f"{arm}_xy"] = mass
                packet[f"{arm}_expected_count"] = np.asarray(mu)
                packet[f"{arm}_prob_any_xy"] = -np.expm1(-mu * mass)
        if packet is not None:
            np.savez_compressed(case_folder / f"{target.dates[day]}.npz", **packet)
    summary = pd.concat([evaluator.finish(reference="engineering_shape") for evaluator in evaluators.values()], ignore_index=True)
    pd.DataFrame(shape_rows).to_csv(output / "morphology_sample.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(output / "daily_calibration.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    return summary


def export_masks(output, target, plan, donors):
    saved = []
    for role, grid, mask in [("source_train", grid, plan.train_masks[grid.site.name]) for grid in donors] + [("target_test", target, plan.target_mask)]:
        saved.append(pd.DataFrame({"role": role, "site": grid.site.name, "date": grid.dates[mask],
                                  "threshold_j": threshold_for(grid.site), "events": grid.tallies[mask],
                                  "h7_full": grid.ready[mask], "known_history_day_marks": grid.known[mask].sum(axis=(1, 2))}))
    pd.concat(saved, ignore_index=True).to_csv(output / "issue_masks.csv", index=False)


def run(output, plan, grids, tables):
    output.mkdir(parents=True, exist_ok=True)
    target, donors = grids[plan.target], [grids[name] for name in plan.donors]
    donors_for_shape = [fixed_training_grid(grid, plan.train_masks[grid.site.name]) for grid in donors]
    beta, spatial_summary = fit(donors_for_shape)
    shape_fits, usable_events = fit_shape(donors, plan.train_masks, beta)
    rate_base, rate_history, rate_history_beta, rate_engineering = fit_rate(donors, target, plan.train_masks, tables)
    summary = scoring(output, target, plan, beta, shape_fits, rate_base, rate_history)
    export_masks(output, target, plan, donors)
    metadata = {"target": plan.target, "threshold_j": threshold_for(plan.target),
                "source_thresholds_j": {grid.site.name: threshold_for(grid.site) for grid in donors},
                "test_start": str(plan.test_start), "training_exclusive_cutoff": str(plan.training_exclusive_cutoff),
                "base_spatial_fit": spatial_summary, "engineering_spatial_coefficients": beta.tolist(),
                "history_training_location_events": usable_events, "history_coefficients": {name: values.tolist() for name, values in shape_fits.items()},
                "geometry": "Actual prior event locations in the fixed registered XY coordinates; the old points do not follow the current front.",
                "predictors": "Prior D−8…D−5 and recent D−4…D−2. Separately aggregate 100 J to below each site's target cutoff, and at/above cutoff. Normalize each mark/window by number of admissible days; no confirmed observation yields zero residual and is counted as missing.",
                "counts": "A source-only engineering Poisson mean is the fixed baseline; the rate variant multiplies it by exp(history residual), separately from location conditioning. Archived coverage differs by site.",
                "shape_sigma_m": SIGMA_M, "shape_quadrature_stride": QUADRATURE_STRIDE, "shape_ridge": SHAPE_RIDGE,
                "rate_history_coefficients": rate_history_beta.tolist(), "rate_ridge": COUNT_RIDGE,
                "rate_engineering_coefficients": rate_engineering[1].tolist(),
                "selection": "Kernel bandwidth, windows, cutoff, model penalty and coefficient bound fixed before held-face scoring; no target training or model selection."}
    (output / "fit.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    main = summary[(summary.model == "engineering_shape") & (summary.cohort == "all_eligible")].iloc[0]
    print(f"{plan.target} | targets {int(main.test_days)} / {int(main.events)} events | H7 full days {int((target.ready & plan.target_mask).sum())}", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--protocols", nargs="+", choices=("whole_face", "strict_forward"), default=("whole_face", "strict_forward"))
    parser.add_argument("--count-robustness", action="store_true", help="Score a source-selected or single-donor pooled count baseline separately")
    args = parser.parse_args()
    sites = load_all()
    plans = {"whole_face": whole_face_plans(sites), "strict_forward": strict_plans(sites)}
    grids = {name: HistoryGrid(site) for name, site in sites.items()}
    tables = {name: scenario_table(site) for name, site in sites.items()}
    if args.count_robustness:
        args.output.mkdir(parents=True, exist_ok=True)
        rows = [row for protocol in args.protocols for plan in plans[protocol].values()
                for row in count_robustness(plan, grids, tables)]
        pd.DataFrame(rows).to_csv(args.output / "count_robustness.csv", index=False)
        return
    results = [run(args.output / protocol / target, plan, grids, tables).assign(protocol=protocol)
               for protocol in args.protocols for target, plan in plans[protocol].items()]
    pd.concat(results, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
