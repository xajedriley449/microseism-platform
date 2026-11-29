"""Matched calendar-order and order-neutral lag models on real rolling H7 history."""

from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_engineering_additive import FLOOR, load_all
from run_temporal_history import HistoryGrid, SIGMA_M, WINDOWS, plot_packet
from run_temporal_engineering import rate_forecasts, source_shape
from engineering_scenarios import scenario_table
from evaluate import Evaluator
from fixed_protocol import threshold_for
from run_combination import HPD_LEVELS, calibration
from temporal_design import EVENT_DAYS, MIN_AB_J, calendar_lags, whole_face_plans


OUTPUT = Path(__file__).resolve().parent / "next_experiments" / "cold_start_extension" / "history_order"
ENGINEERING, SUMMARY, UNORDERED, ORDERED = "engineering", "h7_summary", "h7_unordered", "h7_ordered"
ARMS = (ENGINEERING, SUMMARY, UNORDERED, ORDERED)
INTERRUPTIONS = {"h7_recent3_missing": (0, 4), "h7_only_recent3": (4, 7), "h7_all_missing": (0, 0)}
LOCKED_LAUNCH = {"6306": "2020-02-14", "7304": "2024-06-19"}
CONTEXT_RIDGE = .025
LAG_RIDGE = .10
EXACT_LAGS = (8, 7, 6, 5, 4, 3, 2)


@dataclass(frozen=True)
class HistoryWindow:
    counts: np.ndarray
    tiles: np.ndarray
    order: np.ndarray
    known: np.ndarray


class LagGrid(HistoryGrid):
    def __init__(self, site):
        super().__init__(site)
        self.input_dates = calendar_lags(site, EVENT_DAYS)
        if site.name in LOCKED_LAUNCH:
            self.known &= (self.input_dates >= np.datetime64(LOCKED_LAUNCH[site.name], "D"))[..., None]
        self.history = np.where(self.known, self.history, np.nan)
        self.ready = self.known.all(axis=(1, 2))
        self.any_known = self.known.any(axis=(1, 2))

    @lru_cache(maxsize=None)
    def fingerprint(self, past, low, high):
        digest = blake2b(digest_size=16)
        for flag, group in zip((low, high), self.catalogue_groups, strict=True):
            if flag:
                positions = self.site.event_xy[(self.site.event_day == past) & group]
                positions = positions[np.lexsort((positions[:, 1], positions[:, 0]))]
                digest.update(len(positions).to_bytes(8, "little"))
                digest.update(positions.astype("<f8", copy=False).tobytes())
        return digest.digest()

    def window(self, day, retain=(0, EVENT_DAYS), spatial=True):
        known = self.known[day].copy()
        known[:retain[0]] = False
        known[retain[1]:] = False
        counts = np.where(known, self.history[day], 0.)
        antecedent = self.antecedent[day]
        tiles = np.zeros((*self.qshape, EVENT_DAYS, 2), dtype=np.float32) if spatial else np.empty((0, 0, EVENT_DAYS, 2), np.float32)
        if spatial:
            for lag, band in zip(*np.nonzero(known), strict=True):
                tiles[..., lag, band] = self._kernel(antecedent[lag], band)
        # Whole days are paired across both energy bands. No issue dates or catalogue IDs break ties.
        def key(lag):
            low, high = known[lag]
            numeric = (int(low) + int(high), int(low), counts[lag].sum(), *counts[lag])
            return (*numeric, self.fingerprint(int(antecedent[lag]), bool(low), bool(high)))

        order = np.asarray([lag for window in WINDOWS for lag in sorted(range(window.start, window.stop), key=key)])
        return HistoryWindow(counts, tiles, order, known)


def order_features(values, known):
    """Within-window deviations retain exact input values while sharing each window mean."""
    blocks = []
    for window in WINDOWS:
        admitted = known[window]
        block = values[..., window, :]
        mean = np.where(admitted, block, 0.).sum(axis=-2) / admitted.sum(axis=0).clip(min=1)
        blocks.append(np.where(admitted, block - mean[..., None, :], 0.))
    return np.concatenate(blocks, axis=-2).reshape(*values.shape[:-2], -1)


def predictors(record, name, *, spatial):
    values = record.tiles if spatial else record.counts
    means = []
    for window in WINDOWS:
        known = record.known[window].sum(axis=0)
        density = values[..., window, :].sum(axis=-2) / known.clip(min=1)
        means.append(np.log1p(density).clip(0, 3))
        if not spatial:
            means.append(known / (window.stop - window.start))
    summary = np.concatenate(means, axis=-1)
    if name == SUMMARY:
        return summary.astype(np.float32)
    order = record.order if name == UNORDERED else np.arange(EVENT_DAYS)
    observed = record.known[order]
    deviations = order_features(np.log1p(values[..., order, :]).clip(0, 3), observed)
    extras = [deviations]
    if not spatial:
        extras.append(order_features(observed.astype(float), np.ones_like(observed)))
    return np.concatenate((summary, *extras), axis=-1).astype(np.float32)


@dataclass
class FitBatch:
    counts: np.ndarray
    design: np.ndarray
    event_sum: np.ndarray
    offset: np.ndarray


def prepare_source(grid, train, beta):
    kept = np.flatnonzero(train & grid.any_known & (grid.tallies > 0))
    width = (4, 4 + 2 * EVENT_DAYS, 4 + 2 * EVENT_DAYS)
    designs = {arm: np.empty((len(kept), len(grid.qlog_area), k), dtype=np.float64)
               for arm, k in zip(ARMS[1:], width, strict=True)}
    event_sums = {arm: np.zeros(design.shape[-1]) for arm, design in designs.items()}
    offset = np.empty((len(kept), len(grid.qlog_area)), dtype=np.float64)
    uniform = np.exp(grid.qlog_area.astype(float)) / grid.area.sum()
    for row, day in enumerate(kept):
        linear = grid.spatial_features(day, grid.qindex) @ beta + grid.qlog_area
        p = np.exp(linear - logsumexp(linear))
        offset[row] = np.log((1 - FLOOR) * p + FLOOR * uniform)
        window = grid.window(day)
        event_cells = grid.event_cells[grid.event_day == day]
        for arm, design in designs.items():
            features = predictors(window, arm, spatial=True)
            design[row] = features.reshape(-1, features.shape[-1])
            event_sums[arm] += grid.event_features(features, event_cells).sum(axis=0, dtype=np.float64)
    return {arm: FitBatch(grid.tallies[kept], design, event_sums[arm], offset) for arm, design in designs.items()}


def solve_shape(batches):
    events = sum(batch.counts.sum() for batch in batches)
    if not events:
        raise ValueError("No donor target events have admissible lag history")
    width = batches[0].design.shape[-1]
    ridge = np.r_[np.full(4, CONTEXT_RIDGE), np.full(width - 4, LAG_RIDGE)]

    def objective(weights):
        loss = 0.
        gradient = np.zeros(width)
        for batch in batches:
            linear = batch.offset + batch.design @ weights
            z = logsumexp(linear, axis=1)
            probabilities = np.exp(linear - z[:, None]) * batch.counts[:, None]
            loss += batch.counts @ z - batch.event_sum @ weights
            gradient += np.einsum("nk,nkd->d", probabilities, batch.design) - batch.event_sum
        return loss / events + .5 * (ridge @ weights**2), gradient / events + ridge * weights

    fit = minimize(objective, np.zeros(width), jac=True, method="L-BFGS-B", bounds=[(-2.5, 2.5)] * width,
                   options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 90})
    if not fit.success:
        raise RuntimeError(f"History shape fit failed: {fit.message}")
    return fit.x, {"source_events": int(events), "objective": float(fit.fun), "iterations": int(fit.nit)}


def rate_design(grid, days, retain=(0, EVENT_DAYS)):
    captures = [grid.window(day, retain, spatial=False) for day in days]
    return {arm: np.stack([predictors(window, arm, spatial=False) for window in captures]) for arm in ARMS[1:]}


def solve_rate(features, counts, base):
    width = features.shape[-1]
    ridge = np.r_[np.full(8, .075), np.full(width - 8, .14)]

    def objective(weights):
        offset = features @ weights
        mean = base * np.exp(offset)
        return ((mean - counts * offset).mean() + .5 * (ridge @ weights**2),
                features.T @ (mean - counts) / len(counts) + ridge * weights)

    fit = minimize(objective, np.zeros(width), jac=True, method="L-BFGS-B", bounds=[(-2.5, 2.5)] * width,
                   options={"ftol": 1e-11, "gtol": 1e-6})
    if not fit.success:
        raise RuntimeError(f"History count fit failed: {fit.message}")
    return fit.x, {"objective": float(fit.fun), "iterations": int(fit.nit)}


def forward_plans(sites):
    plans = {}
    for name, site in sites.items():
        start = str(site.dates[np.flatnonzero(site.eligible)[0]])
        cutoff = str(np.datetime64(start, "D") - np.timedelta64(14, "D"))
        retained = {key: donor.eligible & (donor.dates < cutoff) for key, donor in sites.items() if key != name}
        retained = {key: mask for key, mask in retained.items() if mask.any()}
        if retained:
            plans[name] = SimpleNamespace(protocol="strict_forward", target=name, donors=tuple(retained), train_masks=retained,
                                         target_mask=site.eligible, test_start=start, training_exclusive_cutoff=cutoff)
    return plans


def infer(grid, base, rate, record, shape_weights, count_weights, arm):
    # The same call serves cold start, a monitoring outage and partial/full rolling history.
    if record is None or not record.known.any():
        return base, rate
    shape = predictors(record, arm, spatial=True)
    mass = grid.adjust_field(base, shape, shape_weights[arm], tuple(range(shape.shape[-1])))
    factor = float(np.exp(predictors(record, arm, spatial=False) @ count_weights[arm]))
    return mass, rate * factor


def pick_examples(target, eligible):
    examples = set(np.flatnonzero(eligible)[:2])
    for cover in (target.ready, target.any_known & ~target.ready, ~target.any_known):
        dates = np.flatnonzero(eligible & cover & target.front_known)
        if len(dates):
            examples.update(dates[np.rint(np.array([.15, .50, .85]) * (len(dates) - 1)).astype(int)])
    return examples


def save_case(output, target, day, predictions):
    packet = plot_packet(target, day)
    record = target.window(day, spatial=False)
    packet.update(target.past_observations(day))
    packet.update({"history_dates": target.input_dates[day].astype(str), "history_known_mask": record.known,
                   "h7_full": np.asarray(record.known.all()), "history_counts": np.where(record.known, record.counts, np.nan),
                   "unordered_lag_indices": record.order})
    for arm, (mass, mu) in predictions.items():
        packet[f"{arm}_xy"] = mass
        packet[f"{arm}_expected_count"] = np.asarray(mu)
        packet[f"{arm}_prob_any_xy"] = -np.expm1(-mu * mass)
    np.savez_compressed(output / f"{target.dates[day]}.npz", **packet)


def export_inputs(output, plan, grids):
    frames = []
    for name, mask, role in [(name, plan.train_masks[name], "source_train") for name in plan.donors] + [(plan.target, plan.target_mask, "target_test")]:
        grid = grids[name]
        frame = pd.DataFrame({"site": name, "date": grid.dates[mask], "role": role, "threshold_j": threshold_for(name),
                              "h7_full": grid.ready[mask], "h7_any": grid.any_known[mask]})
        for slot, lag in enumerate(EXACT_LAGS):
            frame[f"d{lag}_date"] = grid.input_dates[mask, slot].astype(str)
            for band, label in enumerate(("low", "high")):
                frame[f"d{lag}_{label}"] = grid.history[mask, slot, band]
        frames.append(frame)
    masks = pd.concat(frames, ignore_index=True)
    masks.to_csv(output / "issue_masks.csv", index=False)
    masks[masks.role.eq("target_test")].to_csv(output / "history_inputs.csv", index=False)


def score_fold(output, target, plan, beta, base_expected, shape_weights, count_weights):
    evaluator = Evaluator(output, threshold_for(target.site))
    cases, rows = output / "cases", []
    cases.mkdir(exist_ok=True)
    examples = pick_examples(target, plan.target_mask)
    for day in np.flatnonzero(plan.target_mask):
        base, mu = target.mass(beta, day), float(base_expected[day])
        observed = target.event_cells[target.event_day == day]
        coverage = "h7_full" if target.ready[day] else "h7_partial" if target.any_known[day] else "h7_none"
        record = target.window(day) if target.any_known[day] else None
        baseline = (base, mu)
        predictions = {ENGINEERING: baseline}
        for arm in ARMS[1:]:
            predictions[arm] = infer(target, base, mu, record, shape_weights, count_weights, arm)
        for arm, (mass, rate) in predictions.items():
            if coverage == "h7_none":
                assert mass is base and rate == mu
            for cohort in ("all_eligible", coverage):
                evaluator.score(target.site, day, arm, mass, rate, cohort=cohort)
            hpd = calibration(observed, mass, target.area)
            rows.append({"date": target.dates[day], "model": arm, "cohort": coverage, "events": len(observed),
                         **{f"hpd_{int(level * 100)}_covered": value for level, value in zip(HPD_LEVELS, hpd, strict=True)}})
        if coverage == "h7_full":
            stress = {ENGINEERING: baseline, ORDERED: predictions[ORDERED]}
            for arm, retain in INTERRUPTIONS.items():
                window = target.window(day, retain) if retain[0] < retain[1] else None
                stress[arm] = infer(target, base, mu, window, shape_weights, count_weights, ORDERED)
            assert stress["h7_all_missing"][0] is base and stress["h7_all_missing"][1] == mu
            for arm, (mass, rate) in stress.items():
                evaluator.score(target.site, day, arm, mass, rate, cohort="h7_full_interruptions")
            predictions.update(stress)
        if day in examples:
            save_case(cases, target, day, predictions)
    pd.DataFrame(rows).to_csv(output / "daily_calibration.csv", index=False)
    return evaluator.finish(reference=ENGINEERING)


def run_fold(output, grids, plan, tables):
    output.mkdir(parents=True, exist_ok=True)
    target = grids[plan.target]
    beta, shape_info = source_shape(plan, grids)
    donor_rates, expected, rate_info = rate_forecasts(plan, grids, tables)
    batches, count_sets, count_values, count_offsets = [], [], [], []
    for name in plan.donors:
        grid = grids[name]
        kept = plan.train_masks[name]
        batches.append(prepare_source(grid, kept, beta))
        days = np.flatnonzero(kept & grid.any_known)
        if len(days):
            count_sets.append(rate_design(grid, days))
            count_values.append(grid.tallies[days])
            count_offsets.append(donor_rates[name][days])
    count_values, count_offsets = np.concatenate(count_values), np.concatenate(count_offsets)
    shape_fit = {arm: solve_shape([batch[arm] for batch in batches if len(batch[arm].counts)]) for arm in ARMS[1:]}
    count_fit = {arm: solve_rate(np.concatenate([by_arm[arm] for by_arm in count_sets]), count_values, count_offsets) for arm in ARMS[1:]}
    del batches
    shape_weights = {arm: pair[0] for arm, pair in shape_fit.items()}
    count_weights = {arm: pair[0] for arm, pair in count_fit.items()}
    audit = {"target": plan.target, "threshold_j": threshold_for(plan.target), "protocol": plan.protocol,
             "test_start": plan.test_start, "training_exclusive_cutoff": plan.training_exclusive_cutoff,
             "source_dates": {name: {"first": str(grids[name].dates[mask][0]), "last": str(grids[name].dates[mask][-1]),
                                     "days": int(mask.sum())} for name, mask in plan.train_masks.items()},
             "scope": "Archive-day D-8..D-2 only. Forward means donor label dates guarded before the first held-out archived issue, not physical launch.",
             "coverage": "Admitted regional catalogue availability proxy and independent energy-band masks. Masked dates are unknown, not zero.",
             "cold_start_guards": LOCKED_LAUNCH, "sigma_m": SIGMA_M, "minimum_auxiliary_energy_j": MIN_AB_J,
             "spatial_beta": beta.tolist(), "engineering_shape": shape_info, "engineering_rate": rate_info,
             "input_equivalence": "Two coarse windows and full daily values. The unordered branch sorts entire days inside each window by mask, total/band counts and a date-independent XY digest. Both lag arms have exactly the same design width, ridge and fitter.",
             "shape_models": {arm: {"weights": weights.tolist(), **shape_fit[arm][1]} for arm, weights in shape_weights.items()},
             "count_models": {arm: {"weights": weights.tolist(), **count_fit[arm][1]} for arm, weights in count_weights.items()},
             "illustration_policy": "Availability-calendar quantiles and the earliest two eligible dates; outcome-independent."}
    (output / "fit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    export_inputs(output, plan, grids)
    return score_fold(output, target, plan, beta, expected, shape_weights, count_weights)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--target", nargs="+", choices=("6306", "1208", "7303", "7304"))
    parser.add_argument("--protocol", nargs="+", choices=("whole_face", "strict_forward"), default=("whole_face", "strict_forward"))
    args = parser.parse_args()
    sites = load_all()
    grids = {name: LagGrid(site) for name, site in sites.items()}
    tables = {name: scenario_table(site) for name, site in sites.items()}
    protocols = {"whole_face": whole_face_plans(sites), "strict_forward": forward_plans(sites)}
    for protocol in args.protocol:
        scope = args.output / protocol
        for name, plan in protocols[protocol].items():
            if args.target is not None and name not in args.target:
                continue
            print(f"{protocol} {name} starting with donors {plan.donors}", flush=True)
            summary = run_fold(scope / name, grids, plan, tables)
            full = summary.loc[summary.cohort.eq("h7_full"), ["model", "events", "mass_nll", "count_nll"]]
            print(full.to_string(index=False), flush=True)
        files = sorted(scope.glob("*/summary.csv"))
        if files:
            pd.concat([pd.read_csv(path, dtype={"site": str}) for path in files], ignore_index=True).to_csv(scope / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
