"""A log-linear spatial benchmark for the two-window advance holdout."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_combination import BASE_NAMES, Design, HPD_LEVELS, QUADRATURE_STRIDE, calibration, load_all
from evaluate import Evaluator
from fixed_protocol import threshold_for
from model import EngineeringCount
from two_window_design import HELD_STATE, JOINT_SUPPORT_M_DAY, SPEED_THRESHOLD_M_DAY, build_plans, pick_case_days, window_covariates


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "two_window_baseline"
FEATURES = (*BASE_NAMES, "prior_four_day_rate_times_near_front", "recent_three_day_rate_times_near_front")
RIDGE = .004
ARMS = ("seen_loglinear", "withheld_loglinear")


class WindowGrid(Design):
    def __init__(self, site):
        super().__init__(site)
        self.windows = window_covariates(site)
        self.rates = self.windows[["early_rate_m_day", "late_rate_m_day"]].to_numpy()
        self.state = self.windows.state.to_numpy()
        self.transformed_rates = np.log1p(self.rates) / np.log(3.)

    def spatial_windows(self, day, selection):
        base = super().spatial(day, "progress", selection)[:, :len(BASE_NAMES)]
        window_main_effects = base[:, 2, None] * self.transformed_rates[day]
        return np.concatenate((base, window_main_effects.astype(np.float32)), axis=1)

    def count_windows(self, days):
        return np.column_stack((self.transformed_rates[days], self.progress[days]))


class TrainingArchive:
    """Build the source quadrature once, then subset it for each train arm."""

    def __init__(self, packet, seen):
        self.packet = packet
        self.positive_days = np.flatnonzero(seen & (packet.tallies > 0))
        quadrature = [packet.spatial_windows(day, packet.qindex) for day in self.positive_days]
        self.quad = (np.stack(quadrature) if quadrature else
                     np.empty((0, len(packet.qlog_area), len(FEATURES)), dtype=np.float32))
        aggregates = []
        for day in self.positive_days:
            cells = packet.event_cells[packet.event_day == day]
            aggregates.append(packet.spatial_windows(day, tuple(cells.T)).sum(axis=0, dtype=np.float64))
        self.at_events = np.asarray(aggregates).reshape(-1, len(FEATURES))

    def subset(self, mask):
        selected = mask[self.positive_days]
        return (self.quad[selected], self.at_events[selected].sum(axis=0),
                self.packet.tallies[self.positive_days[selected]], self.packet.qlog_area,
                self.packet.count_windows(np.flatnonzero(mask)), self.packet.tallies[mask])


def fit(archives, masks):
    blocks = [archive.subset(masks[name]) for name, archive in archives.items()]
    event_total = sum(int(counts.sum()) for _, _, counts, _, _, _ in blocks)
    if event_total < 10:
        raise ValueError(f"Too few training events in the source archive: {event_total}")
    rate = EngineeringCount.fit(np.concatenate([block[-2] for block in blocks]), np.concatenate([block[-1] for block in blocks]))

    def objective(beta):
        total_loss = 0.
        gradient = np.zeros(len(beta))
        for quad, event_sums, counts, log_area, _, _ in blocks:
            if not len(counts):
                continue
            raw = quad @ beta.astype(np.float32) + log_area[None]
            log_mass = logsumexp(raw, axis=1)
            weights = counts[:, None] * np.exp(raw - log_mass[:, None])
            total_loss += counts @ log_mass - event_sums @ beta
            gradient += np.einsum("nk,nkd->d", weights.astype(np.float32), quad, dtype=np.float32) - event_sums
        return total_loss / event_total + .5 * RIDGE * (beta @ beta), gradient / event_total + RIDGE * beta

    fitted = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B",
                      options={"ftol": 2e-7, "gtol": 2e-4, "maxiter": 125})
    if not fitted.success and np.linalg.norm(fitted.jac, ord=np.inf) > .003:
        raise RuntimeError(f"Spatial optimization failed: {fitted.message}")
    return fitted.x, rate, event_total, sum(int(mask.sum()) for mask in masks.values())


def check_masks(plan, packets):
    target = packets[plan.target]
    test = plan.target_mask
    if not np.array_equal(plan.target_withheld_mask, test & (target.state == HELD_STATE)):
        raise ValueError(f"Target {plan.target} omitted dates from the {HELD_STATE} cohort")
    for name, seen in plan.train_seen.items():
        donor = packets[name]
        withheld = plan.train_withheld[name]
        if not np.array_equal(withheld, seen & (donor.state != HELD_STATE)):
            raise ValueError(f"Source {name} has misaligned removal for target {plan.target}")
        if np.any(donor.dates[seen] >= str(plan.training_exclusive_cutoff)):
            raise ValueError(f"Source {name} crosses the exclusive source cutoff for {plan.target}")


def issue_frame(packet, mask, withheld, test):
    take = np.asarray(mask, dtype=bool)
    return pd.DataFrame({"site": packet.site.name, "date": packet.dates[take], "state": packet.state[take],
                         "threshold_j": threshold_for(packet.site), "test": test, "train_seen": not test,
                         "train_withheld": withheld[take], "prior_rate_m_day": packet.rates[take, 0],
                         "recent_rate_m_day": packet.rates[take, 1], "primary_events": packet.tallies[take]})


def case_metadata(target, day):
    case = target.case(day, "progress")
    case.update({"experiment": np.asarray("two_window_advance"), "state": np.asarray(target.state[day]),
                 "early_rate_m_day": np.asarray(target.rates[day, 0]),
                 "late_rate_m_day": np.asarray(target.rates[day, 1]),
                 "prior_rate_m_day": np.asarray(target.rates[day, 0]),
                 "recent_rate_m_day": np.asarray(target.rates[day, 1])})
    return case


def score(output, plan, packets):
    target = packets[plan.target]
    check_masks(plan, packets)
    archives = {name: TrainingArchive(packets[name], plan.train_seen[name]) for name in plan.donors}
    seen, withheld = fit(archives, plan.train_seen), fit(archives, plan.train_withheld)
    del archives
    fits = dict(zip(ARMS, (seen, withheld), strict=True))
    target_days = np.flatnonzero(plan.target_mask)
    case_days = set(pick_case_days(target.site, plan))
    cohorts = ("all_complete", *np.unique(target.state[target_days]))
    evaluators = {cohort: Evaluator(output / cohort, threshold_for(target.site)) for cohort in cohorts}
    for day in case_days:
        (output / target.state[day] / "cases").mkdir(parents=True, exist_ok=True)
    rates = {name: model[1].forecast(target.count_windows(target_days)) for name, model in fits.items()}
    calibration_data = []
    for index, day in enumerate(target_days):
        features = target.spatial_windows(day, target.full_index)
        case = case_metadata(target, day) if day in case_days else None
        observed_cells = target.event_cells[target.event_day == day]
        for name, (beta, _, _, _) in fits.items():
            linear = features @ beta.astype(np.float32) + target.log_area
            field = np.exp(linear - logsumexp(linear)).reshape(target.area.shape)
            rate = float(rates[name][index])
            evaluators["all_complete"].score(target.site, day, name, field, rate, cohort="all_complete")
            evaluators[target.state[day]].score(target.site, day, name, field, rate, cohort=target.state[day])
            observed_mass = calibration(observed_cells, field, target.area)
            calibration_data.extend({"model": name, "cohort": cohort, "nominal_mass": level, "events": len(observed_cells),
                                     "covered_events": hits}
                                    for cohort in ("all_complete", target.state[day])
                                    for level, hits in zip(HPD_LEVELS, observed_mass, strict=True))
            if case is not None:
                case[f"{name}_xy"] = field
                case[f"{name}_expected_count"] = np.asarray(rate)
                case[f"{name}_prob_any_xy"] = -np.expm1(-rate * field)
        if case is not None:
            case.update({"joint_support_seen": np.asarray(plan.target_joint_support[day]),
                         "seen_support_distance_m_day": np.asarray(plan.target_seen_support_distance[day]),
                         "withheld_support_distance_m_day": np.asarray(plan.target_withheld_support_distance[day])})
            np.savez_compressed(output / target.state[day] / "cases" / f"{target.dates[day]}.npz", **case)
    summary = pd.concat([evaluator.finish(reference=ARMS[0]) for evaluator in evaluators.values()], ignore_index=True)
    calibrated = pd.DataFrame(calibration_data).groupby(["cohort", "model", "nominal_mass"], as_index=False)[["events", "covered_events"]].sum()
    calibrated["observed_coverage"] = calibrated.covered_events / calibrated.events.replace(0, np.nan)
    calibrated.to_csv(output / "calibration.csv", index=False)
    for cohort in cohorts:
        calibrated.loc[calibrated.cohort.eq(cohort)].to_csv(output / cohort / "calibration.csv", index=False)
    frames = [issue_frame(packets[name], plan.train_seen[name], plan.train_withheld[name], False) for name in plan.donors]
    frames.append(issue_frame(target, plan.target_mask, np.zeros(len(target.dates), dtype=bool), True))
    pd.concat(frames, ignore_index=True).to_csv(output / "issue_masks.csv", index=False)
    metadata = {"target": plan.target, "target_threshold_j": threshold_for(plan.target),
                "source_thresholds_j": {name: threshold_for(name) for name in plan.donors},
                "first_target_issue": str(plan.test_start), "source_exclusive_cutoff": str(plan.training_exclusive_cutoff),
                "held_combination": HELD_STATE, "case_dates": [str(target.dates[day]) for day in sorted(case_days)],
                "spatial_model": "A shared additive engineering model. Both window values independently modulate how close the risk is to the latest visible face line. No product or target seismic history is supplied.",
                "rate_model_features": ["prior_four_day_rate", "recent_three_day_rate", "normalized_progress"],
                "prior_window": "D−8 to D−5 inclusive", "recent_window": "D−4 to D−2 inclusive",
                "rapid_threshold_m_day_inclusive": SPEED_THRESHOLD_M_DAY, "support_distance_m_day": JOINT_SUPPORT_M_DAY,
                "features": FEATURES, "training_ridge": RIDGE, "training_quadrature_stride": QUADRATURE_STRIDE,
                "fits": {name: {"coefficients": model[0].tolist(), "poisson": asdict(model[1]), "source_events": model[2],
                                 "source_days": model[3]} for name, model in fits.items()}}
    (output / "fits.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{plan.target}: {len(target_days)} test dates, {int(plan.target_withheld_mask.sum())} in {HELD_STATE}, source {seen[2]} → {withheld[2]} events", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--targets", nargs="+", default=("7304", "1208"), choices=("7304", "1208"))
    args = parser.parse_args()
    sites = load_all(("6306", "1208", "7304"))
    plans = build_plans(sites)
    packets = {name: WindowGrid(site) for name, site in sites.items()}
    summaries = [score(args.output / target, plans[target], packets) for target in args.targets]
    pd.concat(summaries, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
