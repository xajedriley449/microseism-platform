"""Matched point-process tests with an engineering combination removed from training."""

from argparse import ArgumentParser
from dataclasses import asdict
from functools import cached_property
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from combination_design import daily_covariates, face_segments, fault_segments_at_issue, load_all
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator, compare
from fixed_protocol import primary_event_mask, threshold_for
from geometry_data import load_geometry
from model import EngineeringCount


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "combination"
NEAR_M = 150.0
RAPID_PER_WEEK_M = 14.0
LATE_FRACTION = 0.5
GUARD_DAYS = 7
MIN_ENGINEERING_CELL_DAYS = 10
MIN_FIT_DAYS = 12
MIN_FIT_EVENTS = 12
QUADRATURE_STRIDE = 4
HPD_LEVELS = (0.5, 0.8, 0.9)
BASE_NAMES = ("ahead_distance", "behind_distance", "near_front", "panel_x", "panel_y", "panel_y2", "near_road", "inside_panel")


def usable(packet, experiment):
    eligible = packet.table.eligible & packet.table.front_known & packet.table.advance_known
    return (eligible & packet.table.fault_known).to_numpy() if experiment == "fault" else eligible.to_numpy()


def classify(packet, experiment):
    rapid = np.where(packet.speed_week >= RAPID_PER_WEEK_M, "rapid", "slow")
    if experiment == "fault":
        position = np.where(packet.table.fault_distance_m <= NEAR_M, "near_", "far_")
    else:
        position = np.where(packet.progress >= LATE_FRACTION, "late_", "early_")
    return np.where(usable(packet, experiment), np.char.add(position, rapid), "missing")


def coarse_axis(edges):
    groups = np.arange(0, len(edges) - 1, QUADRATURE_STRIDE)
    right = np.r_[groups[1:], len(edges) - 1]
    return ((groups + right - 1) // 2), (edges[right] - edges[groups])


class Design:
    def __init__(self, site):
        self.site = site
        self.table = daily_covariates(site)
        self.ends = face_segments(site)
        self.geometry = load_geometry(site)
        self.speed_week = self.table.lagged_advance_7d_m.to_numpy()
        left, right, _, _ = site.panel_bounds
        self.progress = ((site.face_x - left) / (right - left)).clip(0, 1)
        self.dates = self.table.date.to_numpy()
        self.centers = tuple((edge[1:] + edge[:-1]) / 2 for edge in site.edges)
        self.area = np.multiply.outer(*(np.diff(edge) for edge in site.edges))
        coarse = [coarse_axis(edge) for edge in site.edges]
        self.qindex = np.ix_(coarse[0][0], coarse[1][0])
        self.qlog_area = np.log(np.multiply.outer(coarse[0][1], coarse[1][1]).ravel()).astype(np.float32)
        self.log_area = np.log(self.area.ravel())
        label_mask = primary_event_mask(site)
        keys = site.event_day[label_mask]
        self.tallies = np.bincount(keys, minlength=len(self.dates))
        self.event_cells = site.event_cells[label_mask, :2]
        self.event_xy = site.event_xy[label_mask]
        self.event_day = keys

    def count_features(self, days, experiment):
        values = [np.log1p(self.speed_week[days] / 7), self.progress[days]]
        if experiment == "fault":
            values.append(np.log1p(self.table.fault_distance_m.to_numpy()[days] / 100))
        return np.column_stack(values)

    def spatial(self, day, experiment, selection):
        x, y = np.broadcast_arrays(self.centers[0][selection[0]], self.centers[1][selection[1]])
        left, right, low, high = self.site.panel_bounds
        a, b = self.ends[day]
        vector = b - a
        line = np.linalg.norm(vector)
        normal = np.array([vector[1], -vector[0]]) / line
        normal = normal if normal[0] >= 0 else -normal
        dx, dy = x - a[0], y - a[1]
        signed = dx * normal[0] + dy * normal[1]
        along = np.clip((dx * vector[0] + dy * vector[1]) / line**2, 0., 1.)
        line_distance = np.hypot(dx - along * vector[0], dy - along * vector[1])
        near_front = np.exp(-line_distance / 120)
        panel_x = (2 * (x - left) / (right - left) - 1).clip(-1.5, 1.5)
        panel_y = ((2 * y - low - high) / (high - low)).clip(-2, 2)
        raster = self.geometry.raster(self.dates[day])
        road = np.square(np.maximum(1 - 2 * raster[0][selection], 0))
        features = [np.clip(signed / 300, 0, 4), np.clip(-signed / 300, 0, 4), near_front,
                    panel_x, panel_y, panel_y**2, road, raster[3][selection]]
        speed = np.log1p(self.speed_week[day] / 7) / np.log(3.)
        if experiment == "fault":
            fault = np.square(1 - raster[4][selection])
            features += [fault, fault * speed]
        else:
            progress = 2 * self.progress[day] - 1
            features += [near_front * progress, near_front * speed, near_front * progress * speed]
        return np.stack(features, axis=-1).reshape(x.size, -1).astype(np.float32)

    @cached_property
    def full_index(self):
        return np.ix_(*(np.arange(len(axis)) for axis in self.centers))

    def case(self, day, experiment):
        kept = self.event_day == day
        front = self.ends[day]
        faults = fault_segments_at_issue(self.site, self.dates[day], self.geometry)
        return {"site": np.asarray(self.site.name), "date": np.asarray(self.dates[day]),
                "threshold_j": np.asarray(threshold_for(self.site)), "x_edges": self.site.edges[0], "y_edges": self.site.edges[1],
                "observed_xy": self.event_xy[kept], "front_segments": front[None], "front_x": np.asarray(front[:, 0].mean()),
                "face_x": np.asarray(front[:, 0].mean()), "face_y_bounds": np.sort(front[:, 1]),
                "fault_segments": np.asarray(faults).reshape(-1, 2, 2),
                "road_segments": self.geometry.overlays["road_segments"],
                "outline_segments": self.geometry.overlays["outline_segments"],
                "front_fault_distance_m": np.asarray(self.table.fault_distance_m.iloc[day]),
                "lagged_advance_7d_m": np.asarray(self.speed_week[day]), "panel_progress": np.asarray(self.progress[day]),
                "experiment": np.asarray(experiment)}


class SourceArrays:
    def __init__(self, packet, days, experiment):
        self.packet = packet
        self.days = days
        self.groups = classify(packet, experiment)[days]
        self.positive = packet.tallies[days] > 0
        positive_days = days[self.positive]
        dimension = len(coefficient_names(experiment))
        self.quad = (np.stack([packet.spatial(day, experiment, packet.qindex) for day in positive_days]) if len(positive_days)
                     else np.empty((0, len(packet.qlog_area), dimension), dtype=np.float32))
        event_sums = []
        for day in positive_days:
            cells = packet.event_cells[packet.event_day == day]
            event_sums.append(packet.spatial(day, experiment, tuple(cells.T)).sum(axis=0, dtype=np.float64))
        self.event_sums = np.asarray(event_sums).reshape(-1, dimension)

    def training(self, exclude, experiment):
        retained = self.groups != exclude if exclude is not None else np.ones(len(self.days), dtype=bool)
        positive = retained[self.positive]
        selected_days = self.days[retained]
        counts = self.packet.tallies[selected_days]
        count_features = self.packet.count_features(selected_days, experiment)
        return self.quad[positive], self.event_sums[positive], counts[counts > 0], self.packet.qlog_area, counts, count_features


def coefficient_names(experiment):
    return BASE_NAMES + (("near_fault", "near_fault_times_speed") if experiment == "fault" else
                         ("progress_times_near_front", "speed_times_near_front", "progress_times_speed_times_near_front"))


def fit_models(source, experiment, exclude=None):
    packets = [block.training(exclude, experiment) for block in source]
    total = sum(int(block[2].sum()) for block in packets)
    days = sum(len(block[-2]) for block in packets)
    if total < MIN_FIT_EVENTS or days < MIN_FIT_DAYS:
        return None
    rate = EngineeringCount.fit(np.concatenate([block[-1] for block in packets]), np.concatenate([block[-2] for block in packets]))
    fits = {}
    for interaction in (False, True):
        size = len(coefficient_names(experiment)) - (not interaction)
        penalty = np.full(size, .004)
        if interaction:
            penalty[-1] = .020
        aggregates = [block[1][:, :size].sum(axis=0) for block in packets]

        def objective(beta):
            summed_events = 0.0
            gradient = np.zeros(size)
            for (quad, _, counts, log_area, _, _), event_sum in zip(packets, aggregates, strict=True):
                if not len(counts):
                    continue
                in_use = quad[:, :, :size]
                density = in_use @ beta.astype(np.float32)
                weighted = density + log_area[None, :]
                log_z = logsumexp(weighted, axis=1)
                probabilities = np.exp(weighted - log_z[:, None]) * counts[:, None]
                summed_events += counts @ log_z - event_sum @ beta
                gradient += np.einsum("nk,nkd->d", probabilities.astype(np.float32), in_use, dtype=np.float32) - event_sum
            return summed_events / total + .5 * (penalty @ beta**2), gradient / total + penalty * beta

        fit = minimize(objective, np.zeros(size), jac=True, method="L-BFGS-B",
                       options={"ftol": 2e-7, "gtol": 2e-4, "maxiter": 125})
        if not fit.success and np.linalg.norm(fit.jac, ord=np.inf) > .003:
            raise RuntimeError(f"Spatial model fit did not converge: {fit.message}; gradient={fit.jac}")
        fits["interaction" if interaction else "additive"] = np.pad(fit.x, (0, len(coefficient_names(experiment)) - size))
    return fits, rate, total, days


def calibration(observed, mass, area):
    if not len(observed):
        return np.zeros(len(HPD_LEVELS), dtype=int)
    ordered = np.argsort(-(mass / area).T.ravel(), kind="stable")
    cumulative = np.cumsum(mass.T.ravel()[ordered])
    rankings = np.empty(len(ordered), dtype=int)
    rankings[ordered] = np.arange(len(ordered))
    event_ranks = rankings[np.ravel_multi_index((observed[:, 1], observed[:, 0]), area.shape[::-1])]
    return np.asarray([(event_ranks <= np.searchsorted(cumulative, level)).sum() for level in HPD_LEVELS])


def calendar_cases(packet, days):
    early_event = days[packet.tallies[days] > 0][:1]
    return set(np.r_[days[0], days[len(days) // 2], early_event])


def interaction_contrast(destination, first_test_date):
    events = pd.read_csv(destination / "event_scores.csv")
    if events.empty:
        return
    metrics = ["mass_nll", "hit_5", "hit_10"]
    wide = events.pivot(index=["date", "event_id", "ix", "iy"], columns="model", values=metrics)
    keys = ("seen_additive", "seen_interaction", "withheld_additive", "withheld_interaction")
    blocks = (pd.to_datetime(wide.index.get_level_values("date")) - pd.Timestamp(first_test_date)).days.to_numpy() // BLOCK_LENGTH
    block_count = int((pd.to_datetime(pd.read_csv(destination / "daily_scores.csv").date).max()
                       - pd.Timestamp(first_test_date)).days // BLOCK_LENGTH + 1)
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(block_count, size=(BOOTSTRAP_DRAWS, block_count))
    rows = []
    for metric in metrics:
        seen_a, seen_i, held_a, held_i = (wide[metric][name] for name in keys)
        rows.append(compare("seen_interaction_minus_additive", "withheld_interaction_minus_additive", metric,
                            seen_i - seen_a, held_i - held_a, blocks, sample, min_blocks=4, min_records=10))
    pd.DataFrame(rows).to_csv(destination / "interaction_by_withholding.csv", index=False)


def run_group(target, days, experiment, destination, fits, cohort):
    if not fits:
        return None
    metric = Evaluator(destination, threshold_for(target.site))
    cases = calendar_cases(target, days)
    case_dir = destination / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    calibration_rows, count_rows = [], []
    rates = {key: fit[1].forecast(target.count_features(days, experiment)) for key, fit in fits.items()}
    for index, day in enumerate(days):
        matrix = target.spatial(day, experiment, target.full_index)
        case = target.case(day, experiment) if day in cases else None
        events = target.event_cells[target.event_day == day]
        for regime, (models, _, _, _) in fits.items():
            rate = float(rates[regime][index])
            for model, beta in models.items():
                arm = f"{regime}_{model}"
                logits = matrix @ beta.astype(np.float32) + target.log_area
                field = np.exp(logits - logsumexp(logits)).reshape(target.area.shape)
                metric.score(target.site, day, arm, field, rate, cohort=cohort)
                location_hits = calibration(events, field, target.area)
                calibration_rows.extend({"model": arm, "test_date": target.dates[day], "nominal_mass": level,
                                         "covered_events": covered, "events": len(events)}
                                        for level, covered in zip(HPD_LEVELS, location_hits, strict=True))
                count_rows.append({"model": arm, "date": target.dates[day], "forecast_any": -np.expm1(-rate),
                                   "observed_any": int(len(events) > 0)})
                if case is not None:
                    case[f"{arm}_xy"] = field
                    case[f"{arm}_expected_count"] = np.asarray(rate)
                    case[f"{arm}_prob_any_xy"] = -np.expm1(-rate * field)
        if case is not None:
            np.savez_compressed(case_dir / f"{target.dates[day]}.npz", **case)
    intended = {str(target.dates[day]) for day in cases}
    for path in case_dir.glob("????-??-??.npz"):
        if path.stem not in intended:
            path.unlink()
    result = metric.finish(reference=f"{next(iter(fits))}_additive")
    if set(fits) == {"seen", "withheld"}:
        interaction_contrast(destination, target.dates[days[0]])
    daily_cal = pd.DataFrame(calibration_rows)
    daily_cal.to_csv(destination / "daily_calibration.csv", index=False)
    loc_cal = daily_cal.groupby(["model", "nominal_mass"], as_index=False)[["events", "covered_events"]].sum()
    loc_cal["observed_coverage"] = loc_cal.covered_events / loc_cal.events.replace(0, np.nan)
    loc_cal.to_csv(destination / "calibration.csv", index=False)
    count_cal = pd.DataFrame(count_rows)
    count_cal["forecast_bin"] = pd.cut(count_cal.forecast_any, np.linspace(0, 1, 6), include_lowest=True)
    count_bins = count_cal.groupby(["model", "forecast_bin"], observed=True, as_index=False).agg(
        days=("date", "size"), mean_forecast=("forecast_any", "mean"), observed_rate=("observed_any", "mean"))
    count_bins.to_csv(destination / "count_reliability.csv", index=False)
    packet = {"features": list(coefficient_names(experiment)), "regularization_base": .004, "regularization_extra_interaction": .020,
              "training_quadrature_5m_cells_per_axis": QUADRATURE_STRIDE, "scoring_cells_m": 5,
              "bootstrap_anchor": str(target.dates[days[0]]), "bootstrap_min_event_blocks": 4,
              "fits": {name: {"coefficients": {key: value.tolist() for key, value in fit[0].items()},
                               "count_fit": asdict(fit[1]), "source_events": fit[2], "source_days": fit[3]}
                       for name, fit in fits.items()}}
    (destination / "fits.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def bounds(values):
    return (float(np.min(values)), float(np.max(values))) if len(values) else (np.nan, np.nan)


def embargo_aware_fault_split(packet, chosen):
    """Choose the earliest eligible issue with engineering support after embargo."""
    dates = packet.dates[chosen].astype("datetime64[D]")
    states = classify(packet, "fault")[chosen]
    cells = ("far_rapid", "far_slow", "near_rapid", "near_slow")
    for start in dates:
        training = dates < start - np.timedelta64(GUARD_DAYS, "D")
        adequate_training = all(np.count_nonzero(training & (states == cell)) >= MIN_ENGINEERING_CELL_DAYS for cell in cells)
        remaining_rapid = np.count_nonzero((dates >= start) & (states == "far_rapid"))
        if adequate_training and remaining_rapid >= MIN_ENGINEERING_CELL_DAYS:
            return str(start)
    raise ValueError("The forward 7304 fault comparison has no embargo-aware engineering support")


def train_plan(packets, experiment, run_whole_face):
    complete = {name: np.flatnonzero(usable(packet, experiment)) for name, packet in packets.items()}
    if experiment == "fault":
        chosen = complete["7304"]
        primary = embargo_aware_fault_split(packets["7304"], chosen)
        earlier = packets["7304"].dates[chosen[int(.7 * len(chosen))]]
        for protocol, split in (("forward_7304", primary), ("forward_7304_70pct", earlier)):
            cutoff = str(np.datetime64(split) - np.timedelta64(GUARD_DAYS, "D"))
            fit_days = chosen[packets["7304"].dates[chosen] < cutoff]
            yield protocol, "7304", {"7304": fit_days}, chosen[packets["7304"].dates[chosen] >= split], cutoff, split
    if experiment == "progress":
        name = "7304"
        test = complete[name]
        split = packets[name].dates[test[0]]
        cutoff = str(np.datetime64(split) - np.timedelta64(GUARD_DAYS, "D"))
        previous = {other: days[packets[other].dates[days] < cutoff] for other, days in complete.items() if other != name and len(days)}
        yield "earlier_source_faces", name, {other: days for other, days in previous.items() if len(days)}, test, cutoff, split
    if experiment == "fault" and run_whole_face:
        for name, test in complete.items():
            if not len(test):
                continue
            sources = {other: days for other, days in complete.items() if other != name and len(days)}
            yield "whole_face", name, sources, test, "", ""


def support(packets, experiment):
    rows = []
    for name, packet in packets.items():
        classified = classify(packet, experiment)
        eligible = packet.table.eligible.to_numpy()
        values = packet.table.fault_distance_m.to_numpy() if experiment == "fault" else packet.progress
        for state in ("missing", *(f"{a}_{b}" for a in (("near", "far") if experiment == "fault" else ("early", "late")) for b in ("slow", "rapid"))):
            selected = eligible & (classified == state)
            lower, upper = bounds(values[selected & np.isfinite(values)])
            rows.append({"experiment": experiment, "site": name, "combination": state, "days": int(selected.sum()),
                         "first": packet.dates[selected][0] if np.any(selected) else "", "last": packet.dates[selected][-1] if np.any(selected) else "",
                         "events": int(packet.tallies[selected].sum()), "marginal_low": lower, "marginal_high": upper,
                         "front_missing_eligible_days": int((eligible & ~packet.table.front_known).sum()),
                         "fault_distance_missing_eligible_days": int((eligible & ~packet.table.fault_known).sum()),
                         "advance_missing_eligible_days": int((eligible & ~packet.table.advance_known).sum()), "threshold_j": threshold_for(name)})
    return rows


def write_issue_masks(destination, packets, classes, source, target_name, tested, state, fit_set):
    kept = []
    for name, days in source.items():
        state_members = classes[name][days] == state
        kept.append(pd.DataFrame({"site": name, "date": packets[name].dates[days], "combination": classes[name][days],
                                  "test": False, "train_seen": "seen" in fit_set,
                                  "train_withheld": ("withheld" in fit_set) & ~state_members,
                                  "train_naturally_unseen": "unseen" in fit_set, "threshold_j": threshold_for(name)}))
    kept.append(pd.DataFrame({"site": target_name, "date": packets[target_name].dates[tested], "combination": state,
                              "test": True, "train_seen": False, "train_withheld": False,
                              "train_naturally_unseen": False, "threshold_j": threshold_for(target_name)}))
    pd.concat(kept, ignore_index=True).to_csv(destination / "issue_masks.csv", index=False)


def run(experiment, packets, output, run_whole_face):
    support_rows, comparisons, summaries = support(packets, experiment), [], []
    states_all = {name: classify(packet, experiment) for name, packet in packets.items()}
    for protocol, name, bases, days, cutoff, split in train_plan(packets, experiment, run_whole_face):
        packet = packets[name]
        source = [SourceArrays(packets[other], keys, experiment) for other, keys in bases.items() if len(keys)]
        full = fit_models(source, experiment)
        for state in sorted(set(states_all[name][days])):
            tested = days[states_all[name][days] == state]
            matched = {other: chosen[states_all[other][chosen] == state] for other, chosen in bases.items()}
            source_state_days = sum(len(keys) for keys in matched.values())
            matched_locations = [((packets[other].table.fault_distance_m.to_numpy() if experiment == "fault" else packets[other].progress)[keys])
                                 for other, keys in matched.items()]
            s_lo, s_hi = bounds(np.concatenate(matched_locations)) if matched_locations else (np.nan, np.nan)
            native = packet.table.fault_distance_m.to_numpy() if experiment == "fault" else packet.progress
            t_lo, t_hi = bounds(native[tested])
            overlap = bool(max(s_lo, t_lo) <= min(s_hi, t_hi)) if np.isfinite(s_lo) else False
            source_state_events = sum(int(packets[other].tallies[keys].sum()) for other, keys in matched.items())
            withheld = fit_models(source, experiment, exclude=state) if full is not None and source_state_days else None
            if full is None:
                fit_set, status = {}, "insufficient_source"
            elif source_state_days == 0:
                fit_set, status = {"unseen": full}, "naturally_unseen"
            elif withheld is None:
                fit_set, status = {"seen": full}, "withholding_leaves_insufficient_source"
            else:
                fit_set, status = {"seen": full, "withheld": withheld}, "matched_removal"
            record = {"experiment": experiment, "protocol": protocol, "site": name, "combination": state,
                      "status": status, "threshold_j": threshold_for(name), "target_days": len(tested),
                      "target_events": int(packet.tallies[tested].sum()), "target_first": packet.dates[tested][0],
                      "target_last": packet.dates[tested][-1], "source_faces": ",".join(bases), "split_day": split,
                      "training_exclusive_cutoff": cutoff, "source_combination_days": source_state_days,
                      "source_combination_events": source_state_events, "source_same_cell_marginal_min": s_lo,
                      "source_same_cell_marginal_max": s_hi, "target_marginal_min": t_lo, "target_marginal_max": t_hi,
                      "raw_marginal_overlap": overlap,
                      "all_source_windows": json.dumps({other: [packets[other].dates[keys[0]], packets[other].dates[keys[-1]], len(keys)]
                                                        for other, keys in bases.items() if len(keys)})}
            comparisons.append(record)
            if fit_set:
                root = output if experiment == "fault" else output / experiment
                destination = root / protocol / name / state
                result = run_group(packet, tested, experiment, destination, fit_set, state)
                write_issue_masks(destination, packets, states_all, bases, name, tested, state, fit_set)
                summaries.append(result.assign(experiment=experiment, protocol=protocol, combination=state, support_status=status,
                                               raw_marginal_overlap=overlap))
            print(f"{experiment} | {protocol} | {name} {state}: {len(tested)} held-out dates, {source_state_days} in source cell, {status}", flush=True)
    return support_rows, comparisons, summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--experiments", nargs="+", choices=("fault", "progress"), default=("fault", "progress"))
    parser.add_argument("--also-run-whole-face-fault", action="store_true", help="Score explicitly unsupported cross-face raw ranges as marginal extrapolation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    packets = {name: Design(site) for name, site in load_all().items()}
    supports, comparisons, summaries = [], [], []
    for experiment in args.experiments:
        s, c, v = run(experiment, packets, args.output, args.also_run_whole_face_fault)
        supports.extend(s)
        comparisons.extend(c)
        summaries.extend(v)
    pd.DataFrame(supports).to_csv(args.output / "support.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.output / "comparison_support.csv", index=False)
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)
    metadata = {"near_front_to_mapped_fault_m_inclusive": NEAR_M, "rapid_lagged_seven_days_m_inclusive": RAPID_PER_WEEK_M,
                "late_normalized_panel_progress_inclusive": LATE_FRACTION, "earlier_time_embargo_days": GUARD_DAYS,
                "fault_support": "1208 and 7304 both have dated fault maps and advance. No raw front-to-fault distance overlap. The primary prospective 7304 split uses the earliest eligible issue whose embargoed training retains at least 10 engineering days in each cell and whose forward test has at least 10 far × rapid engineering days. Earlier 70% split tests time sensitivity. Whole-face numbers, when requested, represent marginal extrapolation.",
                "masks": "Exactly one pre-defined engineering cell is withheld where supported; never use held dates or outcome labels to select dates, cutoffs, or hyperparameters.",
                "cases": "First and middle of the engineering cohort; first observed event date also included for illustration if distinct.",
                "conditional_location": "Spatial log-linear point-process shape, normalized per issue. Common count model fits engineering main effects. Difference of two fitted location models is only one regularized local interaction. Evaluation uses exact native XY mass.",
                "availability": "Missing engineering fields are excluded. 'Slow' includes measured zero; it does not verify a shutdown. Other cohorts keep fixed face energy thresholds."}
    (args.output / "protocol.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
