"""Prospective-input, paired 72-hour spatial distribution of all catalogue events."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from fields import Day, Grid
from geometry_features import geometry_features
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, as_days, load_site
from spatial_attribution import intervals, quadrature


OUTPUT = HERE / "results_geometry_review" / "activity"
HISTORY = 9
HORIZON = 3
ANCHOR = "2020-01-01"
PHASES = ("train", "validation", "evaluation")
RIDGES = (0.03, 0.3)
BUDGETS = (0.01, 0.025, 0.10)
COLUMNS = ("nearby_context", "legacy_track", "surface")
ARMS = {
    "kde": (),
    "kde_track": (1,),
    "kde_surface": (2,),
    "kde_both": (1, 2),
    "context": (0,),
    "context_track": (0, 1),
    "context_surface": (0, 2),
    "context_both": (0, 1, 2),
}


@dataclass(frozen=True)
class CovariateFrame:
    mass: np.ndarray
    features: np.ndarray
    targets: np.ndarray
    event_indices: np.ndarray


def normalize(field, uniform):
    total = field.sum(dtype=np.float64)
    if total > 0:
        return field.astype(np.float64) / total
    return np.full(len(field), uniform, dtype=np.float64)


class ActivityField:
    def __init__(self, site):
        self.site = site
        self.grid = Grid(site.bounds)
        self.points = site.events[["x", "y", "z"]].to_numpy(dtype=float)
        self.time = site.events.time.to_numpy()
        self.day = site.events.day.to_numpy()
        self.voxels = self.grid.locate(self.points)
        if np.any(np.diff(self.time) < 0):
            raise ValueError("Input catalogue must be sorted by time")

    def observation(self, day):
        first, cutoff, end = np.searchsorted(self.time, (day - HISTORY, day, day + HORIZON))
        past = slice(first, cutoff)
        ages = day - self.day[past]
        assert (ages >= 1).all() and (ages <= HISTORY).all()
        weights = np.exp(-(day - self.time[past]) / self.site.tau)
        recent_ids = self.voxels[past]
        uniform = 1 / self.grid.size
        recent = normalize(self.grid.blur(recent_ids, weights, (40, 40, 5)), uniform)
        broad = normalize(self.grid.blur(recent_ids, weights, (80, 80, 20)), uniform)
        background = normalize(self.grid.blur(self.voxels[:cutoff], np.ones(cutoff), (100, 100, 25)), uniform)
        floor = 0.05 * background + 0.02 * uniform
        baseline = 0.93 * recent + floor
        baseline /= baseline.sum()
        contrast = np.clip(np.log((0.93 * broad + floor) / baseline), -3.0, 3.0) / 3.0
        geometry = geometry_features(self.points[past], ages, self.grid.query,
                                     trajectory_days=HISTORY, surface_days=HISTORY)
        features = np.column_stack([contrast, geometry["trajectory"], geometry["surface"]]).astype(np.float32)
        return CovariateFrame(baseline, features, self.voxels[cutoff:end], np.arange(cutoff, end))


def issue_schedule(site):
    dates = site.days.sort_values("day").reset_index(drop=True)
    if dates.day.duplicated().any():
        raise ValueError(f"Duplicate eligible dates for {site.name}")
    anchor = int(as_days([ANCHOR])[0])
    phase = dict(zip(dates.day, dates.split, strict=True))
    dates = dates[(dates.day - anchor) % HORIZON == 0].copy()
    dates["eligible"] = [all(phase.get(day + ahead) == split for ahead in range(HORIZON))
                         for day, split in zip(dates.day, dates.split, strict=True)]
    stop = pd.to_datetime(dates.day + HORIZON, unit="D").dt.strftime("%Y-%m-%d")
    dates["target_end_exclusive"] = stop
    left = np.searchsorted(site.events.time, dates.day.to_numpy())
    right = np.searchsorted(site.events.time, dates.day.to_numpy() + HORIZON)
    count = pd.Series(right - left, index=dates.index)
    dates["catalogue_events"] = count.where(dates.eligible).astype("Int64")
    dates["score_conditional"] = dates.eligible & count.gt(0)
    return dates[["date", "day", "split", "target_end_exclusive", "eligible", "catalogue_events", "score_conditional"]]


def fit_weights(records):
    sampled = np.stack([record[0] for record in records]).astype(np.float64)
    counts = np.array([record[2] for record in records])
    observed = np.stack([record[1] for record in records]).sum(axis=0) / counts.sum()
    phase_weight = counts / counts.sum()
    sample_norm = np.log(sampled.shape[1])
    candidates = {}
    for arm, columns in ARMS.items():
        off = np.zeros(len(COLUMNS))
        candidates[arm] = [("off", off)]
        if not columns:
            continue
        features = np.ascontiguousarray(sampled[:, :, columns])
        target = observed[list(columns)]

        def objective(beta, penalty):
            logs = features @ beta
            total = logsumexp(logs, axis=1)
            probability = np.exp(logs - total[:, None]) * phase_weight[:, None]
            loss = phase_weight @ (total - sample_norm) - target @ beta + 0.5 * penalty * (beta @ beta)
            gradient = np.einsum("ij,ijk->k", probability, features) - target + penalty * beta
            return loss, gradient

        for penalty in RIDGES:
            fitted = minimize(objective, np.zeros(len(columns)), args=(penalty,), jac=True,
                              method="L-BFGS-B", options={"maxiter": 100, "gtol": 1e-7})
            if not fitted.success or not np.isfinite(fitted.fun):
                raise RuntimeError(f"{arm} spatial fit failed: {fitted.message}")
            beta = off.copy()
            beta[list(columns)] = fitted.x
            candidates[arm].append((str(penalty), beta))
    return candidates


def logits(observation, beta):
    return np.log(observation.mass) + observation.features @ beta


def training_records(field, rows):
    for row in rows.itertuples(index=False):
        obs = field.observation(row.day)
        assert len(obs.targets) == row.catalogue_events
        yield quadrature(row.day, Day(obs.features, obs.mass, obs.targets, {}), 1024, seed=621)


def select_weights(field, rows, candidates):
    loss = {name: np.zeros(len(items)) for name, items in candidates.items()}
    total = 0
    for row in rows.itertuples(index=False):
        obs = field.observation(row.day)
        assert len(obs.targets) == row.catalogue_events
        total += len(obs.targets)
        for name, items in candidates.items():
            for index, (_, beta) in enumerate(items):
                score = logits(obs, beta)
                loss[name][index] += len(obs.targets) * logsumexp(score) - score[obs.targets].sum()
    best, summary = {}, []
    for name, items in candidates.items():
        index = min(range(len(items)), key=lambda i: (round(loss[name][i] / total, 10), i))
        best[name] = items[index][1]
        summary.extend(dict(arm=name, ridge=penalty, selected=i == index, validation_events=total,
                            validation_mass_nll=loss[name][i] / total, **dict(zip(COLUMNS, beta, strict=True)))
                       for i, (penalty, beta) in enumerate(items))
    return best, pd.DataFrame(summary)


def budget_hits(score, event_ids):
    results = []
    observed = score[event_ids]
    for budget in BUDGETS:
        size = max(1, int(len(score) * budget))
        limit = np.partition(score, len(score) - size)[-size]
        hit = observed > limit
        ties = observed == limit
        if ties.any():
            num_ties = size - np.count_nonzero(score > limit)
            order = np.cumsum(score == limit)
            hit[ties] = order[event_ids[ties]] <= num_ties
        results.append(hit.astype(int))
    return np.column_stack(results)


def evaluate(field, rows, weights):
    tables = []
    for row in rows.itertuples(index=False):
        obs = field.observation(row.day)
        assert len(obs.targets) == row.catalogue_events
        events = field.site.events.iloc[obs.event_indices]
        assert (events.day.ge(row.day) & events.day.lt(row.day + HORIZON)).all()
        result = pd.DataFrame({"site": field.site.name, "date": row.date, "day": row.day,
                               "target_day": events.day.to_numpy(), "target_time": events.time.to_numpy(),
                               "catalogue_index": obs.event_indices, "voxel": obs.targets,
                               "energy_j": events.energy_j.to_numpy()})
        for name, beta in weights.items():
            score = logits(obs, beta)
            result[f"loss_{name}"] = logsumexp(score) - score[obs.targets]
            hit = budget_hits(score, obs.targets)
            for index, budget in enumerate(BUDGETS):
                result[f"hit_{budget:g}_{name}"] = hit[:, index]
        tables.append(result)
    events = pd.concat(tables, ignore_index=True)
    if not events.catalogue_index.is_unique:
        raise ValueError("Scored event repeated in supposedly nonoverlapping forecast windows")
    return events


def contrasts(events, comparisons, scope="all"):
    rows = []
    days = events.day.to_numpy()
    for name, reference in comparisons:
        differences = [events[f"loss_{reference}"] - events[f"loss_{name}"]]
        differences.extend(events[f"hit_{budget:g}_{name}"] - events[f"hit_{budget:g}_{reference}"]
                           for budget in BUDGETS)
        low, high = intervals(np.column_stack(differences), days)
        row = dict(site=events.site.iloc[0], arm=name, reference=reference, scope=scope,
                   event_windows=events.day.nunique(), events=len(events),
                   blocks_14d=len(np.unique((days - days.min()) // 14)),
                   test_nll=events[f"loss_{name}"].mean(), nll_gain=differences[0].mean(),
                   low_14d=low[0], high_14d=high[0])
        for index, budget in enumerate(BUDGETS, 1):
            row[f"hits_{budget:g}"] = events[f"hit_{budget:g}_{name}"].sum()
            row[f"reference_hits_{budget:g}"] = events[f"hit_{budget:g}_{reference}"].sum()
            row[f"hit_rate_gain_low_{budget:g}"] = low[index]
            row[f"hit_rate_gain_high_{budget:g}"] = high[index]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(events, selection, calendar):
    comparisons = [(name, "context" if name.startswith("context_") else "kde") for name in ARMS]
    ridge = selection.loc[selection.selected].set_index("arm").ridge
    result = contrasts(events, comparisons)
    return result.assign(ridge=result.arm.map(ridge), eligible_windows=int(calendar.loc[calendar.split.eq("evaluation"), "eligible"].sum()))


def selected_pairs(selection):
    selected = selection.loc[selection.selected].set_index("arm").validation_mass_nll
    key = lambda arm: (round(selected.loc[arm], 10), len(ARMS[arm]), arm)
    reference = min(("kde", "context"), key=key)
    model = min(ARMS, key=key)
    return model, reference


def earlier_calendar(calendar):
    calendar = calendar.loc[calendar.split.eq("train") & calendar.eligible].sort_values("day").copy()
    i, j = int(.6 * len(calendar)), int(.8 * len(calendar))
    calendar["split"] = np.repeat(PHASES, [i, j - i, len(calendar) - j])
    return calendar


def fit_and_score(field, calendar):
    name = field.site.name
    phases = [calendar.loc[calendar.split.eq(split) & calendar.score_conditional] for split in PHASES]
    if any(frame.empty for frame in phases):
        raise ValueError(f"Empty spatial phase for {name}: {[len(v) for v in phases]}")
    assert phases[0].day.max() + HORIZON <= phases[1].day.min()
    assert phases[1].day.max() + HORIZON <= phases[2].day.min()
    print(f"{name} valid event-bearing windows: {[len(x) for x in phases]}", flush=True)
    candidates = fit_weights(list(training_records(field, phases[0])))
    weights, selection = select_weights(field, phases[1], candidates)
    events = evaluate(field, phases[2], weights)
    return selection, events


def save_site(output, name, calendar, selection, events):
    summary = summarize(events, selection, calendar)
    calendar.assign(site=name).to_csv(output / f"{name}_issues.csv", index=False, encoding="utf-8-sig")
    selection.assign(site=name).to_csv(output / f"{name}_selection.csv", index=False, encoding="utf-8-sig")
    events.to_csv(output / f"{name}_events.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / f"{name}_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def run(output, sites, *, reuse=False, earlier=False):
    output.mkdir(parents=True, exist_ok=True)
    earlier_output = output / "earlier"
    if earlier:
        earlier_output.mkdir(parents=True, exist_ok=True)
    summaries, bands, choices, earlier_summaries, earlier_choices = [], [], [], [], []
    with threadpool_limits(limits=1):
        for name in sites:
            if reuse:
                calendar = pd.read_csv(output / f"{name}_issues.csv")
                selection = pd.read_csv(output / f"{name}_selection.csv")
                events = pd.read_csv(output / f"{name}_events.csv", dtype={"site": str})
                summary = summarize(events, selection, calendar)
            else:
                field = ActivityField(load_site(name, THRESHOLDS[name], zhaolou_local=True))
                calendar = issue_schedule(field.site)
                selection, events = fit_and_score(field, calendar)
                summary = save_site(output, name, calendar, selection, events)
            summaries.append(summary)
            print(summary[["site", "arm", "events", "nll_gain", "low_14d", "high_14d"]].round(5).to_string(index=False),
                  flush=True)
            comparison = selected_pairs(selection)
            choices.append(contrasts(events, [comparison]))
            compare_bands = [("kde_track", "kde"), ("kde_surface", "kde"), ("kde_both", "kde"),
                             ("context_track", "context"), ("context_surface", "context"), ("context_both", "context"),
                             comparison]
            threshold = THRESHOLDS[name]
            for scope, labels in (("below_site_cutoff", events.energy_j.lt(threshold)),
                                  ("at_or_above_site_cutoff", events.energy_j.ge(threshold))):
                if labels.any():
                    bands.append(contrasts(events.loc[labels], list(dict.fromkeys(compare_bands)), scope).assign(cutoff_j=threshold))
            if earlier:
                if reuse:
                    field = ActivityField(load_site(name, threshold, zhaolou_local=True))
                early = earlier_calendar(calendar)
                if not all(early[early.score_conditional].split.eq(phase).any() for phase in PHASES):
                    print(f"{name}: earlier chronological split has an empty conditional phase", flush=True)
                    early.assign(site=name).to_csv(earlier_output / f"{name}_issues.csv", index=False, encoding="utf-8-sig")
                    continue
                early_selection, early_events = fit_and_score(field, early)
                assert early_events.target_day.max() < events.day.min()
                record = save_site(earlier_output, name, early, early_selection, early_events)
                earlier_summaries.append(record)
                earlier_choices.append(contrasts(early_events, [selected_pairs(early_selection)]))
                print("Earlier", record[["site", "arm", "events", "nll_gain", "low_14d", "high_14d"]].round(5).to_string(index=False), flush=True)
    pd.concat(summaries, ignore_index=True).to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(bands, ignore_index=True).to_csv(output / "energy_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.concat(choices, ignore_index=True).to_csv(output / "validation_selected.csv", index=False, encoding="utf-8-sig")
    if earlier_summaries:
        pd.concat(earlier_summaries, ignore_index=True).to_csv(earlier_output / "summary.csv", index=False, encoding="utf-8-sig")
        pd.concat(earlier_choices, ignore_index=True).to_csv(earlier_output / "validation_selected.csv", index=False, encoding="utf-8-sig")
    settings = {
        "task": "p(voxel | in-domain catalogue event in the next 72 hours)",
        "labels": "Actual direct XYZ catalogue events at all energies; no rasterized target, threshold or shape labels",
        "catalogue_eligibility": "Existing site filters and frozen phase days; target D,D+1,D+2 eligible and within one phase",
        "issue_clock": "Beijing 00:00, fixed disjoint starts counted from " + ANCHOR,
        "history": "D-9 through D-1, recency-weighted recent KDE and geometry; broader background uses D-1 and earlier only",
        "baseline": "0.93 recent KDE (40,40,5m) + 0.05 broad past-only KDE (100,100,25m) + 0.02 uniform",
        "context": "clipped log ratio of 80,80,20 m recent KDE to the recent component with same smoothing mixture",
        "geometry": "existing 9-day trajectory-centre and local plane-patch fields, default bandwidth 60m",
        "training": "1024 deterministic stratified importance samples per origin, penalties 0.03/0.3; exact earlier validation chooses penalty or zero",
        "test": "Exact whole-grid normalization, common event rows and 1%/2.5%/10% volume; event-weighted 14-day paired block bootstrap",
        "validation_selected": "Lowest validation loss among all arms compared with lowest validation loss among the two geometry-free arms",
        "energy_sensitivity": "Same frozen-model heldout event losses, stratified only at the previously locked site-specific high-energy cutoff; no refitting",
        "earlier_sensitivity": "Inside the original train phase only, chronologically split already-eligible issue windows 60/20/20 before event-conditioning",
        "sites": sites,
    }
    (output / "protocol.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS, default=list(THRESHOLDS))
    parser.add_argument("--reuse-primary", action="store_true", help="Read previously scored frozen holdout event arrays")
    parser.add_argument("--earlier", action="store_true", help="Run the additional chronological sensitivity inside the original train phase")
    args = parser.parse_args()
    run(args.output, args.only, reuse=args.reuse_primary, earlier=args.earlier)
