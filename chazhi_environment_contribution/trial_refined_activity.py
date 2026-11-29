"""Paired 72-hour geometry-only forecast with original and revised feature fields."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from geometry_features import geometry_features
from refined_geometry_planes import fit_refined_patches, refined_planes
from refined_geometry_tracks import refined_tracks
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site
from spatial_attribution import intervals
from trial_activity_rolling import audit_labels, build_folds
from trial_geometry_activity import (
    ActivityField, BUDGETS, CovariateFrame, HISTORY, HORIZON, PHASES,
    budget_hits, contrasts, fit_weights, issue_schedule, normalize,
)


OUTPUT = HERE / "results_refined_line_plane" / "activity"
ARCHIVE = HERE / "results_geometry_review" / "activity"
EARLIER_ARCHIVE = HERE / "results_activity_planes" / "rolling"
N_SAMPLES = 1024
COMMON_VOLUME_M3 = 3_000_000.
COLUMNS = ("original_line", "original_plane", "refined_line", "refined_plane")
OLD_ARMS = {"original_line": "kde_track", "original_plane": "kde_surface", "original_both": "kde_both"}
COMPARISONS = (
    *((key, "kde") for key in (*OLD_ARMS, "refined_line", "refined_plane", "refined_both")),
    *((f"refined_{kind}", f"original_{kind}") for kind in ("line", "plane", "both")),
    ("refined_both", "refined_plane"), ("refined_both", "refined_line"),
    ("original_both", "original_plane"), ("original_both", "original_line"),
    ("selected_refined", "kde"), ("selected_refined", "selected_original"),
)


class GeometryActivity(ActivityField):
    """Original KDE and outcomes, with just the four geometry covariates."""

    def __init__(self, site):
        super().__init__(site)
        self.query_tree = cKDTree(self.grid.query)

    def ingredients(self, day):
        start, cutoff, end = np.searchsorted(self.time, (day - HISTORY, day, day + HORIZON))
        ages = day - self.day[start:cutoff]
        assert ((ages >= 1) & (ages <= HISTORY)).all()
        recent = self.grid.blur(self.voxels[start:cutoff], np.exp(-(day - self.time[start:cutoff]) / self.site.tau),
                                (40, 40, 5))
        background = self.grid.blur(self.voxels[:cutoff], np.ones(cutoff), (100, 100, 25))
        uniform = 1. / self.grid.size
        floor = 0.05 * normalize(background, uniform) + 0.02 * uniform
        base = 0.93 * normalize(recent, uniform) + floor
        base /= base.sum()
        return self.points[start:cutoff], ages, base, cutoff, end

    def fields(self, points, ages, query, tree=None):
        if tree is None:
            tree = cKDTree(query)
        original = geometry_features(points, ages, query, trajectory_days=HISTORY, surface_days=HISTORY)
        revised_line = refined_tracks(points, ages, query, query_tree=tree)
        revised_plane = refined_planes(points, ages, query, query_tree=tree)
        return np.column_stack((original["trajectory"], original["surface"], revised_line, revised_plane)).astype(np.float32)

    def observation(self, day):
        points, ages, base, cutoff, end = self.ingredients(day)
        fields = self.fields(points, ages, self.grid.query, self.query_tree)
        return CovariateFrame(base, fields, self.voxels[cutoff:end], np.arange(cutoff, end))

    def sample(self, day):
        points, ages, base, cutoff, end = self.ingredients(day)
        target = self.voxels[cutoff:end]
        rng = np.random.default_rng(621 + int(day))
        strata = (np.arange(N_SAMPLES) + rng.random(N_SAMPLES)) / N_SAMPLES
        cumulative = base.cumsum(dtype=np.float64)
        cumulative /= cumulative[-1]
        sample = np.searchsorted(cumulative, strata)
        query_rows, inverse = np.unique(np.concatenate([sample, target]), return_inverse=True)
        columns = self.fields(points, ages, self.grid.query[query_rows])[inverse]
        return columns[:N_SAMPLES], columns[N_SAMPLES:].sum(axis=0), len(target)


def build_candidates(records):
    """Use the original training optimizer, with a zero placeholder in its context column."""
    candidates = {"kde": [("off", np.zeros(len(COLUMNS)))]}
    for version, start in (("original", 0), ("refined", 2)):
        adapted = [(np.column_stack((np.zeros(len(x), dtype=x.dtype), x[:, start:start+2])),
                    np.concatenate((np.zeros(1, dtype=y.dtype), y[start:start+2])), n) for x, y, n in records]
        internals = fit_weights(adapted)
        for kind, old_key in (("line", "kde_track"), ("plane", "kde_surface"), ("both", "kde_both")):
            candidates[f"{version}_{kind}"] = []
            for penalty, beta in internals[old_key]:
                full = np.zeros(len(COLUMNS))
                full[start:start+2] = beta[1:]
                candidates[f"{version}_{kind}"].append((penalty, full))
    return candidates


def select(field, rows, candidates):
    loss = {name: np.zeros(len(items)) for name, items in candidates.items()}
    total = 0
    for row in rows.itertuples(index=False):
        obs = field.observation(row.day)
        assert len(obs.targets) == row.catalogue_events
        total += len(obs.targets)
        log_base = np.log(obs.mass)
        for name, items in candidates.items():
            for index, (_, beta) in enumerate(items):
                score = log_base + obs.features @ beta
                loss[name][index] += len(obs.targets) * logsumexp(score) - score[obs.targets].sum()
    weights, summaries = {}, []
    for name, items in candidates.items():
        winner = min(range(len(items)), key=lambda i: (round(loss[name][i] / total, 10), i))
        weights[name] = items[winner][1]
        summaries.extend(dict(arm=name, ridge=penalty, selected=i == winner, validation_events=total,
                              validation_mass_nll=loss[name][i] / total, **dict(zip(COLUMNS, beta, strict=True)))
                         for i, (penalty, beta) in enumerate(items))
    summary = pd.DataFrame(summaries)
    preference = summary[summary.selected].set_index("arm").validation_mass_nll
    choices = {}
    for version in ("original", "refined"):
        ranked = ("kde", f"{version}_line", f"{version}_plane", f"{version}_both")
        choices[version] = min(ranked, key=lambda arm: (round(preference.loc[arm], 10), ranked.index(arm)))
    return weights, summary, choices


def fixed_hits(score, event_ids, size):
    target_scores = score[event_ids]
    boundary = np.partition(score, len(score) - size)[-size]
    better, equal = target_scores > boundary, target_scores == boundary
    if equal.any():
        left = size - np.count_nonzero(score > boundary)
        better[equal] = np.cumsum(score == boundary)[event_ids[equal]] <= left
    return better.astype(np.int8)


def evaluate(field, rows, weights, choices):
    out = []
    common_size = min(field.grid.size, int(COMMON_VOLUME_M3 / field.grid.volume))
    assert common_size >= 1
    live = dict(weights)
    live.update({f"selected_{version}": weights[arm] for version, arm in choices.items()})
    for row in rows.itertuples(index=False):
        obs = field.observation(row.day)
        labels = field.site.events.iloc[obs.event_indices]
        result = dict(site=field.site.name, date=row.date, day=row.day, target_day=labels.day.to_numpy(),
                      target_time=labels.time.to_numpy(), catalogue_index=obs.event_indices, voxel=obs.targets,
                      energy_j=labels.energy_j.to_numpy(), common_volume_m3=common_size * field.grid.volume,
                      chosen_original=choices["original"], chosen_refined=choices["refined"])
        log_base = np.log(obs.mass)
        scores = {}
        for arm, beta in live.items():
            key = tuple(beta)
            if key not in scores:
                score = log_base + obs.features @ beta
                scores[key] = (logsumexp(score) - score[obs.targets], budget_hits(score, obs.targets),
                               fixed_hits(score, obs.targets, common_size))
            loss, hits, fixed = scores[key]
            result[f"loss_{arm}"] = loss
            for index, budget in enumerate(BUDGETS):
                result[f"hit_{budget:g}_{arm}"] = hits[:, index]
            result[f"hit_3Mm3_{arm}"] = fixed
        out.append(pd.DataFrame(result))
    events = pd.concat(out, ignore_index=True)
    audit_labels(field, rows, events)
    return events


def score_phase(field, phase, sample_cache):
    train, validate, test = phase
    assert train.day.max() + HORIZON <= validate.day.min()
    assert validate.day.max() + HORIZON <= test.day.min()
    for row in train.itertuples(index=False):
        if row.day not in sample_cache:
            sample_cache[row.day] = field.sample(row.day)
        assert row.catalogue_events == sample_cache[row.day][2]
    candidates = build_candidates([sample_cache[day] for day in train.day])
    beta, selection, choices = select(field, validate, candidates)
    events = evaluate(field, test, beta, choices)
    return selection, events, choices


def compare_archive(new, old):
    for key in ("day", "target_day", "catalogue_index", "voxel"):
        np.testing.assert_array_equal(new[key], old[key])
    np.testing.assert_allclose(new.target_time, old.target_time, rtol=0, atol=1e-9)
    for arm, old_name in {"kde": "kde", **OLD_ARMS}.items():
        np.testing.assert_allclose(new[f"loss_{arm}"], old[f"loss_{old_name}"], rtol=0, atol=3e-9)
        for budget in BUDGETS:
            np.testing.assert_array_equal(new[f"hit_{budget:g}_{arm}"], old[f"hit_{budget:g}_{old_name}"])


def check_causal(field, day):
    original = field.observation(day)
    modified = field.site.events.copy()
    xmin, xmax = field.site.bounds[0]
    modified.loc[modified.day.ge(day), "x"] = .4 * xmin + .6 * xmax
    altered = GeometryActivity(replace(field.site, events=modified)).observation(day)
    np.testing.assert_array_equal(original.mass, altered.mass)
    np.testing.assert_array_equal(original.features, altered.features)


def summarize(events, period, threshold, scope="all"):
    summary = contrasts(events, COMPARISONS, scope)
    fixed_deltas = np.stack([events[f"hit_3Mm3_{arm}"] - events[f"hit_3Mm3_{ref}"] for arm, ref in COMPARISONS], axis=1)
    low, high = intervals(fixed_deltas, events.day.to_numpy())
    summary["hits_3Mm3"] = [events[f"hit_3Mm3_{arm}"].sum() for arm, _ in COMPARISONS]
    summary["reference_hits_3Mm3"] = [events[f"hit_3Mm3_{ref}"].sum() for _, ref in COMPARISONS]
    summary["hit_rate_gain_low_3Mm3"] = low
    summary["hit_rate_gain_high_3Mm3"] = high
    return summary.assign(period=period, site_cutoff_j=threshold, common_volume_m3=events.common_volume_m3.iloc[0],
                          first_issue=events.date.min(), last_issue=events.date.max(),
                          chosen_original=";".join(events.chosen_original.unique()),
                          chosen_refined=";".join(events.chosen_refined.unique()))


def gap_diagnostics(output, sites):
    """Stratify fixed-model scores by whether any historical patch was split."""
    window_tables, summaries = [], []
    for name in sites:
        outcomes = output / f"{name}_events.csv"
        if not outcomes.is_file():
            continue
        site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
        points = site.events[["x", "y", "z"]].to_numpy(dtype=float)
        times = site.events.time.to_numpy()
        days = site.events.day.to_numpy()
        phases = [(outcomes, "frozen"), (output / f"{name}_early_events.csv", "pooled_early")]
        for path, period in phases:
            if not path.is_file():
                continue
            events = pd.read_csv(path, dtype={"site": str})
            per_day = []
            for day, cohort in events.groupby("day", sort=True):
                start, stop = np.searchsorted(times, (day - HISTORY, day))
                diag = {}
                fit_refined_patches(points[start:stop], day - days[start:stop], 60., "refit", diagnostics=diag)
                per_day.append(dict(site=name, day=day, date=cohort.date.iloc[0], period=period,
                                    target_events=len(cohort), **diag))
            windows = pd.DataFrame(per_day)
            window_tables.append(windows)
            split = windows.loc[windows.split_patches.gt(0), "day"]
            for scope, affected in (("gap_screen_fired", True), ("no_gap_screen", False)):
                section = events[events.day.isin(split).eq(affected)]
                if not len(section):
                    continue
                summaries.append(summarize(section, period, THRESHOLDS[name], scope).loc[
                    lambda frame: frame.arm.eq("refined_plane") & frame.reference.isin(("kde", "original_plane"))])
    if window_tables:
        pd.concat(window_tables, ignore_index=True).to_csv(output / "gap_screen_windows.csv", index=False, encoding="utf-8-sig")
        pd.concat(summaries, ignore_index=True).to_csv(output / "gap_screen_summary.csv", index=False, encoding="utf-8-sig")


def print_results(summary):
    example = summary[summary.arm.isin(["refined_line", "refined_plane", "refined_both"]) & summary.reference.eq("kde")]
    print(example[["site", "period", "arm", "events", "nll_gain", "low_14d", "high_14d", "hits_3Mm3"]]
          .round(5).to_string(index=False), flush=True)


def run_site(name, output, earlier):
    output.mkdir(parents=True, exist_ok=True)
    threshold = THRESHOLDS[name]
    field = GeometryActivity(load_site(name, threshold, zhaolou_local=True))
    calendar = issue_schedule(field.site)
    origins = calendar[calendar.score_conditional]
    frozen_phases = [origins[origins.split.eq(phase)] for phase in PHASES]
    print(name, "frozen", [len(rows) for rows in frozen_phases], flush=True)
    cache = {}
    selection, events, _ = score_phase(field, frozen_phases, cache)
    archive = pd.read_csv(ARCHIVE / f"{name}_events.csv")
    compare_archive(events, archive)
    check_causal(field, int(events.day.min()))
    combined = [summarize(events, "frozen", threshold)]
    for scope, mask in (("below_existing_cutoff", events.energy_j.lt(threshold)),
                        ("at_or_above_existing_cutoff", events.energy_j.ge(threshold))):
        if mask.any():
            combined.append(summarize(events[mask], "frozen", threshold, scope))
    selection.assign(site=name, period="frozen").to_csv(output / f"{name}_selection.csv", index=False, encoding="utf-8-sig")
    events.assign(period="frozen").to_csv(output / f"{name}_events.csv", index=False, encoding="utf-8-sig")
    frozen_summary = pd.concat(combined, ignore_index=True)
    frozen_summary.to_csv(output / f"{name}_summary.csv", index=False, encoding="utf-8-sig")
    print_results(frozen_summary[frozen_summary.scope.eq("all")])
    if earlier:
        print(name, "earlier rolls", flush=True)
        earlier_eligible = calendar[calendar.eligible & calendar.split.isin(("train", "validation"))]
        old_early = pd.read_csv(EARLIER_ARCHIVE / f"{name}_events.csv")
        early_tables, early_selection, early_metrics = [], [], []
        for fold, schedule in build_folds(earlier_eligible):
            observed = schedule[schedule.score_conditional]
            partitions = [observed[observed.inner_phase.eq(phase)] for phase in PHASES]
            if not all(len(p) for p in partitions):
                continue
            chosen, scored, _ = score_phase(field, partitions, cache)
            compare_archive(scored, old_early[old_early.period.eq(fold)])
            early_tables.append(scored.assign(period=fold))
            early_selection.append(chosen.assign(site=name, period=fold))
            early_metrics.append(summarize(scored, fold, threshold))
        early = pd.concat(early_tables, ignore_index=True)
        assert early.catalogue_index.is_unique and early.target_day.max() < events.day.min()
        pooled = summarize(early, "pooled_early", threshold)
        pd.concat(early_selection, ignore_index=True).to_csv(output / f"{name}_early_selection.csv", index=False, encoding="utf-8-sig")
        early.to_csv(output / f"{name}_early_events.csv", index=False, encoding="utf-8-sig")
        pd.concat([*early_metrics, pooled], ignore_index=True).to_csv(output / f"{name}_early_summary.csv", index=False, encoding="utf-8-sig")
        print_results(pooled)


def combine(output, sites):
    paths = [output / f"{site}_{suffix}summary.csv" for site in sites for suffix in ("", "early_")]
    frames = [pd.read_csv(path, dtype={"site": str}) for path in paths if path.is_file()]
    pd.concat(frames, ignore_index=True).to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    gap_diagnostics(output, sites)
    protocol = {
        "task": "Conditional XYZ of all observed in-domain catalogue events in next 72 h",
        "clock": "Historical fixed Beijing 00:00; unchanged common and same-phase non-overlapping issue windows",
        "base": "Unchanged pure coordinate-history KDE: 93% recent, 5% historical smoothing and 2% uniform floor",
        "arms": "KDE only, original and refined line only, plane only or line and plane; no extra environment variables",
        "fit": "Same deterministic 1024 KDE quadrature, ridge candidates 0.03/0.3 or zero, earlier exact validation per arm",
        "history": "Geometry and recent KDE use D−9 through D−1 only",
        "comparison": "Exact full-grid conditional mass NLL, 1%/2.5%/10% and common 3,000,000 m3 rounded down to whole cells",
        "intervals": "14-day issue block bootstrap, event weighted, 1,200 resamples, absent below three blocks",
        "cutoffs": "Frozen all-energy models stratified at pre-existing cutoffs; no refitting on energy subsets",
        "gap_diagnostic": "Fixed-model scores grouped by whether a forecast window split any original historical patch",
        "checks": "Verified previous KDE and original geometry eventwise loss/budget hits, exact event IDs/XYZ, and future XYZ invariance",
        "sites": sites,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS, default=list(THRESHOLDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--earlier", action="store_true")
    parser.add_argument("--site-files-only", action="store_true", help="Keep multi-process outputs independent")
    parser.add_argument("--combine-only", action="store_true")
    args = parser.parse_args()
    if not args.combine_only:
        with threadpool_limits(limits=1):
            for name in args.only:
                run_site(name, args.output, args.earlier)
    if not args.site_files_only:
        combine(args.output, args.only)
