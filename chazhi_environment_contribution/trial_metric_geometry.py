"""Hold the catalogue baseline fixed while testing distance geometry and finer fits."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from metric_line_feature import metric_line
from metric_plane_feature import metric_plane
from refined_geometry_planes import refined_planes
from refined_geometry_tracks import refined_tracks
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site
from trial_activity_rolling import build_folds
from trial_geometry_activity import BUDGETS, PHASES, RIDGES, budget_hits, contrasts, issue_schedule
from trial_refined_activity import GeometryActivity, fixed_hits
from trial_refined_high_energy import Catalogue


OUTPUT = HERE / "results_metric_line_plane"
ARCHIVE = HERE / "results_refined_line_plane"
TASKS = ("high_energy", "activity")
WIDTHS_M = (60., 45., 30.)
REPRESENTATIONS = ("kernel", "metric")
KINDS = {"line": (0,), "plane": (1,), "both": (0, 1)}
SAMPLES = 1024
COMMON_VOLUME = 3_000_000.
METHODS = {"kernel": (refined_tracks, refined_planes), "metric": (metric_line, metric_plane)}
ARMS = tuple((representation, width, kind) for representation in REPRESENTATIONS for width in WIDTHS_M for kind in KINDS)
FEATURES = tuple((method, width, dim) for method in REPRESENTATIONS for width in WIDTHS_M for dim in range(2))
FIXED = {f"{method}_60_{kind}": (method, 60., kind) for method in REPRESENTATIONS for kind in KINDS}
COMPARISONS = (
    *((f"{method}_{scale}_{kind}", "kde") for method in REPRESENTATIONS for scale in ("60", "fine") for kind in KINDS),
    *((f"metric_60_{kind}", f"kernel_60_{kind}") for kind in KINDS),
    *((f"{method}_fine_{kind}", f"{method}_60_{kind}") for method in REPRESENTATIONS for kind in KINDS),
    *((f"metric_fine_{kind}", f"kernel_fine_{kind}") for kind in KINDS),
    ("selected", "kde"),
)


@dataclass(frozen=True)
class Inputs:
    points: np.ndarray
    ages: np.ndarray
    mass: np.ndarray
    indices: np.ndarray
    voxels: np.ndarray


class Replay:
    def __init__(self, site, task):
        self.site, self.task = site, task
        self.source = Catalogue(site) if task == "high_energy" else GeometryActivity(site)
        self.grid = self.source.grid
        self.tree = self.source.tree if task == "high_energy" else self.source.query_tree

    def inputs(self, day):
        source = self.source
        if self.task == "activity":
            points, ages, mass, lo, hi = source.ingredients(day)
            indices = np.arange(lo, hi)
            return Inputs(points, ages, mass, indices, source.voxels[indices])
        issue = source.issue(day)
        indices, voxels = source.targets(issue)
        return Inputs(source.xyz[issue.previous], day - source.day[issue.previous], source.base(day, issue), indices, voxels)


def build_design(data, query, tree, requested):
    columns = {}
    for method, width, index in requested:
        score = METHODS[method][index](data.points, data.ages, query, bandwidth_m=width, query_tree=tree)
        columns[method, width, index] = score
    return columns


def snapshot(replay, row):
    data = replay.inputs(row.day)
    assert ((data.ages >= 1) & (data.ages <= 9)).all()
    assert len(data.voxels) == row.count
    return data


def quadrature(replay, dated, cache):
    samples, target_sums, counts = [], [], []
    for row in dated.itertuples(index=False):
        if row.day not in cache:
            data = snapshot(replay, row)
            cumulative = data.mass.cumsum()
            cumulative /= cumulative[-1]
            strata = (np.arange(SAMPLES) + np.random.default_rng(621 + row.day).random(SAMPLES)) / SAMPLES
            selected = np.searchsorted(cumulative, strata)
            unique, restore = np.unique(np.r_[selected, data.voxels], return_inverse=True)
            points = replay.grid.query[unique]
            matrix = np.column_stack(list(build_design(data, points, cKDTree(points), FEATURES).values()))
            target_sum = matrix[restore[SAMPLES:]].sum(axis=0, dtype=np.float64 if replay.task == "high_energy" else None)
            cache[row.day] = matrix[restore[:SAMPLES]], target_sum, row.count
        sample, target_sum, count = cache[row.day]
        assert count == row.count
        samples.append(sample)
        target_sums.append(target_sum)
        counts.append(row.count)
    n = np.asarray(counts, dtype=float)
    return np.asarray(samples, dtype=np.float64), np.asarray(target_sums, dtype=np.float64).sum(axis=0) / n.sum(), n / n.sum()


def fit(replay, dated, cache):
    samples, observed, event_weights = quadrature(replay, dated, cache)
    column_index = {key: i for i, key in enumerate(FEATURES)}
    fits = {}
    for method, width, kind in ARMS:
        indices = [column_index[method, width, i] for i in KINDS[kind]]
        x = np.ascontiguousarray(samples[..., indices])
        y = observed[indices]

        def objective(beta, ridge):
            logit = x @ beta
            normalizer = logsumexp(logit, axis=1)
            weighted = np.exp(logit - normalizer[:, None]) * event_weights[:, None]
            value = event_weights @ (normalizer - np.log(SAMPLES)) - y @ beta + .5 * ridge * (beta @ beta)
            gradient = np.einsum("ij,ijk->k", weighted, x) - y + ridge * beta
            return value, gradient

        variants = [("off", np.zeros(len(indices)))]
        for ridge in RIDGES:
            result = minimize(objective, np.zeros(len(indices)), args=(ridge,), jac=True, method="L-BFGS-B",
                              options={"maxiter": 100, "gtol": 1e-7})
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"Spatial optimizer failed for {(method, width, kind)}: {result.message}")
            variants.append((str(ridge), result.x))
        fits[method, width, kind] = variants
    return fits


def validation(replay, dated, fits):
    delta = {key: np.zeros(len(options)) for key, options in fits.items()}
    total = 0
    for row in dated.itertuples(index=False):
        data = snapshot(replay, row)
        design = build_design(data, replay.grid.query, replay.tree, FEATURES)
        base = data.mass / data.mass.sum()
        total += row.count
        for key, options in fits.items():
            method, width, kind = key
            columns = np.column_stack([design[method, width, i] for i in KINDS[kind]])
            used = columns.any(axis=1)
            x = columns[used].astype(np.float64)
            p = base[used]
            y = columns[data.voxels].sum(axis=0, dtype=np.float64)
            for i, (_, beta) in enumerate(options[1:], 1):
                delta[key][i] += row.count * np.log1p(p @ np.expm1(x @ beta)) - y @ beta

    records, frozen, losses = [], {}, {}
    for key, variants in fits.items():
        method, width, kind = key
        values = delta[key] / total
        index = min(range(len(values)), key=lambda i: (round(values[i], 10), i))
        frozen[key], losses[key] = variants[index][1], values[index]
        for i, ((ridge, beta), value) in enumerate(zip(variants, values, strict=True)):
            row = {"method": method, "width_m": width, "kind": kind, "ridge": ridge,
                   "nll_delta_from_kde": value, "selected_at_width": i == index, "events": total}
            row.update({f"beta_{j}": b for j, b in zip(KINDS[kind], beta, strict=True)})
            records.append(row)
    plans = {**FIXED}
    for method in REPRESENTATIONS:
        for kind in KINDS:
            key = min(((method, w, kind) for w in WIDTHS_M[1:]), key=lambda k: (round(losses[k], 10), -k[1]))
            plans[f"{method}_fine_{kind}"] = key
    selected = min(plans, key=lambda p: (round(losses[plans[p]], 10), len(KINDS[plans[p][2]]), p))
    plans["selected"] = plans[selected] if round(losses[plans[selected]], 10) < 0 else None
    chosen = pd.DataFrame([{"arm": name, "method": key[0], "width_m": key[1], "kind": key[2],
                            "validation_delta_nll": losses[key], "feature_active": bool(np.any(frozen[key]))}
                           for name, key in plans.items() if key is not None])
    return plans, frozen, pd.DataFrame(records), chosen


def evaluate(replay, dated, plans, frozen):
    features = sorted({(method, width, j) for key in plans.values() if key is not None
                       for method, width, kind in [key] for j in KINDS[kind]})
    fixed_cells = min(replay.grid.size, int(COMMON_VOLUME / replay.grid.volume))
    frames = []
    for row in dated.itertuples(index=False):
        data = snapshot(replay, row)
        base = np.log(data.mass)
        design = build_design(data, replay.grid.query, replay.tree, features)
        targets = data.voxels
        result = dict(site=replay.site.name, day=row.day, date=row.date, catalogue_index=data.indices,
                      voxel=targets, energy_j=replay.site.events.energy_j.to_numpy()[data.indices])
        scores = {}
        for name, key in {"kde": None, **plans}.items():
            cache_key = key if key is not None and np.any(frozen[key]) else None
            if cache_key not in scores:
                score = base.copy()
                if cache_key is not None:
                    method, width, kind = key
                    for j, coefficient in zip(KINDS[kind], frozen[key], strict=True):
                        score += coefficient * design[method, width, j].astype(np.float64)
                loss = logsumexp(score) - score[targets]
                scores[cache_key] = loss, budget_hits(score, targets), fixed_hits(score, targets, fixed_cells)
            loss, hit, fixed = scores[cache_key]
            result[f"loss_{name}"] = loss
            for j, budget in enumerate(BUDGETS):
                result[f"hit_{budget:g}_{name}"] = hit[:, j]
            result[f"hit_fixed_{name}"] = fixed
        frames.append(pd.DataFrame(result))
    events = pd.concat(frames, ignore_index=True)
    assert events.catalogue_index.is_unique
    return events


def check_comparability(events, name, task, period="frozen"):
    if task == "activity":
        suffix = "events" if period == "frozen" else "early_events"
        path = ARCHIVE / task / f"{name}_{suffix}.csv"
        old_base = "kde"
        old_geometry = "refined_"
    else:
        path = ARCHIVE / task / f"{name}_location_events.csv"
        old_base = "baseline"
        old_geometry = "new_"
    archive = pd.read_csv(path)
    if period != "frozen":
        archive = archive[archive.period.eq(period)]
    np.testing.assert_array_equal(events.catalogue_index, archive.catalogue_index)
    np.testing.assert_array_equal(events.voxel, archive["voxel" if task == "activity" else "voxel_id"])
    np.testing.assert_allclose(events.loss_kde, archive[f"loss_{old_base}"], rtol=0, atol=1e-9)
    for kind in KINDS:
        np.testing.assert_allclose(events[f"loss_kernel_60_{kind}"], archive[f"loss_{old_geometry}{kind}"], rtol=0, atol=2e-6)


def select_and_score(replay, train, valid, test, cache, period):
    horizon = 3 if replay.task == "activity" else 1
    assert train.day.max() + horizon <= valid.day.min() and valid.day.max() + horizon <= test.day.min()
    print(replay.site.name, replay.task, period, "windows", [len(frame) for frame in (train, valid, test)], flush=True)
    fits = fit(replay, train, cache)
    plans, frozen, validation_rows, chosen = validation(replay, valid, fits)
    events = evaluate(replay, test, plans, frozen)
    check_comparability(events, replay.site.name, replay.task, period)
    return events, validation_rows, chosen


def summary_table(events, replay):
    summary = contrasts(events, COMPARISONS).assign(task=replay.task, threshold_j=replay.site.threshold_j)
    summary["hits_3000000m3"] = [events[f"hit_fixed_{arm}"].sum() for arm, _ in COMPARISONS]
    summary["reference_hits_3000000m3"] = [events[f"hit_fixed_{ref}"].sum() for _, ref in COMPARISONS]
    return summary


def run(site_name, task, output, earlier):
    site = load_site(site_name, THRESHOLDS[site_name], zhaolou_local=True)
    replay = Replay(site, task)
    if task == "activity":
        calendar = issue_schedule(site).rename(columns={"catalogue_events": "count"})
        dated = calendar[calendar.score_conditional]
    else:
        dated = site.days[site.days.n_cd.gt(0)].rename(columns={"n_cd": "count"})
    directory = output / task
    directory.mkdir(parents=True, exist_ok=True)
    if earlier:
        eligible = calendar[calendar.eligible & calendar.split.isin(["train", "validation"])].sort_values("day")
        cache, frames, summaries, fitted, choices = {}, [], [], [], []
        for period, view in build_folds(eligible):
            valid_rows = view[view.score_conditional]
            subsets = [valid_rows[valid_rows.inner_phase.eq(phase)] for phase in PHASES]
            events, validation_rows, chosen = select_and_score(replay, *subsets, cache, period)
            frames.append(events.assign(period=period))
            summaries.append(summary_table(events, replay).assign(period=period))
            fitted.append(validation_rows.assign(period=period))
            choices.append(chosen.assign(period=period))
        joined = pd.concat(frames, ignore_index=True)
        assert joined.catalogue_index.is_unique
        summaries.append(summary_table(joined, replay).assign(period="pooled_early"))
        for suffix, tables in (("summary", summaries), ("events", frames), ("validation", fitted), ("selected", choices)):
            pd.concat(tables, ignore_index=True).to_csv(directory / f"{site_name}_earlier_{suffix}.csv", encoding="utf-8-sig", index=False)
        print(site_name, task, "matched all three earlier archived folds", len(joined), flush=True)
        return
    train, valid, test = (dated[dated.split.eq(phase)].sort_values("day") for phase in PHASES)
    events, validation_rows, chosen = select_and_score(replay, train, valid, test, {}, "frozen")
    summary = summary_table(events, replay)
    summary = summary.merge(chosen[["arm", "method", "width_m", "feature_active"]], how="left", on="arm", validate="m:1")
    for suffix, frame in (("summary", summary), ("events", events), ("validation", validation_rows), ("selected", chosen)):
        frame.to_csv(directory / f"{site_name}_{suffix}.csv", encoding="utf-8-sig", index=False)
    print(site_name, task, "matched exact event keys and previous kernel 60 m", len(events), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--earlier", action="store_true", help="Run the three earlier 72-hour folds")
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    if args.earlier and args.task != "activity":
        parser.error("--earlier requires --task activity")
    sites = args.only or list(THRESHOLDS)
    with threadpool_limits(limits=1):
        if not args.collect:
            for site in sites:
                run(site, args.task, args.output, args.earlier)
        if args.collect or not args.only:
            directory = args.output / args.task
            prefix = "earlier_" if args.earlier else ""
            frames = [pd.read_csv(directory / f"{site}_{prefix}summary.csv", dtype={"site": str}) for site in sites]
            pd.concat(frames, ignore_index=True).to_csv(directory / f"{prefix}summary.csv", encoding="utf-8-sig", index=False)
            protocol = {"task": args.task, "earlier": args.earlier, "sites": sites, "fit_scales_m": WIDTHS_M,
                        "fixed_control_m": 60., "fine_choices_m": WIDTHS_M[1:], "geometry_history_days": 9,
                        "line": "Closest Euclidean point on the unchanged fitted finite segment. Gaussian scale 0.45 times fit scale.",
                        "plane": "Euclidean distance to the unchanged filled central ellipse; retained Z gates and per-patch normal decay scale.",
                        "control": "Previous corrected kernels, at identical nominal extraction scales, compared on the same fixed archive event set.",
                        "grid": "Unchanged original grid (nominal 25 by 25 by 10 m)",
                        "scoring": "Same history-only KDE. 14-day paired block intervals, 1/2.5/10% and 3 million m3 volume hit budgets.",
                        "validation": "Exact probability likelihood in past validation window. Choose ridge or zero, and choose 30/45 m only for fine group."}
            (directory / f"{prefix}protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
