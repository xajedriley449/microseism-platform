"""Compare original and corrected geometry on the next-day high-energy task."""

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

from count_attribution import _feature_matrix, _fit_arm, poisson_nll
from fields import Grid, mix_identity
from geometry_features import geometry_features
from refined_geometry_planes import refined_planes
from refined_geometry_tracks import refined_tracks
from run_mixed_strengths import THRESHOLDS, original_root
from site_data import HERE, load_site
from spatial_attribution import intervals
from trial_geometry_activity import BUDGETS, PHASES, RIDGES, budget_hits, contrasts
from trial_geometry_shape import tube_update


OUTPUT = HERE / "results_refined_line_plane" / "high_energy"
ARMS = {"baseline": (), "old_line": (0,), "old_plane": (1,), "old_both": (0, 1),
        "new_line": (2,), "new_plane": (3,), "new_both": (2, 3), "static_center": (4,)}
FEATURES = ("old_line", "old_plane", "new_line", "new_plane", "static_center")
COMPARISONS = [*((arm, "baseline") for arm in ARMS if arm != "baseline"),
               ("new_line", "old_line"), ("new_plane", "old_plane"), ("new_both", "old_both"),
               ("new_both", "new_line"), ("new_both", "new_plane"),
               ("old_line", "static_center"), ("new_line", "static_center"), ("selected", "baseline")]
COUNT_RIDGES = (0.01, 0.1, 1.0)
COMMON_M3 = 3_000_000.
SAMPLES = 1024


@dataclass(frozen=True)
class Issue:
    previous: slice
    cutoff: int
    end: int


class Catalogue:
    def __init__(self, site):
        self.site = site
        self.grid = Grid(site.bounds)
        self.tree = cKDTree(self.grid.query)
        self.xyz = site.events[["x", "y", "z"]].to_numpy()
        self.time = site.events.time.to_numpy()
        self.day = site.events.day.to_numpy()
        self.high = site.events.energy_j.to_numpy() >= site.threshold_j
        self.voxels = self.grid.locate(self.xyz)
        self.uniform = np.float32(1. / self.grid.size)
        self.volume_cells = max(1, min(self.grid.size, int(COMMON_M3 / self.grid.volume)))
        assert np.all(np.diff(self.time) >= 0.)

    def issue(self, day):
        start, cutoff, end = np.searchsorted(self.time, (day - 9, day, day + 1))
        return Issue(slice(start, cutoff), cutoff, end)

    def geometry(self, day, issue, query, tree=None):
        points, ages = self.xyz[issue.previous], day - self.day[issue.previous]
        trace = {}
        original = geometry_features(points, ages, query, trajectory_days=9, surface_days=9, audit=trace)
        query_tree = tree if tree is not None else cKDTree(query)
        static = np.zeros(len(query), dtype=np.float32)
        for track, fit in zip(trace["tracks"], trace["track_fits"], strict=True):
            center = np.median(fit.observed, axis=0)
            tube_update(static, query, query_tree, center, center, track.strength)
        return np.column_stack((original["trajectory"], original["surface"],
                                refined_tracks(points, ages, query, query_tree=query_tree),
                                refined_planes(points, ages, query, query_tree=query_tree), static))

    def base(self, day, issue):
        recent = issue.previous
        weights = np.exp((self.time[recent] - day) / self.site.tau)
        short = self.grid.blur(self.voxels[recent], weights, (40, 40, 5))
        eligible = self.voxels[:issue.cutoff][self.high[:issue.cutoff]]
        long = self.grid.blur(eligible, np.ones(len(eligible), dtype=np.float32), (100, 100, 25))
        mass = .93 * mix_identity(short, self.uniform) + .05 * mix_identity(long, self.uniform) + .02 * self.uniform
        mass /= mass.sum(dtype=np.float64)
        return mass.astype(np.float64)

    def targets(self, issue):
        indices = np.arange(issue.cutoff, issue.end)
        indices = indices[self.high[indices]]
        return indices, self.voxels[indices]


def train_fit(catalogue, rows):
    sampled, totals, counts = [], [], []
    for row in rows.itertuples(index=False):
        issue = catalogue.issue(row.day)
        _, targets = catalogue.targets(issue)
        assert len(targets) == row.n_cd
        cumulative = np.cumsum(catalogue.base(row.day, issue))
        cumulative /= cumulative[-1]
        strata = (np.arange(SAMPLES) + np.random.default_rng(621 + row.day).random(SAMPLES)) / SAMPLES
        subsample = np.searchsorted(cumulative, strata)
        unique, restore = np.unique(np.r_[subsample, targets], return_inverse=True)
        design = catalogue.geometry(row.day, issue, catalogue.grid.query[unique])
        sampled.append(design[restore[:SAMPLES]])
        totals.append(design[restore[SAMPLES:]].sum(axis=0, dtype=np.float64))
        counts.append(len(targets))

    n = np.asarray(counts) / sum(counts)
    target = np.asarray(totals).sum(axis=0) / sum(counts)
    designs = np.asarray(sampled, dtype=np.float64)
    candidates = {}
    for name, columns in ARMS.items():
        candidates[name] = [("off", np.zeros(len(FEATURES)))]
        if not columns:
            continue
        design = np.ascontiguousarray(designs[:, :, columns])
        observed = target[list(columns)]

        def objective(beta, ridge):
            logit = design @ beta
            normalizer = logsumexp(logit, axis=1)
            weighted = np.exp(logit - normalizer[:, None]) * n[:, None]
            score = n @ (normalizer - np.log(SAMPLES)) - observed @ beta + .5 * ridge * (beta @ beta)
            gradient = np.einsum("ij,ijk->k", weighted, design) - observed + ridge * beta
            return score, gradient

        for ridge in RIDGES:
            fit = minimize(objective, np.zeros(len(columns)), args=(ridge,), jac=True, method="L-BFGS-B",
                           options={"maxiter": 100, "gtol": 1e-7})
            if not fit.success or not np.isfinite(fit.fun):
                raise RuntimeError(f"Failed spatial fit for {catalogue.site.name} {name} ridge {ridge}: {fit.message}")
            beta = np.zeros(len(FEATURES))
            beta[list(columns)] = fit.x
            candidates[name].append((str(ridge), beta))
    return candidates


def validate(catalogue, rows, candidates):
    scores = {name: np.zeros(len(values)) for name, values in candidates.items()}
    events = 0
    for row in rows.itertuples(index=False):
        issue = catalogue.issue(row.day)
        _, targets = catalogue.targets(issue)
        assert len(targets) == row.n_cd
        full = catalogue.geometry(row.day, issue, catalogue.grid.query, catalogue.tree)
        chosen = full.any(axis=1)
        features = full[chosen].astype(np.float64)
        mass = catalogue.base(row.day, issue)
        mass /= mass.sum()
        active = mass[chosen]
        target_value = full[targets].sum(axis=0, dtype=np.float64)
        events += len(targets)
        for name, variants in candidates.items():
            for i, (_, beta) in enumerate(variants[1:], 1):
                normalizer = np.log1p(active @ np.expm1(features @ beta))
                scores[name][i] += len(targets) * normalizer - target_value @ beta

    selections, weights, best_loss = [], {}, {}
    for name, variants in candidates.items():
        best = min(range(len(variants)), key=lambda i: (round(scores[name][i] / events, 10), i))
        weights[name] = variants[best][1]
        best_loss[name] = scores[name][best] / events
        for i, (ridge, beta) in enumerate(variants):
            selections.append({"arm": name, "ridge": ridge, "chosen": i == best,
                               "validation_delta_nll": scores[name][i] / events,
                               **dict(zip(FEATURES, beta, strict=True))})
    selected = min(("baseline", "new_line", "new_plane", "new_both"),
                   key=lambda name: (round(best_loss[name], 10), len(ARMS[name]), name))
    return weights, pd.DataFrame(selections), selected


def absolute_hits(score, targets, limit):
    boundary = np.partition(score, len(score) - limit)[-limit]
    better = score > boundary
    selected = better[targets]
    ties = score[targets] == boundary
    if ties.any():
        selected[ties] = np.cumsum(score == boundary)[targets[ties]] <= limit - better.sum()
    return selected.astype(int)


def evaluate(catalogue, rows, weights, selected):
    tables = []
    for row in rows.itertuples(index=False):
        issue = catalogue.issue(row.day)
        indices, targets = catalogue.targets(issue)
        assert len(targets) == row.n_cd
        assert np.all(catalogue.day[indices] == row.day)
        features = catalogue.geometry(row.day, issue, catalogue.grid.query, catalogue.tree)
        baseline = np.log(catalogue.base(row.day, issue))
        result = {"site": catalogue.site.name, "day": row.day, "date": row.date,
                  "event_on_day": np.arange(1, len(targets) + 1), "catalogue_index": indices,
                  "voxel_id": targets, "energy_j": catalogue.site.events.energy_j.to_numpy()[indices]}
        scores = {}
        for name, beta in weights.items():
            key = tuple(beta)
            if key not in scores:
                logit = baseline + features @ beta if np.any(beta) else baseline
                scores[key] = (logsumexp(logit) - logit[targets], budget_hits(logit, targets),
                               absolute_hits(logit, targets, catalogue.volume_cells))
            nll, hits, absolute = scores[key]
            result[f"loss_{name}"] = nll
            for b, hit in zip(BUDGETS, hits.T, strict=True):
                result[f"hit_{b:g}_{name}"] = hit
            result[f"hit_common_{name}"] = absolute
        for key in ("loss", "hit_common", *(f"hit_{x:g}" for x in BUDGETS)):
            result[f"{key}_selected"] = result[f"{key}_{selected}"]
        tables.append(pd.DataFrame(result))
    events = pd.concat(tables, ignore_index=True)
    assert events.catalogue_index.is_unique
    return events


def verify_archive(events, site):
    previous = pd.read_csv(original_root(site) / site / "spatial_event_scores.csv", usecols=["date", "event_on_day", "voxel_id", "mask", "mass_nll"])
    previous = previous[previous["mask"].eq(0)]
    matched = events.merge(previous, on=["date", "event_on_day"], validate="1:1", suffixes=("", "_archived"))
    assert len(matched) == len(events)
    np.testing.assert_array_equal(matched.voxel_id, matched.voxel_id_archived)
    # The archived 32-arm float32 reduction differs from full-grid float64 sums.
    np.testing.assert_allclose(matched.loss_baseline, matched.mass_nll, rtol=0, atol=.02)
    return float(np.max(np.abs(matched.loss_baseline - matched.mass_nll)))


def spatial_summary(catalogue, events, selected):
    table = contrasts(events, COMPARISONS)
    table["selected_refined_arm"] = selected
    table["threshold_j"] = catalogue.site.threshold_j
    table["hits_common_m3"] = [events[f"hit_common_{name}"].sum() for name, _ in COMPARISONS]
    table["reference_hits_common_m3"] = [events[f"hit_common_{ref}"].sum() for _, ref in COMPARISONS]
    table["common_selected_m3"] = catalogue.volume_cells * catalogue.grid.volume
    return table


def count_data(catalogue, rows):
    metrics = []
    for row in rows.itertuples(index=False):
        issue = catalogue.issue(row.day)
        t = catalogue.time[issue.previous]
        high = catalogue.high[issue.previous]
        history = catalogue.xyz[issue.previous]
        subset = np.linspace(0, len(history) - 1, min(len(history), 60), dtype=int)
        values = catalogue.geometry(row.day, issue, history[subset]).mean(axis=0) if len(history) else np.zeros(len(FEATURES))
        metrics.append({"hist_total": np.log1p(len(t) / 9), "hist_cd": np.log1p(high.sum() / 9),
                        "hist_recent_cd": np.log1p(high[t >= row.day - 3].sum() / 3),
                        **dict(zip(FEATURES, values, strict=True))})
    return pd.DataFrame(metrics)


def count_scores(catalogue, days):
    values = count_data(catalogue, days)
    train, validation, evaluation = (days.split.eq(phase).to_numpy() for phase in PHASES)
    truth = days.n_cd.to_numpy()
    aliases = dict(zip(FEATURES, ("trajectory_old", "surface_old", "trajectory_new", "surface_new", "trajectory_static"), strict=True))
    design = _feature_matrix(values.rename(columns=aliases), train)
    base = [arr for key, arr in design.items() if key.startswith("hist_")]
    output = days.loc[evaluation, ["day", "date", "n_cd"]].copy()
    options = {}
    for name, indices in ARMS.items():
        extra = [design[aliases[FEATURES[i]]] for i in indices if aliases[FEATURES[i]] in design]
        design_matrix = np.column_stack(base + extra) if base or extra else np.empty((len(days), 0))
        mean, ridge, val_loss, converged = _fit_arm(design_matrix, truth, train, validation, COUNT_RIDGES)
        if not converged:
            raise RuntimeError(f"Count fit did not converge: {catalogue.site.name} {name}")
        options[name] = (val_loss, ridge)
        output[f"mean_{name}"] = mean[evaluation]
        output[f"loss_{name}"] = poisson_nll(truth[evaluation], mean[evaluation])
    selected = min(("baseline", "new_line", "new_plane", "new_both"),
                   key=lambda name: (round(options[name][0], 10), len(ARMS[name]), name))
    output["mean_selected"] = output[f"mean_{selected}"]
    output["loss_selected"] = output[f"loss_{selected}"]
    options["selected"] = options[selected]
    summary = []
    for name, ref in COMPARISONS:
        loss = output[f"loss_{name}"]
        gain = output[f"loss_{ref}"] - loss
        low, high = intervals(gain.to_numpy()[:, None], output.day.to_numpy())
        summary.append({"site": catalogue.site.name, "threshold_j": catalogue.site.threshold_j,
                        "arm": name, "reference": ref, "days": len(output), "events": output.n_cd.sum(),
                        "nll_per_day": loss.mean(), "nll_gain": gain.mean(), "low_14d": low.item(),
                        "high_14d": high.item(), "mae": (output[f"mean_{name}"] - output.n_cd).abs().mean(),
                        "reference_mae": (output[f"mean_{ref}"] - output.n_cd).abs().mean(),
                        "validation_nll": options[name][0], "ridge": options[name][1],
                        "selected_refined_arm": selected})
    return pd.DataFrame(summary), output.assign(site=catalogue.site.name)


def run_site(name, output):
    site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
    catalogue = Catalogue(site)
    days = site.days.sort_values("day")
    rows = days[days.n_cd.gt(0)]
    train, validation, evaluation = (rows[rows.split.eq(phase)] for phase in PHASES)
    assert train.day.max() < validation.day.min() <= validation.day.max() < evaluation.day.min()
    print(name, "next-day positive windows", [len(frame) for frame in (train, validation, evaluation)], flush=True)
    weights, selection, selected = validate(catalogue, validation, train_fit(catalogue, train))
    events = evaluate(catalogue, evaluation, weights, selected)
    archive_deviation = verify_archive(events, name)
    location = spatial_summary(catalogue, events, selected).assign(max_archive_float_reduction_delta=archive_deviation)
    counts, forecasts = count_scores(catalogue, days)
    for suffix, frame in (("location_summary", location), ("location_events", events), ("location_validation", selection),
                          ("count_summary", counts), ("count_forecasts", forecasts)):
        frame.to_csv(output / f"{name}_{suffix}.csv", encoding="utf-8-sig", index=False)
    print(name, "archived baseline and event keys verified", len(events), "events", len(forecasts), "count days", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sites = args.only or list(THRESHOLDS)
    with threadpool_limits(limits=1):
        if not args.collect:
            for site in sites:
                run_site(site, args.output)
        if args.collect or not args.only:
            for t in ("location_summary", "count_summary"):
                frames = [pd.read_csv(args.output / f"{site}_{t}.csv", dtype={"site": str}) for site in sites]
                pd.concat(frames, ignore_index=True).to_csv(args.output / f"{t}.csv", encoding="utf-8-sig", index=False)
            protocol = {"threshold_j": {site: THRESHOLDS[site] for site in sites}, "time": "Next day from Beijing 00:00",
                        "history": "Geometry and short KDE take calendar days D-9 through D-1",
                        "spatial_baseline": "Original KDE from catalogue coordinates with historic high event prior and uniform floor",
                        "count_baseline": "Poisson regression with past-nine-day all/high counts and past-three-day high count",
                        "arms": {name: [FEATURES[i] for i in columns] for name, columns in ARMS.items()},
                        "static_center": "Same original clusters and strengths, spatial centres equal median of their daily centres",
                        "validation": "Weights fitted on original training dates and selected on validation dates, then frozen",
                        "scoring": "Same held-out events and grid as prior day task; results paired in 14-day blocks",
                        "archive_check": "Checked event keys and voxels exactly. Archive float32 multicolumn reduction and current float64 scoring differ slightly. All current arms use float64.",
                        "spatial_budgets": [*BUDGETS, "3000000 m3 rounded down to whole cells"]}
            (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
