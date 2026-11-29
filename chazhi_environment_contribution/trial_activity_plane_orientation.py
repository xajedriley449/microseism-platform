"""Test the contribution of local plane orientation to 72h raw catalogue maps."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from fields import Grid
from geometry_features import PlanePatch, _plane_patches
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site
from trial_geometry_activity import (ActivityField, BUDGETS, HISTORY, HORIZON, budget_hits,
                                     contrasts, issue_schedule, normalize)


OUTPUT = HERE / "results_activity_planes" / "orientation"
KDE_WIDTHS = ((25, 25, 5), (40, 40, 5), (40, 40, 12), (60, 60, 8), (80, 80, 20))
DECAY_FACTORS = (0.5, 1., 2.)
PATCH_WIDTHS = (45., 60., 90.)
REPRESENTATIONS = ("sphere", "horizontal", "oriented")
RIDGES = (0.01, 0.1, 1.0)
SAMPLES = 2048
GRIDS = {"original": (25., 25., 10.), "coarse": (50., 50., 20.), "fine": (12.5, 12.5, 5.)}
COMPARISONS = (("kde_tuned", "kde_original"), ("sphere", "kde_tuned"), ("horizontal", "kde_tuned"),
               ("oriented", "kde_tuned"), ("oriented", "sphere"), ("oriented", "horizontal"),
               ("matched_horizontal", "matched_sphere"), ("matched_oriented", "matched_horizontal"),
               ("matched_oriented", "matched_sphere"), ("directional", "same_scale_horizontal"))


def kde_specs():
    original = ((40, 40, 5), 1.)
    return [original] + [(width, decay) for width in KDE_WIDTHS for decay in DECAY_FACTORS
                          if (width, decay) != original]


@dataclass(frozen=True)
class History:
    start: int
    cutoff: int
    end: int


class PlaneField(ActivityField):
    def __init__(self, site, steps):
        super().__init__(site)
        if tuple(steps) != GRIDS["original"]:
            self.grid = Grid(site.bounds, steps)
            self.voxels = self.grid.locate(self.points)
        self.tree = cKDTree(self.grid.query)
        self.uniform = 1. / self.grid.size

    def indices(self, day):
        view = History(*np.searchsorted(self.time, (day - HISTORY, day, day + HORIZON)))
        assert view.cutoff == 0 or self.time[view.cutoff - 1] < day
        return view

    def floor(self, view):
        broad = self.grid.blur(self.voxels[:view.cutoff], np.ones(view.cutoff), (100., 100., 25.))
        return 0.05 * normalize(broad, self.uniform) + 0.02 * self.uniform

    def reference(self, day, view, settings, floor):
        width, decay = settings
        recent = slice(view.start, view.cutoff)
        weights = np.exp((self.time[recent] - day) / (self.site.tau * decay))
        raw = self.grid.blur(self.voxels[recent], weights, width)
        base = .93 * normalize(raw, self.uniform) + floor
        return base / base.sum(dtype=np.float64)

    def patches(self, day, view, width):
        recent = slice(view.start, view.cutoff)
        return _plane_patches(self.points[recent], day - self.day[recent], width)


def represented(patch):
    normal, short, long = patch.scales
    pair = np.sqrt(short * long)
    return (PlanePatch(patch.center, np.eye(3), np.repeat(np.cbrt(normal * short * long), 3), patch.strength),
            PlanePatch(patch.center, np.eye(3), np.array([pair, pair, normal]), patch.strength), patch)


def patch_columns(patches, query, tree):
    values = np.zeros((len(query), len(REPRESENTATIONS)), dtype=np.float32)
    for patch in patches:
        for col, variant in enumerate(represented(patch)):
            nearby = np.asarray(tree.query_ball_point(variant.center, 3 * variant.scales.max()), dtype=int)
            offset = ((query[nearby] - variant.center) @ variant.basis) / variant.scales
            r2 = np.einsum("ij,ij->i", offset, offset)
            kernels = variant.strength * np.exp(-.5 * r2)
            kernels[r2 > 9.] = 0.
            values[nearby, col] = np.maximum(values[nearby, col], kernels)
    return values


def choose_kde(field, validation):
    options = kde_specs()
    scores = np.zeros(len(options))
    count = 0
    for row in validation.itertuples(index=False):
        view = field.indices(row.day)
        target = field.voxels[view.cutoff:view.end]
        assert len(target) == row.catalogue_events
        count += len(target)
        floor = field.floor(view)
        for i, option in enumerate(options):
            reference = field.reference(row.day, view, option, floor)
            scores[i] -= np.log(reference[target]).sum()
    picked = min(range(len(options)), key=lambda i: (round(scores[i] / count, 10), i))
    table = pd.DataFrame({"kde_width_xyz_m": ["/".join(map(str, width)) for width, _ in options],
                          "decay_factor": [decay for _, decay in options], "validation_nll": scores / count,
                          "selected": np.arange(len(options)) == picked})
    return options[picked], table


def fit_values(field, rows, settings):
    features, target_sums, counts = [], [], []
    for row in rows.itertuples(index=False):
        view = field.indices(row.day)
        target = field.voxels[view.cutoff:view.end]
        assert len(target) == row.catalogue_events
        probability = field.reference(row.day, view, settings, field.floor(view))
        cumulative = np.cumsum(probability, dtype=float)
        cumulative /= cumulative[-1]
        sample = (np.arange(SAMPLES) + np.random.default_rng(2471 + row.day).random(SAMPLES)) / SAMPLES
        sampled = np.searchsorted(cumulative, sample)
        query_ids, inverse = np.unique(np.r_[sampled, target], return_inverse=True)
        query = field.grid.query[query_ids]
        tree = cKDTree(query)
        values = np.column_stack([patch_columns(field.patches(row.day, view, width), query, tree)
                                  for width in PATCH_WIDTHS])
        features.append(values[inverse[:SAMPLES]])
        target_sums.append(values[inverse[SAMPLES:]].sum(axis=0, dtype=np.float64))
        counts.append(len(target))
    return np.stack(features).astype(np.float64), np.stack(target_sums), np.asarray(counts)


def fit_coefficients(values, expected, counts):
    variants = []
    event_total = counts.sum()
    for index in range(values.shape[2]):
        samples = np.ascontiguousarray(values[..., index])
        target = expected[:, index].sum() / event_total
        options = [("off", 0.)]
        for ridge in RIDGES:
            def derivative(beta):
                tilted = np.exp(beta * samples)
                sample_mean = (tilted * samples).sum(axis=1) / tilted.sum(axis=1)
                return (counts @ sample_mean) / event_total - target + ridge * beta

            if derivative(0.) < -1.e-10:
                beta = brentq(derivative, 0., target / ridge + 1.)
                options.append((str(ridge), beta))
        variants.append(options)
    return variants


def score_and_choose(field, rows, settings, candidates):
    losses = [np.zeros(len(settings_)) for settings_ in candidates]
    events = 0
    for row in rows.itertuples(index=False):
        view = field.indices(row.day)
        target = field.voxels[view.cutoff:view.end]
        assert len(target) == row.catalogue_events
        events += len(target)
        base = field.reference(row.day, view, settings, field.floor(view))
        for scale_i, width in enumerate(PATCH_WIDTHS):
            values = patch_columns(field.patches(row.day, view, width), field.grid.query, field.tree)
            for type_i in range(len(REPRESENTATIONS)):
                index = scale_i * len(REPRESENTATIONS) + type_i
                feature = values[:, type_i]
                support = feature > 0
                x = feature[support].astype(np.float64)
                mass = base[support]
                observed = feature[target].sum(dtype=np.float64)
                for i, (_, beta) in enumerate(candidates[index]):
                    if beta:
                        losses[index][i] += len(target) * np.log1p(mass @ np.expm1(beta * x)) - beta * observed
    rows, by_scale, best_at_scale = [], {}, {}
    for scale_i, width in enumerate(PATCH_WIDTHS):
        for type_i, shape in enumerate(REPRESENTATIONS):
            index = scale_i * len(REPRESENTATIONS) + type_i
            best = min(range(len(candidates[index])), key=lambda i: (round(losses[index][i] / events, 10), i))
            for i, (penalty, beta) in enumerate(candidates[index]):
                row = {"width_m": width, "shape": shape, "ridge": penalty, "beta": beta,
                       "validation_nll_gain": -losses[index][i] / events, "chosen_at_scale": i == best,
                       "chosen_scale": False, "validation_events": events}
                rows.append(row)
                if i == best:
                    best_at_scale[shape, width] = row
                    by_scale[f"{shape}_{width:g}"] = (shape, width, beta)
    winning = {shape: max(PATCH_WIDTHS, key=lambda w: (round(best_at_scale[shape, w]["validation_nll_gain"], 10),
                                                       w == 60.)) for shape in REPRESENTATIONS}
    for shape, width in winning.items():
        by_scale[shape] = by_scale[f"{shape}_{width:g}"]
        best_at_scale[shape, width]["chosen_scale"] = True
    for shape in REPRESENTATIONS:
        by_scale[f"matched_{shape}"] = by_scale[f"{shape}_60"]
    # Freeze placebos at the very same scale that selected the oriented arm.
    orient_width = winning["oriented"]
    by_scale["directional"] = by_scale["oriented"]
    by_scale["same_scale_horizontal"] = by_scale[f"horizontal_{orient_width:g}"]
    return by_scale, pd.DataFrame(rows)


def evaluate(field, rows, settings, variants):
    destination, coverage = [], []
    original = kde_specs()[0]
    for row in rows.itertuples(index=False):
        view = field.indices(row.day)
        target = field.voxels[view.cutoff:view.end]
        assert len(target) == row.catalogue_events
        used = field.site.events.iloc[view.cutoff:view.end]
        df = pd.DataFrame({"site": field.site.name, "day": row.day, "date": row.date, "catalogue_index": np.arange(view.cutoff, view.end),
                           "target_day": used.day.to_numpy(), "energy_j": used.energy_j.to_numpy(), "voxel": target})
        floor = field.floor(view)
        base = np.log(field.reference(row.day, view, settings, floor))
        logits = {"kde_tuned": base, "kde_original": np.log(field.reference(row.day, view, original, floor))}
        prior_fields = {}
        for name, (shape, width, beta) in variants.items():
            if not beta:
                logits[name] = base
                continue
            if width not in prior_fields:
                patches = field.patches(row.day, view, width)
                x = patch_columns(patches, field.grid.query, field.tree)
                prior_fields[width] = x
                coverage.append({"day": row.day, "date": row.date, "width_m": width, "patches": len(patches),
                                 "target_events": len(target), "target_oriented_support": int((x[target, 2] > 0).sum())})
            logits[name] = base + (beta * prior_fields[width][:, REPRESENTATIONS.index(shape)]).astype(np.float64)
        scores = {}
        for name, vector in logits.items():
            key = ("base" if vector is base else "original" if name == "kde_original" else variants[name])
            if key not in scores:
                scores[key] = logsumexp(vector) - vector[target], budget_hits(vector, target)
            loss, hits = scores[key]
            df[f"loss_{name}"] = loss
            for j, budget in enumerate(BUDGETS):
                df[f"hit_{budget:g}_{name}"] = hits[:, j]
        destination.append(df)
    events = pd.concat(destination, ignore_index=True)
    assert events.catalogue_index.is_unique
    return events, pd.DataFrame(coverage)


def run_site(name, grid, output, fixed_kde=False):
    site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
    field = PlaneField(site, GRIDS[grid])
    calendar = issue_schedule(site)
    valid = calendar[calendar.score_conditional]
    train, validation, evaluation = (valid[valid.split.eq(phase)] for phase in ("train", "validation", "evaluation"))
    assert train.day.max() + HORIZON <= validation.day.min() and validation.day.max() + HORIZON <= evaluation.day.min()
    if fixed_kde:
        option = kde_specs()[0]
        kde = pd.DataFrame({"kde_width_xyz_m": ["/".join(map(str, option[0]))], "decay_factor": [option[1]],
                            "selected": [True]})
    else:
        option, kde = choose_kde(field, validation)
    candidates = fit_coefficients(*fit_values(field, train, option))
    variants, selection = score_and_choose(field, validation, option, candidates)
    scores, coverage = evaluate(field, evaluation, option, variants)
    summary = contrasts(scores, COMPARISONS).assign(grid=grid)
    sensitivity = []
    for width in PATCH_WIDTHS:
        arms = {shape: f"{shape}_{width:g}" for shape in REPRESENTATIONS}
        pairs = [(value, "kde_tuned") for value in arms.values()]
        pairs.extend([(arms["oriented"], arms["sphere"]), (arms["oriented"], arms["horizontal"])])
        sensitivity.append(contrasts(scores, pairs).assign(width_m=width, grid=grid))
    base = (output / "fixed_kde" if fixed_kde else output) / grid / name
    base.mkdir(parents=True, exist_ok=True)
    for filename, frame in (("summary", summary), ("scale_sensitivity", pd.concat(sensitivity, ignore_index=True)),
                            ("kde_selection", kde), ("plane_selection", selection),
                            ("event_scores", scores), ("support", coverage), ("issues", calendar)):
        frame.to_csv(base / f"{filename}.csv", index=False, encoding="utf-8-sig")
    (base / "model.json").write_text(json.dumps({"site": name, "grid": grid, "voxel_shape": field.grid.shape,
                                                  "voxel_volume_m3": field.grid.volume, "kde": option,
                                                  "kde_fixed": fixed_kde,
                                                  "variants": variants}, indent=2), encoding="utf-8")
    print(name, grid, option, flush=True)
    print(summary[["arm", "reference", "nll_gain", "low_14d", "high_14d"]].round(5).to_string(index=False), flush=True)


def same_strength(name, grid, output, fixed_kde=False, source_grid=None):
    """Swap geometry while holding every fitted weight and kernel volume fixed."""
    root = output / "fixed_kde" if fixed_kde else output
    source_grid = source_grid or grid
    base = root / grid / name
    model_path = root / source_grid / name / "model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
    calendar = issue_schedule(site)
    rows = calendar[calendar.split.eq("evaluation") & calendar.score_conditional]
    _, width, beta = model["variants"]["oriented"]
    variants = {shape: (shape, width, beta) for shape in REPRESENTATIONS}
    field = PlaneField(site, GRIDS[grid])
    scores, _ = evaluate(field, rows, model["kde"], variants)
    pairs = (("oriented", "horizontal"), ("oriented", "sphere"), ("horizontal", "sphere"))
    summary = contrasts(scores, pairs).assign(grid=grid, source_grid=source_grid, width_m=width, shared_beta=beta)
    filename = "same_strength.csv" if source_grid == grid else f"same_strength_from_{source_grid}.csv"
    base.mkdir(parents=True, exist_ok=True)
    summary.to_csv(base / filename, index=False, encoding="utf-8-sig")
    print(name, grid, width, beta, flush=True)
    print(summary[["arm", "reference", "nll_gain", "low_14d", "high_14d"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--grid", choices=GRIDS, default="original")
    parser.add_argument("--fixed-kde", action="store_true", help="Use the previously fixed 40/40/5 m base and nominal decay")
    parser.add_argument("--same-strength", action="store_true", help="Reuse saved validation choices without refitting")
    parser.add_argument("--source-grid", choices=GRIDS, help="Load matched weights and radii from a different grid")
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    if args.source_grid and not args.same_strength:
        parser.error("--source-grid requires --same-strength")
    with threadpool_limits(limits=1):
        for face in args.only or THRESHOLDS:
            if args.same_strength:
                same_strength(face, args.grid, args.output, args.fixed_kde, args.source_grid)
            else:
                run_site(face, args.grid, args.output, args.fixed_kde)
