"""Paired single-feature geometry corrections to the frozen spatial core."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from fields import Fields
from geometry_features import _plane_patches, geometry_features
from run_mixed_strengths import THRESHOLDS, original_root, score
from site_data import HERE, load_site
from spatial_attribution import intervals

OUTPUT = HERE / "results_geometry_review" / "shape"
FEATURES = ("legacy_endpoint", "static_centroid", "finite_motion_tube", "legacy_plane", "stable_plane")
REPLACEMENTS = {"static_centroid": "legacy_endpoint", "finite_motion_tube": "legacy_endpoint",
                "stable_plane": "legacy_plane"}
BASE_MASK = 7
BANDWIDTH_M = 60.0
TRACK_SCALE_M = 0.45 * BANDWIDTH_M
PLANE_MATCH_DISTANCE_M = 45.0
PLANE_MATCH_NORMAL_COSINE = float(np.cos(np.deg2rad(25.0)))
RIDGES = (0.005, 0.05, 0.5)


@dataclass(frozen=True)
class WeightedDay:
    targets: int
    target_feature_sum: float
    feature: np.ndarray
    probability: np.ndarray


def tube_update(values, query, tree, start, end, strength):
    segment = end - start
    length = float(np.linalg.norm(segment))
    centre = (start + end) / 2.0
    indices = np.asarray(tree.query_ball_point(centre, 3.0 * TRACK_SCALE_M + length / 2.0), dtype=int)
    delta = query[indices] - start
    if length:
        offset = np.clip((delta @ segment) / length ** 2, 0.0, 1.0)
        delta -= offset[:, None] * segment
    distance2 = np.sum((delta / TRACK_SCALE_M) ** 2, axis=1)
    local = strength * np.exp(-0.5 * distance2)
    local[distance2 > 9.0] = 0.0
    values[indices] = np.maximum(values[indices], local)


def matched_planes(full, early, late):
    if not full or not early or not late:
        return []
    earliest = np.stack([p.center for p in early])
    latest = np.stack([p.center for p in late])
    early_normals = np.stack([p.basis[:, 0] for p in early])
    late_normals = np.stack([p.basis[:, 0] for p in late])

    def corroborated(patch, centres, normals):
        close = np.linalg.norm(centres - patch.center, axis=1) <= PLANE_MATCH_DISTANCE_M
        parallel = np.abs(normals @ patch.basis[:, 0]) >= PLANE_MATCH_NORMAL_COSINE
        return np.any(close & parallel)

    return [p for p in full if corroborated(p, earliest, early_normals) and corroborated(p, latest, late_normals)]


def patch_field(patches, query, tree):
    values = np.zeros(len(query), dtype=np.float32)
    for patch in patches:
        indices = np.asarray(tree.query_ball_point(patch.center, 3.0 * patch.scales.max()), dtype=int)
        delta = ((query[indices] - patch.center) @ patch.basis) / patch.scales
        distance2 = np.sum(delta ** 2, axis=1)
        local = patch.strength * np.exp(-0.5 * distance2)
        local[distance2 > 9.0] = 0.0
        values[indices] = np.maximum(values[indices], local)
    return values


def spatial_day(field, tree, beta, day):
    obs = field.build(day)
    query = field.grid.query
    base_logits = np.log(obs.mass.astype(np.float64)) + obs.features[:, :12] @ beta[:12]
    recent, _, _ = field.rows(day)
    points, ages = field.points[recent], day - field.day[recent]
    audit = {}
    # Query one point to recover the historical fit objects without rasterizing legacy fields twice.
    geometry_features(points, ages, query[:1], trajectory_days=9, surface_days=9, audit=audit)
    static = np.zeros(len(query), dtype=np.float32)
    tube = np.zeros(len(query), dtype=np.float32)
    moving = 0
    for track, fit in zip(audit["tracks"], audit["track_fits"], strict=True):
        centre = np.median(fit.observed, axis=0)
        tube_update(static, query, tree, centre, centre, track.strength)
        if fit.moving:
            end = fit.fitted[0]
            moving += 1
        else:
            end = track.center
        tube_update(tube, query, tree, track.center, end, track.strength)
    old = ages >= 5
    patches_early = _plane_patches(points[old], ages[old], BANDWIDTH_M)
    patches_late = _plane_patches(points[~old], ages[~old], BANDWIDTH_M)
    stable = matched_planes(audit["patches"], patches_early, patches_late)
    stable_field = patch_field(stable, query, tree)
    fields = (obs.features[:, 12], static, tube, obs.features[:, 13], stable_field)
    info = {"tracks": len(audit["tracks"]), "moving_tracks": moving,
            "full_plane_patches": len(audit["patches"]), "stable_plane_patches": len(stable)}
    return base_logits, obs.targets, dict(zip(FEATURES, fields, strict=True)), info


def compressed_feature(probability, targets, feature):
    active = feature > 0
    return WeightedDay(len(targets), float(feature[targets].sum(dtype=np.float64)),
                       feature[active].astype(np.float64), probability[active])


def mean_delta(coef, rows, ridge):
    loss, derivative, n_events = 0.0, 0.0, 0
    for row in rows:
        scaled = coef * row.feature
        normalizer = 1.0 + row.probability @ np.expm1(scaled)
        loss += row.targets * np.log(normalizer) - coef * row.target_feature_sum
        derivative += row.targets * ((row.probability * row.feature) @ np.exp(scaled)) / normalizer - row.target_feature_sum
        n_events += row.targets
    return loss / n_events + ridge * coef ** 2 / 2.0, derivative / n_events + ridge * coef


def fit_coefficient(train, validation):
    options = [(0.0, "off", 0.0)]
    for ridge in RIDGES:
        def objective(arg):
            loss, derivative = mean_delta(arg[0], train, ridge)
            return loss, np.array([derivative])

        opt = minimize(objective, np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-15.0, 15.0)],
                       options={"maxiter": 100, "gtol": 1e-8, "ftol": 1e-13})
        if not opt.success:
            raise RuntimeError(f"Spatial scalar fit failed: {opt.message}")
        coef = float(opt.x[0])
        options.append((mean_delta(coef, validation, 0.0)[0], ridge, coef))
    return min(options, key=lambda row: round(row[0], 11))


def compute_site(name):
    site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
    field = Fields(site)
    tree = cKDTree(field.grid.query)
    root = original_root(name)
    with np.load(root / "spatial_weights.npz") as archive:
        beta = archive[name][:, BASE_MASK].astype(np.float64)
    assert len(beta) == 14 and np.all(beta[12:] == 0.0)
    dates = site.days.loc[site.days.n_cd.gt(0)].sort_values("day")
    phase_dates = {phase: dates.loc[dates.split.eq(phase)] for phase in ("train", "validation", "evaluation")}
    assert phase_dates["train"].day.max() < phase_dates["validation"].day.min() < phase_dates["evaluation"].day.min()
    assert phase_dates["validation"].day.max() < phase_dates["evaluation"].day.min()
    training = {}
    for phase in ("train", "validation"):
        source = {feature: [] for feature in FEATURES}
        for row in phase_dates[phase].itertuples(index=False):
            base, targets, maps, _ = spatial_day(field, tree, beta, row.day)
            assert len(targets) == row.n_cd
            probability = np.exp(base - logsumexp(base))
            for feature, values in maps.items():
                source[feature].append(compressed_feature(probability, targets, values))
        training[phase] = source
        print(name, phase, len(phase_dates[phase]), flush=True)
    fits = {feature: fit_coefficient(training["train"][feature], training["validation"][feature])
            for feature in FEATURES}
    old = pd.read_csv(root / name / "spatial_event_scores.csv")
    old = old[old["mask"].eq(BASE_MASK)].sort_values(["date", "event_on_day"]).reset_index(drop=True)
    saved = []
    coverage = []
    for row in phase_dates["evaluation"].itertuples(index=False):
        base, targets, maps, diag = spatial_day(field, tree, beta, row.day)
        assert len(targets) == row.n_cd
        losses, hits = score(base, targets)
        frame = pd.DataFrame({"site": name, "date": row.date, "day": row.day,
                              "event_on_day": np.arange(1, len(targets) + 1, dtype=np.int64),
                              "voxel_id": targets.astype(np.int64, copy=False),
                              "nll_base": losses, "hit_base": hits.astype(int)})
        for feature, values in maps.items():
            losses, hits = score(base + fits[feature][2] * values, targets)
            frame["nll_" + feature] = losses
            frame["hit_" + feature] = hits.astype(int)
        saved.append(frame)
        coverage.append({"site": name, "date": row.date, "n_target": len(targets), **diag})
    events = pd.concat(saved, ignore_index=True)
    assert len(events) == len(old)
    keys = ["date", "event_on_day", "voxel_id"]
    pd.testing.assert_frame_equal(events[keys], old[keys])
    # Older archive scored all arms with contiguous float32 reductions.
    archived_base = old.mass_nll.to_numpy()
    max_archive_deviation = float(np.max(np.abs(events.nll_base - archived_base)))
    assert max_archive_deviation <= 0.02
    summary = []
    for feature in FEATURES:
        val_loss, ridge, coef = fits[feature]
        alternative = REPLACEMENTS.get(feature)
        comparisons = ["base", alternative] if alternative else ["base"]
        for ref in comparisons:
            gain = events["nll_" + ref].to_numpy() - events["nll_" + feature].to_numpy()
            low, high = intervals(gain[:, None], events.day.to_numpy())
            summary.append({"site": name, "threshold_j": site.threshold_j, "feature": feature, "comparator": ref,
                            "coef": coef, "ridge": ridge, "validation_delta_vs_base": val_loss,
                            "heldout_events": len(events), "heldout_positive_days": events.date.nunique(),
                            "heldout_nll_gain": gain.mean(), "gain_ci_low": low[0], "gain_ci_high": high[0],
                            "hit_1pct_ref": events["hit_" + ref].sum(), "hit_1pct_feature": events["hit_" + feature].sum(),
                            "max_archive_base_deviation": max_archive_deviation})
    return pd.DataFrame(summary), events, pd.DataFrame(coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sites = args.only or list(THRESHOLDS)
    reports = []
    with threadpool_limits(limits=1):
        for site in sites:
            summary_path = args.output / f"{site}_summary.csv"
            if args.collect:
                reports.append(pd.read_csv(summary_path))
                continue
            report, events, coverage = compute_site(site)
            report.to_csv(summary_path, index=False, encoding="utf-8-sig")
            events.to_csv(args.output / f"{site}_heldout_events.csv", index=False, encoding="utf-8-sig")
            coverage.to_csv(args.output / f"{site}_heldout_coverage.csv", index=False, encoding="utf-8-sig")
            reports.append(report)
            print(report[["feature", "comparator", "coef", "heldout_nll_gain", "gain_ci_low", "gain_ci_high",
                          "hit_1pct_ref", "hit_1pct_feature"]].round(5).to_string(index=False), flush=True)
    if len(sites) == len(THRESHOLDS):
        pd.concat(reports, ignore_index=True).to_csv(args.output / "summary.csv", index=False, encoding="utf-8-sig")
        description = {"comparison": "frozen archived mask7; individually fit one added geometry coefficient",
                       "threshold_j": THRESHOLDS,
                       "feature_history": "D-9 through D-1 only; earlier train-fit and validation-select",
                       "static_centroid": "median observed daily centres; original track strength held",
                       "finite_motion_tube": "segment from forecast centre to most recent fitted daily centre; original radius and strength; static fallback held",
                       "stable_plane": "retain a full-window patch when both D-9 to D-5 and D-4 to D-1 fitted patches corroborate centre and unsigned normal",
                       "patch_centre_match_m": PLANE_MATCH_DISTANCE_M, "patch_normal_match_degrees": 25,
                       "ridge_candidates": RIDGES, "pair_interval": "14-day event-weighted percentile block bootstrap"}
        (args.output / "metadata.json").write_text(json.dumps(description, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
