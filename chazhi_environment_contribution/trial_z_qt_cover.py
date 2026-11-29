"""6306 conditional sensitivity of depth and single-hole relative weight."""

import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import Delaunay
from scipy.special import logsumexp

from fields import Fields
from run_mixed_strengths import score
from site_data import HERE, ROOT, load_site
from spatial_attribution import intervals


OUTPUT = HERE / "results_z_qt" / "overburden"
COLLARS = ROOT / "chazhi_st_geology_graph/artifacts/strata/column_source_audit.csv"
TEXT = (ROOT / "chazhi_6306_new/output_6306_materials_v1/session_20261101_125819_988208"
        / "documents/d53c88e953ab77ae")
TABLES = {"4-2": 27, "4-12": 16, "4-22": 6}
ARMS = ("core", "raw_z", "collar_depth", "relative_weight", "existing_rock_z")
RIDGES = (0.03, 0.3, 3.0)
DEFAULT_WEIGHT = 24.0
PROFILE_OFFSETS = (-40., -20., 20., 40.)
QUADRATURE_SIZE = 1024


def measured_intervals():
    text = []
    for path in sorted(TEXT.glob("part_*.txt")):
        text.extend(line.strip().strip("|").strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip() and not line.startswith("[word"))
    intervals = []
    for table, n in TABLES.items():
        start = next(i for i, line in enumerate(text) if line.startswith(f"表{table} "))
        end = next(i for i in range(start + 1, len(text)) if text[i].startswith("（2）"))
        table_rows = []
        for i in range(start, end):
            match = re.fullmatch(r"(\d+\.\d+)\s*[-~～]\s*(\d+\.\d+)", text[i])
            if match:
                density_row = next(j for j in range(i + 2, min(i + 10, end - 1))
                                   if re.fullmatch(r"2\.\d+", text[j]) and re.fullmatch(r"2[0-9]\.\d+", text[j + 1]))
                top, bottom = map(float, match.groups())
                table_rows.append({"table": table, "top_depth_m": top, "bottom_depth_m": bottom,
                                   "natural_density_g_cm3": float(text[density_row]),
                                   "natural_unit_weight_kn_m3": float(text[density_row + 1])})
        assert len(table_rows) == n, (table, len(table_rows))
        intervals.extend(table_rows)
    profile = pd.DataFrame(intervals).sort_values("top_depth_m").reset_index(drop=True)
    assert np.all(profile.bottom_depth_m > profile.top_depth_m)
    assert np.all(profile.top_depth_m.to_numpy()[1:] >= profile.bottom_depth_m.to_numpy()[:-1])
    conversion = profile.natural_unit_weight_kn_m3 / profile.natural_density_g_cm3
    assert conversion.between(9.70, 9.90).all()
    return profile


def cover_predictors(field, profile):
    collars = pd.read_csv(COLLARS)
    xy = collars[["x_m", "y_m"]].to_numpy()
    xy_query = field.grid.query[:, :2]
    separation = np.linalg.norm(xy_query[:, None, :] - xy[None, :, :], axis=-1)
    covered = (separation.min(axis=1) <= 350) & (Delaunay(xy).find_simplex(xy_query) >= 0)
    weights = 1.0 / np.maximum(separation, 10.0)**2
    elevations = collars.collar_elevation_m.to_numpy()
    terrain = np.where(covered, (weights @ elevations) / weights.sum(axis=1), np.median(elevations))
    depth = terrain - field.grid.query[:, 2]

    def integrated(depth_values):
        load = DEFAULT_WEIGHT * depth_values
        sampled_length = np.zeros_like(load)
        for row in profile.itertuples(index=False):
            overlap = np.clip(depth_values - row.top_depth_m, 0, row.bottom_depth_m - row.top_depth_m)
            sampled_length += overlap
            load += overlap * (row.natural_unit_weight_kn_m3 - DEFAULT_WEIGHT)
        return load, sampled_length / depth_values

    def standardize(values):
        return (values - values.mean(axis=0)) / values.std(axis=0)

    load, coverage = integrated(depth)
    features = [standardize(field.grid.query[:, 2]), standardize(depth), standardize(load)]
    for shift in PROFILE_OFFSETS:
        shifted, _ = integrated(depth + shift)
        features.append(standardize(shifted))
    return np.column_stack(features), covered, coverage, terrain, depth, load, elevations


def sample(day, mass, features, targets):
    rng = np.random.default_rng(18341 + day)
    cumulative = np.cumsum(mass, dtype=np.float64)
    cumulative /= cumulative[-1]
    ranks = (np.arange(QUADRATURE_SIZE) + rng.random(QUADRATURE_SIZE)) / QUADRATURE_SIZE
    return features[np.searchsorted(cumulative, ranks)], features[targets].sum(axis=0), len(targets)


def ridge_fits(samples, cols):
    x = np.stack([entry[0][:, cols] for entry in samples])
    targets = np.sum([entry[1][cols] for entry in samples], axis=0)
    event_counts = np.asarray([entry[2] for entry in samples])
    targets /= event_counts.sum()
    event_weights = event_counts / event_counts.sum()

    def objective(beta, ridge):
        logarithms = x @ beta
        normalizer = logsumexp(logarithms, axis=1)
        expectations = np.einsum("ij,ijk->k", np.exp(logarithms - normalizer[:, None]) * event_weights[:, None], x)
        loss = event_weights @ normalizer - targets @ beta + ridge * (beta @ beta) / 2
        return loss, expectations - targets + ridge * beta

    for ridge in RIDGES:
        fit = minimize(objective, np.zeros(len(cols)), args=(ridge,), jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-6, "maxiter": 100})
        assert fit.success and np.isfinite(fit.fun), fit.message
        yield ridge, fit.x


def raw_design(field, day, static, shared_cols):
    observation = field.build(day)
    features = np.column_stack([observation.features[:, shared_cols],
                                observation.features[:, field.col_groups["geology"]], static])
    return observation, features


def score_phase(field, days, static, shared_cols, fits):
    readings = []
    for row in days.itertuples(index=False):
        observation, design = raw_design(field, row.day, static, shared_cols)
        assert len(observation.targets) == row.n_cd
        assert observation.diagnostics["max_history_day"] < row.day
        base = np.log(observation.mass.astype(np.float64))
        for (arm, ridge), (columns, beta) in fits.items():
            logits = base + design[:, columns] @ beta
            losses, hits = score(logits, observation.targets)
            readings.extend({"date": row.date, "event": i, "voxel_id": v, "arm": arm, "ridge": ridge,
                             "mass_nll": loss, "hit_1pct": hit}
                            for i, (v, loss, hit) in enumerate(zip(observation.targets, losses, hits, strict=True)))
    return pd.DataFrame(readings)


def contrasts(test, field):
    tests = [("raw_z", "core"), ("collar_depth", "raw_z"), ("relative_weight", "collar_depth"),
             ("relative_weight", "existing_rock_z"), ("existing_rock_z", "raw_z")]
    tests.extend((f"relative_weight_z{shift:+.0f}", "collar_depth") for shift in PROFILE_OFFSETS)
    scores = test.pivot(index=["date", "event", "voxel_id"], columns="arm", values="mass_nll")
    hits = test.pivot(index=["date", "event", "voxel_id"], columns="arm", values="hit_1pct")
    days = pd.to_datetime(scores.index.get_level_values("date")).to_numpy(dtype="datetime64[D]").astype(np.int64)
    rows = []
    for arm, control in tests:
        gain = scores[control].to_numpy() - scores[arm].to_numpy()
        lo, hi = intervals(gain[:, None], days)
        rows.append({"arm": arm, "control": control, "days_with_events": len(np.unique(days)),
                     "events": len(gain), "arm_density_nll": scores[arm].mean() + np.log(field.grid.volume),
                     "control_density_nll": scores[control].mean() + np.log(field.grid.volume),
                     "nll_gain": gain.mean(), "gain_ci_low": lo[0], "gain_ci_high": hi[0],
                     "arm_hits_1pct": int(hits[arm].sum()), "control_hits_1pct": int(hits[control].sum())})
    return pd.DataFrame(rows)


def calendar_sensitivity(test):
    values = test.pivot(index=["date", "event", "voxel_id"], columns="arm", values="mass_nll")
    gain = values.collar_depth - values.relative_weight
    months = pd.to_datetime(gain.index.get_level_values("date")).to_period("M")
    summary = gain.groupby(months).agg(events="count", gain_mean="mean", gain_sum="sum")
    summary["gain_excluding_month"] = (gain.sum() - summary.gain_sum) / (len(gain) - summary.events)
    return summary.rename_axis("month").reset_index()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    field = Fields(load_site("6306", 10_000, zhaolou_local=True))
    profile = measured_intervals()
    static, supported, sampled, terrain, depth, load, collars = cover_predictors(field, profile)
    phase_days = {phase: field.site.days[field.site.days.split.eq(phase)].sort_values("day")
                  for phase in ("train", "validation", "evaluation")}
    assert phase_days["train"].day.max() < phase_days["validation"].day.min()
    assert phase_days["validation"].day.max() < phase_days["evaluation"].day.min()
    positive = {phase: days[days.n_cd.gt(0)] for phase, days in phase_days.items()}
    shared_cols = np.r_[field.col_groups["mining"], field.col_groups["route3"][:2]]
    core = np.arange(len(shared_cols))
    rock = np.arange(len(core), len(core) + field.rock.shape[1])
    raw_index = 1 + rock[-1]
    designs = dict(zip(ARMS, (core, np.r_[core, raw_index], np.r_[core, raw_index + 1],
                             np.r_[core, raw_index + 2], np.r_[core, rock, raw_index]), strict=True))
    for i, shift in enumerate(PROFILE_OFFSETS):
        designs[f"relative_weight_z{shift:+.0f}"] = np.r_[core, raw_index + 3 + i]
    manifest = {"site": "6306", "threshold_j": 10000, "shared_groups": ["mining", "Route3 without elevation"],
                "candidate_data_as_of": "2019-09 report and archived borehole completion, conditional datum",
                "fit_method": "Conditional multinomial exponential tilt with shared causal history KDE",
                "ridge_grid": RIDGES, "quadrature_size": QUADRATURE_SIZE,
                "default_unit_weight_kn_m3": DEFAULT_WEIGHT, "tested_depth_offsets_m": PROFILE_OFFSETS,
                "terrain_collars": len(collars), "terrain_support_voxel_fraction": float(supported.mean()),
                "observed_collar_range_m": [float(collars.min()), float(collars.max())],
                "terrain_proxy_grid_range_m": [float(terrain.min()), float(terrain.max())],
                "depth_range_m": [float(depth.min()), float(depth.max())],
                "weight_depth_rank_relation": "Strictly increasing unit weight integral of same depth; identical ordering",
                "correlation_depth_relative_weight": float(np.corrcoef(depth, load)[0, 1]),
                "grid_measured_interval_fraction_quantiles": np.quantile(sampled, [0., .1, .5, .9, 1.]).tolist(),
                "real_calibrated_overburden_eligible": False, "final_set_previously_examined": True,
                "phases": {p: {"days": len(d), "dates": [d.date.min(), d.date.max()], "targets": int(d.n_cd.sum())}
                           for p, d in phase_days.items()}}
    (OUTPUT / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    profile.to_csv(OUTPUT / "6D2_natural_unit_weights.csv", index=False, encoding="utf-8-sig")
    training = []
    coverage_frames = []
    for phase in ("train", "validation", "evaluation"):
        for row in positive[phase].itertuples(index=False):
            targets = field.voxels[(field.day == row.day) & field.is_high]
            assert len(targets) == row.n_cd
            coverage_frames.extend({"phase": phase, "date": row.date, "event": i,
                                    "sampled_column_fraction": sampled[voxel], "collar_surface_supported": supported[voxel]}
                                   for i, voxel in enumerate(targets))
            if phase == "train":
                obs, features = raw_design(field, row.day, static, shared_cols)
                training.append(sample(row.day, obs.mass, features, obs.targets))
    coverage = pd.DataFrame(coverage_frames)
    coverage.to_csv(OUTPUT / "target_coverage.csv", index=False, encoding="utf-8-sig")
    coverage.groupby("phase", sort=False).agg(
        events=("date", "size"), xy_supported_events=("collar_surface_supported", "sum"),
        measured_coverage_min=("sampled_column_fraction", "min"),
        measured_coverage_median=("sampled_column_fraction", "median"),
        measured_coverage_max=("sampled_column_fraction", "max"),
    ).to_csv(OUTPUT / "phase_coverage.csv", encoding="utf-8-sig")
    fits = {(arm, ridge): (columns, beta) for arm, columns in designs.items()
            for ridge, beta in ridge_fits(training, columns)}
    validation = score_phase(field, positive["validation"], static, shared_cols, fits)
    selection = validation.groupby(["arm", "ridge"], as_index=False).mass_nll.mean()
    best = selection.sort_values(["mass_nll", "ridge"], ascending=[True, False]).drop_duplicates("arm")
    best.to_csv(OUTPUT / "validation_selection.csv", index=False, encoding="utf-8-sig")
    locked = {key: fits[key] for key in zip(best.arm, best.ridge, strict=True)}
    test = score_phase(field, positive["evaluation"], static, shared_cols, locked)
    assert len(test) == len(locked) * phase_days["evaluation"].n_cd.sum()
    test.to_csv(OUTPUT / "event_scores.csv", index=False, encoding="utf-8-sig")
    result = contrasts(test, field)
    result.to_csv(OUTPUT / "paired_contrasts.csv", index=False, encoding="utf-8-sig")
    calendar_sensitivity(test).to_csv(OUTPUT / "paired_by_month.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
