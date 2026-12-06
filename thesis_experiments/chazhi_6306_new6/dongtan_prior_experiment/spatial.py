"""Prospective 6306 conditional location models on the native 5 m grid."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits


FEATURE_LAG = 2
LOOKBACK_DAYS = 9
UNIFORM_FLOOR = 0.001
VIEWS = {"XY": 0, "XZ": 1, "YZ": 2}
BANDWIDTHS = ((20, 20), (40, 40), (40, 80), (80, 80))
MIX_WEIGHTS = (0.1, 0.25, 0.5, 0.75)
VIEW_WEIGHTS = (0.25, 0.5, 1.0)
CASE_DAY = pd.Timestamp("2023-06-09")
COORDINATES = ["z_m", "local_y_m", "local_x_m"]


@dataclass(frozen=True)
class Grid:
    axes: tuple
    centers: tuple
    volume: np.ndarray
    uniform: np.ndarray

    @classmethod
    def from_domain(cls, domain):
        axes = []
        for axis, width in (
            ("z", domain["z_nominal_cell_m"]),
            ("y", domain["xy_cell_m"]),
            ("x", domain["xy_cell_m"]),
        ):
            lo, hi = domain[f"{axis}_min_m"], domain[f"{axis}_max_m"]
            axes.append(np.r_[np.arange(lo, hi, width), hi])
        dz, dy, dx = (np.diff(edge) for edge in axes)
        volume = (dz[:, None, None] * dy[None, :, None] * dx[None, None, :]).astype(
            np.float32
        )
        assert tuple(volume.shape[::-1]) == tuple(domain["shape_xyz"])
        return cls(
            tuple(axes),
            tuple((edge[:-1] + edge[1:]) / 2 for edge in axes),
            volume,
            volume / volume.sum(dtype=np.float64),
        )

    def indices(self, points):
        indices = []
        for i, edge in enumerate(self.axes):
            values = points[:, i]
            assert np.all((edge[0] <= values) & (values <= edge[-1]))
            indices.append(
                np.minimum(np.searchsorted(edge, values, side="right") - 1, len(edge) - 2)
            )
        return tuple(indices)


@dataclass(frozen=True)
class Scope:
    threshold: int
    include_lower_history: bool
    fixed_partner: bool = False

    @property
    def name(self):
        source = "all_energy_history" if self.include_lower_history else "above_threshold_history"
        return f"{self.threshold}_{source}{'_fixed' if self.fixed_partner else ''}"

    def is_target(self, energy):
        # The archival 100 kJ comparison follows the strict >100 kJ wording.
        return energy >= self.threshold if self.threshold == 10_000 else energy > self.threshold


def _catalogue(events):
    result = events.copy()
    result["day"] = pd.to_datetime(result["day"]).dt.normalize()
    return result.sort_values(["day", "event_id", "source_row"], kind="stable").reset_index(
        drop=True
    )


def _history(catalogue, day):
    end = day - pd.Timedelta(days=FEATURE_LAG)
    start = end - pd.Timedelta(days=LOOKBACK_DAYS - 1)
    begin = catalogue["day"].searchsorted(start, side="left")
    stop = catalogue["day"].searchsorted(end, side="right")
    return catalogue.iloc[begin:stop]


def _verify_cutoff(catalogue, days):
    day = CASE_DAY
    earliest_future = day - pd.Timedelta(days=FEATURE_LAG - 1)
    before = _history(catalogue, day)
    mutated = catalogue.copy()
    mask = mutated["day"] >= earliest_future
    mutated.loc[mask, "energy_j"] = 987654321.0
    mutated.loc[mask, "local_x_m"] = -123456789.0
    pd.testing.assert_frame_equal(before, _history(mutated, day))
    if not before.empty:
        assert before["day"].max() <= day - pd.Timedelta(days=FEATURE_LAG)
    for key in ("position_asof_day", "production_asof_day"):
        dates = pd.to_datetime(days[key].dropna())
        assert (dates <= dates.index - pd.Timedelta(days=FEATURE_LAG)).all(), key
    return {"day": day.date().isoformat(), "recent_rows_unchanged": len(before), "passed": True}


def _axis_masses(points, grid, bandwidth):
    sigma_xy, sigma_z = bandwidth
    answer = []
    for coordinate, edge, sigma in zip(points.T, grid.axes, (sigma_z, sigma_xy, sigma_xy)):
        limits = (edge[None, :] - coordinate[:, None]) / sigma
        lo, hi = limits[:, :-1], limits[:, 1:]
        masses = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
        # Each recorded event contributes one unit of mass on the bounded domain.
        masses /= masses.sum(axis=1, keepdims=True)
        answer.append(masses.astype(np.float32))
    return tuple(answer)


def _kde_masses(catalogue, grid, bandwidth, day=None):
    if catalogue.empty:
        return None
    points = catalogue[COORDINATES].to_numpy(dtype=float)
    if day is None:
        weights = np.full(len(points), 1.0 / len(points), dtype=np.float32)
    else:
        age = (day - catalogue["day"]).dt.days.to_numpy(dtype=float) - FEATURE_LAG
        assert age.min() >= 0
        weights = np.exp2(-age / 4.0).astype(np.float32)
        weights /= weights.sum()
    return _axis_masses(points, grid, bandwidth), weights


def _kde_at_events(kernels, indices):
    masses, weights = kernels
    at_events = weights[:, None].copy()
    at_events = at_events * masses[0][:, indices[0]]
    for axis in (1, 2):
        at_events *= masses[axis][:, indices[axis]]
    return at_events.sum(axis=0)


def _kde_dense(kernels, grid):
    (z, y, x), w = kernels
    field = np.zeros(grid.volume.shape, dtype=np.float32)
    flat_field = field.reshape(len(grid.axes[0]) - 1, -1)
    for begin in range(0, len(w), 64):
        subset = slice(begin, begin + 64)
        xy = (y[subset, :, None] * x[subset, None, :]).reshape(len(w[subset]), -1)
        flat_field += (z[subset] * w[subset, None]).T @ xy
    return field


def _kde_pair(kernels, skipped_axis):
    masses, weights = kernels
    a, b = [axis for i, axis in enumerate(masses) if i != skipped_axis]
    return (a * weights[:, None]).T @ b


def _history_components(history, scope, grid, bandwidth, stationary, day):
    above = scope.is_target(history["energy_j"])
    target = _kde_masses(history.loc[above], grid, bandwidth, day)
    lower = (
        _kde_masses(history.loc[~above], grid, bandwidth, day)
        if scope.include_lower_history
        else None
    )
    with_background_channel = scope.include_lower_history or scope.fixed_partner
    target_share = 0.6 if with_background_channel else 0.8
    lower_share = 0.2 if with_background_channel else 0.0
    stationary_share = 0.2 + target_share * (target is None) + lower_share * (lower is None)
    parts = [(stationary_share, stationary)]
    if target is not None:
        parts.append((target_share, target))
    if lower is not None:
        parts.append((lower_share, lower))
    return parts


def _history_at_events(parts, grid, indices):
    mass = grid.uniform[indices] * UNIFORM_FLOOR
    for weight, kernels in parts:
        mass += (1 - UNIFORM_FLOOR) * weight * _kde_at_events(kernels, indices)
    return mass


def _history_field(parts, grid):
    field = grid.uniform * UNIFORM_FLOOR
    for weight, kernels in parts:
        field += (1 - UNIFORM_FLOOR) * weight * _kde_dense(kernels, grid)
    return field


def _projection_ratio(coarse, fine, grid):
    ratios = {}
    for view, dim in VIEWS.items():
        uniform = grid.uniform.sum(axis=dim)
        rough = uniform * UNIFORM_FLOOR
        sharp = uniform * UNIFORM_FLOOR
        for weight, kernels in coarse:
            rough += (1 - UNIFORM_FLOOR) * weight * _kde_pair(kernels, dim)
        for weight, kernels in fine:
            sharp += (1 - UNIFORM_FLOOR) * weight * _kde_pair(kernels, dim)
        ratios[view] = np.clip(sharp / rough, 0.25, 4)
    return ratios


def _archive_summary(historical):
    by_face = {}
    for record in historical["records"]:
        face = str(record["working_face_during_event"])
        advancement = record.get("face_advance_or_position_m")
        distance = record.get("distance_to_face_reported_m")
        cut_distance = record.get("distance_to_cut_reported_m")
        location = record.get("reported_location") or ""
        if advancement is None or distance is None:
            continue
        if face == "6305" and cut_distance is not None:
            # Direct distance is usable where the reported face/cut geometry agrees.
            if abs(advancement - distance - cut_distance) > 50:
                continue
        elif face == "6304" and location == "6304采空区":
            cut_distance = advancement - distance
        elif face == "6303" and "63上03采空区" in location:
            cut_distance = advancement - distance
        else:
            continue
        if 0 <= cut_distance <= advancement:
            by_face.setdefault(face, []).append((record["case_id"], cut_distance))
    assert set(by_face) == {"6303", "6304", "6305"}
    fractions = {face: float(np.mean([x <= 400 for _, x in pairs])) for face, pairs in by_face.items()}
    return {
        "source_counts": {face: len(pairs) for face, pairs in by_face.items()},
        "archive_case_ids": {face: [name for name, _ in pairs] for face, pairs in by_face.items()},
        "case_fraction_within_400m_of_cut_by_face": fractions,
        "fraction_weighting": "Equal weight per donor face; fractions describe report selections only.",
        "cut_mixture_weight": float(0.5 * np.mean(list(fractions.values()))),
        "cut_mixture_shrinkage": 0.5,
    }


def _field_axes(grid, day_row, base_cut, historical_weight):
    z, y, x = grid.centers
    front = day_row["face_u_m_d2"]
    low, high = day_row["v_min_m_d2"], day_row["v_max_m_d2"]
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = grid.axes[1][0], grid.axes[1][-1]
    beyond_lane = np.maximum.reduce((low - y, np.zeros_like(y), y - high))
    transverse = 0.07 + np.exp(-0.5 * (beyond_lane / 55) ** 2)
    if np.isfinite(front):
        behind = front - x
        general_x = (
            0.04
            + expit(behind / 30) * np.exp(-np.maximum(behind, 0) / 260)
            + 0.35 * np.exp(-0.5 * (behind / 85) ** 2)
        )
    else:
        general_x = np.ones_like(x)
    cut = expit((x - base_cut) / 35) * expit((base_cut + 400 - x) / 60)
    widths = [np.diff(edge) for edge in grid.axes]
    x_mass = general_x * widths[2]
    x_mass /= x_mass.sum()
    cut_mass = x_mass * cut
    cut_mass /= cut_mass.sum()
    archive_x_mass = (1 - historical_weight) * x_mass + historical_weight * cut_mass
    y_mass = transverse * widths[1]
    y_mass /= y_mass.sum()
    z_mass = widths[0] / widths[0].sum()
    return z_mass, y_mass, x_mass, archive_x_mass


def _engineering_at_events(axes, indices, archive):
    z, y, generic_x, archive_x = axes
    x = archive_x if archive else generic_x
    return z[indices[0]] * y[indices[1]] * x[indices[2]]


def _engineering_field(axes, archive):
    z, y, generic_x, archive_x = axes
    x = archive_x if archive else generic_x
    return (z[:, None, None] * y[None, :, None] * x[None, None, :]).astype(np.float32)


def _condition(field, ratios, updates):
    corrected = field.copy()
    for view, power in updates:
        corrected *= np.expand_dims(ratios[view] ** power, VIEWS[view])
    corrected /= corrected.sum(dtype=np.float64)
    return corrected


def _day_state(catalogue, days, day, scope, grid, bandwidth, stationary, cut, prior):
    history = _history(catalogue, day)
    row = days.loc[day]
    engineers = _field_axes(grid, row, cut, prior["cut_mixture_weight"])
    coarse = _history_components(history, scope, grid, bandwidth, stationary, day)
    return history, engineers, coarse


def _case_groups(frame, domain, quick):
    days_by_split = {}
    for split, selected in (
        ("validation", frame["day"].dt.year == domain["splits"]["validation_year"]),
        ("evaluation", frame["day"] >= pd.Timestamp(domain["splits"]["evaluation_start"])),
    ):
        groups = list(frame.loc[selected].groupby("day", sort=True))
        if quick:
            groups = groups[:4] + [item for item in groups[4:] if item[0] == CASE_DAY]
        if not groups:
            raise ValueError(f"No target events in {split}")
        days_by_split[split] = groups
    return days_by_split


def _winner(scores):
    return min(scores, key=lambda key: (float(scores[key]), key))


def _distance_selection(groups, catalogue, days, scope, grid, stationary, cut, prior):
    scores = dict.fromkeys(BANDWIDTHS, 0.0)
    for day, events in groups:
        history = _history(catalogue, day)
        indices = grid.indices(events[COORDINATES].to_numpy(float))
        for bandwidth in scores:
            parts = _history_components(history, scope, grid, bandwidth, stationary, day)
            scores[bandwidth] -= np.log(_history_at_events(parts, grid, indices)).sum()
    bandwidth = _winner(scores)
    totals = dict.fromkeys(MIX_WEIGHTS, 0.0)
    for day, events in groups:
        _, engineers, coarse = _day_state(
            catalogue, days, day, scope, grid, bandwidth, stationary, cut, prior
        )
        indices = grid.indices(events[COORDINATES].to_numpy(float))
        history = _history_at_events(coarse, grid, indices)
        generic = _engineering_at_events(engineers, indices, False)
        for weight in totals:
            totals[weight] -= np.log((1 - weight) * history + weight * generic).sum()
    weight = _winner(totals)
    return bandwidth, weight, scores, totals


def _pair_state(catalogue, days, day, scope, grid, bandwidth, stationary, cut, prior, weight):
    history, engineers, coarse = _day_state(
        catalogue, days, day, scope, grid, bandwidth, stationary, cut, prior
    )
    fine_bw = tuple(max(10.0, width * 0.5) for width in bandwidth)
    fine = _history_components(history, scope, grid, fine_bw, stationary, day)
    history_field = _history_field(coarse, grid)
    generic = _engineering_field(engineers, False)
    archive = _engineering_field(engineers, True)
    combined = (1 - weight) * history_field + weight * archive
    return history, history_field, generic, archive, combined, _projection_ratio(coarse, fine, grid)


def _projection_selection(groups, get_pair_state, grid):
    single = {(v, w): 0.0 for v in VIEWS for w in VIEW_WEIGHTS}
    triple = dict.fromkeys(VIEW_WEIGHTS, 0.0)
    for day, events in groups:
        _, _, _, _, combined, ratios = get_pair_state(day)
        indices = grid.indices(events[COORDINATES].to_numpy(float))
        for candidate in single:
            # Exact normalizing constant from the common field's pair marginal.
            view, strength = candidate
            pair = (indices[axis] for axis in range(3) if axis != VIEWS[view])
            multiplier = ratios[view] ** strength
            normalizer = (combined.sum(axis=VIEWS[view]) * multiplier).sum(dtype=np.float64)
            predicted = combined[indices] * multiplier[tuple(pair)] / normalizer
            single[candidate] -= np.log(predicted).sum()
    selected_single = _winner(single)
    selected_view = selected_single[0]
    remaining = [view for view in VIEWS if view != selected_view]
    for day, events in groups:
        _, _, _, _, combined, ratios = get_pair_state(day)
        indices = grid.indices(events[COORDINATES].to_numpy(float))
        strong_single = _condition(combined, ratios, [selected_single])
        for strength in VIEW_WEIGHTS:
            corrected = _condition(strong_single, ratios, [(view, strength / 2) for view in remaining])
            triple[strength] -= np.log(corrected[indices]).sum()
    selected_triple = _winner(triple)
    return selected_single, selected_triple, single, triple


def _volume_ranks(density, volumes, indices):
    """Volume of cells preceding each target in density order, then flat index."""
    flat_density, flat_volume = density.ravel(), volumes.ravel()
    positions = np.ravel_multi_index(indices, density.shape)
    before = []
    for position in positions:
        value = flat_density[position]
        higher = flat_volume[flat_density > value].sum(dtype=np.float64)
        tied = flat_volume[:position][flat_density[:position] == value].sum(dtype=np.float64)
        before.append(higher + tied)
    return np.asarray(before) / flat_volume.sum(dtype=np.float64)


def _score_fields(groups, days, get_pair_state, grid, scope, weight, single, triple):
    scores, projections = [], {}
    remaining = [view for view in VIEWS if view != single[0]]
    field_checks = []
    for split, days_events in groups.items():
        for day, events in days_events:
            history, historical_kde, generic, archive, combined, ratios = get_pair_state(day)
            one = _condition(combined, ratios, [single])
            three = _condition(one, ratios, [(view, triple / 2) for view in remaining])
            fields = {
                "engineering_generic": generic,
                "engineering_historical": archive,
                "history_only": historical_kde,
                "history_plus_generic": (1 - weight) * historical_kde + weight * generic,
                "history_plus_historical": combined,
                "single_view": one,
                "three_view": three,
            }
            event_coordinates = events[COORDINATES].to_numpy(float)
            indices = grid.indices(event_coordinates)
            position_asof = days.at[day, "position_asof_day"]
            if day == CASE_DAY and scope.threshold == 10_000:
                projections = {
                    "x_edges": grid.axes[2],
                    "y_edges": grid.axes[1],
                    "z_edges": grid.axes[0],
                    "events_xyz": event_coordinates[:, ::-1],
                    "front_asof_x": np.asarray([days.at[day, "face_u_m_d2"]]),
                    "day": np.asarray([day.date().isoformat()]),
                }
            for name, field in fields.items():
                total = field.sum(dtype=np.float64)
                assert np.isclose(total, 1, rtol=5e-6, atol=5e-6), (day, name, total)
                field_checks.append(abs(total - 1))
                if day == CASE_DAY and scope.threshold == 10_000:
                    for view, dim in VIEWS.items():
                        projections[f"{name}_{view}"] = field.sum(axis=dim)
                mass = field[indices]
                density = field / grid.volume
                ranks = _volume_ranks(density, grid.volume, indices)
                for i, event in enumerate(events.itertuples(index=False)):
                    scores.append(
                        {
                            "event_id": event.event_id,
                            "source_row": event.source_row,
                            "day": day.date().isoformat(),
                            "split": split,
                            "threshold_j": scope.threshold,
                            "threshold_cmp": ">=" if scope.threshold == 10_000 else ">",
                            "scope": scope.name,
                            "model": name,
                            "nll_location": -float(np.log(mass[i])),
                            "nll_density": -float(np.log(density[tuple(a[i] for a in indices)])),
                            "mass_at_event": float(mass[i]),
                            "preceding_volume_fraction": float(ranks[i]),
                            "hit_top_1pct_volume": int(ranks[i] < 0.01),
                            "hit_top_5pct_volume": int(ranks[i] < 0.05),
                            "history_asof_latest_day": (
                                history["day"].max().date().isoformat() if len(history) else ""
                            ),
                            "historical_input_event_rows": int(
                                len(history)
                                if scope.include_lower_history
                                else scope.is_target(history["energy_j"]).sum()
                            ),
                            "position_asof_day": (
                                pd.Timestamp(position_asof).date().isoformat()
                                if pd.notna(position_asof)
                                else ""
                            ),
                            "front_asof_x_m": days.at[day, "face_u_m_d2"],
                        }
                    )
    return scores, projections, max(field_checks)


def _pair_summary(scores):
    pairs = [
        ("engineering_historical", "engineering_generic"),
        ("history_plus_generic", "history_only"),
        ("history_plus_historical", "engineering_historical"),
        ("history_plus_historical", "history_only"),
        ("history_plus_historical", "history_plus_generic"),
        ("single_view", "history_plus_historical"),
        ("three_view", "single_view"),
    ]
    results = []
    rng = np.random.default_rng(20261204)
    for (scope, split), rows in scores.groupby(["scope", "split"], sort=True):
        frame = rows.pivot(index=["day", "event_id", "source_row"], columns="model",
                           values=["nll_location", "hit_top_1pct_volume", "hit_top_5pct_volume"])
        block = pd.to_datetime(frame.index.get_level_values("day")).normalize()
        block = (block - block.min()).days // 14
        for model, ref in pairs:
            delta = frame["nll_location"][model] - frame["nll_location"][ref]
            blocks = delta.groupby(block).agg(["sum", "count"]).to_numpy()
            if len(blocks) >= 2:
                # Resamples event-bearing 14-day blocks within this scoring period.
                ix = rng.integers(0, len(blocks), size=(1500, len(blocks)))
                sums = blocks[ix].sum(axis=1)
                lo, hi = np.quantile(sums[:, 0] / sums[:, 1], (0.025, 0.975))
            else:
                lo, hi = np.nan, np.nan
            results.append(
                {"scope": scope, "split": split, "model": model, "reference": ref,
                 "events": len(delta), "event_bearing_14day_blocks": len(blocks),
                 "delta_nll_location": delta.mean(), "ci_low": lo, "ci_high": hi,
                 "delta_hits_1pct": int((frame["hit_top_1pct_volume"][model] -
                                          frame["hit_top_1pct_volume"][ref]).sum()),
                 "delta_hits_5pct": int((frame["hit_top_5pct_volume"][model] -
                                          frame["hit_top_5pct_volume"][ref]).sum())}
            )
    return pd.DataFrame(results)


def _criterion_rows(scores, selected, event_count):
    return [
        {"candidate": list(key) if isinstance(key, tuple) else key,
         "mean_nll_location": float(value / event_count), "selected": key == selected}
        for key, value in scores.items()
    ]


def _masked_model_ablation(scores):
    columns = ["split", "model", "event_id", "source_row", "day"]
    metrics = ["nll_location", "hit_top_1pct_volume", "hit_top_5pct_volume"]
    full = scores.loc[scores["scope"] == "100000_all_energy_history", columns + metrics]
    masked = scores.loc[scores["scope"] == "100000_above_threshold_history_fixed", columns + metrics]
    paired = full.merge(masked, on=columns, suffixes=("_full", "_masked"), validate="one_to_one")
    assert len(paired) == len(full) == len(masked)
    # Positive NLL delta means dropping the lower-energy input worsens the forecast.
    for metric in metrics:
        paired[f"delta_{metric}"] = paired[f"{metric}_masked"] - paired[f"{metric}_full"]
    return paired


def run_spatial(data, output_dir, *, quick=False):
    """Fit on training/validation, freeze choices, then score native voxel mass."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = Grid.from_domain(data.domain)
    catalogue = _catalogue(data.events)
    verification = _verify_cutoff(catalogue, data.days)
    train_end = pd.Timestamp(data.domain["splits"]["train_end"])
    train = catalogue.loc[catalogue["day"] <= train_end]
    train_day_rows = data.days.loc[:train_end]
    cut_estimate = train_day_rows["face_u_m_d2"] - train_day_rows["cumulative_m_d2"]
    base_cut = float(cut_estimate.dropna().median())
    if not np.isfinite(base_cut):
        raise ValueError("No known lagged 6306 cutting-eye anchor during training")
    archive = _archive_summary(data.historical)
    records, selections, cases = [], {}, {}
    max_mass_error = 0.0
    fixed_100k = None
    for scope in (
        Scope(10_000, True),
        Scope(100_000, True),
        Scope(100_000, False),
        Scope(100_000, False, fixed_partner=True),
    ):
        stationary_rows = train.loc[scope.is_target(train["energy_j"])]
        stationary = _kde_masses(stationary_rows, grid, (100, 80))
        assert stationary is not None
        targets = catalogue.loc[scope.is_target(catalogue["energy_j"])]
        groups = _case_groups(targets, data.domain, quick)
        val = groups["validation"]
        val_events = sum(len(events) for _, events in val)
        assert all(day.year == data.domain["splits"]["validation_year"] for day, _ in val)
        assert train["day"].max() < val[0][0]
        assert val[-1][0] < groups["evaluation"][0][0]
        if scope.fixed_partner:
            bandwidth, mix, single, triple = fixed_100k
            bandwidth_scores, mix_scores, single_scores, triple_scores = {}, {}, {}, {}
        else:
            bandwidth, mix, bandwidth_scores, mix_scores = _distance_selection(
                val, catalogue, data.days, scope, grid, stationary, base_cut, archive
            )

        # Close over the frozen baseline settings before computing any held-out field.
        def day_fields(day):
            return _pair_state(
                catalogue, data.days, day, scope, grid, bandwidth, stationary, base_cut, archive, mix
            )

        with threadpool_limits(limits=2, user_api="blas"):
            if not scope.fixed_partner:
                single, triple, single_scores, triple_scores = _projection_selection(
                    val, day_fields, grid
                )
            if scope.threshold == 100_000 and scope.include_lower_history:
                fixed_100k = (bandwidth, mix, single, triple)
            scored, projections, error = _score_fields(
                groups, data.days, day_fields, grid, scope, mix, single, triple
            )
        records.extend(scored)
        cases.update(projections)
        max_mass_error = max(max_mass_error, error)
        selections[scope.name] = {
            "threshold_j": scope.threshold,
            "validation_events": val_events,
            "evaluation_events": sum(len(events) for _, events in groups["evaluation"]),
            "stationary_training_events": len(stationary_rows),
            "recent_bandwidth_xy_z_m": list(bandwidth),
            "engineering_mixture_weight_same_for_both_prior_variants": mix,
            "single_view": single[0],
            "single_weight": single[1],
            "three_view_additional_combined_weight": triple,
            "fixed_from_scope": "100000_all_energy_history" if scope.fixed_partner else None,
            "masked_lower_history_arm_mass": (
                "The unchanged lower-energy share is replaced by the training-only reference."
                if scope.fixed_partner else None
            ),
            "recent_bandwidth_selection": _criterion_rows(bandwidth_scores, bandwidth, val_events),
            "mix_selection_uses_generic_engineering_only": _criterion_rows(mix_scores, mix, val_events),
            "strongest_single_view_selection": _criterion_rows(single_scores, single, val_events),
            "three_view_increment_selection": _criterion_rows(triple_scores, triple, val_events),
        }
    scores = pd.DataFrame(records)
    counts = scores.groupby(["scope", "split", "model"], sort=True).agg(
        events=("event_id", "size"),
        event_days=("day", "nunique"),
        mean_nll_location=("nll_location", "mean"),
        mean_nll_density=("nll_density", "mean"),
        hits_1pct=("hit_top_1pct_volume", "sum"),
        hits_5pct=("hit_top_5pct_volume", "sum"),
    ).reset_index()
    paired = _pair_summary(scores)
    low_mask = _masked_model_ablation(scores)
    scores.to_csv(out / "spatial_event_scores.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(out / "spatial_summary.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(out / "spatial_paired.csv", index=False, encoding="utf-8-sig")
    low_mask.to_csv(out / "spatial_matched_low_history.csv", index=False, encoding="utf-8-sig")
    if cases:
        np.savez_compressed(out / "spatial_case_2023-06-09.npz", **cases)
    report = {
        "domain": data.domain["domain_id"],
        "sample": "All in-domain threshold-qualified events on the stated validation/test calendar.",
        "quick": bool(quick),
        "output_event_scores": "spatial_event_scores.csv",
        "output_matched_low_history": "spatial_matched_low_history.csv",
        "output_case": "spatial_case_2023-06-09.npz" if cases else None,
        "selected_from": "Chronological 2022 validation only; lower mean native voxel mass NLL wins.",
        "selection_no_evaluation": True,
        "history": "Documents report as-of day when available. Event history includes recorded days D-10 to D-2 inclusive with 4-day half-life; absence of events does not certify monitoring. Stationary target KDE uses the training split and a fixed 100 m, 80 m bandwidth.",
        "verification": {
            "future_mutation_invariant": verification,
            "max_abs_native_probability_mass_error": max_mass_error,
        },
        "native_grid": "XY 5m, Z 5m except final partial cell. Dense native voxel mass and surface marginals use Gaussian cell integration, true volume, original event XYZ and no resampling.",
        "budget": "Rank cells by descending native probability density followed by native flattened cell id; include the crossing boundary cell at each volume budget.",
        "three_view": "Shared joint XYZ KDE field plus engineering mass. Fine/coarse pairwise marginal ratios adjust this field, with clipping [0.25, 4]. The two other viewpoints correct the already-selected strong single-view field.",
        "cut_anchor_u_m": base_cut,
        "archive_prior": archive,
        "scopes": selections,
    }
    (out / "spatial_protocol.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
