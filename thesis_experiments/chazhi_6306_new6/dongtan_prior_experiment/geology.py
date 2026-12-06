"""Test a supported borehole-relative height term in existing location fields."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.special import ndtr

from data import domain_edges


PRIMARY_RADIUS_M = 350
RADII_M = (250, PRIMARY_RADIUS_M, 450)
STRENGTHS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
MIN_SIGMA_M = 40.0
VOLUME_FLOOR = 0.05
MODELS = {
    "engineering_generic": "engineering_generic",
    "engineering_historical": "engineering_historical",
    "history_plus_generic": "engineering_generic",
    "history_plus_historical": "engineering_historical",
}
KEYS = ["event_id", "source_row", "day", "split"]


def _cell_index(edges, values):
    result = np.searchsorted(edges, values, side="right") - 1
    assert np.all((edges[0] <= values) & (values <= edges[-1]))
    return np.minimum(result, len(edges) - 2)


def _roof_grid(anchors, x_edges, y_edges):
    x = (x_edges[:-1] + x_edges[1:]) / 2
    y = (y_edges[:-1] + y_edges[1:]) / 2
    xx, yy = np.meshgrid(x, y)
    query = np.column_stack((xx.ravel(), yy.ravel()))
    xy = anchors[["u_m", "v_m"]].to_numpy()
    roof = LinearNDInterpolator(xy, anchors["conditional_coal_top_z_m"])(query)
    distance = np.linalg.norm(query[:, None, :] - xy[None, :, :], axis=2).min(axis=1)
    return roof.reshape(xx.shape), distance.reshape(xx.shape)


def _height_fit(train, roof, distance, x_edges, y_edges, threshold):
    if threshold == 10_000:
        selected = train.loc[train["energy_j"] >= threshold]
    else:
        selected = train.loc[train["energy_j"] > threshold]
    iy = _cell_index(y_edges, selected["local_y_m"])
    ix = _cell_index(x_edges, selected["local_x_m"])
    heights = roof[iy, ix]
    inside = np.isfinite(heights) & (distance[iy, ix] <= PRIMARY_RADIUS_M)
    residual = selected["z_m"].to_numpy()[inside] - heights[inside]
    if not len(residual):
        raise ValueError(f"No supported early height observations at {threshold} J")
    location = float(np.median(residual))
    sigma = float(max(MIN_SIGMA_M, 1.4826 * np.median(np.abs(residual - location))))
    return {
        "target_training_events": len(selected),
        "supported_training_events": int(inside.sum()),
        "median_height_relative_to_proxy_roof_m": location,
        "matched_fixed_height_center_z_m": float(np.median(heights[inside]) + location),
        "height_sigma_before_borehole_distance_m": sigma,
    }


def _conditional_z_mass(roof, distance, radius, z_edges, fit, *, fixed_height=False):
    """Normalized probability per native Z cell for every fixed native XY column."""
    support = np.isfinite(roof) & (distance <= radius)
    uniform = np.diff(z_edges) / (z_edges[-1] - z_edges[0])
    mass = np.broadcast_to(uniform, roof.shape + uniform.shape).copy()
    if fixed_height:
        center = np.full(int(support.sum()), fit["matched_fixed_height_center_z_m"])
    else:
        center = roof[support] + fit["median_height_relative_to_proxy_roof_m"]
    sigma = np.hypot(fit["height_sigma_before_borehole_distance_m"], distance[support] * 0.10)
    limits = (z_edges[None, :] - center[:, None]) / sigma[:, None]
    lo, hi = limits[:, :-1], limits[:, 1:]
    supported_mass = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    supported_mass /= supported_mass.sum(axis=1, keepdims=True)
    mass[support] = (1 - VOLUME_FLOOR) * supported_mass + VOLUME_FLOOR * uniform
    error = float(np.max(np.abs(mass.sum(axis=-1) - 1.0)))
    assert error < 1e-12
    assert np.array_equal(mass[~support], np.broadcast_to(uniform, mass[~support].shape))
    return mass, uniform, support, error


def _adjust(base_probability, engineering_probability, ratio, share, strength):
    return base_probability + (share * strength) * engineering_probability * (ratio - 1)


def _block_interval(delta, days):
    index = pd.DatetimeIndex(days)
    block = (index - index.min()).days // 14
    totals = pd.Series(delta).groupby(block).agg(["sum", "size"]).to_numpy()
    if len(totals) < 2:
        return None, None, len(totals)
    rng = np.random.default_rng(6306350)
    samples = totals[rng.integers(0, len(totals), size=(1500, len(totals)))].sum(axis=1)
    lo, hi = np.quantile(samples[:, 0] / samples[:, 1], (0.025, 0.975))
    return float(lo), float(hi), len(totals)


def _compare_mass(base, engineering, ratio, share, strength):
    corrected = _adjust(base, engineering, ratio, share, strength)
    assert np.isfinite(corrected).all() and (corrected > 0).all()
    assert np.array_equal(corrected[ratio == 1], base[ratio == 1])
    return -np.log(corrected)


def _scored_event_keys(scores, events):
    base = scores.pivot(index=KEYS, columns="model", values="mass_at_event").reset_index()
    event_columns = ["event_id", "source_row", "day", "local_x_m", "local_y_m", "z_m"]
    paired = base.merge(events[event_columns], on=KEYS[:3], validate="one_to_one")
    assert len(paired) == len(base) and set(MODELS).issubset(paired.columns)
    return paired


def _summarize(paired):
    output = []
    for (scope, model, radius, split), frame in paired.groupby(
        ["scope", "model", "support_radius_m", "split"], sort=True
    ):
        for subset, rows in (("all", frame), ("supported", frame.loc[frame["roof_supported"]])):
            delta = rows["delta_nll"].to_numpy()
            lo, hi, blocks = _block_interval(delta, rows["day"]) if len(rows) else (None, None, 0)
            matched = rows["delta_roof_vs_fixed_height_nll"].to_numpy()
            matched_lo, matched_hi, _ = (
                _block_interval(matched, rows["day"]) if len(rows) else (None, None, 0)
            )
            output.append(
                {"scope": scope, "model": model, "support_radius_m": radius,
                 "split": split, "subset": subset, "events": len(rows),
                 "supported_events": int(rows["roof_supported"].sum()),
                 "selected_strength": float(frame["selected_strength"].iloc[0]),
                 "base_nll_per_event": float(rows["base_nll"].mean()) if len(rows) else None,
                 "with_roof_nll_per_event": float(rows["with_roof_nll"].mean()) if len(rows) else None,
                 "delta_nll_per_event": float(rows["delta_nll"].mean()) if len(rows) else None,
                 "block_95_low": lo, "block_95_high": hi, "event_bearing_blocks": blocks,
                 "matched_fixed_height_nll_per_event": (
                     float(rows["matched_fixed_height_nll"].mean()) if len(rows) else None
                 ),
                 "delta_roof_vs_fixed_height_nll_per_event": (
                     float(rows["delta_roof_vs_fixed_height_nll"].mean()) if len(rows) else None
                 ),
                 "delta_roof_vs_fixed_height_95_low": matched_lo,
                 "delta_roof_vs_fixed_height_95_high": matched_hi}
            )
    return pd.DataFrame(output)


def run_geology(data, output_dir, *, quick=False):
    """Use stored exact location mass and change only its engineering Z component."""
    out = Path(output_dir)
    anchors_path = (
        Path(data.repo).parent / "chazhi_6306_new2" / "stage04_coarse" / "outputs" / "coal3_anchors.csv"
    )
    anchors = pd.read_csv(anchors_path, dtype={"borehole_id": str})
    assert len(anchors) == 7 and anchors["borehole_id"].is_unique
    x_edges, y_edges, z_edges = domain_edges(data.domain)
    roof, distance = _roof_grid(anchors, x_edges, y_edges)
    spatial_scores = pd.read_csv(out / "spatial_event_scores.csv", parse_dates=["day"],
                                 dtype={"event_id": str})
    spatial_protocol = json.loads((out / "spatial_protocol.json").read_text(encoding="utf-8"))
    assert spatial_protocol["quick"] == bool(quick)
    train_end = pd.Timestamp(data.domain["splits"]["train_end"])
    early = data.events.loc[data.events["day"] <= train_end]
    all_cases, choices, fits = [], [], {}
    numerical_error = 0.0
    projections = {
        "x_edges": x_edges, "y_edges": y_edges, "z_edges": z_edges,
        "proxy_roof_z_m": roof, "nearest_anchor_m": distance,
    }
    for threshold in (10_000, 100_000):
        scope = f"{threshold}_all_energy_history"
        space = spatial_scores.loc[spatial_scores["scope"] == scope]
        paired = _scored_event_keys(space, data.events)
        iy = _cell_index(y_edges, paired["local_y_m"])
        ix = _cell_index(x_edges, paired["local_x_m"])
        iz = _cell_index(z_edges, paired["z_m"])
        fit = _height_fit(early, roof, distance, x_edges, y_edges, threshold)
        fits[scope] = fit
        mix = spatial_protocol["scopes"][scope]["engineering_mixture_weight_same_for_both_prior_variants"]
        evaluations = {}
        for radius in RADII_M:
            conditional, uniform, support, error = _conditional_z_mass(
                roof, distance, radius, z_edges, fit
            )
            fixed, _, _, control_error = _conditional_z_mass(
                roof, distance, radius, z_edges, fit, fixed_height=True
            )
            numerical_error = max(numerical_error, error, control_error)
            evaluations[radius] = (
                support[iy, ix], conditional[iy, ix, iz] / uniform[iz], fixed[iy, ix, iz] / uniform[iz]
            )
            if threshold == 10_000 and radius == PRIMARY_RADIUS_M:
                projections["supported_xy"] = support
        validation = paired["split"].eq("validation").to_numpy()
        assert validation.any()
        assert paired.loc[validation, "day"].dt.year.eq(data.domain["splits"]["validation_year"]).all()
        assert paired.loc[validation, "day"].min() > train_end
        for model, engineering_model in MODELS.items():
            base = paired[model].to_numpy()
            engineering = paired[engineering_model].to_numpy()
            share = 1.0 if engineering_model == model else mix
            _, ratio, _ = evaluations[PRIMARY_RADIUS_M]
            scores = {}
            for strength in STRENGTHS:
                after = _compare_mass(base[validation], engineering[validation], ratio[validation],
                                      share, strength)
                scores[strength] = float(after.mean())
            selected = min(scores, key=lambda strength: (scores[strength], strength))
            choices.extend(
                {"scope": scope, "model": model, "selection_split": "validation",
                 "strength": strength, "validation_nll_per_event": value, "chosen": strength == selected}
                for strength, value in scores.items()
            )
            for radius, (support, ratio, fixed_ratio) in evaluations.items():
                corrected = _compare_mass(base, engineering, ratio, share, selected)
                fixed = _compare_mass(base, engineering, fixed_ratio, share, selected)
                original = -np.log(base)
                result = paired[KEYS].copy()
                result["scope"] = scope
                result["model"] = model
                result["support_radius_m"] = radius
                result["roof_supported"] = support
                result["selected_strength"] = selected
                result["roof_z_m_at_native_xy_center"] = roof[iy, ix]
                result["nearest_anchor_m"] = distance[iy, ix]
                result["base_nll"] = original
                result["with_roof_nll"] = corrected
                result["delta_nll"] = corrected - original
                result["matched_fixed_height_nll"] = fixed
                result["delta_roof_vs_fixed_height_nll"] = corrected - fixed
                all_cases.append(result)
    event_scores = pd.concat(all_cases, ignore_index=True)
    summary = _summarize(event_scores)
    with np.errstate(invalid="ignore"):
        event_scores.to_csv(out / "geology_event_scores.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(out / "geology_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(choices).to_csv(out / "geology_model_selection.csv", index=False,
                                 encoding="utf-8-sig")
    np.savez_compressed(out / "geology_support.npz", **projections)
    report = {
        "anchors_path": str(anchors_path),
        "anchors_sha256": sha256(anchors_path.read_bytes()).hexdigest(),
        "anchor_ids": anchors["borehole_id"].to_list(),
        "primary_radius_m": PRIMARY_RADIUS_M,
        "sensitivity_radii_m": [250, 450],
        "height_fit": fits,
        "height_fit_dates": ["2020-02-14", train_end.date().isoformat()],
        "selection": "2022 validation per model and threshold, strength 0 included.",
        "support": "Piecewise-linear interpolated proxy roof within borehole convex hull and maximum nearest distance. Unsupported columns retain original volume-uniform Z mass.",
        "conditional_z": "Gaussian relative height with training median and max(40m, 1.4826 MAD), spread inflated by nearest anchor distance*0.1 in quadrature; truncated to native bounds with 5% volume-uniform floor.",
        "matched_fixed_height_control": "Keep the same support mask, scale, inflation, floor and fitted mixture strength; replace the XY-varying roof with the median of roof elevations at the supported training events.",
        "mass_update": "Existing voxel mass + engineering share * geology strength * original engineering voxel mass * (new roof-based conditional Z mass / original volume-uniform conditional Z mass - 1).",
        "verification": {
            "max_conditional_z_sum_error": numerical_error,
            "xy_marginal_preservation_by_normalized_vertical_replacement": True,
            "unsupported_events_unchanged_exactly": True,
            "evaluation_unused_for_selection": True,
        },
        "sensitivity": "The primary-radius height fit and validation-selected weights stay fixed.",
        "limitations": "The seven anchors provide a relative-height proxy under the shared local coordinate assumption. Absolute Z datum, dates of geological information availability, true high-resolution geology and seismic location uncertainty remain unverified. No fixed-volume reranking is scored by this post-score test.",
        "files": ["geology_event_scores.csv", "geology_model_selection.csv",
                  "geology_summary.csv", "geology_support.npz"],
    }
    (out / "geology_protocol.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
