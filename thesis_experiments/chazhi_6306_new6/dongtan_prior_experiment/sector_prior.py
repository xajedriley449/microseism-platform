"""Transfer historical case shares between analogous fixed-outline sectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import historical_cases
from spatial import COORDINATES, Grid, _field_axes


SCOPE = "10000_all_energy_history"
BAND_M = 25.0
SECTORS = ("interior", "boundary_band", "exterior")
BLENDS = (0.0, 0.10, 0.25, 0.50, 0.75)
BASE_MODELS = ("engineering_generic", "history_plus_generic")
KEYS = ["day", "event_id", "source_row", "split"]


def _sectors(signed_distance):
    return np.where(signed_distance < -BAND_M, 0, np.where(signed_distance > BAND_M, 2, 1))


def _donor_shares(data):
    cases = historical_cases(data)
    counts, shares = {}, {}
    for face in ("6304", "6305"):
        subset = cases.loc[
            cases.face.eq(face) & cases.signed_final_outline_distance_m.notna(),
            "signed_final_outline_distance_m",
        ]
        if subset.empty:
            raise ValueError(f"No coordinate-matched cases with a fixed outline for donor {face}")
        counts[face] = np.bincount(_sectors(subset.to_numpy()), minlength=len(SECTORS))
        shares[face] = counts[face] / len(subset)
    pooled = np.mean(list(shares.values()), axis=0)
    return counts, shares, pooled


def _receiver_sectors(data, grid):
    receiver = next(f for f in data.geometry["polygons"]["features"]
                    if f["properties"]["id"] == "6306_reference")
    ring = np.asarray(receiver["geometry"]["coordinates"][0], dtype=float)
    if len(ring) < 4 or not np.array_equal(ring[0], ring[-1]):
        raise ValueError("The fixed receiver outline must be a closed XY polygon")
    y, x = np.meshgrid(grid.centers[1], grid.centers[2], indexing="ij")
    minimum_sq = np.full(x.shape, np.inf)
    inside = np.zeros(x.shape, dtype=bool)
    for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):
        dx, dy = bx - ax, by - ay
        norm_sq = dx**2 + dy**2
        if norm_sq == 0:
            continue
        fraction = np.clip(((x - ax) * dx + (y - ay) * dy) / norm_sq, 0, 1)
        minimum_sq = np.minimum(minimum_sq, (x - ax - fraction * dx)**2 + (y - ay - fraction * dy)**2)
        if dy:
            inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * dx / dy)
    clusters = _sectors(np.sqrt(minimum_sq) * np.where(inside, -1, 1))
    if np.unique(clusters).size != len(SECTORS):
        raise ValueError("At least one sector has no support in the native receiver grid")
    return clusters, receiver["properties"]


def _load_baselines(data, output, quick):
    protocol = json.loads((output / "spatial_protocol.json").read_text(encoding="utf-8-sig"))
    if not protocol["selection_no_evaluation"] or protocol["quick"] != bool(quick):
        raise ValueError("Sector validation must use the same frozen spatial protocol and target cohort")
    config = protocol["scopes"][SCOPE]
    score_file = output / "spatial_event_scores.csv"
    scores = pd.read_csv(score_file, parse_dates=["day"])
    models = [*BASE_MODELS, "history_only"]
    scores = scores.loc[scores.scope.eq(SCOPE) & scores.model.isin(models)]
    cases = scores.pivot(index=KEYS, columns="model", values="mass_at_event").reset_index()
    cases.columns.name = None
    if cases[models].isna().any().any():
        raise ValueError("A native-location baseline is missing for a paired case")
    case_inputs = data.events[["day", "event_id", "source_row", "energy_j", *COORDINATES]]
    cases = cases.merge(case_inputs, on=KEYS[:3], validate="one_to_one", how="left")
    if not cases.energy_j.ge(10_000).all() or not np.isfinite(cases[COORDINATES].to_numpy()).all():
        raise ValueError("Native-location baseline rows do not match the canonical 10 kJ events")
    validation_year = data.domain["splits"]["validation_year"]
    evaluation_start = pd.Timestamp(data.domain["splits"]["evaluation_start"])
    if not (cases.loc[cases.split.eq("validation"), "day"].dt.year.eq(validation_year).all()
            and cases.loc[cases.split.eq("evaluation"), "day"].ge(evaluation_start).all()
            and cases.split.value_counts().to_dict() == {
                "validation": config["validation_events"], "evaluation": config["evaluation_events"],
            }):
        raise ValueError("Sector event keys or dates differ from the frozen validation/evaluation scope")
    return cases.sort_values(KEYS).reset_index(drop=True), protocol["cut_anchor_u_m"], float(
        config["engineering_mixture_weight_same_for_both_prior_variants"]
    )


def _basis_by_event(cases, days, grid, clusters, base_cut, sector_prior, base_mix):
    measurements = []
    checks = {"native_engineering_mass_max_abs_error": 0.0,
              "baseline_mixture_max_abs_error": 0.0, "sector_normalization_max_abs_error": 0.0}
    for day, group in cases.groupby("day", sort=True):
        z, y, x, _ = _field_axes(grid, days.loc[day], base_cut, 0.0)
        xy = y[:, None] * x[None, :]
        daily_shares = np.bincount(clusters.ravel(), xy.ravel(), minlength=len(SECTORS))
        indices = grid.indices(group[COORDINATES].to_numpy(float))
        region = clusters[indices[1], indices[2]]
        engine_native = (z[indices[0]] * xy[indices[1], indices[2]]).astype(np.float32)
        mix_native = (1 - base_mix) * group.history_only + base_mix * group.engineering_generic
        np.testing.assert_allclose(engine_native, group.engineering_generic, rtol=1e-6, atol=1e-16)
        np.testing.assert_allclose(mix_native, group.history_plus_generic, rtol=1e-6, atol=1e-16)
        checks["native_engineering_mass_max_abs_error"] = max(checks["native_engineering_mass_max_abs_error"],
                                                               float(np.abs(engine_native - group.engineering_generic).max()))
        checks["baseline_mixture_max_abs_error"] = max(checks["baseline_mixture_max_abs_error"],
                                                       float(np.abs(mix_native - group.history_plus_generic).max()))
        for blend in BLENDS:
            target_share = (1 - blend) * daily_shares + blend * sector_prior
            total = float((xy * (target_share / daily_shares)[clusters]).sum() * z.sum())
            if not np.isclose(total, 1.0, rtol=0, atol=1e-12):
                raise ValueError("Sector reweighting did not preserve normalized 3D probability mass")
            checks["sector_normalization_max_abs_error"] = max(checks["sector_normalization_max_abs_error"], abs(total - 1))
        rows = group.copy()
        rows["region"] = np.asarray(SECTORS)[region]
        rows["region_base_engineering_share"] = daily_shares[region]
        rows["region_donor_share"] = sector_prior[region]
        for i, name in enumerate(SECTORS):
            rows[f"base_share_{name}"] = daily_shares[i]
        rows["donor_to_base_region_ratio"] = rows.region_donor_share / rows.region_base_engineering_share
        measurements.append(rows)
    return pd.concat(measurements, ignore_index=True), checks


def _candidate_mass(rows, model, engineering_weight, blend):
    multiplier_change = blend * (rows.donor_to_base_region_ratio - 1)
    return rows[model] + engineering_weight * rows.engineering_generic * multiplier_change


def _paired_interval(day, delta):
    blocks = ((day - day.min()).dt.days // 14).to_numpy()
    totals = np.bincount(blocks, delta)
    counts = np.bincount(blocks)
    use = counts > 0
    totals, counts = totals[use], counts[use]
    if len(counts) < 2:
        return None
    rng = np.random.default_rng(6306)
    ix = rng.integers(0, len(counts), size=(1500, len(counts)))
    return np.quantile(totals[ix].sum(axis=1) / counts[ix].sum(axis=1), [0.025, 0.975]).tolist()


def run_sector_prior(data, output_dir, *, quick=False) -> dict:
    """Fit a historical sector weight on 2022 and score exact paired voxel masses."""
    output = Path(output_dir)
    grid = Grid.from_domain(data.domain)
    clusters, receiver = _receiver_sectors(data, grid)
    donor_counts, donor_shares, prior = _donor_shares(data)
    cases, base_cut, base_mix = _load_baselines(data, output, quick)
    cases, checks = _basis_by_event(cases, data.days, grid, clusters, base_cut, prior, base_mix)
    validation = cases.loc[cases.split.eq("validation")]
    comparisons, event_scores, selections = [], [], []
    for model, engineering_weight in zip(BASE_MODELS, (1.0, base_mix)):
        means = {
            blend: float(-np.log(_candidate_mass(validation, model, engineering_weight, blend)).mean())
            for blend in BLENDS
        }
        selected = min(means, key=lambda blend: (means[blend], blend))
        selections.extend({"baseline": model, "blend": blend, "validation_nll": score,
                           "validation_events": len(validation), "selected": blend == selected}
                          for blend, score in means.items())
        rows = cases.copy()
        rows["baseline"] = model
        rows["engineering_component_weight"] = engineering_weight
        rows["selected_blend"] = selected
        rows["adjusted_share_of_event_region"] = ((1 - selected) * rows.region_base_engineering_share
                                                  + selected * rows.region_donor_share)
        rows["exact_engineering_region_factor"] = rows.adjusted_share_of_event_region / rows.region_base_engineering_share
        for name, share in zip(SECTORS, prior):
            rows[f"adjusted_share_{name}"] = (1 - selected) * rows[f"base_share_{name}"] + selected * share
            rows[f"engineering_factor_{name}"] = rows[f"adjusted_share_{name}"] / rows[f"base_share_{name}"]
        rows["baseline_mass"] = rows[model]
        rows["adjusted_engineering_mass"] = rows.engineering_generic * rows.exact_engineering_region_factor
        rows["adjusted_mass"] = _candidate_mass(rows, model, engineering_weight, selected)
        rows["delta_nll"] = np.log(rows.baseline_mass) - np.log(rows.adjusted_mass)
        for split, subset in rows.groupby("split", sort=False):
            comparisons.append({
                "baseline": model, "split": split, "events": len(subset), "event_days": subset.day.nunique(),
                "selected_blend": selected, "baseline_nll": float(-np.log(subset.baseline_mass).mean()),
                "adjusted_nll": float(-np.log(subset.adjusted_mass).mean()), "delta_nll": float(subset.delta_nll.mean()),
                "delta_nll_95_paired_14day_block_interval": _paired_interval(subset.day, subset.delta_nll.to_numpy()),
            })
        event_scores.append(rows)

    pd.concat(event_scores, ignore_index=True).to_csv(output / "sector_prior_event_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(output / "sector_prior_selection.csv", index=False, encoding="utf-8-sig")
    summary = {
        "scope": SCOPE, "quick": bool(quick), "threshold_j": 10_000,
        "definitions": {"inward_and_outward_band_m": BAND_M, "sector_order": list(SECTORS),
                        "native_cell_assignment": "XY cell center, identical class along Z",
                        "donor": "6304 and 6305 matched positive report cases, each face weight 0.5",
                        "base": "The existing engineering_generic normalized native field and fixed history_plus_generic mixture",
                        "adjustment": "q=(1-blend)*base_sector_share+blend*donor_sector_share. Multiply native engineering mass by q/base_sector_share inside each sector.",
                        "conditional_shape": "Within-sector XY distribution and the volume-proportional Z distribution remain unchanged."},
        "receiver_outline": receiver,
        "historical_case_source": data.audit["sources"]["historical"],
        "registered_outline_source": data.audit["sources"]["polygons"],
        "reference_inputs": ["spatial_protocol.json", "spatial_event_scores.csv"],
        "receiver_xy_cell_counts": np.bincount(clusters.ravel(), minlength=len(SECTORS)).tolist(),
        "donor_figure_matched_case_counts": {face: values.tolist() for face, values in donor_counts.items()},
        "donor_shares_by_face": {face: values.tolist() for face, values in donor_shares.items()},
        "equal_face_donor_shares": prior.tolist(),
        "frozen_history_plus_generic_engineering_component_weight": base_mix,
        "selection": "Each of the two existing baseline comparisons selects sector blend separately in 2022 by mean native voxel NLL, favoring a smaller blend for ties.",
        "comparison": comparisons,
        "checks": checks,
        "limitations": "Historic selected positive cases describe reported cases. The 6306 final-reference outline and retrospective CAD registration are spatial proxies. This test assesses placement after occurrence, without observed region exposure, physical validation, or an operational probability claim.",
    }
    (output / "sector_prior_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
