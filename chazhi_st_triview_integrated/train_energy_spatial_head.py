"""Fit an energy-allocation correction on frozen thesis three-view features."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from predict import ROOT, WORKSPACE, save_npz, write_json

OUTPUT = ROOT / "energy_spatial_comparison"
COHORTS = WORKSPACE / "chazhi_environment_contribution/inputs"
BUDGETS = (.01, .025, .05, .10)
STRENGTHS = (.25, .50, 1.0)
TRAIN_MODES = ("raw", "limited_tail")
SAMPLES = 3072
PENALTY = .10
CHUNK = 420_000


def factory(site):
    if site == "6306":
        from energy_6306_features import Energy6306Features
        return Energy6306Features()
    from energy_1208_features import Energy1208Features
    return Energy1208Features()


def cohorts(adapter, site):
    path = COHORTS / f"release_strict_{site}.csv"
    rows = pd.read_csv(path)
    days = {day.isoformat(): i for i, day in enumerate(adapter.site.dates)}
    rows["day_index"] = rows.date.map(days).astype(int)
    assert rows.date.is_unique and rows.date.is_monotonic_increasing
    train = rows.loc[rows.split.eq("train"), "day_index"]
    val = rows.loc[rows.split.eq("validation"), "day_index"]
    test = rows.loc[rows.split.eq("evaluation"), "day_index"]
    assert train.max() < val.min() and val.max() < test.min()
    return rows


def targets(adapter, row):
    site = adapter.site
    d = row.day_index
    history = (site.times >= d - 9) & (site.times < d) & (site.energy_j >= 10_000.)
    picked = np.flatnonzero((site.times >= d) & (site.times < d + 1) & (site.energy_j >= 10_000.))
    assert len(picked) == row.n_cd, (row.date, row.n_cd, len(picked))
    cells = site.voxels[picked, ::-1].astype(np.int64)
    energy = site.energy_j[picked].astype(np.float64)
    return picked, cells, energy, float(site.energy_j[history].sum() / 9.)


def sample_cells(probability, count, seed):
    cumulative = np.cumsum(probability.ravel(), dtype=np.float64)
    cumulative /= cumulative[-1]
    offsets = (np.arange(count) + np.random.default_rng(seed).random(count)) / count
    return np.column_stack(np.unravel_index(np.searchsorted(cumulative, offsets), probability.shape))


def collect_training(adapter, rows):
    sampled, actual, energies = [], [], []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        _, cells, energy, _ = targets(adapter, row)
        issue = adapter.prepare(row.date)
        p = issue.fields().probability
        points = sample_cells(p, SAMPLES, 1970 + row.day_index)
        sampled.append(np.asarray(issue.point_features(points), dtype=np.float32))
        actual.append(np.asarray(issue.point_features(cells), dtype=np.float32))
        energies.append(energy)
        if i % 15 == 0 or i == len(rows):
            print(f"training features {i}/{len(rows)}", flush=True)
    return np.stack(sampled), np.concatenate(actual), energies


def transform(x, center, scale):
    return np.clip((x - center) / scale, -6, 6)


def fit_heads(samples, actual, energies):
    center = samples.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(samples.std(axis=(0, 1), dtype=np.float64), .025).astype(np.float32)
    x = np.ascontiguousarray(transform(samples, center, scale).astype(np.float64))
    y = transform(actual, center, scale).astype(np.float64)
    threshold = float(np.quantile(np.concatenate(energies), .98))
    params = {}
    for mode in TRAIN_MODES:
        used = energies if mode == "raw" else [np.minimum(e, threshold) for e in energies]
        event = np.concatenate(used)
        total = event.sum()
        weight_by_day = np.array([e.sum() / total for e in used])
        observed = (event / total) @ y

        def objective(coef):
            logit = x @ coef
            log_z = logsumexp(logit, axis=1)
            p = np.exp(logit - log_z[:, None]) * weight_by_day[:, None]
            value = weight_by_day @ (log_z - np.log(x.shape[1])) - observed @ coef + .5 * PENALTY * (coef @ coef)
            derivative = np.einsum("ij,ijk->k", p, x) - observed + PENALTY * coef
            return value, derivative

        solution = minimize(objective, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True,
                            options={"maxiter": 100, "gtol": 5e-7})
        if not solution.success or not np.isfinite(solution.fun):
            raise RuntimeError(f"{mode} energy head failed: {solution.message}")
        params[mode] = solution.x.astype(np.float32)
    return center, scale, params, threshold


def responses(issue, shape, center, scale, heads):
    size = int(np.prod(shape))
    result = np.empty((size, len(heads)), dtype=np.float32)
    matrix = np.column_stack(list(heads.values()))
    for start in range(0, size, CHUNK):
        end = min(start + CHUNK, size)
        indices = np.column_stack(np.unravel_index(np.arange(start, end), shape))
        features = np.asarray(issue.point_features(indices), dtype=np.float32)
        result[start:end] = transform(features, center, scale) @ matrix
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite energy-head response")
    return result


def energy_log_z(base, response, strength):
    scaled = np.exp(strength * response, dtype=np.float64)
    np.multiply(scaled, base, out=scaled)
    return np.log(scaled.sum(dtype=np.float64))


def validate(adapter, rows, center, scale, heads):
    records = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        _, cells, energy, _ = targets(adapter, row)
        issue = adapter.prepare(row.date)
        base = issue.fields().probability
        r = responses(issue, base.shape, center, scale, heads)
        cell_id = np.ravel_multi_index(cells.T, base.shape)
        old = -np.log(base.ravel()[cell_id])
        records.append({"date": row.date, "arm": "count_share", "strength": 0., "energy_j": energy.sum(),
                        "loss_times_j": energy @ old})
        for j, name in enumerate(heads):
            for strength in STRENGTHS:
                log_z = energy_log_z(base.ravel(), r[:, j], strength)
                nll = old - strength * r[cell_id, j] + log_z
                records.append({"date": row.date, "arm": name, "strength": strength, "energy_j": energy.sum(),
                                "loss_times_j": energy @ nll})
        if i % 8 == 0 or i == len(rows):
            print(f"validation fields {i}/{len(rows)}", flush=True)
    return pd.DataFrame(records)


def uniform_hits(mass, cell_ids):
    flat = mass.ravel()
    sizes = np.maximum(1, np.floor(len(flat) * np.asarray(BUDGETS)).astype(int))
    boundaries = np.partition(flat, len(flat) - sizes)[len(flat) - sizes]
    hits = np.empty((len(BUDGETS), len(cell_ids)), dtype=bool)
    for i, (size, boundary) in enumerate(zip(sizes, boundaries, strict=True)):
        chosen = flat[cell_ids]
        result = chosen > boundary
        ties = chosen == boundary
        if ties.any():
            left = size - np.count_nonzero(flat > boundary)
            result[ties] = np.cumsum(flat == boundary)[cell_ids[ties]] <= left
        hits[i] = result
    return hits


def budget_hits(mass, cells, volumes, site):
    cell_ids = np.ravel_multi_index(cells.T, mass.shape)
    if site == "1208":
        return uniform_hits(mass, cell_ids)
    volume = volumes.ravel()
    order = np.argsort(-(mass.ravel() / volume), kind="stable")
    running = np.cumsum(volume[order], dtype=np.float64)
    budgets = np.searchsorted(running, running[-1] * np.asarray(BUDGETS), side="left") + 1
    reverse = np.empty(len(order), dtype=np.int32)
    reverse[order] = np.arange(len(order), dtype=np.int32)
    return reverse[cell_ids][None, :] < budgets[:, None]


def verify_anchor(base, reference, cells, hits, adapter, day, event_ids):
    canonical = [(adapter.archive.candidate_archive, base, hits),
                 (adapter.archive.reference_archive, reference, None)]
    for source, field, use_hits in canonical:
        scores = source[source.cohort.eq("common") & source.date.eq(day)].set_index("event_id")
        assert set(scores.index) == set(event_ids), (day, scores.index.tolist(), list(event_ids))
        aligned = scores.loc[event_ids]
        np.testing.assert_array_equal(aligned[["iz", "iy", "ix"]].to_numpy(), cells)
        np.testing.assert_allclose(aligned.mass_nll.to_numpy(), -np.log(field[tuple(cells.T)]), atol=2e-5, rtol=0)
        if use_hits is not None:
            for i, name in enumerate(("hit_1", "hit_2p5")):
                np.testing.assert_array_equal(aligned[name].to_numpy(), use_hits[i])


def curve_records(site, row, name, hits, values, energy, cell_volume, event_ids):
    return pd.DataFrame({"site": site, "date": row.date, "event_id": event_ids, "model": name,
                         "observed_j": energy, "nll_mass": -np.log(values),
                         "nll_density": -np.log(values) + np.log(cell_volume),
                         **{f"hit_{b:g}": hits[i].astype(int) for i, b in enumerate(BUDGETS)}})


def calibrated_field(base, r, strength):
    if strength == 0:
        return base
    mass = np.exp(strength * r, dtype=np.float64).reshape(base.shape)
    np.multiply(mass, base, out=mass)
    mass /= mass.sum(dtype=np.float64)
    return mass


def export_projections(output, site, row, adapter, picked, energy, total, maps):
    xyz = adapter.site.xyz[picked]
    summary = {"site": site, "date": row.date, "predicted_day_total_j": total,
               "observed_xyz": xyz, "observed_j": energy}
    for coordinate, edges in zip("xyz", adapter.edges_xyz, strict=True):
        summary[f"{coordinate}_edges"] = np.asarray(edges)
    for name, field in maps.items():
        for axes, reduction in (("xy", 0), ("xz", 1), ("yz", 2)):
            projected = field.sum(axis=reduction, dtype=np.float64) * total
            np.testing.assert_allclose(projected.sum(), total, atol=1e-8, rtol=1e-11)
            summary[f"{name}_{axes}_j"] = projected
    save_npz(output / "example_projections.npz", summary)


def evaluate(adapter, site, rows, center, scale, heads, selected, selected_strength, fitted, output, *, export_example=True):
    dx, dy, dz = map(np.diff, adapter.edges_xyz)
    volumes = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    records, days = [], []
    display = len(rows) // 2 + 1
    for i, row in enumerate(rows.itertuples(index=False), 1):
        selected_events, cells, energy, total = targets(adapter, row)
        event_ids = np.asarray(adapter.site.event_ids[selected_events]).astype(str)
        issue = adapter.prepare(row.date)
        field = issue.fields()
        base = field.probability
        needed = {name: heads[name] for name in heads if name in (selected, fitted)}
        r = responses(issue, base.shape, center, scale, needed)
        look = {name: i for i, name in enumerate(needed)}
        maps = {"count_share": base, "route3_share": field.reference,
                "energy_head_full": calibrated_field(base, r[:, look[fitted]], 1.)}
        maps["energy_head_selected"] = (maps["energy_head_full"] if selected == fitted and selected_strength == 1 else
                                        base if selected_strength == 0 else calibrated_field(base, r[:, look[selected]], selected_strength))
        base_hits = budget_hits(base, cells, volumes, site)
        verify_anchor(base, field.reference, cells, base_hits, adapter, row.date, event_ids)
        checked = {id(base): base_hits}
        for name, mass in maps.items():
            if id(mass) not in checked:
                checked[id(mass)] = budget_hits(mass, cells, volumes, site)
            coords = tuple(cells.T)
            np.testing.assert_allclose(mass.sum(dtype=np.float64), 1., atol=2e-10)
            records.append(curve_records(site, row, name, checked[id(mass)], mass[coords], energy,
                                         volumes[coords], event_ids))
        days.append({"date": row.date, "predicted_day_energy_j_fixed": total, "actual_day_energy_j": float(energy.sum()),
                     "positive_events": len(energy)})
        if i == display and export_example:
            export_projections(output, site, row, adapter, selected_events, energy, total, maps)
        if i % 10 == 0 or i == len(rows):
            print(f"evaluation fields {i}/{len(rows)}", flush=True)
    return pd.concat(records, ignore_index=True), pd.DataFrame(days)


def run(site):
    out = OUTPUT / site
    out.mkdir(parents=True, exist_ok=True)
    adapter = factory(site)
    calendar = cohorts(adapter, site)
    counted = calendar[calendar.n_cd.gt(0)]
    train, validation, evaluation = (counted[counted.split.eq(phase)] for phase in ("train", "validation", "evaluation"))
    shape = [len(edges) - 1 for edges in reversed(adapter.edges_xyz)]
    print(site, "native grid", shape, "positive days", len(train), len(validation), len(evaluation), flush=True)
    samples, actual, energies = collect_training(adapter, train)
    center, scale, heads, cap = fit_heads(samples, actual, energies)
    save_npz(out / "weights.npz", {"center": center, "scale": scale, **heads})
    del samples, actual, energies
    exact_val = validate(adapter, validation, center, scale, heads)
    candidates = exact_val.groupby(["arm", "strength"], sort=False)[["loss_times_j", "energy_j"]].sum().reset_index()
    candidates["energy_nll"] = candidates.loss_times_j / candidates.energy_j
    candidates = candidates.sort_values(["energy_nll", "strength"], kind="stable")
    best = candidates.iloc[0]
    best_active = candidates[candidates.strength.eq(1.)].iloc[0]
    print(site, "validation selected", best.arm, float(best.strength), "full-strength sensitivity", best_active.arm, flush=True)
    candidates.to_csv(out / "validation_summary.csv", index=False, encoding="utf-8-sig")
    exact_val.to_csv(out / "validation_daily.csv", index=False, encoding="utf-8-sig")
    scores, days = evaluate(adapter, site, evaluation, center, scale, heads, best.arm, float(best.strength),
                            best_active.arm, out)
    scores.to_csv(out / "evaluation_events.csv", index=False, encoding="utf-8-sig")
    days.to_csv(out / "evaluation_daily.csv", index=False, encoding="utf-8-sig")
    calendar.to_csv(out / "calendar.csv", index=False, encoding="utf-8-sig")
    report = {"site": site, "head_reference": "frozen_thesis_corrected_count_share",
              "selection": {"mode": best.arm, "strength": float(best.strength), "full": best_active.arm},
              "grid_shape_zyx": shape, "ridge": PENALTY, "quadrature_points_per_day": SAMPLES,
              "training_cap_j": cap, "num_features": len(center), "day_total": "prior_9_calendar_day_mean_j",
              "example_date": str(evaluation.iloc[len(evaluation) // 2].date),
              "evaluation_positive_events": int(evaluation.n_cd.sum()),
              "cohort_sha256": hashlib.sha256((COHORTS / f"release_strict_{site}.csv").read_bytes()).hexdigest()}
    write_json(out / "protocol.json", report)
    print(site, "energy allocation experiment complete", flush=True)


def equal_day_sensitivity(site):
    """Replay a validation-only alternate selection without refitting any coefficients."""
    out = OUTPUT / site
    with np.load(out / "weights.npz") as saved:
        center, scale = saved["center"], saved["scale"]
        heads = {name: saved[name] for name in TRAIN_MODES}
    validation = pd.read_csv(out / "validation_daily.csv")
    ranked = validation.assign(day_nll=validation.loss_times_j / validation.energy_j).groupby(
        ["arm", "strength"], as_index=False, sort=False).day_nll.mean().sort_values(["day_nll", "strength"], kind="stable")
    best = ranked.iloc[0]
    full = ranked[ranked.strength.eq(1.)].iloc[0]
    print(site, "equal-day validation selected", best.arm, float(best.strength), flush=True)
    adapter = factory(site)
    calendar = cohorts(adapter, site)
    eligible = calendar[calendar.split.eq("evaluation") & calendar.n_cd.gt(0)]
    scores, _ = evaluate(adapter, site, eligible, center, scale, heads, best.arm, float(best.strength), full.arm,
                         out, export_example=False)
    result = scores[scores.model.eq("energy_head_selected")].copy()
    result["model"] = "energy_head_equal_day"
    result.to_csv(out / "equal_day_sensitivity_events.csv", index=False, encoding="utf-8-sig")
    write_json(out / "equal_day_sensitivity.json", {"site": site, "mode": best.arm, "strength": float(best.strength),
               "validation_equal_day_nll": float(best.day_nll), "posthoc_sensitivity": True})
    print(site, "equal-day sensitivity complete", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=("6306", "1208"))
    parser.add_argument("--equal-day-sensitivity", action="store_true")
    args = parser.parse_args()
    (equal_day_sensitivity if args.equal_day_sensitivity else run)(args.site)


if __name__ == "__main__":
    main()
