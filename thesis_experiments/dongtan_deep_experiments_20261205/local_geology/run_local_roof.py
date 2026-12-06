"""Test relative coal-roof height and its interaction with the known D-2 front."""
from __future__ import annotations

from argparse import ArgumentParser
from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_environment_extension_20261205/geology"))
from run_geology import (  # noqa: E402
    CACHE, ROOF, ROOF_EVIDENCE, digest, paired_interval, read_csv, read_json,
    save_table, write_json,
)

PRODUCTION = ROOT / "chazhi_6306_new6/data/reference/production_daily.csv"
CALIBRATION = ROOT / "chazhi_6306_new4/data/reference/mining_monthly_calibration.csv"
L2_OPTIONS = (0.05, 0.2, 1., 4.)
METRICS = (
    "xyz_nll", "xy_nll", "z_given_xy_nll", "xz_nll", "yz_nll",
    "hit_1pct", "hit_5pct", "xz_hit_5pct", "yz_hit_5pct",
)


def load_front(cohort):
    reports = {row["source_day"]: row for row in read_csv(PRODUCTION)}
    offsets = [float(row["offset_m"]) for row in read_csv(CALIBRATION) if row["source_day"] <= "2021-12-31"]
    offset = float(np.median(offsets))
    rows = []
    for panel in cohort:
        as_of = date.fromisoformat(panel["date"]) - timedelta(days=2)
        report = reports.get(as_of.isoformat(), {})
        front = float(report["cumulative_m"]) + offset if report.get("chainage_valid") == "1" else None
        rows.append({"date": panel["date"], "source_day": str(as_of), "front_x_m": front, "cad_offset_m": offset})
    return rows


def center(edges):
    return (edges[1:] + edges[:-1]) / 2


def prepare(cohort, mass, edges, roof, support, fronts, kind, front_mode):
    x, _, z = map(center, edges)
    upper = (z[:, None, None] >= roof[None] + 80.) & support[None]
    offsets, features, labels, applicable = [], [], [], []
    terms = ["above_relative_80m"] if kind != "front_alone" else []
    if front_mode in ("signed", "near_signed"):
        terms.append("above_relative_80m_x_signed")
    if front_mode == "near_signed":
        terms.append("above_relative_80m_x_near")
    for j, panel in enumerate(cohort):
        front = fronts[j]["front_x_m"]
        for event in panel["events"]:
            a, b, c = event["cell"]
            selected = upper[:, b, c]
            column = np.asarray(mass[j, :, b, c], dtype=np.float64)
            probability = column[selected].sum() / column.sum()
            row = make_design(x[c], front, kind, front_mode)
            offsets.append(probability)
            features.append(row)
            labels.append(selected[a])
            applicable.append(support[b, c])
    return upper, np.asarray(features), np.asarray(offsets), np.asarray(labels), np.asarray(applicable), terms


def make_design(x, front, kind, front_mode):
    values = [] if kind == "front_alone" else [np.ones_like(x, dtype=float)]
    if front_mode != "none":
        distance = (x - front) / 80. if front is not None else np.full_like(x, np.nan, dtype=float)
        values.append(np.where(np.isfinite(distance), np.tanh(distance), 0.))
        if front_mode == "near_signed":
            values.append(np.where(np.isfinite(distance), np.exp(-0.5 * distance**2), 0.))
    return np.stack(values, axis=-1)


def difference(coefficient, design, probability, label):
    tilt = design @ coefficient
    return np.log1p(probability * np.expm1(tilt)) - label * tilt


def lock_fit(design, probability, label, applicable, calibration, months):
    def fit(indices, ridge):
        if not indices.any():
            return np.zeros(design.shape[-1])
        x, p, y = design[indices], probability[indices], label[indices]

        def objective(beta):
            tilt = x @ beta
            value = np.log1p(p * np.expm1(tilt)) - y * tilt
            gradient = (expit(logit(p) + tilt) - y) @ x / len(x) + ridge * beta
            return value.mean() + ridge / 2 * (beta @ beta), gradient

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                          bounds=[(-4., 4.)] * x.shape[1],
                          options={"gtol": 1e-7, "ftol": 1e-11, "maxls": 50})
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    # Constant/no-support columns are unchanged, including in calendar CV.
    usable = applicable & (probability > 1e-12) & (probability < 1. - 1e-12)
    scores = {}
    for ridge in L2_OPTIONS:
        oof = np.zeros(len(calibration))
        for month in np.unique(months[calibration]):
            test = calibration & (months == month)
            coefficients = fit(calibration & usable & ~test, ridge)
            indices = test & usable
            oof[indices] = difference(coefficients, design[indices], probability[indices], label[indices])
        scores[ridge] = float(oof[calibration].mean())
    best = min(scores, key=lambda ridge: (scores[ridge], -ridge))
    active = fit(calibration & usable, best)
    chosen = active if scores[best] < 0. else np.zeros_like(active)
    return chosen, active, {"best_ridge": best, "calendar_validation_deltas": scores, "active": active.tolist(),
                            "chosen": chosen.tolist(), "eligible_validation_events": int((calibration & usable).sum())}


def hit(density, measure, cell, fraction):
    value = density[cell]
    flat = np.ravel_multi_index(cell, density.shape)
    preceding = density.ravel() > value
    preceding[:flat] |= density.ravel()[:flat] == value
    size = measure.ravel()
    return int(size[preceding].sum() + size[flat] <= fraction * size.sum())


def score(field, edges, events):
    dx, dy, dz = map(np.diff, edges)
    area_xy = dy[:, None] * dx
    area_xz = dz[:, None] * dx
    area_yz = dz[:, None] * dy
    volume = dz[:, None, None] * area_xy[None]
    pxyz = field / volume
    pxy = field.sum(axis=0) / area_xy
    pxz = field.sum(axis=1) / area_xz
    pyz = field.sum(axis=2) / area_yz
    output = []
    for event in events:
        z, y, x = event["cell"]
        xyz, xy, xz, yz = (z, y, x), (y, x), (z, x), (z, y)
        nll = -np.log(pxyz[xyz])
        nll_xy = -np.log(pxy[xy])
        output.append([nll, nll_xy, nll - nll_xy, -np.log(pxz[xz]), -np.log(pyz[yz]),
                       hit(pxyz, volume, xyz, 0.01), hit(pxyz, volume, xyz, 0.05),
                       hit(pxz, area_xz, xz, 0.05), hit(pyz, area_yz, yz, 0.05)])
    return np.asarray(output)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    cohort = read_json(CACHE / "cohort.json")
    mass = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    x, y, _ = map(center, edges)
    with np.load(ROOF) as info:
        np.testing.assert_allclose(info["x_centers_m"], x, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(info["y_centers_m"], y, atol=1e-9, rtol=0.)
        support = info["support_yx"].astype(bool)
        roof = info["coal_roof_z_yx_m"]
    flat = np.full_like(roof, np.median(roof[support]))
    fronts = load_front(cohort)
    observations = [
        {**event, "split": day["split"], "date": day["date"], "front_x_m": fronts[j]["front_x_m"]}
        for j, day in enumerate(cohort) for event in day["events"]
    ]
    months = np.array([event["date"][:7] for event in observations])
    calibration = np.array([r["split"] == "validation" for r in observations])
    evaluation = np.array([r["split"] == "evaluation" for r in observations])
    extension = np.array([r["split"] == "extension" for r in observations])
    bands = np.asarray([r["band"] for r in observations])
    roof_evidence = read_json(ROOF_EVIDENCE)
    assert roof_evidence["availability_or_3d_datum_strict_eligible_count"] == 0
    assert (calibration.sum(), evaluation.sum(), extension.sum()) == (36, 139, 10)
    write_json(out / "protocol.json", {
        "purpose": __doc__,
        "status": "Historical sensitivity only. All roof anchors predate testing, but shared seismic Z and dated interpretation distribution are unverified.",
        "support": roof_evidence,
        "front": "D-2 report with variable signed distance; unavailable front produces zero interaction.",
        "height": "Coarse upper class Z >= roof + 80m. Flat-roof reference uses exact same XY support. Plus/minus 20m are Z registration sensitivity.",
        "cutoff": "Calendar-month held-block validation on 36 events; 139 and 10 evaluation events untouched during fitting.",
        "field": "Bayesian odds tilt upper class, normalized separately in each XY column; base XY invariant.",
        "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                           (CACHE / "cohort.json", CACHE / "axes.npz", CACHE / "mass_cache.npy", ROOF,
                            ROOF_EVIDENCE, PRODUCTION, CALIBRATION)},
    })
    save_table(out / "front_provenance.csv", fronts)
    candidates = {
        "flat_static": (flat, "roof", "none"),
        "flat_with_front": (flat, "roof", "near_signed"),
        "local_static": (roof, "roof", "none"),
        "local_front_only": (roof, "front_alone", "near_signed"),
        "local_with_front": (roof, "roof", "near_signed"),
        "local_with_front_z_minus20": (roof - 20., "roof", "near_signed"),
        "local_with_front_z_plus20": (roof + 20., "roof", "near_signed"),
    }
    locks, scoring, optimized_delta = {}, {}, {}
    for name, (height, kind, use_front) in candidates.items():
        upper, design, probability, label, applicable, terms = prepare(
            cohort, mass, edges, height, support, fronts, kind, use_front
        )
        chosen, active, lock = lock_fit(design, probability, label, applicable, calibration, months)
        locks[name] = {**lock, "terms": terms, "supported_eval_events": int((applicable & evaluation).sum())}
        scoring[name] = upper, kind, use_front, chosen
        optimized_delta[name] = difference(chosen, design, probability, label)
        if not chosen.any():
            scoring[name + "_active_diagnostic"] = upper, kind, use_front, active
            optimized_delta[name + "_active_diagnostic"] = difference(active, design, probability, label)
        print(name, locks[name], flush=True)
    write_json(out / "locked_models.json", locks)

    scored = {name: [] for name in ("baseline", *scoring)}
    archived = {row["event_id"]: row for row in read_csv(CACHE / "event_scores.csv")
                if row["model"] == "baseline" and row["group"] == "C+D"}
    maximum_xy_error = 0.
    for j, day in enumerate(cohort):
        field = np.asarray(mass[j], dtype=np.float64)
        field /= field.sum()
        pxy = field.sum(axis=0)
        baseline = score(field, edges, day["events"])
        for event, scores in zip(day["events"], baseline, strict=True):
            expected = archived[event["event_id"]]
            np.testing.assert_allclose(scores[0], float(expected["xyz_density_nll"]), atol=1e-10, rtol=0.)
            assert scores[5] == int(expected["hit_1pct"]) and scores[6] == int(expected["hit_5pct"])
        scored["baseline"].append(baseline)
        for name, (upper, kind, use_front, coefficients) in scoring.items():
            if not coefficients.any():
                scored[name].append(baseline)
                continue
            factors = np.expm1(make_design(x, fronts[j]["front_x_m"], kind, use_front) @ coefficients)
            p_upper = np.einsum("zyx,zyx->yx", field, upper)
            norm = 1. + (p_upper / pxy) * factors[None]
            corrected = field * (1. + upper * factors[None, None]) / norm[None]
            maximum_xy_error = max(maximum_xy_error, float(np.max(np.abs(corrected.sum(axis=0) - pxy))))
            scored[name].append(score(corrected, edges, day["events"]))
    assert maximum_xy_error < 1e-12
    scored = {name: np.concatenate(result) for name, result in scored.items()}
    baseline = scored["baseline"]
    groups = {"validation": calibration, "evaluation": evaluation, "extension": extension}
    applicable = np.array([support[tuple(r["cell"][1:])] for r in observations])
    near = np.array([
        r["front_x_m"] is not None and abs(x[r["cell"][2]] - r["front_x_m"]) <= 80 for r in observations
    ])
    front_present = np.array([r["front_x_m"] is not None for r in observations])
    summary, detail, head_to_head = [], [], []
    for name, result in scored.items():
        delta = result[:, 0] - baseline[:, 0]
        if name != "baseline":
            np.testing.assert_allclose(delta, optimized_delta[name], atol=2e-10, rtol=0.)
        for i, (event, values) in enumerate(zip(observations, result, strict=True)):
            detail.append({"model": name, **event, **dict(zip(METRICS, values, strict=True)),
                           "roof_supported": bool(applicable[i]), "near_front80": bool(near[i]),
                           "delta_xyz_nll": float(delta[i])})
        for split, mask in groups.items():
            subsets = {
                "C+D": mask, "D": mask & (bands == 3), "supported_C+D": mask & applicable,
                "supported_near_front_C+D": mask & applicable & near,
                "supported_far_front_C+D": mask & applicable & front_present & (~near),
            }
            for subgroup, subset in subsets.items():
                n = int(subset.sum())
                if n == 0:
                    continue
                ci = paired_interval(delta[subset], months[subset]) if n >= 3 else ("", "")
                metrics = [*result[subset, :5].mean(axis=0), *result[subset, 5:].sum(axis=0).astype(int)]
                summary.append({"model": name, "split": split, "group": subgroup, "events": n,
                                **dict(zip(METRICS, metrics, strict=True)), "delta_xyz": float(delta[subset].mean()),
                                "ci_low": ci[0], "ci_high": ci[1]})
    for first, second in (("local_static", "flat_static"), ("local_with_front", "flat_with_front"),
                          ("local_with_front", "local_static"), ("local_with_front", "local_front_only"),
                          ("local_static_active_diagnostic", "flat_static_active_diagnostic"),
                          ("local_with_front_active_diagnostic", "flat_with_front_active_diagnostic")):
        if first not in scored or second not in scored:
            continue
        for split, mask in groups.items():
            for group, subset in (("C+D", mask), ("D", mask & (bands == 3))):
                delta = scored[first][subset, 0] - scored[second][subset, 0]
                ci = paired_interval(delta, months[subset]) if len(delta) >= 3 else ("", "")
                head_to_head.append({"first": first, "second": second, "split": split, "group": group,
                                     "events": len(delta), "delta_xyz": float(delta.mean()),
                                     "ci_low": ci[0], "ci_high": ci[1]})
    save_table(out / "summary.csv", summary)
    save_table(out / "event_scores.csv", detail)
    save_table(out / "pairs.csv", head_to_head)
    save_table(out / "registered_bands.csv", [{"name": name, "n_upper": int(mask.sum())}
                                              for name, (mask, *_rest) in scoring.items()])
    write_json(out / "verify.json", {
        "archived_xyz_nll_and_coverage_exact": len(observations),
        "maximum_xy_marginal_error": maximum_xy_error,
        "validated_analytical_xyz_delta": True,
        "front_available_events_by_split": {name: int((front_present & mask).sum()) for name, mask in groups.items()},
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "roof_results")
    main(cli.parse_args().out)
