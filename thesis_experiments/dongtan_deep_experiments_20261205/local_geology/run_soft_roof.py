"""Test whether a soft height transition rescues the relative coal-roof signal."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import minimize

from run_local_roof import (
    CACHE, HERE, L2_OPTIONS, METRICS, ROOF, center, load_front, make_design, paired_interval,
    read_json, save_table, score, write_json,
)


def objective_parts(beta, base, height, design, truth):
    tilt = design @ beta
    log = base + tilt[:, None] * height
    log_norm = logsumexp(log, axis=1)
    probability = np.exp(log - log_norm[:, None])
    return log_norm - tilt * truth, design * ((probability * height).sum(axis=1) - truth)[:, None]


def fit(base, height, design, truth, train, months):
    def coefficients(use, ridge):
        p, h, x, y = base[use], height[use], design[use], truth[use]

        def loss(beta):
            errors, gradients = objective_parts(beta, p, h, x, y)
            return errors.mean() + ridge * (beta @ beta) / 2., gradients.mean(axis=0) + ridge * beta

        result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                          bounds=[(-4., 4.)] * design.shape[1], options={"gtol": 1e-7, "maxls": 50})
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    scores = {}
    for ridge in L2_OPTIONS:
        oof = np.zeros(len(train))
        for month in np.unique(months[train]):
            test = train & (months == month)
            coefficients_oof = coefficients(train & ~test, ridge)
            oof[test], _ = objective_parts(coefficients_oof, base[test], height[test], design[test], truth[test])
        scores[ridge] = float(oof[train].mean())
    best = min(scores, key=lambda r: (scores[r], -r))
    active = coefficients(train, best)
    selected = active if scores[best] < 0 else np.zeros_like(active)
    return selected, {"frozen": selected.tolist(), "active": active.tolist(), "cv": scores}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    cohort = read_json(CACHE / "cohort.json")
    mass = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    x, y, z = map(center, edges)
    with np.load(ROOF) as info:
        np.testing.assert_allclose(info["x_centers_m"], x, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(info["y_centers_m"], y, atol=1e-9, rtol=0.)
        support = info["support_yx"].astype(bool)
        roof = info["coal_roof_z_yx_m"]
    flat = np.full_like(roof, np.median(roof[support]))
    fronts = load_front(cohort)
    events = [{**r, "date": d["date"], "split": d["split"], "stage": j}
              for j, d in enumerate(cohort) for r in d["events"]]
    train = np.array([e["split"] == "validation" for e in events])
    months = np.array([e["date"][:7] for e in events])
    positions = np.asarray([e["cell"] for e in events])
    columns = np.stack([mass[e["stage"], :, e["cell"][1], e["cell"][2]] for e in events]).astype(np.float64)
    columns /= columns.sum(axis=1, keepdims=True)
    base = np.log(columns)
    candidates, locked, analytic = {}, {}, {}
    for datum, height in (("flat", flat), ("local", roof)):
        signal = np.where(support[None], expit((z[:, None, None] - height[None] - 80.) / 20.), 0.)
        conditional_signal = signal[:, positions[:, 1], positions[:, 2]].T
        truth = signal[tuple(positions.T)]
        for mode in ("none", "near_signed"):
            name = f"{datum}_{mode}"
            design = np.stack([make_design(x[e["cell"][2]], fronts[e["stage"]]["front_x_m"], "roof", mode)
                               for e in events])
            selected, locked[name] = fit(base, conditional_signal, design, truth, train, months)
            candidates[name] = (signal, mode, selected)
            analytic[name], _ = objective_parts(selected, base, conditional_signal, design, truth)
            print(name, locked[name], flush=True)
    write_json(out / "locked_models.json", locked)
    all_scores = {name: [] for name in ("baseline", *candidates)}
    err = 0.
    for j, day in enumerate(cohort):
        field = np.asarray(mass[j], dtype=np.float64)
        field /= field.sum()
        xy = field.sum(axis=0)
        all_scores["baseline"].extend(score(field, edges, day["events"]))
        for name, (signal, mode, selected) in candidates.items():
            tilt = make_design(x, fronts[j]["front_x_m"], "roof", mode) @ selected
            updated = field * np.exp(signal * tilt[None, None])
            updated *= (xy / updated.sum(axis=0))[None]
            err = max(err, float(np.max(np.abs(updated.sum(axis=0) - xy))))
            all_scores[name].extend(score(updated, edges, day["events"]))
    assert err < 1e-12
    all_scores = {name: np.stack(results) for name, results in all_scores.items()}
    baseline = all_scores["baseline"]
    rows, summaries, pairs = [], [], []
    for name, values in all_scores.items():
        delta = values[:, 0] - baseline[:, 0]
        if name != "baseline":
            np.testing.assert_allclose(delta, analytic[name], atol=1e-10, rtol=0.)
        for e, row, change in zip(events, values, delta, strict=True):
            rows.append({"model": name, **e, **dict(zip(METRICS, row, strict=True)), "delta_xyz": float(change)})
        for label in ("validation", "evaluation", "extension"):
            for group in ("C+D", "D"):
                mask = np.array([e["split"] == label and (group == "C+D" or e["band"] == 3) for e in events])
                ci = paired_interval(delta[mask], months[mask]) if mask.sum() >= 3 else ("", "")
                nlls = values[mask, :5].mean(axis=0)
                hits = values[mask, 5:].sum(axis=0).astype(int)
                summaries.append({"model": name, "split": label, "group": group, "events": int(mask.sum()),
                                  **dict(zip(METRICS, [*nlls, *hits], strict=True)),
                                  "delta_xyz": float(delta[mask].mean()), "ci_low": ci[0], "ci_high": ci[1]})
    for a, b in (("local_none", "flat_none"), ("local_near_signed", "flat_near_signed"),
                 ("local_near_signed", "local_none"), ("flat_near_signed", "flat_none")):
        delta = all_scores[a][:, 0] - all_scores[b][:, 0]
        for label in ("validation", "evaluation", "extension"):
            for group in ("C+D", "D"):
                mask = np.array([e["split"] == label and (group == "C+D" or e["band"] == 3) for e in events])
                ci = paired_interval(delta[mask], months[mask]) if mask.sum() >= 3 else ("", "")
                pairs.append({"first": a, "second": b, "split": label, "group": group, "events": int(mask.sum()),
                              "delta_xyz": float(delta[mask].mean()), "ci_low": ci[0], "ci_high": ci[1]})
    save_table(out / "summary.csv", summaries)
    save_table(out / "pairs.csv", pairs)
    save_table(out / "event_scores.csv", rows)
    write_json(out / "verify.json", {"maximum_xy_marginal_error": err, "validated_analytical_xyz_delta": True,
               "soft_height": "sigmoid((Z - roof - 80 m) / 20 m), fixed before fitting; unsupported columns unchanged",
               "eligible_z_control_points": 0, "status": "Historical sensitivity only"})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "soft_roof_results")
    run(cli.parse_args().out)
