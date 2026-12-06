"""Compose frozen donor XY and soft local-roof conditional Z corrections."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import expit

from run_local_roof import (
    CACHE, HERE, ROOT, ROOF, METRICS, center, digest, load_front, make_design, paired_interval,
    read_csv, read_json, save_table, score, write_json,
)

DONOR = ROOT / "dongtan_multilevel_coupling_20261205/donor/results/prior_6306.npz"
ROOF_LOCK = HERE / "soft_roof_results/locked_models.json"
ROOF_SCORE = HERE / "soft_roof_results/event_scores.csv"


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    cohort = read_json(CACHE / "cohort.json")
    mass = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    x, _, z = map(center, edges)
    donor_lock = read_json(CACHE / "locked_weights.json")
    alpha = donor_lock["selected"]["C+D"]["direct_d"]
    assert digest(DONOR) == donor_lock["donor_prior_sha256"]
    with np.load(DONOR) as donor:
        for axis, metric in zip("xy", edges, strict=False):
            np.testing.assert_allclose(donor[f"{axis}_edges"], metric, atol=1e-9, rtol=0.)
        donor_ratio = (donor["direct_d"] / donor["geometry"])**alpha
    with np.load(ROOF) as data:
        support = data["support_yx"].astype(bool)
        roof = data["coal_roof_z_yx_m"]
    signal = np.where(support[None], expit((z[:, None, None] - roof[None] - 80.) / 20.), 0.)
    coefficient = np.asarray(read_json(ROOF_LOCK)["local_near_signed"]["frozen"])
    reference_donor = {r["event_id"]: float(r["xyz_density_nll"]) for r in read_csv(CACHE / "event_scores.csv")
                       if r["model"] == "direct_d" and r["group"] == "C+D"}
    reference_z = {r["event_id"]: float(r["xyz_nll"]) for r in read_csv(ROOF_SCORE)
                   if r["model"] == "local_near_signed"}
    fronts = load_front(cohort)
    rows = []
    maximum_xy_error, maximum_column_error = 0., 0.
    for j, day in enumerate(cohort):
        baseline = np.asarray(mass[j], dtype=np.float64)
        baseline /= baseline.sum()
        base_xy = baseline.sum(axis=0)
        tilted_xy = baseline * donor_ratio[None]
        tilted_xy /= tilted_xy.sum()
        tilt_z = make_design(x, fronts[j]["front_x_m"], "roof", "near_signed") @ coefficient
        multiplier_z = np.exp(signal * tilt_z[None, None])
        tilted_z = baseline * multiplier_z
        tilted_z *= (base_xy / tilted_z.sum(axis=0))[None]
        combined = tilted_z * donor_ratio[None]
        combined /= combined.sum()
        donor_xy = tilted_xy.sum(axis=0)
        maximum_xy_error = max(maximum_xy_error, float(np.max(np.abs(combined.sum(axis=0) - donor_xy))))
        maximum_column_error = max(maximum_column_error, float(np.max(
            np.abs(combined / donor_xy[None] - tilted_z / base_xy[None]))))
        fields = {"baseline": baseline, "donor_xy": tilted_xy, "roof_z": tilted_z, "combined": combined}
        results = {name: score(field, edges, day["events"]) for name, field in fields.items()}
        np.testing.assert_allclose(results["combined"][:, 0],
                                   results["donor_xy"][:, 0] + results["roof_z"][:, 0] - results["baseline"][:, 0],
                                   atol=2e-10, rtol=0.)
        for name, result in results.items():
            for event, values in zip(day["events"], result, strict=True):
                if name in ("donor_xy", "roof_z"):
                    ref = reference_donor if name == "donor_xy" else reference_z
                    np.testing.assert_allclose(values[0], ref[event["event_id"]], atol=2e-10, rtol=0.)
                rows.append({"model": name, "split": day["split"], "date": day["date"],
                             "event_id": event["event_id"], "band": event["band"],
                             **dict(zip(METRICS, values, strict=True))})
    assert maximum_xy_error < 1e-12 and maximum_column_error < 1e-12
    reference = {r["event_id"]: r for r in rows if r["model"] == "baseline"}
    summaries = []
    for name in ("baseline", "donor_xy", "roof_z", "combined"):
        for split in ("validation", "evaluation", "extension"):
            for group in ("C+D", "D subgroup"):
                group_rows = [r for r in rows if r["model"] == name and r["split"] == split and
                              (group == "C+D" or r["band"] == 3)]
                values = np.asarray([[r[m] for m in METRICS] for r in group_rows])
                delta = np.asarray([r["xyz_nll"] - reference[r["event_id"]]["xyz_nll"] for r in group_rows])
                interval = paired_interval(delta, np.asarray([r["date"][:7] for r in group_rows])) if len(delta) >= 3 else ("", "")
                metrics = [*values[:, :5].mean(axis=0), *values[:, 5:].sum(axis=0).astype(int)]
                summaries.append({"model": name, "split": split, "group": group, "events": len(group_rows),
                                  **dict(zip(METRICS, metrics, strict=True)), "delta_xyz": float(delta.mean()),
                                  "ci_low": interval[0], "ci_high": interval[1]})
    save_table(out / "event_scores.csv", rows)
    save_table(out / "summary.csv", summaries)
    write_json(out / "verify.json", {
        "weights": {"donor_2022_C+D_alpha": alpha, "roof_2022_locked_coefficients": coefficient.tolist()},
        "status": "Frozen composition sensitivity. Both corrections were historically evaluated, no new model selection or independent test period.",
        "d_subgroup": "Retained same C+D model; not a separately selected D model.",
        "delta_additive_eventwise": True, "conditional_components_unchanged": True,
        "max_xy_error": maximum_xy_error, "max_height_error": maximum_column_error,
        "provenance_sha256": {str(p.relative_to(ROOT)): digest(p) for p in (DONOR, ROOF_LOCK, ROOF_SCORE)},
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "roof_donor_results")
    run(cli.parse_args().out)
