"""Reconstruct the thesis's frozen 90% KDE plus 10% XYZ probability ensemble."""

from importlib import import_module
import json
import math
import time

import numpy as np
import pandas as pd
import torch


shared = import_module("1208_xyz_ms_replay")
pilot = shared.pilot
from run_kde_matched_ablation import (
    Kernel, dense_log_mass, frozen_models, historical_xyz, kernel_axes,
)


def load_inputs(device):
    root = shared.MAIN / "results"
    kde = root / "new6_kde_matched_ablation_v1"
    fusion = root / "new6_kde_xyz_fusion_v1"
    archive_path = fusion / "event_metrics.csv"
    pick = json.loads((fusion / "selection.json").read_text(encoding="utf-8-sig"))
    kde_pick = json.loads((kde / "selection.json").read_text(encoding="utf-8-sig"))
    if pick["xyz_weight"] != 0.1 or pick["evaluation_used_for_selection"] or kde_pick["evaluation_used_for_selection"]:
        raise ValueError("Unexpected archived mixture weights or selection support")
    if shared.sha(kde / "event_metrics.csv") != pick["source_event_metrics_sha256"]:
        raise ValueError("The mixture score source no longer matches the frozen selection")
    protocol_path = shared.SOURCE / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    for relative, expected in protocol["source_hashes"].items():
        if shared.sha(shared.MAIN / relative) != expected:
            raise ValueError(f"Pilot source changed: {relative}")
    paths = {seed: pilot.checkpoint(shared.SOURCE, f"XYZ_seed{seed}", "best") for seed in pilot.SEEDS}
    models = frozen_models(paths, protocol["sha256"], device)
    data = pilot.load_spatial_pilot(pilot.ROOT)
    positives, sizes = pilot.cohorts(data)
    if sizes != protocol["split_sizes"]:
        raise ValueError("Mixture target support does not match the original")
    rows = pd.read_csv(archive_path, dtype={"event_id": str})
    rows = rows[rows["view"].eq("XYZ") & rows.split.eq("evaluation") & rows.arm.eq("KDE_XYZ_mix")]
    misses = [seed for seed in pilot.SEEDS if len(rows[rows.seed.eq(seed)]) != 105]
    if misses:
        raise ValueError(f"Mixture archive is missing event rows for seeds: {misses}")
    meta = pd.read_csv(shared.ARCHIVE, dtype={"site": str, "event_id": str})
    meta = meta[meta.site.eq("1208") & meta.spatial_arm.eq("XYZ") & meta.split.eq("evaluation")]
    fingerprints = {str(path.relative_to(shared.WORKSPACE)): shared.sha(path)
                    for path in (archive_path, kde / "selection.json", fusion / "selection.json", *paths.values())}
    return data, positives["evaluation"], models, rows, meta, Kernel(**kde_pick["selected"]), fingerprints


def score_day(data, inputs, day, models, saved, metadata, kernel, device):
    current = data.days[day]
    cells = tuple(current.cd_zyx.T)
    base = np.exp(dense_log_mass(kernel_axes(historical_xyz(data, day, kernel.group), data.edges, kernel),
                                 data.shape, device))
    base *= 0.9
    mean_mass = np.zeros(data.shape, dtype=np.float64)
    old = metadata[metadata.date.eq(day)].set_index("event_id").reindex(current.cd_event_ids)
    if len(old) != current.n_cd or old.source_row.isna().any():
        raise ValueError(f"Mixture day target archive differs: {day}")
    np.testing.assert_array_equal(old[["iz", "iy", "ix"]], current.cd_zyx)
    errors = []
    for seed, model in models.items():
        scores = inputs.predict(model, "XYZ", day)
        mass = np.exp(scores, dtype=np.float64)
        del scores
        mass *= 0.1
        mass += base
        mass /= mass.sum(dtype=np.float64)
        expected = saved[saved.date.eq(day) & saved.seed.eq(seed)].set_index("event_id").reindex(current.cd_event_ids)
        np.testing.assert_array_equal(old.source_row, expected.source_row)
        density_loss = -np.log(mass[cells]) + math.log(125.0)
        np.testing.assert_allclose(density_loss, expected.density_nll, rtol=0, atol=shared.NLL_ATOL)
        errors.append(float(abs(density_loss - expected.density_nll).max()))
        mean_mass += mass
        del mass
    mean_mass /= len(models)
    rows = old.reset_index().loc[:, shared.KEYS].copy()
    rows["mass_nll"] = -np.log(mean_mass[cells])
    rows["density_nll"] = rows.mass_nll + math.log(125.0)
    flat = mean_mass.ravel()
    ranks = []
    for idx in np.ravel_multi_index(cells, mean_mass.shape):
        ranks.append(1 + np.count_nonzero(flat > flat[idx]) + np.count_nonzero(flat[:idx] == flat[idx]))
    rows["rank_zyx_one_based"] = ranks
    for label, budget in shared.BUDGETS.items():
        limit = math.floor(flat.size * budget)
        rows[f"hit_{label}"] = rows.rank_zyx_one_based.le(limit).astype(int)
        rows[f"realized_{label}"] = limit / flat.size
        rows[f"volume_m3_{label}"] = limit * 125.0
    for history_key in tuple(inputs.histories):
        if history_key[0] == day:
            del inputs.histories[history_key]
    inputs.targets.pop(day, None)
    inputs.mining.pop(day, None)
    return rows, max(errors)


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched mixture replay uses original BF16 CUDA")
    start = time.perf_counter()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    data, days, models, saved, metadata, kernel, fingerprints = load_inputs(device)
    inputs = pilot.ModelInputs(data, device)
    parts, progress = [], []
    for idx, day in enumerate(days, 1):
        rows, error = score_day(data, inputs, day, models, saved, metadata, kernel, device)
        parts.append(rows)
        progress.append({"date": day, "events": len(rows), "seed_nll_error_max": error,
                         "elapsed_seconds": time.perf_counter() - start})
        if idx % 5 == 0 or idx == len(days):
            pd.concat(parts, ignore_index=True).to_csv(shared.OUTPUT / "1208_xyz_mixture_partial.csv", index=False)
            pd.DataFrame(progress).to_csv(shared.OUTPUT / "1208_xyz_mixture_progress.csv", index=False)
            print(f"Mixture {idx}/{len(days)} days verified", flush=True)
    scored = pd.concat(parts, ignore_index=True)
    if len(scored) != 105 or scored.duplicated(shared.KEYS).any():
        raise ValueError("The site mixture replay must have exactly 105 unique event rows")
    candidates = pd.read_csv(shared.CHALLENGERS, dtype={"site": str, "event_id": str})
    paired = shared.pair_results(scored, candidates[candidates.site.eq("1208")], reference_label="thesis_mix")
    scored.to_csv(shared.OUTPUT / "1208_xyz_mixture_events.csv", index=False)
    paired.to_csv(shared.OUTPUT / "1208_xyz_mixture_pairs.csv", index=False)
    summary = {
        "event_days": len(progress), "events": len(scored), "xyz_weight": 0.1,
        "elapsed_seconds": time.perf_counter() - start, "inputs_sha256": fingerprints,
        "archived_seed_nll_max_abs_difference": max(row["seed_nll_error_max"] for row in progress),
        "mean_density_nll": scored.density_nll.mean(),
        "hits": {label: int(scored[f"hit_{label}"].sum()) for label in shared.BUDGETS},
        "pairs": {},
    }
    for arm, subset in paired.groupby("candidate"):
        diff = subset.density_nll_candidate - subset.density_nll_thesis_mix
        summary["pairs"][arm] = {"delta_nll": float(diff.mean()), "hits": {
            label: {"candidate": int(subset[f"hit_{label}_candidate"].sum()),
                    "gained": int((subset[f"hit_{label}_candidate"] > subset[f"hit_{label}_thesis_mix"]).sum()),
                    "lost": int((subset[f"hit_{label}_candidate"] < subset[f"hit_{label}_thesis_mix"]).sum())}
            for label in ("1", "2p5")}}
    shared.write_json("1208_xyz_mixture_audit.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
