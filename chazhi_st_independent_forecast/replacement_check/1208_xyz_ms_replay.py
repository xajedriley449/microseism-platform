"""Replay frozen 1208 XYZ_MS checkpoints and rank the mean probability field."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch


OUTPUT = Path(__file__).resolve().parent
INDEPENDENT = OUTPUT.parent
WORKSPACE = INDEPENDENT.parent
MAIN = WORKSPACE / "chazhi_1208_new6"
SOURCE = MAIN / "results/new6_spatial_pilot_v1"
ARCHIVE = WORKSPACE / "chazhi_st_release_benchmark/reference_1208/event_masses.csv"
CHALLENGERS = INDEPENDENT / "results/events.csv"
ARM = "XYZ_MS"
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
BUDGETS = {"1": 0.01, "2p5": 0.025, "5": 0.05, "10": 0.10}
NLL_ATOL = 3e-5

sys.path.insert(0, str(MAIN / "scripts"))
import run_spatial_pilot as pilot


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sources():
    manifest_path = SOURCE / "protocol.json"
    protocol = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    protocol_hash = protocol.pop("sha256")
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != protocol_hash:
        raise ValueError("Frozen 1208 protocol checksum differs")
    for relative, expected in protocol["source_hashes"].items():
        if sha(MAIN / relative) != expected:
            raise ValueError(f"Frozen 1208 source changed: {relative}")
    archive = pd.read_csv(ARCHIVE, dtype={"site": str, "event_id": str})
    archive = archive[archive.site.eq("1208") & archive.spatial_arm.eq(ARM)]
    if archive.duplicated(["date", "event_id"]).any():
        raise ValueError("Duplicate archived 1208 XYZ_MS forecast keys")
    train_reports = json.loads((SOURCE / "training/runs.json").read_text(encoding="utf-8-sig"))
    models, checkpoints = [], []
    device = torch.device("cuda")
    for seed in pilot.SEEDS:
        label = f"{ARM}_seed{seed}"
        path = pilot.checkpoint(SOURCE, label, "best")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        report = train_reports[label]
        if (saved["arm"], saved["seed"], saved["protocol_hash"], saved["epoch"]) != (
            ARM, seed, protocol_hash, report["best_epoch"],
        ) or not report["complete"]:
            raise ValueError(f"Frozen weight identity differs: {path}")
        model, initial_hash = pilot.initialize(ARM, seed, device)
        if initial_hash != saved["initial_weights"]:
            raise ValueError(f"Model initialization differs: {path}")
        model.load_state_dict(saved["model"])
        models.append(model.eval())
        checkpoints.append({"seed": seed, "epoch": saved["epoch"], "sha256": sha(path)})
    return protocol, archive, models, checkpoints


def checked_day(models, inputs, archive, day):
    target = inputs.data.days[day]
    cells = tuple(target.cd_zyx.T)
    archived = archive[archive.date.eq(day)].set_index("event_id").reindex(target.cd_event_ids)
    if len(archived) != target.n_cd or archived.source_row.isna().any():
        raise ValueError(f"Archived 1208 event keys differ on {day}")
    np.testing.assert_array_equal(archived[["iz", "iy", "ix"]], target.cd_zyx)
    mean_mass = np.zeros(inputs.data.shape, dtype=np.float64)
    largest_seed_error = 0.0
    for model, seed in zip(models, pilot.SEEDS, strict=True):
        score = inputs.predict(model, ARM, day)
        masses = np.exp(score, dtype=np.float64)
        total = masses.sum(dtype=np.float64)
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise ValueError(f"Frozen seed field failed to normalize on {day}, seed {seed}")
        masses /= total
        ref = archived[f"seed{seed}_voxel_mass_nll"].to_numpy()
        nll = -np.log(masses[cells])
        np.testing.assert_allclose(nll, ref, atol=NLL_ATOL, rtol=0, err_msg=f"{day} seed {seed}")
        largest_seed_error = max(largest_seed_error, float(abs(nll - ref).max()))
        mean_mass += masses
        del score, masses
    mean_mass /= len(models)
    nll = -np.log(mean_mass[cells])
    ref = archived.ensemble_voxel_mass_nll.to_numpy()
    np.testing.assert_allclose(nll, ref, atol=NLL_ATOL, rtol=0, err_msg=f"{day} ensemble")

    flat = mean_mass.ravel()
    positions = np.ravel_multi_index(cells, mean_mass.shape)
    rank = []
    for i in positions:
        # Equal-volume XYZ voxels, with ties broken by original ZYX flat index.
        event_prob = flat[i]
        rank.append(1 + np.count_nonzero(flat > event_prob) + np.count_nonzero(flat[:i] == event_prob))
    rows = archived.reset_index().loc[:, KEYS].copy()
    rows["density_nll"] = nll + math.log(125.0)
    rows["mass_nll"] = nll
    rows["rank_zyx_one_based"] = rank
    for label, budget in BUDGETS.items():
        limit = math.floor(flat.size * budget)
        rows[f"hit_{label}"] = rows.rank_zyx_one_based.le(limit).astype(int)
        rows[f"realized_{label}"] = limit / flat.size
        rows[f"volume_m3_{label}"] = limit * 125.0
    for history_key in tuple(inputs.histories):
        if history_key[0] == day:
            del inputs.histories[history_key]
    inputs.targets.pop(day, None)
    inputs.mining.pop(day, None)
    return rows, largest_seed_error, float(abs(nll - ref).max())


def pair_results(replayed, candidates, reference_label="xyz_ms"):
    output = []
    for name in ("v4_marked", "local_marked"):
        source_fields = [*KEYS, "density_nll", "hit_1", "hit_2p5"]
        arm = candidates[candidates.space.eq(name)][source_fields]
        paired = replayed.merge(arm, on=KEYS, how="outer", suffixes=(f"_{reference_label}", "_candidate"),
                                validate="one_to_one", indicator=True)
        if len(paired) != 105 or not paired._merge.eq("both").all():
            raise ValueError(f"The independent forecast does not match {reference_label} event keys for {name}")
        paired = paired.drop(columns="_merge")
        paired.insert(0, "candidate", name)
        output.append(paired)
    return pd.concat(output, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if OUTPUT.name != "replacement_check" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This matched replay requires its dedicated output directory and BF16 CUDA")
    start = time.perf_counter()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    protocol, archive, models, checkpoints = sources()
    data = pilot.load_spatial_pilot(pilot.ROOT)
    positive, sizes = pilot.cohorts(data)
    if sizes != protocol["split_sizes"] or len(positive["evaluation"]) != 65:
        raise ValueError("The original 1208 cohort changed")
    inputs = pilot.ModelInputs(data, torch.device("cuda"))
    probe = [positive["validation"][0], positive["evaluation"][0]]
    checks = []
    for day in probe:
        rows, seed_error, ensemble_error = checked_day(models, inputs, archive, day)
        checks.append({"date": day, "events": len(rows), "seed_nll_error_max": seed_error,
                       "ensemble_nll_error_max": ensemble_error})
    write_json("1208_xyz_ms_preflight.json", checks)
    if args.preflight:
        print(checks, flush=True)
        return

    parts = []
    progress = []
    for index, day in enumerate(positive["evaluation"], 1):
        rows, seed_error, ensemble_error = checked_day(models, inputs, archive, day)
        parts.append(rows)
        progress.append({"day": day, "events": len(rows), "seed_nll_error_max": seed_error,
                         "ensemble_nll_error_max": ensemble_error,
                         "elapsed_seconds": time.perf_counter() - start})
        if index % 5 == 0 or index == 65:
            pd.concat(parts, ignore_index=True).to_csv(OUTPUT / "1208_xyz_ms_partial.csv", index=False)
            pd.DataFrame(progress).to_csv(OUTPUT / "1208_xyz_ms_progress.csv", index=False)
            print(f"{index}/65 days and {sum(row['events'] for row in progress)} events verified", flush=True)
    scores = pd.concat(parts, ignore_index=True)
    if len(scores) != 105 or scores.duplicated(KEYS).any():
        raise ValueError("The final XYZ_MS replay does not contain exactly 105 unique events")
    candidates = pd.read_csv(CHALLENGERS, dtype={"site": str, "event_id": str})
    paired = pair_results(scores, candidates[candidates.site.eq("1208")])
    scores.to_csv(OUTPUT / "1208_xyz_ms_event_scores.csv", index=False)
    paired.to_csv(OUTPUT / "1208_xyz_ms_paired.csv", index=False)
    summary = {
        "event_days": len(progress), "events": len(scores), "elapsed_seconds": time.perf_counter() - start,
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "checkpoints": checkpoints,
        "events_archive_sha256": sha(ARCHIVE), "challenger_scores_sha256": sha(CHALLENGERS),
        "archived_density_nll_max_abs_difference": max(row["ensemble_nll_error_max"] for row in progress),
        "xyz_ms_mean_density_nll": scores.density_nll.mean(),
        "xyz_ms_hits": {label: int(scores[f"hit_{label}"].sum()) for label in BUDGETS},
        "comparisons": {},
    }
    for arm, subset in paired.groupby("candidate"):
        summary["comparisons"][arm] = {
            "delta_nll": float((subset.density_nll_candidate - subset.density_nll_xyz_ms).mean()),
            "hits": {budget: {"candidate": int(subset[f"hit_{budget}_candidate"].sum()),
                              "gained": int((subset[f"hit_{budget}_candidate"] > subset[f"hit_{budget}_xyz_ms"]).sum()),
                              "lost": int((subset[f"hit_{budget}_candidate"] < subset[f"hit_{budget}_xyz_ms"]).sum())}
                     for budget in ("1", "2p5")},
        }
    write_json("1208_xyz_ms_audit.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
