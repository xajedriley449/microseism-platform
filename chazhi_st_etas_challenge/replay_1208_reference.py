"""Reconstruct exact ensemble event masses and ranks for the frozen 1208 models."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "chazhi_1208_new6"
ROUTE3 = OUT.parent / "chazhi_st_event_process/results/v5_end_to_end/1208"
sys.path.insert(0, str(SOURCE / "scripts"))
import run_spatial_pilot as pilot


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ranked_hits(field, target):
    flat_field = field.ravel()
    flat_cells = np.ravel_multi_index(target.T, field.shape)
    for cell in flat_cells:
        value = flat_field[cell]
        rank = np.count_nonzero(flat_field > value)
        rank += np.count_nonzero(flat_field[:cell] == value)
        yield [int(rank < int(flat_field.size * budget)) for budget in (0.01, 0.025)]


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Frozen reference replay requires BF16 CUDA")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = pilot.load_spatial_pilot(SOURCE)
    if any(not np.allclose(np.diff(data.edges[axis]), 5.0) for axis in "XYZ"):
        raise ValueError("Frozen 1208 ensemble ranking requires equal 5 m cubes")
    source_protocol = json.loads((pilot.OUT / "protocol.json").read_text(encoding="utf-8"))
    refs = read_rows(pilot.OUT / "evaluation/event_metrics.csv")
    reference = {
        (row["arm"], int(row["seed"]), row["date"], row["event_id"]): float(row["density_nll"])
        for row in refs
        if row["arm"] in ("XYZ", "XYZ_MS") and row["split"] == "evaluation" and row["view"] == "XYZ"
    }
    canonical = {
        (row["date"], row["event_id"]): row
        for row in read_rows(ROUTE3 / "event_scores.csv")
        if row["cohort"] == "common" and row["method"] == "XYZ_MS_HM"
    }
    if len(canonical) != 105 or len(reference) != 630:
        raise ValueError("Unexpected original spatial scoring support")
    inputs = pilot.ModelInputs(data, device)
    receipts = {}
    output_rows = []
    for arm in ("XYZ", "XYZ_MS"):
        models = {}
        max_delta = 0.0
        max_ensemble_delta = 0.0
        for seed in pilot.SEEDS:
            path = pilot.checkpoint(pilot.OUT, f"{arm}_seed{seed}", "best")
            receipts[f"{arm}/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["arm"], state["seed"], state["protocol_hash"]) != (arm, seed, source_protocol["sha256"]):
                raise ValueError(f"Frozen checkpoint metadata failed: {path}")
            model, _ = pilot.initialize(arm, seed, device)
            model.load_state_dict(state["model"])
            models[seed] = model.eval()
        for day in sorted({day for day, _ in canonical}):
            obs = data.days[day]
            ensemble = np.zeros(data.shape, dtype=np.float64)
            coords = tuple(obs.cd_zyx.T)
            for seed, model in models.items():
                log_mass = inputs.predict(model, arm, day).astype(np.float64)
                density = -log_mass[coords] + math.log(125)
                expected = [reference[arm, seed, day, event] for event in obs.cd_event_ids]
                max_delta = max(max_delta, float(np.max(np.abs(density - expected))))
                ensemble += np.exp(log_mass) / len(models)
            norm = float(ensemble.sum())
            if abs(norm - 1.0) > 3e-6:
                raise ValueError(f"Mass conservation failed at {arm}/{day}: {norm}")
            ensemble /= norm
            days = [canonical[day, event] for event in obs.cd_event_ids]
            hits = ranked_hits(ensemble, obs.cd_zyx)
            for event, source, voxel, reference_row, mass, (hit1, hit25) in zip(
                obs.cd_event_ids, obs.cd_source_rows, obs.cd_zyx, days, ensemble[coords], hits, strict=True,
            ):
                if (int(source), tuple(voxel)) != (int(reference_row["source_row"]),
                                                  tuple(int(reference_row[f"i{axis}"]) for axis in "zyx")):
                    raise ValueError(f"Canonical observation mismatch for {day}/{event}")
                mass_nll = -math.log(mass)
                if arm == "XYZ_MS":
                    max_ensemble_delta = max(max_ensemble_delta, abs(mass_nll - float(reference_row["mass_nll"])))
                output_rows.append({
                    "site": "1208", "date": day, "method": arm, "event_id": event, "source_row": source,
                    "ix": voxel[2], "iy": voxel[1], "iz": voxel[0], "voxel_volume_m3": 125,
                    "mass_nll": mass_nll, "hit_1": hit1, "hit_2p5": hit25,
                })
        print(f"{arm}: 105 events, maximum archived seed score difference {max_delta:.8g}", flush=True)
        if max_delta > 2e-5 or max_ensemble_delta > 2e-5:
            raise ValueError(f"Frozen neural replay discrepancy for {arm}: {max_delta}, {max_ensemble_delta}")
        receipts[arm] = {"max_seed_density_nll_diff": max_delta, "max_ensemble_mass_nll_diff": max_ensemble_delta}
    with (OUT / "reference_1208_spatial.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (OUT / "reference_1208_replay.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
