"""Export the existing 6306 T ensemble on the paired experiment's XYZ grid."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT.parent / "chazhi_6306_new6"
OUTPUT = PROJECT / "results" / "paired_v1" / "frozen_fields.npz"
PROBE_DAYS = ("2022-09-25", "2023-04-17", "2023-06-09")

sys.dont_write_bytecode = True
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
import migrated_runtime as runtime
import run_new6_kde_matched_ablation as kde
from run_new6_t_lagged_mining_replay import MASKED, lagged_batches, predict


def coarsen(mass):
    for axis, length in enumerate(mass.shape):
        mass = np.add.reduceat(mass, np.arange(0, length, 3), axis=axis)
    return mass


def coarse_edges(edges):
    return np.r_[edges[:-1:3], edges[-1]]


def normalized_mass(field):
    total = field.sum(dtype=np.float64)
    if not np.isfinite(field).all() or field.min() < 0 or abs(total - 1) > 2e-5:
        raise ValueError(f"Invalid probability field with total mass {total}")
    return field / total


def replay():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to replay the frozen T with its original FP16 autocast")
    device = torch.device("cuda:0")
    start = perf_counter()
    print("Loading frozen model inputs and checkpoints", flush=True)
    axes = kde.domain_axes(kde.DOMAIN)
    targets = {split: kde.target_events(split, axes[::-1]) for split in kde.EXPECTED}
    manifest = kde.load_t_manifests()
    day_keys = sorted((day, split) for split, days in targets.items() for day in days)
    if set(manifest) != {(split, day) for day, split in day_keys}:
        raise ValueError("Frozen field manifest differs from the canonical event-day queue")

    source_protocol = SOURCE / "results/new6_t_lagged_mining_replay_v1/protocol.json"
    source_hashes = json.loads(source_protocol.read_text(encoding="utf-8"))["source_sha256"]
    for path, expected in source_hashes.items():
        if kde.sha256(SOURCE / path) != expected:
            raise ValueError(f"Source file differs from the frozen replay protocol: {path}")

    context = runtime.context()
    geo = context["geo"]
    for actual, expected in zip((geo.x_edges, geo.y_edges, geo.z_edges), axes, strict=True):
        np.testing.assert_array_equal(actual, expected)
    static = runtime.static(context, device)
    model_days = {str(day): index for index, day in enumerate(context["xy"].days)}
    models = {seed: runtime.MigratedTriViewModel("T", seed, device) for seed in sorted(kde.SEEDS)}

    probe_max_error = 0.0
    for day, split in day_keys:
        if day not in PROBE_DAYS:
            continue
        for row in manifest[split, day]:
            model = models[int(row["seed"])]
            probability = predict(model, runtime.one_batch(context, model_days[day], model.decoder.active, device), static)
            with np.load(kde.NEW4 / row["path"], allow_pickle=False) as archive:
                error = np.max(np.abs(probability - archive["probability"]))
            if error > 2e-5:
                raise ValueError(f"Original frozen T differs at {day} seed {row['seed']}: {error}")
            probe_max_error = max(probe_max_error, float(error))
    print(f"Original replay verified, maximum absolute error {probe_max_error:g}", flush=True)

    actual_fields = []
    lagged_fields = []
    for number, (day, split) in enumerate(day_keys, start=1):
        rows = manifest[split, day]
        actual = kde.frozen_t(rows, geo.shape)
        batches = lagged_batches(context, model_days[day], device)
        lagged = np.zeros(geo.shape, dtype=np.float64)
        for row in rows:
            lagged += predict(models[int(row["seed"])], batches[MASKED], static)
        lagged /= len(rows)
        actual_fields.append(normalized_mass(coarsen(actual)))
        lagged_fields.append(normalized_mass(coarsen(lagged)))
        if number == 1 or number % 10 == 0 or number == len(day_keys):
            print(f"{number}/{len(day_keys)} dates, {perf_counter() - start:.1f} seconds", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        dates=np.asarray([day for day, _ in day_keys]),
        splits=np.asarray([split for _, split in day_keys]),
        actual=np.stack(actual_fields).astype(np.float32),
        lagged=np.stack(lagged_fields).astype(np.float32),
        x_edges=coarse_edges(axes[0]),
        y_edges=coarse_edges(axes[1]),
        z_edges=coarse_edges(axes[2]),
        seeds=np.asarray(sorted(models)),
        original_probe_max_absolute_error=probe_max_error,
    )
    temporary.replace(OUTPUT)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    replay()
