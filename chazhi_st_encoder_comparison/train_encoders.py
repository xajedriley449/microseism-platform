"""Train the encoder arms on one matched 6306 historical replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from encoders import build_encoder
from replay_data import EXPECTED, LOOKBACK, ROOT, SEEDS, VIEWS, load_replay, replay_protocol
from triview_joint_field import JointFieldDecoder, event_loss_terms, normalized_coordinates


ARMS = ("convgru", "stack_cnn", "temporal_conv")
BATCH = 8
MAX_EPOCHS = 25
PATIENCE = 6
LR = 0.002
MIN_DELTA = 1e-5
OUT = ROOT / "results/paired_v1"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class Arm(nn.Module):
    def __init__(self, name, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.decoder = JointFieldDecoder("T")
        self.fusion = nn.ModuleDict({view: nn.Conv2d(31, 16, 3, padding=1) for view in VIEWS})
        self.encoders = nn.ModuleDict({view: build_encoder(name) for view in VIEWS})

    def forward(self, sequence, mining, static):
        features = tuple(torch.nn.functional.silu(self.fusion[view](torch.cat((
            self.encoders[view](sequence[view]), mining[view],
        ), dim=1))) for view in VIEWS)
        return self.decoder.log_mass(features, *static, chunk=static[1].shape[0], use_checkpoint=False)


class Batches:
    def __init__(self, replay, device):
        days = np.concatenate(tuple(replay.days.values()))
        windows = days[:, None] + np.arange(-LOOKBACK, 0)
        self.position = {int(day): i for i, day in enumerate(days)}
        self.sequence = {v: torch.as_tensor(replay.histories[v][windows], device=device) for v in VIEWS}
        self.mining = {v: torch.as_tensor(replay.mining[v][days], device=device) for v in VIEWS}
        self.events = {int(day): [e.cell for e in replay.events[day] if e.band >= 2] for day in days}
        self.static = tuple(torch.as_tensor(a, device=device) for a in (
            replay.geology, normalized_coordinates(replay.geometry), np.log(replay.geometry.volume),
        ))
        self.device = device

    def get(self, days):
        positions = [self.position[day] for day in days]
        inputs = ({v: self.sequence[v][positions] for v in VIEWS},
                  {v: self.mining[v][positions] for v in VIEWS}, self.static)
        rows = [(batch_idx, *cell, 1) for batch_idx, day in enumerate(days) for cell in self.events[day]]
        targets = torch.as_tensor(rows, dtype=torch.float32, device=self.device)
        return inputs, targets


def groups(days):
    for start in range(0, len(days), BATCH):
        yield days[start:start + BATCH]


@torch.inference_mode()
def validate(model, batches, replay):
    model.eval()
    sums = np.zeros(2, dtype=np.float64)
    denominator = 0
    for days in groups(replay.days["validation"]):
        inputs, targets = batches.get(days)
        with torch.autocast("cuda", dtype=torch.float16):
            log_mass = model(*inputs)
        loss, stats = event_loss_terms(log_mass, targets, replay.geometry)
        sums += [float(loss), stats["xyz"]]
        denominator += len(targets)
    if denominator != EXPECTED["validation"][1] or not np.isfinite(sums).all():
        raise ValueError("Nonfinite validation loss or incorrect event denominator")
    return tuple(float(x) for x in sums / denominator)


@torch.inference_mode()
def predict(model, batches, replay):
    model.eval()
    days = np.concatenate((replay.days["validation"], replay.days["evaluation"]))
    masses = []
    for subset in groups(days):
        inputs, _ = batches.get(subset)
        with torch.autocast("cuda", dtype=torch.float16):
            log_mass = model(*inputs)
        mass = log_mass.exp().cpu().numpy()
        if not np.isfinite(mass).all() or not np.allclose(mass.sum(axis=(1, 2, 3)), 1, atol=2e-5):
            raise ValueError("Invalid XYZ probability mass")
        masses.append(mass)
    return replay.dates[days], np.concatenate(masses, axis=0)


def save_checkpoint(path, model, identity, epoch):
    temp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "identity": identity, "epoch": epoch}, temp)
    temp.replace(path)


def train(name, seed, replay, batches, protocol_hash):
    run = OUT / "training" / f"{name}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    summary = run / "completion.json"
    fields = run / "fields.npz"
    best_path = run / "best.pt"
    identity = {"protocol_sha256": protocol_hash, "arm": name, "seed": seed}
    if all(p.is_file() for p in (summary, fields, best_path, run / "history.csv")):
        existing = json.loads(summary.read_text(encoding="utf-8"))
        if existing["identity"] != identity:
            raise ValueError(f"Existing run uses a different protocol: {run}")
        print(f"Reusing {run.name}", flush=True)
        return existing

    start = time.perf_counter()
    model = Arm(name, seed).to(batches.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    train_days = replay.days["train"]
    events_per_step = BATCH * EXPECTED["train"][1] / len(train_days)
    best, xyz = validate(model, batches, replay)
    history = [dict(epoch=0, train_composite_nll=None, validation_composite_nll=best, validation_xyz_nll=xyz)]
    best_epoch = 0
    save_checkpoint(best_path, model, identity, best_epoch)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        denominator = 0
        shuffled = np.random.default_rng(seed + epoch).permutation(train_days)
        for days in groups(shuffled):
            optimizer.zero_grad(set_to_none=True)
            inputs, targets = batches.get(days)
            with torch.autocast("cuda", dtype=torch.float16):
                log_mass = model(*inputs)
            loss, _ = event_loss_terms(log_mass, targets, replay.geometry)
            scaler.scale(loss / events_per_step).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            denominator += len(targets)
        if denominator != EXPECTED["train"][1] or not np.isfinite(total):
            raise ValueError("Nonfinite training loss or incorrect event denominator")

        val, xyz = validate(model, batches, replay)
        history.append(dict(epoch=epoch, train_composite_nll=total / denominator,
                            validation_composite_nll=val, validation_xyz_nll=xyz))
        if val < best - MIN_DELTA:
            best, best_epoch = val, epoch
            save_checkpoint(best_path, model, identity, epoch)
        write_csv(run / "history.csv", history)
        print(f"{run.name} epoch={epoch:02d} train={total / denominator:.5f} val={val:.5f} "
              f"val_xyz={xyz:.5f} best={best_epoch} elapsed={time.perf_counter() - start:.1f}s", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break

    checkpoint = torch.load(best_path, map_location=batches.device, weights_only=True)
    if checkpoint["identity"] != identity or checkpoint["epoch"] != best_epoch:
        raise ValueError(f"Unexpected checkpoint identity for {run.name}")
    model.load_state_dict(checkpoint["model"])
    dates, mass = predict(model, batches, replay)
    temp = fields.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, dates=dates, mass=mass)
    temp.replace(fields)
    result = dict(identity=identity, best_epoch=best_epoch, epochs=history[-1]["epoch"],
                  validation_composite_nll=best, validation_xyz_nll=history[best_epoch]["validation_xyz_nll"],
                  seconds=round(time.perf_counter() - start, 2),
                  parameters=sum(p.numel() for p in model.parameters()),
                  encoder_parameters=sum(p.numel() for p in model.encoders.parameters()))
    write_json(summary, result)
    print(f"Completed {run.name} at selected epoch {best_epoch}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment uses CUDA with FP16 autocast")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    replay = load_replay()
    batches = Batches(replay, torch.device("cuda"))
    protocol = {**replay_protocol(replay), "arms": ARMS, "seeds": SEEDS,
                "decoder": "6306 JointFieldDecoder + per-view shared-init 31-to-16 condition fusion",
                "objective": "per-event XYZ density NLL + mean XY/XZ/YZ marginal density NLL",
                "checkpoint": "earliest best composite validation NLL, epoch 0 eligible",
                "training": {"batch_days": BATCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                             "min_delta": MIN_DELTA, "lr": LR, "optimizer": "AdamW",
                             "weight_decay": 1e-4, "clip_norm": 5, "precision": "AMP FP16",
                             "init": "independent fresh encoders, identical fusion/decoder by seed",
                             "shuffle": "numpy.default_rng(seed + epoch)",
                             "optimization_scale": "fixed expected number of events per full batch",
                             "device": torch.cuda.get_device_name(), "torch": torch.__version__},
                "implementation_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                          for name in ("encoders.py", "replay_data.py", "train_encoders.py")}}
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.is_file() and json.loads(protocol_path.read_text(encoding="utf-8"))["protocol_sha256"] != protocol_hash:
        raise ValueError(f"Output already contains a different protocol: {OUT}")
    write_json(protocol_path, {**protocol, "protocol_sha256": protocol_hash})
    available_days = np.concatenate(tuple(replay.days.values()))
    write_csv(OUT / "mining_visibility.csv", [replay.mining_trace[i] for i in available_days])
    print(f"Training on {torch.cuda.get_device_name()} with matched protocol {protocol_hash[:12]}", flush=True)
    for seed in args.seed or SEEDS:
        for name in args.arm or ARMS:
            train(name, seed, replay, batches, protocol_hash)


if __name__ == "__main__":
    main()
