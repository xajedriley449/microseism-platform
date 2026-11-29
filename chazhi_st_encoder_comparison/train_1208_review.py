"""Run the fixed capacity-matched 1208 external historical replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

from encoders import ConvGRUEncoder
from external_1208_data import (EXPECTED, EXTERNAL, REVIEW, VIEW_AXES, coarse_geology,
                                input_audit, load_external, projection_frames, visibility_rows)
from replay_data import ROOT, SEEDS, VIEWS
from train_encoders import Arm, LR, MAX_EPOCHS, MIN_DELTA, PATIENCE, save_checkpoint, write_csv, write_json
from triview_joint_field import JointFieldDecoder, event_loss_terms, normalized_coordinates


ARMS = ("convgru", "stack_cnn")
BATCH = 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ExternalArm(Arm):
    def __init__(self, name, seed):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.decoder = JointFieldDecoder("T")
        self.fusion = nn.ModuleDict({v: nn.Conv2d(26, 16, 3, padding=1) for v in VIEWS})
        self.encoders = nn.ModuleDict({v: self.make_encoder(name) for v in VIEWS})

    @staticmethod
    def make_encoder(name):
        if name == "convgru":
            return ConvGRUEncoder()
        return nn.Sequential(nn.Flatten(1, 2), nn.Conv2d(18, 12, 3, padding=1), nn.SiLU(),
                             nn.Conv2d(12, 16, 3, padding=1), nn.SiLU())


def shared_weights_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith(("decoder.", "fusion.")):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Batches1208:
    def __init__(self, data, geo, dates, device):
        self.device = device
        self.geometry = geo
        self.shapes = {v: tuple(geo.shape[i] for i in axes) for v, axes in VIEW_AXES.items()}
        inputs = sorted({d for date in dates for d in data.days[date].history_days})
        offsets = {d: i for i, d in enumerate(inputs)}
        self.lookup = {d: i for i, d in enumerate(dates)}
        self.windows = torch.as_tensor([[offsets[d] for d in data.days[date].history_days] for date in dates], device=device)
        self.frames = {v: torch.from_numpy(values).to(device) for v, values in projection_frames(data, geo, inputs).items()}
        self.mining = torch.as_tensor(np.stack([data.mining(d) for d in dates]), dtype=torch.float16, device=device)
        self.targets = {d: tuple(map(tuple, data.days[d].cd_zyx // 3)) for d in dates}
        self.static = tuple(torch.as_tensor(a, device=device) for a in (
            coarse_geology(data, geo), normalized_coordinates(geo), np.log(geo.volume),
        ))

    def get(self, dates):
        pos = [self.lookup[d] for d in dates]
        windows = self.windows[pos]
        histories = {v: self.frames[v][windows] for v in VIEWS}
        mining = {v: self.mining[pos, :, None, None].expand(-1, -1, *self.shapes[v]) for v in VIEWS}
        rows = [(i, *cell, 1) for i, date in enumerate(dates) for cell in self.targets[date]]
        return (histories, mining, self.static), torch.as_tensor(rows, dtype=torch.float32, device=self.device)


def groups(dates):
    for first in range(0, len(dates), BATCH):
        yield dates[first:first + BATCH]


def step_loss(model, batch, dates):
    inputs, events = batch.get(dates)
    with torch.autocast("cuda", dtype=torch.float16):
        log_mass = model(*inputs)
    total, stats = event_loss_terms(log_mass, events, batch.geometry)
    return total, stats["xyz"], len(events)


@torch.inference_mode()
def validate(model, batch, dates):
    model.eval()
    totals = np.zeros(2, dtype=np.float64)
    count = 0
    for subset in groups(dates):
        total, xyz, n = step_loss(model, batch, subset)
        totals += [float(total), xyz]
        count += n
    if count != EXPECTED["validation"][1] or not np.isfinite(totals).all():
        raise ValueError("Validation has an incorrect denominator or nonfinite losses")
    return tuple(float(value / count) for value in totals)


@torch.inference_mode()
def save_fields(path, model, batch, dates):
    model.eval()
    masses = []
    for subset in groups(dates):
        inputs, _ = batch.get(subset)
        with torch.autocast("cuda", dtype=torch.float16):
            masses.append(model(*inputs).exp().cpu().numpy())
    values = np.concatenate(masses)
    if not np.isfinite(values).all() or not np.allclose(values.sum(axis=(1, 2, 3), dtype=np.float64), 1,
                                                       atol=2e-5, rtol=0):
        raise ValueError(f"Invalid mass in {path.name}")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, dates=np.asarray(dates), mass=values)
    temporary.replace(path)


def run_folder(arm, seed):
    return EXTERNAL / "training" / f"{arm}_seed{seed}"


def model_at_checkpoint(arm, seed, identity, run, device):
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=True)
    summary = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    if (checkpoint["identity"] != identity or summary["identity"] != identity
            or checkpoint["epoch"] != summary["best_epoch"]):
        raise ValueError(f"Inconsistent checkpoint identity: {run}")
    model = ExternalArm(arm, seed).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def train(arm, seed, identity, batch, days):
    run = run_folder(arm, seed)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "completion.json").is_file():
        if not (run / "validation_fields.npz").is_file():
            raise RuntimeError(f"Incomplete validation fields for {run}")
        model_at_checkpoint(arm, seed, identity, run, batch.device)
        print(f"Reusing {run.name}", flush=True)
        return

    start = time.perf_counter()
    model = ExternalArm(arm, seed).to(batch.device)
    init_hash = shared_weights_hash(model)
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    per_step = BATCH * EXPECTED["train"][1] / len(days["train"])
    best, xyz = validate(model, batch, days["validation"])
    best_epoch = 0
    history = [dict(epoch=0, train_composite_nll=None, validation_composite_nll=best, validation_xyz_nll=xyz)]
    best_path = run / "best.pt"
    save_checkpoint(best_path, model, identity, best_epoch)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        count = 0
        order = np.random.default_rng(seed + epoch).permutation(days["train"])
        for subset in groups(order):
            optimizer.zero_grad(set_to_none=True)
            loss, _, n = step_loss(model, batch, subset)
            scaler.scale(loss / per_step).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            count += n
        if count != EXPECTED["train"][1] or not np.isfinite(total):
            raise ValueError("Training has an incorrect denominator or nonfinite losses")
        val, xyz = validate(model, batch, days["validation"])
        history.append(dict(epoch=epoch, train_composite_nll=total / count,
                            validation_composite_nll=val, validation_xyz_nll=xyz))
        if val < best - MIN_DELTA:
            best, best_epoch = val, epoch
            save_checkpoint(best_path, model, identity, epoch)
        write_csv(run / "history.csv", history)
        print(f"{run.name} epoch={epoch:02d} val={val:.6f} xyz={xyz:.6f} best={best_epoch} "
              f"elapsed={time.perf_counter() - start:.1f}s", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break

    checkpoint = torch.load(best_path, map_location=batch.device, weights_only=True)
    if checkpoint["identity"] != identity or checkpoint["epoch"] != best_epoch:
        raise ValueError(f"Unexpected selected checkpoint for {run.name}")
    model.load_state_dict(checkpoint["model"])
    save_fields(run / "validation_fields.npz", model, batch, days["validation"])
    summary = dict(identity=identity, best_epoch=best_epoch, epochs=history[-1]["epoch"],
                   validation_composite_nll=best, validation_xyz_nll=history[best_epoch]["validation_xyz_nll"],
                   common_initial_sha256=init_hash,
                   best_checkpoint_sha256=sha(best_path),
                   parameters=sum(p.numel() for p in model.parameters()),
                   encoder_parameters=sum(p.numel() for p in model.encoders.parameters()),
                   peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                   seconds=round(time.perf_counter() - start, 2))
    write_json(run / "completion.json", summary)
    print(f"Completed {run.name} selected epoch {best_epoch}", flush=True)


def initialize_protocol(data, geo, days):
    audit = input_audit(data, geo, days)
    files = ("encoders.py", "external_1208_data.py", "replay_data.py", "train_1208_review.py", "train_encoders.py",
             "results/paired_v2_review/protocol.md")
    protocol = dict(audit=audit, plan_sha256=sha(REVIEW / "protocol.md"),
                    seed=list(SEEDS), arms=list(ARMS), batch_days=BATCH,
                    max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA, lr=LR,
                    precision="AMP FP16", device=torch.cuda.get_device_name(), torch=torch.__version__,
                    implementation_sha256={name: sha(ROOT / name) for name in files})
    run_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = EXTERNAL / "training_protocol.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8"))["protocol_sha256"] != run_hash:
            raise ValueError("Input or experiment protocol has changed")
    else:
        EXTERNAL.mkdir(parents=True, exist_ok=True)
        write_json(path, {**protocol, "protocol_sha256": run_hash})
        write_csv(EXTERNAL / "input_visibility.csv", visibility_rows(data))
    return run_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "evaluate"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA under the existing env2")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data, geo, days = load_external()
    run_hash = initialize_protocol(data, geo, days)
    device = torch.device("cuda")
    selection_path = EXTERNAL / "selection.json"
    if args.stage == "evaluate":
        if not selection_path.is_file():
            raise ValueError("Freeze validation-only KDE/fusion selection before creating evaluation fields")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if (selection.get("stage") != "validation_only" or selection.get("evaluation_used_for_selection") is not False
                or selection.get("training_protocol_sha256") != run_hash or not selection.get("kde")
                or set(selection.get("fusion", {})) != set(ARMS)):
            raise ValueError("Selection must freeze KDE and both mixtures from this validation protocol")
        selection_digest = sha(selection_path)
        dates = days["evaluation"]
    else:
        dates = days["train"] + days["validation"]
    batch = Batches1208(data, geo, dates, device)
    for seed in SEEDS:
        for arm in ARMS:
            identity = {"protocol_sha256": run_hash, "arm": arm, "seed": seed}
            if args.stage == "train":
                train(arm, seed, identity, batch, days)
                continue
            run = run_folder(arm, seed)
            model = model_at_checkpoint(arm, seed, identity, run, device)
            fields = run / "evaluation_fields.npz"
            save_fields(fields, model, batch, dates)
            write_json(run / "evaluation_receipt.json", {"identity": identity,
                "selection_sha256": selection_digest, "evaluation_fields_sha256": sha(fields)})
            print(f"Created held-out fields for {run.name}", flush=True)


if __name__ == "__main__":
    main()
