"""Train and issue all-day historical forecasts for a locked 15 m study."""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoders_v3 import build_temporal_encoder
from replay_data import ROOT, SEEDS, SOURCE, VIEWS
from replay_v3_data import VERSION, InputBatches, load_site
from train_1208_review import EXTERNAL, ExternalArm, shared_weights_hash
from train_encoders import Arm, LR, MAX_EPOCHS, MIN_DELTA, OUT, PATIENCE, save_checkpoint, write_csv, write_json
from triview_joint_field import JointFieldDecoder, event_loss_terms
from volume_encoder_v3 import build_volume_encoder


ARMS = ("attention", "diagonal_ssm", "volume_conv")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ForecastArm(Arm):
    def __init__(self, name, seed, mining_channels):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.decoder = JointFieldDecoder("T")
        self.fusion = nn.ModuleDict({v: nn.Conv2d(16 + mining_channels, 16, 3, padding=1) for v in VIEWS})
        self.volumetric = name == "volume_conv"
        self.encoders = (build_volume_encoder() if self.volumetric else
                         nn.ModuleDict({v: build_temporal_encoder(name) for v in VIEWS}))

    def forward(self, histories, mining, static):
        if not self.volumetric:
            return super().forward(histories, mining, static)
        geology, xyz, log_volume = static
        batch, _, nz, ny, nx = histories.shape
        mining_planes = []
        for v in VIEWS:
            condition = mining[v]
            zeros = condition.new_zeros((batch, 16, *condition.shape[-2:]))
            mining_planes.append(F.silu(self.fusion[v](torch.cat((zeros, condition), dim=1))))
        xy, xz, yz = [q.movedim(1, -1) for q in self.decoder.project(mining_planes)]
        plane_terms = (xy[:, None].expand(-1, nz, -1, -1, -1), xz[:, :, None].expand(-1, -1, ny, -1, -1),
                       yz[:, :, :, None].expand(-1, -1, -1, nx, -1))
        voxel_history = self.encoders(histories).movedim(1, -1)
        available = voxel_history + torch.cat(plane_terms, dim=-1)
        strata = geology.T[None, :, None, None].expand(batch, -1, ny, nx, -1).to(available)
        coords = xyz[None].expand(batch, -1, -1, -1, -1).to(available)
        score = self.decoder.mlp(torch.cat((available, strata, coords), dim=-1)).squeeze(-1).float()
        log_mass = score + log_volume[None]
        return log_mass - torch.logsumexp(log_mass.flatten(1), dim=1)[:, None, None, None]


def batches(dates, batch_size):
    for i in range(0, len(dates), batch_size):
        yield dates[i:i + batch_size]


def predict(model, inputs):
    with torch.autocast("cuda", dtype=torch.float16):
        return model(*inputs)


def event_loss(model, cohort, dates):
    inputs, targets = cohort.get(dates, model.volumetric)
    loss, stats = event_loss_terms(predict(model, inputs), targets, cohort.geometry)
    return loss, stats["xyz"], len(targets)


@torch.inference_mode()
def validate(model, cohort, study):
    model.eval()
    numerator = np.zeros(2, dtype=np.float64)
    denominator = 0
    for dates in batches(study.dates["validation"], study.batch_size):
        total, xyz, count = event_loss(model, cohort, dates)
        numerator += float(total), xyz
        denominator += count
    expected = 56 if study.site == "1208" else 36
    if denominator != expected or not np.isfinite(numerator).all():
        raise ValueError("Validation scores or denominators are invalid")
    return (numerator / denominator).tolist()


@torch.inference_mode()
def latency(model, cohort, study, volumetric):
    model.eval()
    dates = study.dates["validation"][:study.batch_size]
    inputs, _ = cohort.get(dates, volumetric)
    for _ in range(5):
        predict(model, inputs)
    durations = []
    for _ in range(15):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        predict(model, inputs)
        stop.record()
        stop.synchronize()
        durations.append(start.elapsed_time(stop) / len(dates))
    return round(float(np.median(durations)), 5)


def write_fields(path, dates, mass):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, dates=np.asarray(dates), mass=mass)
    temp.replace(path)


def checked_mass(log_mass):
    field = log_mass.exp().cpu().numpy()
    if not np.isfinite(field).all() or not np.allclose(field.sum(axis=(1, 2, 3), dtype=np.float64), 1, rtol=0, atol=2e-5):
        raise ValueError("Full-domain probability field is invalid")
    return field


@torch.inference_mode()
def validation_archive(model, cohort, study, path):
    model.eval()
    dates = study.dates["validation"]
    arrays = [checked_mass(predict(model, cohort.get(subset, model.volumetric)[0]))
              for subset in batches(dates, study.batch_size)]
    write_fields(path, dates, np.concatenate(arrays))


def checkpoint_model(arm, seed, study, directory, identity, device):
    summary = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
    best = directory / "best.pt"
    if summary["identity"] != identity or summary["best_checkpoint_sha256"] != sha(best):
        raise ValueError(f"Training identity changed for {directory}")
    checkpoint = torch.load(best, map_location=device, weights_only=True)
    if checkpoint["identity"] != identity or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError(f"Selected checkpoint changed for {directory}")
    model = ForecastArm(arm, seed, study.mining_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def train(arm, seed, study, cohort, directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "completion.json").exists():
        checkpoint_model(arm, seed, study, directory, identity, cohort.device)
        if not (directory / "validation_fields.npz").is_file():
            raise ValueError(f"Missing validation forecast for {directory}")
        return
    start = time.perf_counter()
    model = ForecastArm(arm, seed, study.mining_channels).to(cohort.device)
    common_hash = shared_weights_hash(model)
    comparison = ExternalArm("convgru", seed) if study.site == "1208" else Arm("convgru", seed)
    if common_hash != shared_weights_hash(comparison):
        raise ValueError(f"Common initialization differs from archived baseline for {directory}")
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    train_dates = study.dates["train"]
    expected = 83 if study.site == "1208" else 515
    expected_step_events = study.batch_size * expected / len(train_dates)
    best, xyz = validate(model, cohort, study)
    best_epoch = 0
    history = [dict(epoch=0, train_composite_nll=None, validation_composite_nll=best, validation_xyz_nll=xyz)]
    path = directory / "best.pt"
    save_checkpoint(path, model, identity, best_epoch)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_nll, count = 0.0, 0
        order = np.random.default_rng(seed + epoch).permutation(train_dates)
        for dates in batches(order, study.batch_size):
            optimizer.zero_grad(set_to_none=True)
            total, _, n = event_loss(model, cohort, dates)
            scaler.scale(total / expected_step_events).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            train_nll += float(total.detach())
            count += n
        if count != expected or not np.isfinite(train_nll):
            raise ValueError("Training scores or denominators are invalid")
        val, xyz = validate(model, cohort, study)
        history.append(dict(epoch=epoch, train_composite_nll=train_nll / count,
                            validation_composite_nll=val, validation_xyz_nll=xyz))
        if val < best - MIN_DELTA:
            best, best_epoch = val, epoch
            save_checkpoint(path, model, identity, epoch)
        write_csv(directory / "history.csv", history)
        print(f"{study.site}/{directory.name} epoch={epoch:02d} validation={val:.6f} xyz={xyz:.6f} "
              f"best={best_epoch} time={time.perf_counter() - start:.1f}s", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(torch.load(path, map_location=cohort.device, weights_only=True)["model"])
    validation_archive(model, cohort, study, directory / "validation_fields.npz")
    train_seconds = time.perf_counter() - start
    peak_memory = torch.cuda.max_memory_allocated() / 2**20
    write_json(directory / "completion.json", dict(identity=identity, best_epoch=best_epoch, epochs=history[-1]["epoch"],
        validation_composite_nll=best, validation_xyz_nll=history[best_epoch]["validation_xyz_nll"],
        common_initial_sha256=common_hash, best_checkpoint_sha256=sha(path),
        parameters=sum(p.numel() for p in model.parameters()), encoder_parameters=sum(p.numel() for p in model.encoders.parameters()),
        peak_cuda_allocated_mib=round(peak_memory, 2), seconds=round(train_seconds, 2),
        inference_cuda_ms_per_date=latency(model, cohort, study, model.volumetric)))


def benchmark_archives(study, cohort, destination):
    arcs = ("convgru", "stack_cnn") if study.site == "1208" else ("convgru", "stack_cnn", "temporal_conv")
    root = (EXTERNAL if study.site == "1208" else OUT) / "training"
    constructor = ExternalArm if study.site == "1208" else Arm
    rows = []
    for arm in arcs:
        for seed in SEEDS:
            run = root / f"{arm}_seed{seed}"
            baseline = json.loads((run / "completion.json").read_text(encoding="utf-8"))
            model = constructor(arm, seed).to(cohort.device)
            model.load_state_dict(torch.load(run / "best.pt", map_location=cohort.device, weights_only=True)["model"])
            rows.append(dict(method=arm, seed=seed, parameters=baseline["parameters"],
                             encoder_parameters=baseline["encoder_parameters"], seconds=baseline["seconds"],
                             inference_cuda_ms_per_date=latency(model, cohort, study, False),
                             peak_cuda_allocated_mib=baseline.get("peak_cuda_allocated_mib")))
    write_csv(destination / "archive_costs.csv", rows)


@torch.inference_mode()
def issue_fields(model, cohort, study, directory, selection_hash, identity):
    model.eval()
    dates = study.issue_dates
    output = directory / "all_issued_mass.npy"
    temp = output.with_suffix(".tmp")
    mmap = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(dates), *study.geo.shape))
    completed = 0
    for subset in batches(dates, study.batch_size):
        fields = checked_mass(predict(model, cohort.get(subset, model.volumetric)[0]))
        mmap[completed:completed + len(subset)] = fields
        completed += len(subset)
    mmap.flush()
    del mmap
    temp.replace(output)
    offsets = {d: i for i, d in enumerate(dates)}
    keys = study.dates["evaluation"]
    full_archive = np.load(output, mmap_mode="r")
    subset = directory / "evaluation_fields.npz"
    write_fields(subset, keys, full_archive[[offsets[d] for d in keys]])
    del full_archive
    write_json(directory / "evaluation_receipt.json", dict(identity=identity, selection_sha256=selection_hash,
        evaluation_fields_sha256=sha(subset), all_issued_mass_sha256=sha(output), issue_count=completed))
    print(f"{study.site}/{directory.name}: issued {completed} complete probability fields", flush=True)


def configure(study, destination):
    files = ("train_v3.py", "replay_v3_data.py", "encoders_v3.py", "volume_encoder_v3.py", "replay_data.py",
             "external_1208_data.py", "encoders.py", "train_1208_review.py", "train_encoders.py")
    protocol = dict(site=study.site, plan_sha256=sha(VERSION / "protocol.md"), audit=study.audit,
        batch_days=study.batch_size, arms=list(ARMS), seeds=list(SEEDS), device=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, implementation_sha256={f: sha(ROOT / f) for f in files},
        shared_decoder_sha256=sha(SOURCE / "src/triview_joint_field.py"))
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = destination / "training_protocol.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8"))["protocol_sha256"] != identity:
            raise ValueError("Study input or implementation changed after registration")
    else:
        destination.mkdir(parents=True, exist_ok=True)
        write_json(path, {**protocol, "protocol_sha256": identity})
        write_csv(destination / "issue_eligibility.csv", study.eligibility)
        write_csv(destination / "issued_dates.csv", [dict(index=i, date=d) for i, d in enumerate(study.issue_dates)])
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("1208", "6306"), required=True)
    parser.add_argument("--stage", choices=("train", "evaluate"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This study requires the existing CUDA environment")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    study = load_site(args.site)
    destination = VERSION / study.site
    run_hash = configure(study, destination)
    training = args.stage == "train"
    if training:
        dates = study.dates["train"] + study.dates["validation"]
    else:
        path = destination / "selection.json"
        selection = json.loads(path.read_text(encoding="utf-8"))
        if (selection.get("stage") != "validation_only" or selection.get("evaluation_used_for_selection") is not False
                or selection.get("training_protocol_sha256") != run_hash or selection.get("site") != study.site):
            raise ValueError("Freeze this study's validation baselines and fusion weights first")
        selection_hash = sha(path)
        dates = study.issue_dates
    cohort = InputBatches(study, dates, torch.device("cuda"), labels=training)
    if training and not (destination / "archive_costs.csv").is_file():
        benchmark_archives(study, cohort, destination)
    for seed in SEEDS:
        for arm in ARMS:
            directory = destination / "training" / f"{arm}_seed{seed}"
            identity = dict(protocol_sha256=run_hash, site=study.site, arm=arm, seed=seed)
            if training:
                train(arm, seed, study, cohort, directory, identity)
                continue
            model = checkpoint_model(arm, seed, study, directory, identity, cohort.device)
            issue_fields(model, cohort, study, directory, selection_hash, identity)


if __name__ == "__main__":
    main()
