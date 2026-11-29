"""Train identical four-channel ConvGRUs with two or four historical energy bands."""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoders import ConvGRUEncoder
from energy_v4_data import load_energy_study
from native_decoder_v4 import log_mass as native_log_mass
from replay_data import ROOT, SEEDS, SOURCE, VIEWS
from replay_v3_data import prior
from train_encoders import LR, MIN_DELTA, save_checkpoint, write_csv, write_json
from train_v3 import batches, checked_mass, sha, write_fields
from triview_joint_field import JointFieldDecoder, event_loss_terms, normalized_coordinates


VERSION = ROOT / "results/paired_v4_energy_groups"
ARMS = ("two_band", "four_band")
COUNTS = {"1208": (83, 56, 105), "6306": (515, 36, 139)}
NATIVE_CHUNK = 75


def knobs(study, grid_m):
    if grid_m == 5:
        return dict(batch_days=1, effective_days=8, max_epochs=8, patience=4, native_z_chunk=NATIVE_CHUNK,
                    native_gradient_checkpoint=False)
    return dict(batch_days=study.batch_size, effective_days=study.batch_size, max_epochs=25, patience=6)


class EnergyModel(nn.Module):
    def __init__(self, seed, mining_channels, native):
        super().__init__()
        torch.manual_seed(seed)
        self.native = native
        self.decoder = JointFieldDecoder("T")
        self.fusion = nn.ModuleDict({v: nn.Conv2d(16 + mining_channels, 16, 3, padding=1) for v in VIEWS})
        self.encoders = nn.ModuleDict({v: ConvGRUEncoder() for v in VIEWS})
        for encoder in self.encoders.values():
            encoder.stem = nn.Conv2d(4, 8, 3, padding=1)

    def forward(self, sequence, mining, static):
        values = tuple(F.silu(self.fusion[v](torch.cat((self.encoders[v](sequence[v]), mining[v]), dim=1)))
                       for v in VIEWS)
        if self.native:
            return native_log_mass(self.decoder, values, *static, chunk=NATIVE_CHUNK, use_checkpoint=False)
        return self.decoder.log_mass(values, *static, chunk=static[1].shape[0], use_checkpoint=False)


def weights_hash(model):
    hash_ = hashlib.sha256()
    for name, values in model.state_dict().items():
        hash_.update(name.encode())
        hash_.update(values.detach().cpu().contiguous().numpy().tobytes())
    return hash_.hexdigest()


class EnergyBatches:
    def __init__(self, study, dates, arm, device, labels):
        self.device = device
        self.geometry = study.geo
        windows = {d: prior(d, 9, 1) for d in dates}
        sources = sorted({s for w in windows.values() for s in w})
        offsets = {d: i for i, d in enumerate(sources)}
        self.index = {d: i for i, d in enumerate(dates)}
        self.windows = torch.as_tensor([[offsets[s] for s in windows[d]] for d in dates], device=device)
        self.frames = {v: torch.from_numpy(a).to(device) for v, a in study.projection(sources, arm).items()}
        mine = study.mining(dates)
        if isinstance(mine, dict):
            self.mining = {v: torch.as_tensor(a, device=device) for v, a in mine.items()}
        else:
            nz, ny, nx = study.geo.shape
            values = torch.as_tensor(mine, dtype=torch.float16, device=device)[:, :, None, None]
            self.mining = {v: values.expand(-1, -1, *shape)
                           for v, shape in zip(VIEWS, ((ny, nx), (nz, nx), (nz, ny)), strict=True)}
        self.static = tuple(torch.as_tensor(a, device=device) for a in (
            study.geology, normalized_coordinates(study.geo), np.log(study.geo.volume),
        ))
        self.targets = {d: study.targets(d) for d in dates} if labels else {}

    def get(self, dates):
        ids = [self.index[d] for d in dates]
        sequence = {v: self.frames[v][self.windows[ids]] for v in VIEWS}
        mining = {v: self.mining[v][ids] for v in VIEWS}
        rows = [(i, *cell, 1) for i, d in enumerate(dates) for cell in self.targets.get(d, ())]
        events = torch.as_tensor(rows, dtype=torch.float32, device=self.device).reshape(-1, 5)
        return (sequence, mining, self.static), events


def predict(model, inputs):
    with torch.autocast("cuda", dtype=torch.float16):
        return model(*inputs)


def loss(model, data, dates):
    inputs, targets = data.get(dates)
    logits = predict(model, inputs)
    total, stats = event_loss_terms(logits, targets, data.geometry)
    return total, stats["xyz"], len(targets)


@torch.inference_mode()
def validate(model, data, study, batch_days):
    model.eval()
    total = np.zeros(2, dtype=np.float64)
    count = 0
    for chunk in batches(study.dates["validation"], batch_days):
        value, xyz, n = loss(model, data, chunk)
        total += [float(value), xyz]
        count += n
    if count != COUNTS[study.site][1] or not np.isfinite(total).all():
        raise ValueError("Validation losses or event counts are invalid")
    return tuple(float(x) for x in total / count)


@torch.inference_mode()
def validation_mass(model, data, dates, batch_days, path):
    model.eval()
    fields = [checked_mass(predict(model, data.get(chunk)[0])) for chunk in batches(dates, batch_days)]
    write_fields(path, dates, np.concatenate(fields))


def run_identity(study, grid_m, hash_, arm, seed):
    return dict(protocol_sha256=hash_, site=study.site, grid_m=grid_m, arm=arm, seed=seed)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_model(study, grid_m, identity, directory, device):
    note = read_json(directory / "completion.json")
    checkpoint = directory / "best.pt"
    if note["identity"] != identity or note["best_checkpoint_sha256"] != sha(checkpoint):
        raise ValueError(f"Checkpoint lineage differs from completion: {directory.name}")
    archive = torch.load(checkpoint, map_location=device, weights_only=True)
    if archive["identity"] != identity or archive["epoch"] != note["best_epoch"]:
        raise ValueError(f"Selected state differs from completion: {directory.name}")
    chosen = EnergyModel(identity["seed"], study.mining_channels, grid_m == 5).to(device)
    chosen.load_state_dict(archive["model"])
    return chosen


def train(study, grid_m, data, arm, seed, identity, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "completion.json").is_file():
        get_model(study, grid_m, identity, directory, data.device)
        return
    config = knobs(study, grid_m)
    batch_days, effective_days = config["batch_days"], config["effective_days"]
    start = time.perf_counter()
    model = EnergyModel(seed, study.mining_channels, grid_m == 5).to(data.device)
    init_sha = weights_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    n_train = COUNTS[study.site][0]
    per_update = effective_days * n_train / len(study.dates["train"])
    checkpoint = directory / "best.pt"
    torch.cuda.reset_peak_memory_stats()
    best, xyz = validate(model, data, study, batch_days)
    first = dict(epoch=0, train_composite_nll=None, validation_composite_nll=best, validation_xyz_nll=xyz,
                 amp_skipped_updates=0)
    trace, best_epoch = [first], 0
    save_checkpoint(checkpoint, model, identity, 0)
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        numerator, count, skipped = 0., 0, 0
        order = np.random.default_rng(seed + epoch).permutation(study.dates["train"])
        for whole_step in batches(order, effective_days):
            optimizer.zero_grad(set_to_none=True)
            for chunk in batches(whole_step, batch_days):
                total, _, n = loss(model, data, chunk)
                scaler.scale(total / per_update).backward()
                numerator += float(total.detach())
                count += n
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < scale)
        if count != n_train or not np.isfinite(numerator):
            raise ValueError("Training losses or event counts are invalid")
        val, xyz = validate(model, data, study, batch_days)
        trace.append(dict(epoch=epoch, train_composite_nll=numerator / count, validation_composite_nll=val,
                          validation_xyz_nll=xyz, amp_skipped_updates=skipped))
        if val < best - MIN_DELTA:
            best, best_epoch = val, epoch
            save_checkpoint(checkpoint, model, identity, epoch)
        write_csv(directory / "history.csv", trace)
        print(f"{study.site}_{grid_m}m/{directory.name} e{epoch:02d} validation={val:.6f} xyz={xyz:.6f} "
              f"best={best_epoch} time={time.perf_counter()-start:.2f}s", flush=True)
        if epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=data.device, weights_only=True)["model"])
    validation_mass(model, data, study.dates["validation"], batch_days, directory / "validation_fields.npz")
    write_json(directory / "completion.json", dict(identity=identity, best_epoch=best_epoch, epochs=trace[-1]["epoch"],
        common_initial_sha256=init_sha, best_checkpoint_sha256=sha(checkpoint),
        validation_fields_sha256=sha(directory / "validation_fields.npz"),
        validation_composite_nll=best, validation_xyz_nll=trace[best_epoch]["validation_xyz_nll"],
        amp_skipped_updates=sum(r["amp_skipped_updates"] for r in trace),
        parameters=sum(p.numel() for p in model.parameters()),
        encoder_parameters=sum(p.numel() for p in model.encoders.parameters()),
        peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        seconds=round(time.perf_counter() - start, 2)))


def freeze_checkpoints(output, study, grid_m, hash_):
    keys = {}
    for seed in SEEDS:
        hashes = set()
        parameters = set()
        for arm in ARMS:
            run = output / "training" / f"{arm}_seed{seed}"
            path = run / "completion.json"
            obj = read_json(path)
            if (obj["identity"] != run_identity(study, grid_m, hash_, arm, seed)
                    or obj["best_checkpoint_sha256"] != sha(run / "best.pt")
                    or obj["validation_fields_sha256"] != sha(run / "validation_fields.npz")):
                raise ValueError(f"Incomplete or mismatched validation artifact: {run.name}")
            hashes.add(obj["common_initial_sha256"])
            parameters.add(obj["parameters"])
            keys[run.name] = dict(completion_sha256=sha(path), best_checkpoint_sha256=obj["best_checkpoint_sha256"],
                                 validation_fields_sha256=obj["validation_fields_sha256"], best_epoch=obj["best_epoch"])
        if len(hashes) != 1 or len(parameters) != 1:
            raise ValueError(f"Seed {seed} did not share full initialization and parameter count")
    info = dict(stage="validation_only", evaluation_used_for_selection=False, site=study.site, grid_m=grid_m,
                protocol_sha256=hash_, runs=keys,
                kde=dict(group="AB", sigma_xy_m=40, sigma_z_m=5 if study.site == "1208" else 80, background=1e-4),
                paired_contrast="four_band minus two_band")
    path = output / "selection.json"
    if path.is_file():
        if read_json(path) != info:
            raise ValueError("Existing frozen checkpoint selection differs")
    else:
        write_json(path, info)
    return sha(path)


@torch.inference_mode()
def issue(study, grid_m, data, model, directory, identity, selection_sha):
    outputs = directory / "all_issued_mass.npy"
    done = directory / "evaluation_receipt.json"
    if outputs.is_file() and done.is_file():
        receipt = read_json(done)
        if receipt["identity"] != identity or receipt["selection_sha256"] != selection_sha or sha(outputs) != receipt["all_issued_mass_sha256"]:
            raise ValueError(f"Existing original mass differs from issuing receipt for {directory.name}")
        return
    start = time.perf_counter()
    temp = outputs.with_suffix(".tmp")
    dates = study.issue_dates
    mass = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(dates), *study.geo.shape))
    put = 0
    model.eval()
    for chunk in batches(dates, knobs(study, grid_m)["batch_days"]):
        field = checked_mass(predict(model, data.get(chunk)[0]))
        mass[put:put + len(chunk)] = field
        put += len(chunk)
    mass.flush()
    del mass
    temp.replace(outputs)
    write_json(done, dict(identity=identity, selection_sha256=selection_sha, all_issued_mass_sha256=sha(outputs),
                          issue_count=put, seconds=round(time.perf_counter() - start, 2)))
    print(f"{study.site}_{grid_m}m/{directory.name} issued {put} original fields", flush=True)


def setup(study, grid_m, output):
    tracked = ("energy_v4_data.py", "train_energy_v4.py", "native_decoder_v4.py", "encoders.py", "replay_v3_data.py",
               "external_1208_data.py", "replay_data.py", "train_encoders.py", "train_v3.py")
    normal = study.normalization
    obj = dict(site=study.site, grid_m=grid_m, grid_shape_zyx=study.geo.shape,
               grid_edges_xyz_m={a: getattr(study.geo, f"{a}_edges").tolist() for a in "xyz"},
               physical_volume_m3=float(study.geo.volume.sum(dtype=np.float64)), seeds=SEEDS, arms=ARMS,
               settings=knobs(study, grid_m), inputs=study.audit,
               normalization_sha256=hashlib.sha256(json.dumps(normal, sort_keys=True).encode()).hexdigest(),
               start="00:00 Asia/Shanghai", cutoff="event D-9 through D-1 and mining D-8 through D-2",
               device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
               plan_sha256=sha(VERSION / "protocol.md"), files_sha256={name: sha(ROOT / name) for name in tracked},
               shared_decoder_sha256=sha(SOURCE / "src/triview_joint_field.py"))
    hash_ = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    path = output / "training_protocol.json"
    if path.is_file():
        if read_json(path)["protocol_sha256"] != hash_:
            raise ValueError("Inputs or code changed since this grid was registered")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, {**obj, "protocol_sha256": hash_})
        write_json(output / "normalization.json", normal)
        write_csv(output / "issue_eligibility.csv", study.eligibility)
        write_csv(output / "issued_dates.csv", [dict(index=i, date=d) for i, d in enumerate(study.issue_dates)])
    return hash_


def probe_native(study, output, device):
    dates = study.dates["train"] + study.dates["validation"]
    store = EnergyBatches(study, dates, "four_band", device, labels=True)
    model = EnergyModel(SEEDS[0], study.mining_channels, True).to(device)
    torch.cuda.reset_peak_memory_stats()
    elapsed_train, elapsed_val = [], []
    for training, elapsed, split in ((True, elapsed_train, "train"), (False, elapsed_val, "validation")):
        model.train(training)
        for d in study.dates[split][:16]:
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.set_grad_enabled(training):
                value, _, _ = loss(model, store, [d])
                if training:
                    value.backward()
            torch.cuda.synchronize()
            if not torch.isfinite(value):
                raise ValueError("Native forward/backward loss is not finite")
            elapsed.append(time.perf_counter() - start)
    memory_mib = torch.cuda.max_memory_allocated() / 2**20
    train_time = float(np.median(elapsed_train[4:]))
    val_time = float(np.median(elapsed_val[4:]))
    duration = 6 * knobs(study, 5)["max_epochs"] * (
        len(study.dates["train"]) * train_time + len(study.dates["validation"]) * val_time)
    audit = dict(grid_zyx=study.geo.shape, peak_cuda_allocated_mib=memory_mib, train_median_seconds_per_day=train_time,
                 validation_median_seconds_per_day=val_time, estimated_six_runs_max_epoch_seconds=duration,
                 gates=dict(memory_mib=12 * 1024, seconds=720), feasible=memory_mib < 12 * 1024 and duration <= 720)
    write_json(output / "native_preflight.json", audit)
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=("1208", "6306"))
    parser.add_argument("--grid-m", type=int, choices=(15, 5), required=True)
    parser.add_argument("--stage", required=True, choices=("probe", "train", "evaluate"))
    args = parser.parse_args()
    if args.grid_m == 5 and args.site != "6306":
        parser.error("Native 5 m scope is limited to 6306")
    if args.stage == "probe" and args.grid_m != 5:
        parser.error("The resource gate applies to the native 5 m run")
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA in the existing env2")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    study = load_energy_study(args.site, args.grid_m)
    output = VERSION / f"{args.site}_{args.grid_m}m"
    protocol_sha = setup(study, args.grid_m, output)
    device = torch.device("cuda")
    if args.stage == "probe":
        probe_native(study, output, device)
        return
    if args.grid_m == 5 and not read_json(output / "native_preflight.json")["feasible"]:
        raise ValueError("Native 5 m resource gate did not pass")
    training = args.stage == "train"
    if training:
        dates = study.dates["train"] + study.dates["validation"]
    else:
        if not (output / "selection.json").is_file():
            raise ValueError("Freeze validation checkpoints before original forecasts")
        selection_sha = freeze_checkpoints(output, study, args.grid_m, protocol_sha)
        dates = study.issue_dates
    for arm in ARMS:
        data = EnergyBatches(study, dates, arm, device, labels=training)
        for seed in SEEDS:
            directory = output / "training" / f"{arm}_seed{seed}"
            identity = run_identity(study, args.grid_m, protocol_sha, arm, seed)
            if training:
                train(study, args.grid_m, data, arm, seed, identity, directory)
            else:
                model = get_model(study, args.grid_m, identity, directory, device)
                issue(study, args.grid_m, data, model, directory, identity, selection_sha)
        del data
    if training:
        freeze_checkpoints(output, study, args.grid_m, protocol_sha)


if __name__ == "__main__":
    main()
