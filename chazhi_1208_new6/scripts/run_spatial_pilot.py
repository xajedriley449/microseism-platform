"""Train and evaluate the first same-cohort 1208 spatial ablations."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog import sha256
from spatial_pilot_data import load_spatial_pilot
from spatial_pilot_model import ARM_VIEWS, GridGeometry, SpatialPilotModel
from spatial_pilot_metrics import evaluate_log_mass, raw_history_log_mass
from spatial_pilot_report import publish_report


SEEDS = (42, 43, 44)
MAX_EPOCHS = 25
PATIENCE = 6
MIN_DELTA = 1e-6
EFFECTIVE_DAYS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CHUNK_Z = 8
OUT = ROOT / "results/new6_spatial_pilot_v1"
BASELINES = {"History_AB": "AB", "History_CD": "CD"}
INCLUDED_FILES = (
    "config/spatial_pilot.json",
    "data/source/events_local.csv",
    "data/source/daily_catalog.csv",
    "data/source/k47_section_layers.csv",
    "src/spatial_pilot_data.py",
    "src/spatial_pilot_model.py",
    "src/spatial_pilot_metrics.py",
    "src/spatial_pilot_report.py",
    "scripts/run_spatial_pilot.py",
)


def write_json(path, value):
    write_atomic(path, lambda p: p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def write_csv(path, rows):
    def emit(p):
        with p.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_atomic(path, emit)


def write_atomic(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    emit(pending)
    pending.replace(path)


@contextmanager
def exclusive_run(directory):
    """Keep checkpoint writers mutually exclusive and release on process exit."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"A pilot process is already using {directory}") from error
            yield
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def cohorts(data):
    positives = {
        split: [day for day in days if data.days[day].n_cd]
        for split, days in data.splits.items()
    }
    sizes = {
        split: {
            "calendar_days": len(days),
            "positive_days": len(positives[split]),
            "cd_events": sum(data.days[day].n_cd for day in days),
        }
        for split, days in data.splits.items()
    }
    return positives, sizes


def initialize(arm, seed, device):
    model = SpatialPilotModel(arm, seed, mining_dim=10, strata_dim=16, chunk_z=CHUNK_Z)
    digest = hashlib.sha256()
    for key, param in model.named_parameters():
        digest.update(key.encode())
        digest.update(param.detach().contiguous().numpy().tobytes())
    return model.to(device), digest.hexdigest()


class ModelInputs:
    def __init__(self, data, device):
        self.data = data
        self.device = device
        self.geometry = GridGeometry(*(data.edges[axis] for axis in "XYZ"), device=device)
        self.strata = torch.from_numpy(data.geology_z).to(device=device, dtype=torch.float32)
        self.histories = {}
        self.mining = {}
        self.targets = {}

    def for_day(self, arm, day):
        histories = {}
        for view in ARM_VIEWS[arm]:
            key = (day, view)
            if key not in self.histories:
                plane = np.asarray(self.data.history(day, view, normalize=True), dtype=np.float16)
                self.histories[key] = torch.from_numpy(plane).unsqueeze(0)
            histories[view] = self.histories[key].to(self.device)
        if day not in self.targets:
            self.targets[day] = torch.as_tensor(
                self.data.days[day].cd_zyx, device=self.device, dtype=torch.long
            )
        mining = None
        if arm in ("XYZ_M", "XYZ_MS"):
            if day not in self.mining:
                self.mining[day] = torch.as_tensor(
                    self.data.mining(day), device=self.device, dtype=torch.float32
                ).unsqueeze(0)
            mining = self.mining[day]
        strata = self.strata if arm == "XYZ_MS" else None
        return histories, self.targets[day], mining, strata

    def loss(self, model, arm, day):
        histories, cells, mining, strata = self.for_day(arm, day)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.loss(histories, self.geometry, cells, mining=mining, strata=strata)[0]

    def predict(self, model, arm, day):
        histories, _, mining, strata = self.for_day(arm, day)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model.log_mass(histories, self.geometry, mining=mining, strata=strata)[0].float().cpu().numpy()


def score_validation(model, arm, batch, days):
    model.eval()
    with torch.no_grad():
        score = torch.zeros((), device=batch.device)
        count = 0
        for day in days:
            score += batch.loss(model, arm, day).detach()
            count += batch.data.days[day].n_cd
    value = float(score) / count
    if not math.isfinite(value):
        raise ValueError(f"Non-finite validation objective for {arm}")
    return value


def checkpoint(folder, label, stage):
    return folder / "training" / "checkpoints" / f"{label}_{stage}.pt"


def train_arm(batch, arm, seed, positives, folder, protocol_hash, max_epochs, patience):
    label = f"{arm}_seed{seed}"
    model, init_hash = initialize(arm, seed, batch.device)
    identity = {"arm": arm, "seed": seed, "protocol_hash": protocol_hash, "initial_weights": init_hash}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    last_path = checkpoint(folder, label, "last")
    best_path = checkpoint(folder, label, "best")
    history_path = folder / "training" / "histories" / f"{label}.csv"
    steps, stale, elapsed_before = 0, 0, 0.0
    train_events = sum(batch.data.days[day].n_cd for day in positives["train"])
    if last_path.exists():
        resume = torch.load(last_path, map_location="cpu", weights_only=True)
        if any(resume[key] != value for key, value in identity.items()):
            raise ValueError(f"Resume protocol or initialization differs for {label}")
        report = resume["report"]
        if report["complete"]:
            write_atomic(best_path, lambda path: torch.save(resume["best"], path))
            write_csv(history_path, resume["history"])
            return report
        history, best, steps, stale = (resume[k] for k in ("history", "best", "steps", "stale"))
        elapsed_before = report["elapsed_seconds"]
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
    else:
        history = []
        best = None
    started = time.perf_counter()
    print(f"TRAIN {label}, starting epoch {len(history) + 1}", flush=True)
    for epoch in range(len(history) + 1, max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(positives["train"]).tolist()
        train_loss = torch.zeros((), device=batch.device)
        for offset in range(0, len(order), EFFECTIVE_DAYS):
            group = order[offset:offset + EFFECTIVE_DAYS]
            total_events = sum(batch.data.days[day].n_cd for day in group)
            optimizer.zero_grad(set_to_none=True)
            for day in group:
                loss = batch.loss(model, arm, day)
                (loss / total_events).backward()
                train_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        training_value = float(train_loss) / train_events
        if not math.isfinite(training_value):
            raise ValueError(f"Non-finite train objective for {label}")
        validation_value = score_validation(model, arm, batch, positives["validation"])
        row = {
            "epoch": epoch, "training_loss": training_value, "validation_loss": validation_value,
            "optimizer_steps": steps, "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        if best is None or validation_value < best["validation_loss"] - MIN_DELTA:
            best = {**identity, "epoch": epoch, "validation_loss": validation_value,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
        complete = stale >= patience or epoch == max_epochs
        report = {
            **identity, "best_epoch": best["epoch"], "last_epoch": epoch,
            "best_validation_loss": best["validation_loss"], "optimizer_steps": steps,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started,
            "complete": complete, "best_path": best_path.relative_to(folder).as_posix(),
        }
        state = {**identity, "history": history, "best": best, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "report": report, "steps": steps, "stale": stale}
        write_atomic(last_path, lambda path: torch.save(state, path))
        write_csv(history_path, history)
        print(f"  {label} epoch {epoch:02d}: train {training_value:.5f}, val {validation_value:.5f}, "
              f"best {best['epoch']:02d}, {row['epoch_seconds']:.1f}s", flush=True)
        if complete:
            write_atomic(best_path, lambda path: torch.save(best, path))
            return report
    raise RuntimeError(f"Training finished without a completion checkpoint for {label}")


def validate_checkpoints(folder, reports, required, protocol_hash):
    for arm, seed in required:
        label = f"{arm}_seed{seed}"
        path = checkpoint(folder, label, "best")
        if label not in reports or not reports[label]["complete"] or not path.is_file():
            raise ValueError(f"No completed training for {label}")
        best = torch.load(path, map_location="cpu", weights_only=True)
        if best["protocol_hash"] != protocol_hash or best["epoch"] != reports[label]["best_epoch"]:
            raise ValueError(f"Selection or protocol mismatch for {label}")
    for seed in SEEDS:
        matching = {row["initial_weights"] for row in reports.values() if row["seed"] == seed}
        if len(matching) > 1:
            raise ValueError(f"Arms did not share initial values for seed {seed}")


def evaluate_arm(data, positives, folder, label, arm, seed, log_mass):
    destination = folder / "evaluation" / "by_run" / f"{label}.csv"
    if destination.is_file():
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    pending = []
    rows = []
    origin = tuple(float(data.edges[axis][0]) for axis in "XYZ")

    def worker(split, day, value):
        target = data.days[day]
        metrics = evaluate_log_mass(
            value, target.cd_xyz_m, target.cd_zyx, target.cd_event_ids, origin_xyz=origin,
        )
        return [{"arm": arm, "seed": seed, "split": split, "date": day, **row} for row in metrics]

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for split in ("validation", "evaluation"):
            for day in positives[split]:
                pending.append(pool.submit(worker, split, day, log_mass(day)))
                if len(pending) >= 3:
                    rows.extend(pending.pop(0).result())
            print(f"EVAL {label} {split}: {len(positives[split])} positive days submitted", flush=True)
        for future in pending:
            rows.extend(future.result())
    expected = 4 * sum(data.days[day].n_cd for split in ("validation", "evaluation") for day in positives[split])
    if len(rows) != expected:
        raise ValueError(f"{label} evaluation expected {expected} event/views, got {len(rows)}")
    write_csv(destination, rows)
    print(f"EVAL {label} complete in {time.perf_counter() - start:.1f}s", flush=True)
    return rows


def protocol(data, sizes, max_epochs, patience):
    return {
        "site": "shilawusu_1208",
        "status": "first_site_specific_paired_spatial_pilot",
        "source_hashes": {name: sha256(ROOT / name) for name in INCLUDED_FILES},
        "shape_zyx": list(data.shape),
        "bounds_xyz_m": [[float(data.edges[a][0]), float(data.edges[a][-1])] for a in "XYZ"],
        "voxel_cell_m": 5,
        "split_sizes": sizes,
        "counts_input": "AB/CD integer projected counts, log1p and training-history-only standardization",
        "baselines": "Direct raw AB and C+D voxel counts D-9 through D-1, uniform floor 0.0001",
        "arms": {"views": ARM_VIEWS, "lagged_advance": ["XYZ_M", "XYZ_MS"], "K47_static": ["XYZ_MS"]},
        "seeds": SEEDS,
        "initialization": "Random site-specific weights, identical within seed; no imported weights",
        "optim": {"name": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                  "effective_positive_days": EFFECTIVE_DAYS, "clip_norm": 5},
        "selection": {"split": "validation", "max_epochs": max_epochs, "patience": patience,
                      "min_delta": MIN_DELTA, "minimum_epoch": 1},
        "loss": "Event-weighted XYZ density NLL plus mean XY/XZ/YZ marginal density NLL",
        "budget_fractions": [0.05, 0.10],
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "precision": "BF16 autocast and FP32 reductions",
        "max_z_chunk": CHUNK_Z,
    }


def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The experiment requires a CUDA device with BF16 support")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = load_spatial_pilot(ROOT)
    positives, sizes = cohorts(data)
    print(json.dumps(sizes, ensure_ascii=False), flush=True)
    batch = ModelInputs(data, torch.device("cuda"))
    if args.preflight:
        smoke_preflight(data, positives, batch)
        return

    folder = OUT
    with exclusive_run(folder):
        manifest = protocol(data, sizes, MAX_EPOCHS, PATIENCE)
        protocol_hash = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        protocol_path = folder / "protocol.json"
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding="utf-8"))["sha256"] != protocol_hash:
                raise ValueError("Protocol changed since the first checkpoint")
        else:
            write_json(protocol_path, {**manifest, "sha256": protocol_hash})
            write_csv(folder / "cohort.csv", [
                {"date": day, "split": split, "n_cd": data.days[day].n_cd}
                for split, days in data.splits.items() for day in days
            ])

        runs_path = folder / "training" / "runs.json"
        reports = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else {}
        required = [(arm, seed) for seed in SEEDS for arm in ARM_VIEWS]
        if args.stage in ("train", "all"):
            for arm, seed in required:
                label = f"{arm}_seed{seed}"
                reports[label] = train_arm(batch, arm, seed, positives, folder, protocol_hash, MAX_EPOCHS, PATIENCE)
                write_json(runs_path, reports)
                write_csv(folder / "training" / "runs.csv", list(reports.values()))
        validate_checkpoints(folder, reports, required, protocol_hash)
        if args.stage in ("evaluate", "all"):
            rows = []
            for label, band in BASELINES.items():
                def baseline(day, band=band):
                    return raw_history_log_mass(data.history_zyx(day, band), shape_zyx=data.shape)
                rows.extend(evaluate_arm(data, positives, folder, label, label, "baseline", baseline))
            for arm, seed in required:
                label = f"{arm}_seed{seed}"
                weights = torch.load(checkpoint(folder, label, "best"), map_location="cpu", weights_only=True)
                model, _ = initialize(arm, seed, batch.device)
                model.load_state_dict(weights["model"])
                model.eval()
                rows.extend(evaluate_arm(
                    data, positives, folder, label, arm, seed, lambda day: batch.predict(model, arm, day)
                ))
            write_csv(folder / "evaluation" / "event_metrics.csv", rows)
            publish_report(folder, rows, reports, sizes)
            write_json(folder / "completion.json", {
                "status": "completed", "formal_training_runs": len(required),
                "optimizer_steps": sum(row["optimizer_steps"] for row in reports.values()),
                "evaluated_event_view_rows": len(rows),
                "event_denominators": {split: sizes[split]["cd_events"] for split in ("validation", "evaluation")},
                "protocol_sha256": protocol_hash,
            })


def smoke_preflight(data, positives, batch):
    day = positives["train"][-1]
    first, hash_first = initialize("XY", SEEDS[0], batch.device)
    advanced, hash_advanced = initialize("XYZ_MS", SEEDS[0], batch.device)
    if hash_first != hash_advanced:
        raise ValueError("Arms have different initial parameter values")
    started = time.perf_counter()
    loss = batch.loss(advanced, "XYZ_MS", day)
    loss.backward()
    mass = batch.predict(advanced.eval(), "XYZ_MS", day)
    total = float(np.exp(mass, dtype=np.float64).sum())
    if abs(total - 1) > 3e-5:
        raise ValueError(f"Probability normalization failed: {total}")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "day": day,
        "cd_events": data.days[day].n_cd, "init_hash_equal": True, "mass_total": total, "loss": float(loss),
        "seconds": time.perf_counter() - started, "optimizer_steps": 0,
    }), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Validate real inputs and one GPU forward/backward.")
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    run(parser.parse_args())
