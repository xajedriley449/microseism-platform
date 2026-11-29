"""Matched three-view environment and two-view controls, trained on the new6 catalog."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch import nn

from migrated_runtime import MigratedTriViewModel, context, one_batch, source_paths, static
from triview_joint_field import JointFieldDecoder, event_loss_terms, shared_initial_decoders
from vertical_projection_baseline import VerticalProjectionModel
from xy_clean_legacy_protocol import XYModel, restore_rng, rng_state, state_from_old_grid, valid_days

TASK = "new6_t_gap_ablation_v1"
OUT = ROOT / "results" / TASK / "training"
CK = OUT / "checkpoints"
SEEDS = (42, 43, 44)
ACTIVE = {
    "T": (True, True, True),
    "T_no_mining": (True, True, True),
    "T_no_strat": (True, True, True),
    "D_xy_xz": (True, True, False),
    "D_xy_yz": (True, False, True),
    "D_xz_yz": (False, True, True),
}
ARMS = tuple(ACTIVE)
VIEWS = ("xy", "xz", "yz")
EXPECTED = {"train": (164, 515), "validation": (29, 36), "evaluation": (107, 139)}
MIN_DELTA = 1e-7
CHUNK_Z = 5
MAX_EPOCHS = 50
FROZEN_EPOCHS = 3
PATIENCE = 8
EFFECTIVE_DAYS = 8


class GapDecoder(JointFieldDecoder):
    def __init__(self, active):
        super().__init__("T")
        self.active_views = active

    @property
    def active(self):
        return self.active_views


class GapModel(nn.Module):
    features = MigratedTriViewModel.features

    def __init__(self, arm, seed):
        super().__init__()
        self.arm = arm
        self.decoder = GapDecoder(ACTIVE[arm])
        self.decoder.load_state_dict(shared_initial_decoders(seed)["T"].state_dict())
        self.views = nn.ModuleDict()
        for enabled, view, path in zip(ACTIVE[arm], VIEWS, source_paths(seed)):
            if not enabled:
                continue
            state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
            encoder = XYModel(True) if view == "xy" else VerticalProjectionModel()
            if view == "xy" and seed == 42:
                state = state_from_old_grid(state, True)
            encoder.load_state_dict(state)
            self.views[view] = encoder

    def freeze_backbones(self, frozen):
        self.views.requires_grad_(not frozen)

    def forward(self, batch, static_values, chunk=CHUNK_Z, use_checkpoint=False):
        if self.arm == "T_no_mining":
            batch = {view: (history, torch.zeros_like(mining)) for view, (history, mining) in batch.items()}
        if self.arm == "T_no_strat":
            strat, xyz, log_volume = static_values
            static_values = (torch.zeros_like(strat), xyz, log_volume)
        return self.decoder.log_mass(self.features(batch), *static_values, chunk, use_checkpoint)


def build_model(arm, seed, device):
    return GapModel(arm, seed).to(device)


def prediction_inputs(ctx, arm, day, device):
    """Return original features; the model itself applies the arm's fixed mask."""
    static_cache = ctx.setdefault("_gap_static", {})
    device_key = str(device)
    if device_key not in static_cache:
        static_cache[device_key] = static(ctx, device)
    return one_batch(ctx, int(day), ACTIVE[arm], device), static_cache[device_key]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def atomic_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def input_hashes():
    paths = [
        ROOT / "data/source/events_local.csv",
        ROOT / "config/domain.json",
        ROOT / "data/reference/production_daily.csv",
        ROOT / "data/reference/production_reports_raw.csv",
        ROOT / "data/reference/mining_positions_calibrated.csv",
        ROOT / "stratified_count_reconstruction/profile_excerpt.csv",
        ROOT / "results/xy_plan_conditioned_v1/protocol.json",
        ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv",
        ROOT / "imported_results/triview_joint_field_v1/source_manifest.csv",
        ROOT / "imported_results/triview_joint_field_v1/initialization_manifest.csv",
        *[(ROOT / "src" / name) for name in (
            "migrated_runtime.py", "triview_joint_field.py", "xy_clean_legacy_protocol.py",
            "vertical_projection_baseline.py", "vertical_mining_ablation.py", "mining_features.py",
        )],
        Path(__file__).resolve(),
        *(path for seed in SEEDS for path in source_paths(seed)),
    ]
    return {relative(path): sha(path) for path in paths}


def protocol(hashes):
    return {
        "task_id": TASK,
        "arms": {arm: {"active_views": [v for v, on in zip(VIEWS, ACTIVE[arm]) if on],
                       "zero_mining": arm == "T_no_mining", "zero_stratigraphy": arm == "T_no_strat"}
                 for arm in ARMS},
        "seeds": list(SEEDS),
        "device": {"name": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda},
        "history": "D-9 through D-1 daily raw AB/CD count frames, legacy normalization",
        "domain_shape_zyx": [75, 107, 304],
        "split_days_events": EXPECTED,
        "loss": "event-weighted XYZ density NLL + mean event-weighted XY, XZ, YZ density NLL",
        "selection": {
            "split": "validation",
            "criterion": "same composite event-density NLL as training",
            "include_epoch_zero": True,
            "min_delta": MIN_DELTA,
            "early_stop_patience_after_unfreeze": PATIENCE,
        },
        "training": {
            "optimizer": "AdamW", "decoder_lr": 0.001, "encoder_lr": 0.0001, "weight_decay": 0.0001,
            "effective_days": EFFECTIVE_DAYS, "micro_days": 1, "freeze_epochs": FROZEN_EPOCHS,
            "max_epochs": MAX_EPOCHS, "amp": "fp16", "clip_norm": 5.0, "chunk_z": CHUNK_Z,
            "activation_checkpointing": True, "shuffle": "numpy.default_rng(seed + epoch)",
        },
        "scope": "existing chronological holdout reassessed; exploratory, not independent confirmation",
        "input_sha256": hashes,
    }


def targets(ctx, device):
    catalog, grid = ctx["xy"], ctx["geo"]
    ids, event_counts, event_tensors, keys = {}, {}, {}, set()
    assert grid.shape == (75, 107, 304) and math.isclose(float(grid.dz[-1]), 0.93, abs_tol=1e-5)
    for split, (expected_days, expected_events) in EXPECTED.items():
        ids[split] = valid_days(catalog, split)
        assert len(ids[split]) == expected_days
        for day in ids[split]:
            rows = []
            assert day >= 9
            for energy, iy, ix, source_row, x, y, z, _, event_id in catalog.events[day]:
                if energy < 2:
                    continue
                iz = min(grid.shape[0] - 1, int(np.searchsorted(grid.z_edges, z, side="right") - 1))
                assert grid.x_edges[ix] <= x <= grid.x_edges[ix + 1]
                assert grid.y_edges[iy] <= y <= grid.y_edges[iy + 1]
                assert grid.z_edges[iz] <= z <= grid.z_edges[iz + 1]
                rows.append((0, iz, iy, ix, 1))
                if split != "train":
                    keys.add((split, str(catalog.days[day]), str(source_row), event_id, energy, iz, iy, ix))
            event_counts[day] = len(rows)
            if split != "evaluation":
                event_tensors[day] = torch.tensor(rows, dtype=torch.float32, device=device)
        assert sum(event_counts[day] for day in ids[split]) == expected_events

    ref_path = ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
    with ref_path.open(encoding="utf-8-sig", newline="") as handle:
        reference = {
            (r["split"], r["date"], r["source_row"], r["event_id"],
             int(r["energy_band"]), int(r["iz"]), int(r["iy"]), int(r["ix"]))
            for r in csv.DictReader(handle)
        }
    assert len(reference) == len(keys) == 175 and reference == keys
    return ids, event_counts, event_tensors


def validation_nll(model, ctx, days, event_tensors, device):
    model.eval()
    numerator = 0.0
    event_count = 0
    with torch.inference_mode():
        for day in days:
            batch, static_values = prediction_inputs(ctx, model.arm, day, device)
            with torch.autocast("cuda", dtype=torch.float16):
                log_mass = model(batch, static_values)
            target = event_tensors[day]
            loss, _ = event_loss_terms(log_mass, target, ctx["geo"])
            numerator += float(loss)
            event_count += len(target)
    result = numerator / event_count
    if event_count != EXPECTED["validation"][1] or not math.isfinite(result):
        raise ValueError("Validation criterion has invalid denominator or non-finite value")
    return result


def selected_row(history):
    assert [row["epoch"] for row in history] == list(range(len(history)))
    best = history[0]
    for row in history[1:]:
        assert math.isfinite(row["validation_nll"])
        if row["validation_nll"] < best["validation_nll"] - MIN_DELTA:
            best = row
    return best


def preflight(ctx, device, day, event_tensors):
    imported = ROOT / "imported_results/triview_joint_field_v1"
    with (imported / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        parent_sha = {(int(r["seed"]), r["view"]): r["sha256"] for r in csv.DictReader(handle)}
    with (imported / "initialization_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        initial_sha = {int(r["seed"]): r["initial_state_sha256"] for r in csv.DictReader(handle)}

    initialization = []
    for seed in SEEDS:
        assert all(sha(p) == parent_sha[seed, view] for view, p in zip(VIEWS, source_paths(seed)))
        reference = build_model("T", seed, "cpu")
        decoder_hash = state_hash(reference.decoder.state_dict())
        assert decoder_hash == initial_sha[seed]
        for arm in ARMS:
            model = build_model(arm, seed, "cpu")
            assert state_hash(model.decoder.state_dict()) == decoder_hash
            count = sum(p.numel() for p in model.parameters())
            assert all(state_hash(m.state_dict()) == state_hash(reference.views[v].state_dict())
                       for v, m in model.views.items())
            if arm.startswith("T"):
                assert count == sum(p.numel() for p in reference.parameters())
            initialization.append({"arm": arm, "seed": seed, "decoder_sha256": decoder_hash,
                                   "active_decoder_parameters": model.decoder.active_parameters(),
                                   "nominal_model_parameters": count})
    atomic_csv(OUT / "initialization_manifest.csv", initialization)

    model = build_model("T", 42, device)
    model.train()
    model.freeze_backbones(True)
    batch, static_values = prediction_inputs(ctx, "T", day, device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        log_mass = model(batch, static_values, use_checkpoint=True)
        loss, _ = event_loss_terms(log_mass, event_tensors[day], ctx["geo"])
    loss.backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert bool(torch.isfinite(log_mass).all()) and abs(float(log_mass.detach().exp().sum()) - 1.0) < 2e-5
    assert any(p.grad is not None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.views.parameters())
    del log_mass, loss

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for arm in ARMS:
            model = build_model(arm, 42, device).eval()
            inputs, features = prediction_inputs(ctx, arm, day, device)
            assert list(inputs) == [view for on, view in zip(ACTIVE[arm], VIEWS) if on]
            prediction = model(inputs, features)
            assert bool(torch.isfinite(prediction).all()) and abs(float(prediction.exp().sum()) - 1.0) < 2e-5
            if arm == "T_no_mining":
                altered = {view: (history, mining + 1) for view, (history, mining) in inputs.items()}
                assert torch.equal(prediction, model(altered, features))
            if arm == "T_no_strat":
                altered = (features[0] + 1, *features[1:])
                assert torch.equal(prediction, model(inputs, altered))
        original = MigratedTriViewModel("T", 42, device)
        comparable = build_model("T", 42, device).eval()
        comparable.load_state_dict(original.state_dict())
        old = original(batch, static_values, CHUNK_Z)
        new = comparable(batch, static_values, CHUNK_Z)
        assert torch.equal(old, new)

    return {"status": "passed", "same_parent_initialization": True, "deterministic_feature_masks": True,
            "original_checkpoint_inference_bitwise_equal": True, "canonical_event_keys_equal": 175,
            "seconds_one_day_frozen_forward_backward": seconds,
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}


def selected_checkpoint(model, row, identity):
    return {**identity, "epoch": row["epoch"], "validation_nll": row["validation_nll"],
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}


def ensure_selected(best_path, history, run, identity):
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    assert all(best[k] == value for k, value in identity.items())
    winner = selected_row(history)
    assert best["epoch"] == winner["epoch"] == run["best_epoch"]
    assert best["validation_nll"] == winner["validation_nll"] == run["validation_nll"]


def train(arm, seed, ctx, device, ids, event_counts, event_tensors, protocol_hash):
    key = f"{arm}_seed{seed}"
    best_path, last_path = CK / f"{key}_best.pt", CK / f"{key}_last.pt"
    identity = {"task_id": TASK, "arm": arm, "seed": seed, "protocol_hash": protocol_hash}
    resume = torch.load(last_path, map_location="cpu", weights_only=False) if last_path.exists() else None
    if resume:
        assert all(resume[k] == v for k, v in identity.items())
        if resume["complete"]:
            if not best_path.exists():
                atomic_torch(best_path, resume["best_checkpoint"])
            ensure_selected(best_path, resume["history"], resume["report"], identity)
            return resume["report"]

    model = build_model(arm, seed, device)
    optimizer = torch.optim.AdamW([{"params": model.decoder.parameters(), "lr": 1e-3},
                                   {"params": model.views.parameters(), "lr": 1e-4}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    steps = skips = stale = 0
    elapsed_before = 0.0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        restore_rng(resume["rng"])
        history, steps, skips, stale = (resume[k] for k in ("history", "steps", "amp_skips", "stale"))
        elapsed_before = resume["report"]["elapsed_seconds"]
        best_checkpoint = resume["best_checkpoint"]
    else:
        validation = validation_nll(model, ctx, ids["validation"], event_tensors, device)
        history = [{"epoch": 0, "train_nll": "NA", "validation_nll": validation,
                    "optimizer_steps": 0, "frozen": True}]
        best_checkpoint = selected_checkpoint(model, history[0], identity)
    chosen = selected_row(history)
    started = time.perf_counter()

    for epoch in range(len(history), MAX_EPOCHS + 1):
        frozen = epoch <= FROZEN_EPOCHS
        model.train()
        model.freeze_backbones(frozen)
        ordered = np.random.default_rng(seed + epoch).permutation(ids["train"])
        numerator = 0.0
        for offset in range(0, len(ordered), EFFECTIVE_DAYS):
            group = ordered[offset:offset + EFFECTIVE_DAYS]
            denominator = sum(event_counts[day] for day in group)
            optimizer.zero_grad(set_to_none=True)
            prev_scale = scaler.get_scale()
            for day in group:
                batch, static_values = prediction_inputs(ctx, arm, day, device)
                with torch.autocast("cuda", dtype=torch.float16):
                    log_mass = model(batch, static_values, use_checkpoint=True)
                    loss, _ = event_loss_terms(log_mass, event_tensors[day], ctx["geo"])
                    normalized = loss / denominator
                scaler.scale(normalized).backward()
                numerator += float(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            skipped = int(scaler.get_scale() < prev_scale)
            skips += skipped
            steps += 1 - skipped

        value = validation_nll(model, ctx, ids["validation"], event_tensors, device)
        row = {"epoch": epoch, "train_nll": numerator / EXPECTED["train"][1], "validation_nll": value,
               "optimizer_steps": steps, "frozen": frozen}
        if not math.isfinite(row["train_nll"]):
            raise ValueError(f"Non-finite training loss for {key} epoch {epoch}")
        history.append(row)
        if value < chosen["validation_nll"] - MIN_DELTA:
            chosen = row
            stale = 0
            best_checkpoint = selected_checkpoint(model, row, identity)
        elif not frozen:
            stale += 1
        complete = stale >= PATIENCE or epoch == MAX_EPOCHS
        report = {
            "arm": arm, "seed": seed, "best_epoch": chosen["epoch"], "last_epoch": epoch,
            "validation_nll": chosen["validation_nll"], "optimizer_steps": steps, "amp_skips": skips,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started, "complete": complete,
            "best_path": relative(best_path),
        }
        assert best_checkpoint["epoch"] == selected_row(history)["epoch"] == report["best_epoch"]
        atomic_csv(OUT / "histories" / f"{key}.csv", history)
        if complete:
            atomic_torch(best_path, best_checkpoint)
            ensure_selected(best_path, history, report, identity)
        atomic_torch(last_path, {**identity, "complete": complete, "history": history, "report": report,
                                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "scaler": scaler.state_dict(), "rng": rng_state(),
                                 "steps": steps, "amp_skips": skips, "stale": stale,
                                 "best_checkpoint": best_checkpoint})
        print(json.dumps({"stage": "training", **report, "current_validation_nll": value}), flush=True)
        if complete:
            return report
    raise AssertionError(f"No completion record for {key}")


@contextmanager
def single_writer():
    import msvcrt

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("A matched T training writer is already running") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the 18 fixed formal arms after preflight")
    args = parser.parse_args()
    if Path(sys.prefix).name.lower() != "env2":
        raise RuntimeError("Use the env2 interpreter for this experiment")
    if not torch.cuda.is_available() or "4080 SUPER" not in torch.cuda.get_device_name():
        raise RuntimeError("This experiment requires the local NVIDIA RTX 4080 SUPER")
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    with single_writer():
        hashes = input_hashes()
        spec = protocol(hashes)
        spec_path = OUT / "protocol.json"
        if spec_path.exists():
            expected = json.loads(json.dumps(spec))
            if json.loads(spec_path.read_text(encoding="utf-8")) != expected:
                raise RuntimeError("Existing run protocol differs; preserve the original run directory")
        else:
            atomic_json(spec_path, spec)
        protocol_hash = sha(spec_path)
        print(json.dumps({"stage": "loading_context", "protocol_hash": protocol_hash}), flush=True)
        ctx = context()
        ids, event_counts, event_tensors = targets(ctx, device)
        checks = preflight(ctx, device, ids["validation"][0], event_tensors)
        atomic_json(OUT / "preflight.json", {**checks, "protocol_hash": protocol_hash})
        print(json.dumps({"stage": "preflight", **checks}), flush=True)
        if not args.run:
            return
        reports = []
        for arm in ARMS:
            for seed in SEEDS:
                reports.append(train(arm, seed, ctx, device, ids, event_counts, event_tensors, protocol_hash))
                atomic_csv(OUT / "runs.csv", reports)
        assert all(report["complete"] for report in reports) and len(reports) == len(ARMS) * len(SEEDS)
        assert input_hashes() == hashes
        atomic_json(OUT / "completion.json", {
            "task_id": TASK, "status": "complete", "formal_runs": len(reports),
            "protocol_hash": protocol_hash, "source_hashes_unchanged": True,
            "validation_selection_verified": True,
        })
        print(json.dumps({"stage": "complete", "formal_runs": len(reports)}), flush=True)


if __name__ == "__main__":
    main()
