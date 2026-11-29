"""Fit and score a catalogue-only ConvGRU reference on one chronological split."""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
GRID = (30, 23, 7)
CELL_VOLUME = 100**3
BUDGETS = (("1", 0.01), ("2p5", 0.025), ("5", 0.05))
SETTINGS = {"seeds": [42, 43, 44], "hidden": 10, "features_per_view": 6,
            "channels": 4, "history_days": 9, "epochs": 35, "patience": 7,
            "batch": 12, "learning_rate": 0.002, "weight_decay": 0.01,
            "min_delta": 1e-6, "grad_clip": 5.0, "uniform_mass_fraction": 0.0001}


class ConvGRU(nn.Module):
    """A 3-by-3 gated recurrent unit on one 2D projection of the event grid."""

    def __init__(self, input_channels, hidden):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(input_channels + hidden, 2 * hidden, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden, hidden, 3, padding=1)

    def forward(self, history):
        state = history.new_zeros(history.shape[0], self.hidden, *history.shape[-2:])
        for step in history.unbind(dim=1):
            reset, update = torch.sigmoid(self.gates(torch.cat((step, state), dim=1))).chunk(2, dim=1)
            candidate = torch.tanh(self.candidate(torch.cat((step, reset * state), dim=1)))
            state = state.lerp(candidate, update)
        return state


class TriView(nn.Module):
    """Independently encode XY, XZ and YZ, then fuse at each voxel in XYZ."""

    def __init__(self, grid=GRID):
        super().__init__()
        self.grid = grid
        hidden = SETTINGS["hidden"]
        channels = SETTINGS["channels"]
        features = SETTINGS["features_per_view"]
        self.views = nn.ModuleList(nn.Sequential(ConvGRU(channels, hidden),
                                  nn.Conv2d(hidden, features, 3, padding=1), nn.GELU())
                                  for _ in range(3))
        coords = torch.stack(torch.meshgrid(*(torch.linspace(-1, 1, n) for n in grid), indexing="ij"))
        self.register_buffer("coords", coords.unsqueeze(0))
        self.decoder = nn.Sequential(nn.Conv3d(3 * features + 3, 24, 1), nn.GELU(),
                                     nn.Conv3d(24, 12, 1), nn.GELU(), nn.Conv3d(12, 1, 1))

    def forward(self, views):
        xy, xz, yz = (encoder(data) for encoder, data in zip(self.views, views, strict=True))
        batch = xy.shape[0]
        features = torch.cat((xy.unsqueeze(-1).expand(-1, -1, *self.grid),
                              xz.unsqueeze(-2).expand(-1, -1, *self.grid),
                              yz.unsqueeze(-3).expand(-1, -1, *self.grid),
                              self.coords.expand(batch, -1, -1, -1, -1)), dim=1)
        mass = torch.softmax(self.decoder(features).flatten(1), dim=1)
        alpha = SETTINGS["uniform_mass_fraction"]
        return ((1 - alpha) * mass + alpha / mass.shape[1]).reshape(batch, *self.grid)


@dataclass
class Cohort:
    date: np.ndarray
    split: np.ndarray
    views: tuple
    counts: np.ndarray


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def projections(history):
    return tuple(np.ascontiguousarray(np.log1p(history.sum(axis=axis, dtype=np.float32)) / 3)
                 for axis in (-1, -2, -3))


def load_data(path, development):
    with np.load(path, allow_pickle=False) as data:
        date = np.array(data["dates" if "dates" in data else "date"]).astype(str)
        labels = "cohort" if "cohort" in data else "split"
        split = np.array(data[labels]).astype(str) if labels in data else np.repeat("test", len(date))
        history = data["history"]
        counts = data["targets"]
    if not len(date) or np.any(date[1:] <= date[:-1]) or np.any(date.astype("datetime64[D]").astype(str) != date):
        raise ValueError(f"Expected nonempty, ordered unique ISO dates in {path}")
    if history.shape != (len(date), SETTINGS["history_days"], SETTINGS["channels"], *GRID):
        raise ValueError(f"Unexpected history shape {history.shape} in {path}")
    if counts.shape != (len(date), *GRID) or split.shape != date.shape:
        raise ValueError(f"Unexpected label shapes in {path}")
    if set(split) != ({"train", "validation"} if development else {"test"}):
        raise ValueError(f"Unexpected date splits {set(split)} in {path}")
    if development and max(date[split == "train"]) >= min(date[split == "validation"]):
        raise ValueError("Training must be earlier than validation")
    if not np.isfinite(history).all() or np.min(history) < 0 or not np.isfinite(counts).all():
        raise ValueError(f"Nonfinite or negative input counts in {path}")
    if np.any(history != np.rint(history)) or np.any(counts != np.rint(counts)) or np.min(counts) < 0:
        raise ValueError(f"History and target values must be integer event counts in {path}")
    return Cohort(date, split, projections(history), counts)


def tensor_data(data, device):
    return tuple(torch.as_tensor(view, device=device) for view in data.views), torch.as_tensor(
        data.counts, dtype=torch.float32, device=device)


@torch.inference_mode()
def prediction(model, views, dates):
    model.eval()
    return np.concatenate([model(tuple(view[batch] for view in views)).cpu().numpy()
                           for batch in dates.split(SETTINGS["batch"])])


def loss_np(mass, counts):
    if counts.sum() <= 0:
        raise ValueError("A scoring cohort has no positive events")
    return float(-np.sum(counts * np.log(mass), dtype=np.float64) / counts.sum())


def fit_seed(data, device, seed, output):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    views, targets = tensor_data(data, device)
    has_events = data.counts.reshape(len(data.date), -1).sum(axis=1) > 0
    train = np.flatnonzero((data.split == "train") & has_events)
    validation = np.flatnonzero((data.split == "validation") & has_events)
    if not len(train) or not len(validation):
        raise ValueError("Both development cohorts must contain qualifying events")
    validation_t = torch.as_tensor(validation, device=device)
    weight = float(data.counts[train].sum() / len(train))
    model = TriView().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"],
                                  weight_decay=SETTINGS["weight_decay"])
    best, best_epoch, progress = float("inf"), 0, []
    path = output / f"seed_{seed}.pt"
    start = time.perf_counter()
    for epoch in range(SETTINGS["epochs"] + 1):
        train_nll = None
        if epoch:
            model.train()
            loss_sum = 0.0
            permutation = torch.as_tensor(rng.permutation(train), device=device)
            for batch in permutation.split(SETTINGS["batch"]):
                optimizer.zero_grad(set_to_none=True)
                mass = model(tuple(view[batch] for view in views))
                loss = -(torch.log(mass) * targets[batch]).sum()
                (loss / (weight * len(batch))).backward()
                nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["grad_clip"])
                optimizer.step()
                loss_sum += loss.item()
            train_nll = loss_sum / (weight * len(train))
        valid_nll = loss_np(prediction(model, views, validation_t), data.counts[validation])
        progress.append({"seed": seed, "epoch": epoch, "train_mass_nll": train_nll,
                         "validation_mass_nll": valid_nll})
        if valid_nll < best - SETTINGS["min_delta"]:
            best, best_epoch = valid_nll, epoch
            torch.save(model.state_dict(), path)
        if epoch - best_epoch >= SETTINGS["patience"]:
            break
    elapsed = time.perf_counter() - start
    print(f"seed {seed} done in {elapsed:.2f}s, epoch {best_epoch}, validation NLL {best:.6f}", flush=True)
    return {"seed": seed, "checkpoint": path.name, "sha256": sha(path), "best_epoch": best_epoch,
            "validation_mass_nll": best, "seconds": elapsed,
            "parameters": sum(p.numel() for p in model.parameters())}, progress


def frozen_ensemble(data, indices, device, output, seed_rows):
    views, _ = tensor_data(data, device)
    selection = torch.as_tensor(indices, device=device)
    ensemble = np.zeros((len(indices), *GRID), dtype=np.float64)
    for record in seed_rows:
        path = output / record["checkpoint"]
        if sha(path) != record["sha256"]:
            raise ValueError(f"Changed frozen checkpoint {path}")
        model = TriView().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        ensemble += prediction(model, views, selection) / len(seed_rows)
    if np.any(ensemble <= 0) or not np.allclose(ensemble.sum(axis=(1, 2, 3)), 1, atol=1e-6):
        raise ValueError("Invalid ensemble grid mass")
    return ensemble.astype(np.float32)


def day_scores(dates, split, counts, mass):
    rows = []
    for date, target, p in zip(dates, counts, mass, strict=True):
        n = int(target.sum())
        loss = float(-np.sum(target * np.log(p), dtype=np.float64))
        ranked = np.argsort(-p.ravel(), kind="stable")
        row = {"date": date, "cohort": split, "n_events": n, "mass_nll_sum": loss,
               "density_nll_sum": loss + n * float(np.log(CELL_VOLUME))}
        for label, budget in BUDGETS:
            capacity = int(budget * ranked.size)
            row[f"hit_{label}"] = int(target.ravel()[ranked[:capacity]].sum())
            row[f"actual_budget_{label}"] = capacity / ranked.size
        rows.append(row)
    return rows


def fit(data_dir, output, device):
    data_path = data_dir / "development.npz"
    frozen_path = output / "frozen.json"
    if frozen_path.exists():
        raise ValueError(f"A frozen experiment exists at {frozen_path}")
    protocol = {"set_before_fit": True, "settings": SETTINGS, "grid": GRID,
                "cell_volume_m3": CELL_VOLUME, "fixed_volume_budgets": BUDGETS,
                "design": "Four-band catalogue inputs, three independent ConvGRUs, pointwise XYZ decoder",
                "normalization": "Per-view log1p(projected counts)/3 and global conditional mass softmax",
                "stage_selection": "Earliest validation-minimizing checkpoint for each seed; equal mass ensemble",
                "development_file": str(data_path), "development_sha256": sha(data_path),
                "script_sha256": sha(Path(__file__)), "device": str(device)}
    json_file(output / "protocol.json", protocol)
    data = load_data(data_path, development=True)
    checkpoints, curves = [], []
    for seed in SETTINGS["seeds"]:
        summary, curve = fit_seed(data, device, seed, output)
        checkpoints.append(summary)
        curves.extend(curve)
    validation = np.flatnonzero(data.split == "validation")
    ensemble = frozen_ensemble(data, validation, device, output, checkpoints)
    np.savez_compressed(output / "validation_fields.npz", dates=data.date[validation], triview=ensemble)
    write_rows(output / "fit_curve.csv", curves)
    write_rows(output / "validation_daily.csv", day_scores(data.date[validation], "validation",
                                                           data.counts[validation], ensemble))
    json_file(frozen_path, {"protocol_sha256": sha(output / "protocol.json"), "checkpoints": checkpoints,
                            "validation_fields_sha256": sha(output / "validation_fields.npz"),
                            "last_validation_date": max(data.date[validation]),
                            "validation_ensemble_mass_nll": loss_np(ensemble, data.counts[validation])})


def score(data_dir, output, device):
    frozen = json.loads((output / "frozen.json").read_text())
    protocol_file = output / "protocol.json"
    if sha(protocol_file) != frozen["protocol_sha256"]:
        raise ValueError("Changed frozen validation protocol")
    protocol = json.loads(protocol_file.read_text())
    if sha(Path(__file__)) != protocol["script_sha256"] or sha(data_dir / "development.npz") != protocol["development_sha256"]:
        raise ValueError("Training program or development data changed after validation")
    validation_path = output / "validation_fields.npz"
    if sha(validation_path) != frozen["validation_fields_sha256"]:
        raise ValueError("Changed frozen validation probability fields")
    for record in frozen["checkpoints"]:
        if sha(output / record["checkpoint"]) != record["sha256"]:
            raise ValueError("Changed frozen checkpoint")
    test_path = data_dir / "test.npz"
    test = load_data(test_path, development=False)
    if min(test.date) <= frozen["last_validation_date"]:
        raise ValueError("Test overlaps development dates")
    ensemble = frozen_ensemble(test, np.arange(len(test.date)), device, output, frozen["checkpoints"])
    with np.load(validation_path, allow_pickle=False) as valid:
        np.savez_compressed(output / "neural_fields.npz", dates=np.concatenate((valid["dates"], test.date)),
                            triview=np.concatenate((valid["triview"], ensemble)))
    write_rows(output / "test_daily.csv", day_scores(test.date, "test", test.counts, ensemble))
    nll = loss_np(ensemble, test.counts)
    result = {"test_sha256": sha(test_path), "frozen_sha256": sha(output / "frozen.json"),
              "dates": len(test.date), "first_day": min(test.date), "last_day": max(test.date),
              "test_events": int(test.counts.sum()), "test_mass_nll": nll,
              "test_density_nll_per_event": nll + float(np.log(CELL_VOLUME)),
              "probability_fields_sha256": sha(output / "neural_fields.npz")}
    json_file(output / "test_summary.json", result)
    print(result, flush=True)


def self_test(device):
    raw = np.zeros((2, SETTINGS["history_days"], 4, *GRID), dtype=np.float32)
    raw[0, -1, -1, 7, 4, 2] = 5
    views = tuple(torch.as_tensor(v, device=device) for v in projections(raw))
    torch.manual_seed(42)
    model = TriView().to(device)
    mass = model(views)
    assert mass.shape == (2, *GRID)
    assert torch.allclose(mass.sum((1, 2, 3)), torch.ones(2, device=device))
    loss = -torch.log(mass[:, 7, 4, 2]).mean()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    uniform = np.full((2, *GRID), 1 / np.prod(GRID))
    counts = np.zeros(uniform.shape, dtype=int)
    counts[0, 0, 0, 0] = 3
    checked = day_scores(["2026-01-01", "2026-01-02"], "test", counts, uniform)
    assert checked[0]["hit_1"] == 3 and checked[1]["n_events"] == 0
    assert np.isclose(loss_np(uniform, counts), np.log(np.prod(GRID)))
    print(f"TriView forward, deterministic scoring and gradients passed on {device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("self-test", "fit", "score"))
    parser.add_argument("--data-dir", type=Path, default=HERE.parent)
    parser.add_argument("--output-dir", type=Path, default=HERE / "episode_2013")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if args.stage == "self-test":
        self_test(device)
        return
    output = args.output_dir.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError(f"Neural artifacts must stay under {HERE}")
    output.mkdir(parents=True, exist_ok=True)
    runner = fit if args.stage == "fit" else score
    runner(args.data_dir.resolve(), output, device)


if __name__ == "__main__":
    main()
