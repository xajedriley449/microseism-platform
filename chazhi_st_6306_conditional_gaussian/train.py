"""Train and compare 6306 engineering-only conditional spatial fields."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from data import load_data
from evaluate import Evaluator
from model import Geometry, ResidualGrid, SpatialField
from sequence_context import make_context


HERE = Path(__file__).resolve().parent
CASE_DATE = "2023-06-09"
STATIC_ARMS = {
    "fixed_gaussian": ("fixed", False),
    "refit_gaussian": ("refit", False),
    "adaptive_gaussian": ("adaptive", False),
    "fixed_residual": ("fixed", True),
    "refit_residual": ("refit", True),
    "adaptive_residual": ("adaptive", True),
}
SEQUENCE_MODES = ("gru_mean", "gru", "tcn")


class Experiment:
    def __init__(self, device):
        self.data = load_data()
        data = self.data
        self.device = device
        self.daily = torch.as_tensor(data.mining, device=device, dtype=torch.float32)
        self.sequence = torch.as_tensor(data.sequence, device=device, dtype=torch.float32)
        if not (torch.isfinite(self.daily).all() and torch.isfinite(self.sequence).all()):
            raise ValueError("Exogenous covariates must be imputed and supply explicit availability flags")
        layer_features = data.layer_features if hasattr(data, "layer_features") else data.z_features
        self.fine = Geometry(data.edges, layer_features, device)
        self.grid = ResidualGrid(self.fine, Geometry(data.edges, layer_features, device, stride=(7, 7, 1)))
        self.event_rows = {int(day): np.flatnonzero(data.event_day == day) for day in np.unique(data.event_day)}
        self.cohorts = {split: np.array([day for day in self.event_rows if data.split[day] == split], dtype=int)
                        for split in ("train", "validation", "evaluation")}
        if (sum(len(self.event_rows[d]) for d in self.cohorts["validation"]),
                sum(len(self.event_rows[d]) for d in self.cohorts["evaluation"])) != (33, 137):
            raise ValueError("The fixed validation and evaluation C+D label cohorts changed")
        usable = np.isin(data.event_day, self.cohorts["train"]) & np.isfinite(data.face[data.event_day])
        source = data.xyz[usable].astype(float, copy=True)
        source[:, 0] -= data.face[data.event_day[usable]]
        self.base_mean, self.base_scale = source.mean(axis=0), source.std(axis=0)
        self.fit_events = int(usable.sum())
        if self.fit_events != 412:
            raise ValueError(f"Expected exactly 412 valid source events from the previous fixed Gaussian, got {self.fit_events}")
        self.cohorts["train"] = np.array([d for d in self.cohorts["train"] if np.isfinite(data.face[d])], dtype=int)
        observed_indices = np.concatenate(tuple(self.cohorts.values()))
        if not np.isfinite(data.face[observed_indices]).all():
            raise ValueError("A modeled reference day needs its causal D−2 face location")
        self.face = torch.as_tensor(data.face, device=device, dtype=torch.float32)
        self.geology_dim = layer_features.shape[1]

    def model(self, gaussian, residual, mode, seed):
        torch.manual_seed(seed)
        encoder = make_context(self.daily.shape[1], self.sequence.shape[2], mode=mode)
        return SpatialField(self.base_mean, self.base_scale, self.geology_dim, encoder, gaussian, residual).to(self.device)

    def inputs(self, days):
        index = torch.as_tensor(days, device=self.device, dtype=torch.long)
        return self.daily[index], self.sequence[index], self.face[index]

    def targets(self, days):
        target_lists = [self.data.voxel[self.event_rows[int(day)]] for day in days]
        maximum = max(map(len, target_lists))
        labels = np.zeros((len(days), maximum, 3), dtype=np.int64)
        mask = np.zeros((len(days), maximum), dtype=bool)
        for index, targets in enumerate(target_lists):
            labels[index, :len(targets)] = targets
            mask[index, :len(targets)] = True
        return torch.as_tensor(labels, device=self.device), torch.as_tensor(mask, device=self.device)

    def loss(self, model, days, regularize=False):
        return model.event_loss(self.fine, self.grid, *self.inputs(days), *self.targets(days), regularize)

    def validation_loss(self, model):
        model.eval()
        with torch.inference_mode():
            results = [self.loss(model, batch)[1].cpu().numpy() for batch in batch_days(self.cohorts["validation"])]
        return float(np.concatenate(results).mean())

    def field(self, models, day):
        daily, seq, face = self.inputs([day])
        total = models[0].exact(self.fine, self.grid, daily, seq, face)
        for model in models[1:]:
            total += model.exact(self.fine, self.grid, daily, seq, face)
        return total / len(models)

    def exact_validation(self, models):
        results = []
        for day in self.cohorts["validation"]:
            mass = self.field(models, day)
            cells = self.data.voxel[self.event_rows[day]]
            results.extend(-np.log(mass[tuple(cells.T)]))
        return float(np.mean(results))


def batch_days(days, size=8):
    return [days[index:index + size] for index in range(0, len(days), size)]


def inherit_static(model, parent):
    inherited = parent.state_dict()
    current = model.state_dict()
    for name, source in inherited.items():
        target = current[name]
        if target.shape == source.shape:
            current[name] = source.clone()
        elif target.ndim == 2 and target.shape[0] == source.shape[0] and target.shape[1] > source.shape[1]:
            target.zero_()
            target[:, :source.shape[1]].copy_(source)
        else:
            raise ValueError(f"Temporal warm start cannot map {name}: {source.shape} to {target.shape}")
    model.load_state_dict(current)


def fit(experiment, model, name, seed, max_epochs, history):
    score = experiment.validation_loss(model)
    history.append({"model": name, "seed": seed, "epoch": 0, "val_nll": score})
    if not any(parameter.requires_grad for parameter in model.parameters()):
        return 0
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in batch_days(rng.permutation(experiment.cohorts["train"])):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = experiment.loss(model, batch, regularize=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        validation = experiment.validation_loss(model)
        if not np.isfinite(validation):
            raise FloatingPointError(f"Invalid {name} validation loss at epoch {epoch}")
        history.append({"model": name, "seed": seed, "epoch": epoch, "val_nll": validation})
        if validation < score - 1e-5:
            best_epoch, score = epoch, validation
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best_state)
    return best_epoch


def train_arm(experiment, output, name, config, mode, seeds, epochs, traces, parents=None):
    models, best = [], []
    for index, seed in enumerate(seeds):
        model = experiment.model(*config, mode, seed)
        if parents is not None:
            inherit_static(model, parents[index])
            with torch.inference_mode():
                day = experiment.cohorts["validation"][0]
                parent_nll = experiment.loss(parents[index], [day])[1]
                torch.testing.assert_close(experiment.loss(model, [day])[1], parent_nll, atol=2e-6, rtol=0)
        best.append(fit(experiment, model, name, seed, epochs, traces))
        models.append(model.eval())
        torch.save({"model": model.state_dict(), "gaussian": config[0], "residual": config[1], "encoder": mode,
                    "seed": seed, "epoch": best[-1]}, output / f"{name}_seed{seed}.pt")
        pd.DataFrame(traces).to_csv(output / "training.csv", index=False)
        print(f"{name} seed {seed} | frozen epoch {best[-1]}", flush=True)
    exact = experiment.exact_validation(models)
    for model in models:
        np.testing.assert_allclose(experiment.exact_validation([model]), experiment.validation_loss(model),
                                   rtol=0, atol=3e-5)
    print(f"{name} | exact validation NLL {exact:.6f}", flush=True)
    return models, {"mode": mode, "gaussian": config[0], "residual": config[1],
                    "epochs": best, "validation_nll": exact,
                    "trainable_parameters": sum(p.numel() for p in models[0].parameters() if p.requires_grad)}


def evaluate(experiment, models, output, limit):
    scorer = Evaluator(experiment.data, output)
    example = {f"{axis}_edges": edge for axis, edge in zip("xyz", experiment.data.edges, strict=True)}
    parameters = []
    tested = 0
    for split, days in experiment.cohorts.items():
        if split == "train":
            continue
        for step, day in enumerate(days[:limit] if limit else days, 1):
            label = experiment.data.days[day]
            for name, ens in models.items():
                field = experiment.field(ens, day)
                scorer.add(name, day, field)
                if label == CASE_DATE:
                    example[f"{name}_xy"] = field.sum(axis=2).T
                    example[f"{name}_xz"] = field.sum(axis=1).T
                    example[f"{name}_yz"] = field.sum(axis=0).T
                    example["date"] = np.asarray(label)
                    example["face_x_d2"] = experiment.data.face[day]
                    example["observed_xyz"] = experiment.data.xyz[experiment.event_rows[day]]
                with torch.inference_mode():
                    inputs = experiment.inputs([day])
                    for seed_index, model in enumerate(ens):
                        _, mean, sigma, _, _ = model.parameters_for_day(*inputs)
                        parameters.append({"model": name, "seed_index": seed_index, "date": label, "split": split,
                                           "mean_x_m": mean[0, 0].item(), "mean_x_from_face_m": mean[0, 0].item() - experiment.data.face[day],
                                           "mean_y_m": mean[0, 1].item(), "mean_z_m": mean[0, 2].item(),
                                           "sd_x_m": sigma[0, 0].item(), "sd_y_m": sigma[0, 1].item(), "sd_z_m": sigma[0, 2].item()})
            tested += 1
            if step % 10 == 0:
                print(f"{split} exact field {step}/{len(days)}", flush=True)
    scorer.finish(reference="fixed_gaussian", require_complete=not bool(limit))
    pd.DataFrame(parameters).to_csv(output / "daily_gaussian_parameters.csv", index=False)
    if "date" in example:
        np.savez_compressed(output / "example_maps.npz", **example)
    return tested


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results_exact")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 137))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--temporal-epochs", type=int, default=28)
    parser.add_argument("--limit", type=int, default=0, help="Limit final scoring for a smoke run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    experiment = Experiment(args.device)
    print(f"Loaded {experiment.fit_events} train labels and {len(experiment.cohorts['evaluation'])} held-out event dates", flush=True)
    models, lock, traces = {}, {}, []
    for name, config in STATIC_ARMS.items():
        seeds = args.seeds[:1] if name == "fixed_gaussian" else args.seeds
        models[name], lock[name] = train_arm(experiment, args.output, name, config, "daily", seeds, args.epochs, traces)
    parent = min((name for name in STATIC_ARMS if STATIC_ARMS[name][1]), key=lambda name: lock[name]["validation_nll"])
    print(f"Temporal parent locked by exact validation NLL: {parent}", flush=True)
    for mode in SEQUENCE_MODES:
        if args.temporal_epochs < 0:
            break
        models[mode], lock[mode] = train_arm(experiment, args.output, mode, STATIC_ARMS[parent], mode,
                                            args.seeds, args.temporal_epochs, traces, parents=models[parent])
    metadata = {"models": lock, "seeds": args.seeds, "temporal_parent": parent,
                "declared_choice": min(lock, key=lambda name: lock[name]["validation_nll"]),
                "base_mean_x_relative_y_z": experiment.base_mean.tolist(), "base_sd_xyz": experiment.base_scale.tolist(),
                "training_events_with_front": experiment.fit_events, "geometry": "35 m XY residual knots with bilinear interpolation in multiplier space and all original Z bins; normalization exactly matches the fine scoring grid within FP32 precision",
                "clock": "latest observation D-2; only archived mining and static covariates are passed at inference",
                "covariate_source": experiment.data.source_info,
                "cohort_strict": {tag: {"positive_days": len(days), "events": sum(len(experiment.event_rows[d]) for d in days)}
                                  for tag, days in experiment.cohorts.items()},
                "heldout_note": "Same-face historical development replay, dates previously seen in prior experiments"}
    (args.output / "validation_lock.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    evaluate(experiment, models, args.output, args.limit)


if __name__ == "__main__":
    main()
