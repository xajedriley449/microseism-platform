"""Compare temporal encoders in the same 6306 three-view D−2 / 100 J model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_new6_strict_d2_spatial as strict
import run_new6_strict_d2_threshold_100j as cut
from migrated_runtime import static
from vertical_projection_baseline import domain_edges


OUT = strict.ROOT / "results/d2_encoder_ablation"
METHODS = ("convgru", "ema", "tcn")
SEEDS = strict.SEEDS
VIEWS = strict.VIEWS
EMA_HALF_LIFE = 3.0


class EmaHistory(nn.Module):
    def __init__(self, stem):
        super().__init__()
        self.stem = stem
        weights = torch.exp2(torch.arange(-8, 1, dtype=torch.float32) / EMA_HALF_LIFE)
        self.register_buffer("weights", weights / weights.sum())

    def forward(self, sequence):
        features = F.silu(self.stem(sequence.flatten(0, 1))).unflatten(0, sequence.shape[:2])
        return (features * self.weights.to(features)[None, :, None, None, None]).sum(1)


class TemporalConvHistory(nn.Module):
    def __init__(self, stem):
        super().__init__()
        self.stem = stem
        # The first layer spans three adjacent days. The second spans three
        # groups, so its sole output can use every one of the nine input days.
        self.local = nn.Conv3d(8, 8, 3, padding=(0, 1, 1))
        self.window = nn.Conv3d(8, 8, 3, padding=(0, 1, 1), dilation=(3, 1, 1))

    def forward(self, sequence):
        features = F.silu(self.stem(sequence.flatten(0, 1))).unflatten(0, sequence.shape[:2])
        return self.window(F.silu(self.local(features.transpose(1, 2)))).squeeze(2)


class EncoderModel(strict.SpatialModel):
    def __init__(self, name, seed):
        super().__init__("three_view", seed)
        if name not in METHODS:
            raise ValueError(name)
        if name == "convgru":
            return
        history = EmaHistory if name == "ema" else TemporalConvHistory
        with torch.random.fork_rng(devices=[]):
            for index, view in enumerate(VIEWS):
                torch.manual_seed(seed * 100 + index)
                self.views[view].history = history(self.views[view].history.stem)


def make_context():
    catalogue = strict.read_csv(strict.EVENTS)
    _, *edges = domain_edges()
    weak = list(cut.rows_with_indices([
        row for row in catalogue if 0 < float(row["energy_j"]) < cut.MIN_ENERGY_J
    ], edges[::-1]))
    assert len(weak) == 107 and len({row["event_id"] for row, _, _ in weak}) == 107
    load_xy = strict.load_history_data
    load_projection = strict.load_projection_data

    def filtered_xy():
        return cut.without_weak_counts(load_xy(), weak, cut.VIEW_AXES["xy"])

    def filtered_projection(view):
        return cut.without_weak_counts(load_projection(view), weak, cut.VIEW_AXES[view.lower()])

    with patch.object(strict, "load_history_data", filtered_xy):
        with patch.object(strict, "load_projection_data", filtered_projection):
            context, metadata = strict.make_context()
    reference = json.loads((cut.OUT / "protocol.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(metadata)) == {
        key: value for key, value in reference["training_setup"].items() if key != "history_cut"
    }
    return context, reference["training_setup"]


def checkpoint_path(name, seed):
    if name == "convgru":
        return cut.OUT / "checkpoints" / f"three_view_seed{seed}.pt"
    return OUT / "checkpoints" / f"{name}_seed{seed}.pt"


def load_ensemble(name, device):
    protocol = (cut.OUT if name == "convgru" else OUT) / "protocol.json"
    protocol_hash = strict.sha(protocol)
    models = []
    for seed in SEEDS:
        model = EncoderModel(name, seed)
        checkpoint = torch.load(checkpoint_path(name, seed), map_location="cpu", weights_only=True)
        assert checkpoint["protocol_sha256"] == protocol_hash
        model.load_state_dict(checkpoint["model"])
        models.append(model.to(device).eval())
    return models


@torch.inference_mode()
def predict_mass(models, context, day_index, values, device):
    batch = strict.model_inputs(context, day_index, VIEWS, device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"):
        return torch.stack([model(batch, values)[0].exp() for model in models]).mean(0)


def check_protocol(setup, device):
    reference = cut.OUT / "protocol.json"
    hashes = {str(path): strict.sha(path) for path in (Path(__file__), reference, *(
        checkpoint_path("convgru", seed) for seed in SEEDS
    ))}
    old_protocol = json.loads(reference.read_text(encoding="utf-8"))
    assert all(strict.sha(Path(path)) == digest for path, digest in old_protocol["input_sha256"].items())
    assert (strict.MAX_EPOCHS, strict.PATIENCE, strict.EFFECTIVE_DAYS) == (36, 8, 8)
    path = OUT / "protocol.json"
    spec = {
        "task": OUT.name,
        "models": {"convgru": "frozen three trained seeds, same protocol",
                   "ema": f"shared frame stem, fixed exponential half-life {EMA_HALF_LIFE:g} days",
                   "tcn": "shared frame stem, two valid-time 3x3x3 convolutions, temporal dilations 1 and 3"},
        "seeds": list(SEEDS), "device": torch.cuda.get_device_name(device), "input_sha256": hashes,
        "common": "Same nine days through D−2, 100 J cut, stem initialization, mining & geology inputs, fusion and XYZ decoder, targets, optimizer, checkpoint criterion and budget as the frozen baseline.",
        "trainable_parameters": {name: sum(p.numel() for p in EncoderModel(name, SEEDS[0]).parameters())
                                 for name in METHODS},
        "training_setup": setup,
        "checkpoint_selection": old_protocol["checkpoint_selection"],
        "encoder_selection": "Lowest validation-only ensemble C+D XYZ density NLL, ties prefer fewer parameters then name.",
        "heldout": "Opened for comparative scoring only after encoder selection is locked; same historical retrospective holdout as previous thesis experiments.",
    }
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == spec
    else:
        strict.atomic_json(path, spec)
    return strict.sha(path)


def preflight(context, ids, event_tensors, values, device):
    day = ids["validation"][0]
    seed = SEEDS[0]
    baseline = EncoderModel("convgru", seed).state_dict()
    batch = strict.model_inputs(context, day, VIEWS, device)
    result = {}
    for name in METHODS[1:]:
        model = EncoderModel(name, seed)
        compared = {key: tensor for key, tensor in model.state_dict().items()
                    if ".history." not in key or ".history.stem." in key}
        assert all(torch.equal(tensor, baseline[key]) for key, tensor in compared.items())
        model = model.to(device)
        log_mass = strict.model_with_amp(model, batch, values)
        loss, _ = strict.event_loss_terms(log_mass, event_tensors[day], context["geo"])
        loss.backward()
        assert abs(float(log_mass.detach().exp().sum()) - 1.0) < 2e-5
        assert all(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                       for p in view.history.parameters()) for view in model.views.values())
        result[name] = {"same_common_initialization": True, "finite_encoder_gradients": True,
                        "normalized": True, "peak_gpu_mib": torch.cuda.max_memory_allocated(device)/2**20}
    strict.atomic_json(OUT / "preflight.json", result)


def score_split(name, context, values, device, split):
    models = load_ensemble(name, device)
    geometry = context["geo"]
    edges = geometry.x_edges, geometry.y_edges, geometry.z_edges
    volume = torch.as_tensor(np.diff(edges[2])[:, None, None] * np.diff(edges[1])[None, :, None]
                             * np.diff(edges[0])[None, None, :], device=device)
    indices = {str(day): i for i, day in enumerate(context["xy"].days)}
    rows = []
    for (current, day), events in strict.evaluation_days(edges).items():
        if current != split:
            continue
        mass = predict_mass(models, context, indices[day], values, device)
        for (key, band, _, _), (nll, hit1, hit5) in zip(events, strict.score(mass, events, volume), strict=True):
            rows.append({"split": split, "date": day, "source_row": key[0], "event_id": key[1],
                         "band": band, "model": name, "xyz_density_nll": float(nll),
                         "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
    assert len(rows) == {"validation": 36, "evaluation": 139}[split]
    return rows


def archived_kde(split):
    return [{**item, "band": int(item["band"]), "xyz_density_nll": float(item["xyz_density_nll"]),
             "hit_1pct": int(item["hit_1pct"]), "hit_5pct": int(item["hit_5pct"])}
            for item in strict.read_csv(cut.OUT / "event_scores.csv")
            if item["split"] == split and item["model"] == "KDE"]


def verify_frozen_baseline(rows, split):
    archived = {row["event_id"]: row for row in strict.read_csv(cut.OUT / "event_scores.csv")
                if row["split"] == split and row["model"] == "three_view"}
    assert len(archived) == len(rows)
    for row in rows:
        prior = archived[row["event_id"]]
        assert abs(row["xyz_density_nll"] - float(prior["xyz_density_nll"])) < 1e-4
        assert all(row[key] == int(prior[key]) for key in ("hit_1pct", "hit_5pct"))


def select(context, values, device):
    path = OUT / "selected_encoder.json"
    all_rows = []
    for name in METHODS:
        rows = score_split(name, context, values, device, "validation")
        if name == "convgru":
            verify_frozen_baseline(rows, "validation")
        all_rows.extend(rows)
    scores = {name: float(np.mean([row["xyz_density_nll"] for row in all_rows if row["model"] == name]))
              for name in METHODS}
    parameters = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["trainable_parameters"]
    selected = min(scores, key=lambda name: (scores[name], parameters[name], name))
    resolved = {"selected_encoder": selected, "selection_split": "validation", "events": 36,
                "validation_xyz_density_nll": scores,
                "checkpoint_sha256": {name: [strict.sha(checkpoint_path(name, seed)) for seed in SEEDS]
                                      for name in METHODS}}
    strict.atomic_csv(OUT / "validation_event_scores.csv", all_rows + archived_kde("validation"))
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == resolved
    else:
        strict.atomic_json(path, resolved)
    print(json.dumps(resolved), flush=True)


def evaluate(context, values, device):
    locked = json.loads((OUT / "selected_encoder.json").read_text(encoding="utf-8"))
    assert locked["selection_split"] == "validation"
    all_rows = []
    for name in METHODS:
        assert locked["checkpoint_sha256"][name] == [strict.sha(checkpoint_path(name, seed)) for seed in SEEDS]
        rows = score_split(name, context, values, device, "evaluation")
        if name == "convgru":
            verify_frozen_baseline(rows, "evaluation")
        all_rows.extend(rows)
    cohort = all_rows + archived_kde("evaluation")
    strict.atomic_csv(OUT / "evaluation_event_scores.csv", cohort)
    validation = strict.read_csv(OUT / "validation_event_scores.csv")
    summary, paired = [], []
    for split_rows in (validation, cohort):
        by_model = defaultdict(dict)
        for row in split_rows:
            by_model[row["model"]][row["event_id"]] = row
        assert all(group.keys() == by_model["convgru"].keys() for group in by_model.values())
        for band, compare in (("C+D", (2, 3)), ("C", (2,)), ("D", (3,))):
            for name, predictions in by_model.items():
                cells = [row for row in predictions.values() if int(row["band"]) in compare]
                summary.append({"split": cells[0]["split"], "model": name, "energy_group": band,
                                "events": len(cells),
                                "xyz_density_nll": float(np.mean([float(row["xyz_density_nll"]) for row in cells])),
                                "hit_1pct": sum(int(row["hit_1pct"]) for row in cells),
                                "hit_5pct": sum(int(row["hit_5pct"]) for row in cells)})
                if name == "convgru":
                    continue
                monthly = defaultdict(list)
                for row in cells:
                    ref = by_model["convgru"][row["event_id"]]
                    assert all(key in row and row[key] == ref[key] for key in ("split", "date", "event_id"))
                    monthly[row["date"][:7]].append(float(row["xyz_density_nll"]) - float(ref["xyz_density_nll"]))
                sizes = np.array([len(block) for block in monthly.values()])
                sums = np.array([sum(block) for block in monthly.values()])
                draw = np.random.default_rng(20261205).integers(len(sizes), size=(3000, len(sizes)))
                boot = sums[draw].sum(1)/sizes[draw].sum(1)
                paired.append({"split": cells[0]["split"], "candidate": name, "baseline": "convgru",
                               "energy_group": band, "events": len(cells), "event_months": len(sizes),
                               "delta_xyz_density_nll": float(sums.sum()/sizes.sum()),
                               "q025": float(np.quantile(boot, 0.025)), "q975": float(np.quantile(boot, 0.975))})
    strict.atomic_csv(OUT / "summary.csv", summary)
    strict.atomic_csv(OUT / "paired_nll_month_blocks.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "select", "evaluate"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    context, setup = make_context()
    values = static(context, device)
    digest = check_protocol(setup, device)
    if args.stage in ("all", "train"):
        ids, counts, event_tensors = strict.targets(context, device)
        preflight(context, ids, event_tensors, values, device)
        with patch.object(strict, "OUT", OUT), patch.object(strict, "SpatialModel", EncoderModel):
            for seed in SEEDS:
                for name in METHODS[1:]:
                    strict.train(name, seed, context, ids, counts, event_tensors, values, device, digest)
        strict.atomic_json(OUT / "training_complete.json", {"fits": 6, "protocol_sha256": digest})
    if args.stage in ("all", "select"):
        assert json.loads((OUT / "training_complete.json").read_text(encoding="utf-8"))["protocol_sha256"] == digest
        select(context, values, device)
    if args.stage in ("all", "evaluate"):
        evaluate(context, values, device)


if __name__ == "__main__":
    main()
