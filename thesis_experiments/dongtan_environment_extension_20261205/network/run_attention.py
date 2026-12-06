"""Capacity-matched temporal attention in the existing strict D−2 6306 model."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "chazhi_6306_new6" / "scripts"))
import run_new6_d2_encoder_ablation as reference
import run_new6_strict_d2_extension as extension

strict = reference.strict
NAME = "lag_attention"
SEEDS = strict.SEEDS
GROUPS = {"C+D": (2, 3), "C": (2,), "D": (3,)}
OUT = ROOT / "results"


class LagAttention(nn.Module):
    """At each pixel, query the nine past frames via the most recent frame."""

    def __init__(self, stem):
        super().__init__()
        self.stem = stem
        self.query = nn.Conv2d(8, 8, 3, padding=1)
        self.context = nn.Conv2d(8, 24, 3, padding=1)
        self.readout = nn.Conv2d(16, 8, 3, padding=1)
        prior_log_weights = torch.arange(-8, 1, dtype=torch.float32) * (np.log(2) / 3)
        self.lag_bias = nn.Parameter(prior_log_weights[:, None].expand(-1, 4).clone())

    def forward(self, sequence):
        batch, days, _, height, width = sequence.shape
        assert days == 9
        frames = F.silu(self.stem(sequence.flatten(0, 1)))
        latest = frames.reshape(batch, days, 8, height, width)[:, -1]
        query = self.query(latest).reshape(batch, 4, 2, height, width)
        keys, values = self.context(frames).split((8, 16), dim=1)
        keys = keys.reshape(batch, days, 4, 2, height, width)
        values = values.reshape(batch, days, 4, 4, height, width)
        scores = (keys * query[:, None]).float().sum(3) * (2 ** -0.5)
        weights = F.softmax(scores + self.lag_bias[None, :, :, None, None], dim=1)
        pooled = (values * weights.to(values.dtype)[:, :, :, None]).sum(1)
        return self.readout(pooled.reshape(batch, 16, height, width))


class AttentionModel(strict.SpatialModel):
    def __init__(self, arm, seed):
        if arm != NAME:
            raise ValueError(arm)
        super().__init__("three_view", seed)
        with torch.random.fork_rng(devices=[]):
            for index, view in enumerate(strict.VIEWS):
                torch.manual_seed(seed * 100 + index)
                self.views[view].history = LagAttention(self.views[view].history.stem)


def checkpoint(out, seed):
    return out / "checkpoints" / f"{NAME}_seed{seed}.pt"


def load_models(out, device):
    digest = strict.sha(out / "protocol.json")
    models = []
    for seed in SEEDS:
        model = AttentionModel(NAME, seed)
        data = torch.load(checkpoint(out, seed), map_location="cpu", weights_only=True)
        assert data["protocol_sha256"] == digest
        model.load_state_dict(data["model"])
        models.append(model.to(device).eval())
    return models


def protocol(out, device):
    paths = (Path(__file__), Path(strict.__file__), Path(reference.__file__),
             Path(extension.__file__), reference.cut.OUT / "protocol.json", reference.OUT / "protocol.json",
             reference.OUT / "validation_event_scores.csv", reference.OUT / "evaluation_event_scores.csv",
             reference.OUT / "extension_93days" / "event_scores.csv")
    spec = {"name": NAME, "architecture": "Four-head pixel-wise attention across nine frames; 3×3 query, key, value and readout; learned lag biases initialized to 3-day exponential weights.",
            "fairness": "Original 100 J and D−2 cohort, same shared initial stem and decoder, field, data, loss, optimizer, seeds, early stopping, inputs and environment. Earlier encoders are frozen. Recognition as a retrospective repeat on the same historical holdout.",
            "seeds": list(SEEDS), "device": torch.cuda.get_device_name(device),
            "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in (
                (NAME, AttentionModel(NAME, SEEDS[0])), ("convgru", strict.SpatialModel("three_view", SEEDS[0])))},
            "fitting": {"maximum_epochs": strict.MAX_EPOCHS, "patience": strict.PATIENCE,
                        "effective_days": strict.EFFECTIVE_DAYS,
                        "checkpoint_selection": "Frozen strict composite XYZ and marginalized density NLL on 2022 only",
                        "encoder_selection": "Minimum validation C+D ensemble XYZ density NLL among ConvGRU, EMA, TCN and attention; KDE reported as external nonencoder reference"},
            "sha256": {str(p): strict.sha(p) for p in paths}}
    file = out / "protocol.json"
    if file.exists():
        assert json.loads(file.read_text(encoding="utf-8")) == spec
    else:
        strict.atomic_json(file, spec)
    return strict.sha(file)


def preflight(out, context, day, targets, values, device):
    seed = SEEDS[0]
    baseline = strict.SpatialModel("three_view", seed)
    new = AttentionModel(NAME, seed)
    for key, param in new.state_dict().items():
        if ".history." not in key or ".history.stem." in key:
            assert torch.equal(param, baseline.state_dict()[key]), key
    device_batch = strict.model_inputs(context, day, strict.VIEWS, device)
    assert all(pair[0].shape[1] == 9 for pair in device_batch.values())
    new = new.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    log_mass = strict.model_with_amp(new, device_batch, values)
    loss, _ = strict.event_loss_terms(log_mass, targets, context["geo"])
    loss.backward()
    assert abs(float(log_mass.detach().exp().sum())-1) < 2e-5
    assert all(p.grad is not None and bool(p.grad.isfinite().all())
               for view in new.views.values() for p in view.history.parameters())
    strict.atomic_json(out / "preflight.json", {
        "initial_stem_and_decoder_match": True, "normalized_finite_gradient": True,
        "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20,
    })


def references(split):
    if split == "extension":
        p = reference.OUT / "extension_93days" / "event_scores.csv"
    else:
        p = reference.OUT / f"{split}_event_scores.csv"
    return [{**r, "split": split} for r in strict.read_csv(p)]


def score(out, context, values, device, split):
    models = load_models(out, device)
    g = context["geo"]
    edges = g.x_edges, g.y_edges, g.z_edges
    if split == "extension":
        with patch.object(strict, "OUT", reference.cut.OUT):
            cases, _ = extension.attach_extension(context, edges)
    else:
        cases = {day: e for (s, day), e in strict.evaluation_days(edges).items() if s == split}
    volume = torch.as_tensor(np.diff(edges[2])[:, None, None] * np.diff(edges[1])[None, :, None]
                             * np.diff(edges[0])[None, None, :], device=device)
    days = {str(day): i for i, day in enumerate(context["xy"].days)}
    new = []
    for day, events in sorted(cases.items()):
        mass = reference.predict_mass(models, context, days[day], values, device)
        for (key, band, _, _), (nll, hit1, hit5) in zip(events, strict.score(mass, events, volume), strict=True):
            new.append({"split": split, "date": day, "event_id": key[1], "source_row": key[0], "band": band,
                        "model": NAME, "xyz_density_nll": float(nll), "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
    archived = references(split)
    count = {"validation": 36, "evaluation": 139, "extension": 10}[split]
    keys = {(r["date"], str(r["source_row"]), r["event_id"], int(r["band"])) for r in new}
    assert len(keys) == len(new) == count
    for arm in ("convgru", "ema", "tcn", "KDE"):
        paired_keys = {(r["date"], str(r["source_row"]), r["event_id"], int(r["band"]))
                       for r in archived if r["model"] == arm}
        assert keys == paired_keys, (split, arm)
    rows = new + archived
    strict.atomic_csv(out / f"{split}_event_scores.csv", rows)
    return rows


def lock_selection(out, rows):
    average = {name: float(np.mean([float(r["xyz_density_nll"]) for r in rows if r["model"] == name]))
               for name in ("convgru", "ema", "tcn", NAME)}
    lock = {"selection_split": "validation", "selected_encoder": min(average, key=lambda name: (average[name], name)),
            "validation_density_nll": average, "event_count": 36,
            "attention_checkpoints_sha256": {str(seed): strict.sha(checkpoint(out, seed)) for seed in SEEDS}}
    file = out / "validation_selection.json"
    if file.exists():
        assert json.loads(file.read_text(encoding="utf-8")) == lock
    else:
        strict.atomic_json(file, lock)
    print(json.dumps(lock), flush=True)


def summarize(out, cohorts):
    summary, paired = [], []
    for split, rows in cohorts.items():
        for name in ("convgru", "ema", "tcn", NAME, "KDE"):
            for group, bands in GROUPS.items():
                events = [r for r in rows if r["model"] == name and int(r["band"]) in bands]
                summary.append({"split": split, "model": name, "energy_group": group, "events": len(events),
                                "xyz_density_nll": float(np.mean([float(r["xyz_density_nll"]) for r in events])),
                                "hit_1pct": sum(int(r["hit_1pct"]) for r in events),
                                "hit_5pct": sum(int(r["hit_5pct"]) for r in events)})
                if name == NAME:
                    continue
                target = {r["event_id"]: float(r["xyz_density_nll"])
                          for r in rows if r["model"] == NAME and int(r["band"]) in bands}
                by_month = defaultdict(list)
                for r in events:
                    by_month[r["date"][:7]].append(target[r["event_id"]] - float(r["xyz_density_nll"]))
                counts = np.asarray([len(x) for x in by_month.values()])
                sums = np.asarray([sum(x) for x in by_month.values()])
                draw = np.random.default_rng(20261205).integers(len(counts), size=(3000, len(counts)))
                low, high = np.quantile(sums[draw].sum(1) / counts[draw].sum(1), (.025, .975))
                paired.append({"split": split, "candidate": NAME, "baseline": name, "energy_group": group,
                               "events": len(events), "months": len(counts),
                               "delta_density_nll": sums.sum() / counts.sum(), "q025": low, "q975": high})
    strict.atomic_csv(out / "summary.csv", summary)
    strict.atomic_csv(out / "paired_month_blocks.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out in (reference.OUT.resolve(), reference.cut.OUT.resolve()):
        raise ValueError("The earlier results are read-only.")
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, _ = reference.make_context()
    values = reference.static(context, device)
    digest = protocol(out, device)
    ids, counts, tensors = strict.targets(context, device)
    day = ids["validation"][0]
    preflight(out, context, day, tensors[day], values, device)
    with patch.object(strict, "OUT", out), patch.object(strict, "SpatialModel", AttentionModel):
        for seed in SEEDS:
            strict.train(NAME, seed, context, ids, counts, tensors, values, device, digest)
    cohorts = {"validation": score(out, context, values, device, "validation")}
    lock_selection(out, cohorts["validation"])
    for split in ("evaluation", "extension"):
        cohorts[split] = score(out, context, values, device, split)
    summarize(out, cohorts)
    strict.atomic_json(out / "completion.json", {"seconds": round(perf_counter() - started, 2),
        "seeds": list(SEEDS), "matched_event_cohorts": [36, 139, 10],
        "selection_sha256": strict.sha(out / "validation_selection.json")})


if __name__ == "__main__":
    main()
