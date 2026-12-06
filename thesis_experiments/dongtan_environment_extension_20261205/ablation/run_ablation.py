"""Matched environmental ablations of the strict 6306 D−2 three-view model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "chazhi_6306_new6"
sys.path.insert(0, str(PROJECT / "scripts"))

import run_new6_d2_encoder_ablation as encoder
import run_new6_strict_d2_extension as extension
import run_new6_strict_d2_threshold_100j as threshold


strict = encoder.strict
MASKS = {
    "no_front": (0, 1, 4),
    "no_production": tuple(range(5, 20)),
    "no_mining": tuple(range(20)),
    "no_strata": (),
}
COUNTS = {"validation": (36, 6), "evaluation": (139, 10), "extension": (10, 1)}
NAMES = ("full", *MASKS)


class MaskedModel(strict.SpatialModel):
    def __init__(self, name, seed):
        super().__init__("three_view", seed)
        self.name = name
        keep = torch.ones(20)
        keep[list(MASKS.get(name, ()))] = 0
        self.register_buffer("mining_keep", keep.reshape(1, -1, 1, 1), persistent=False)

    def forward(self, batch, values):
        if MASKS.get(self.name):
            batch = {view: (history, conditions * self.mining_keep.to(conditions))
                     for view, (history, conditions) in batch.items()}
        if self.name == "no_strata":
            geology, coordinates, log_volume = values
            values = (torch.zeros_like(geology), coordinates, log_volume)
        return super().forward(batch, values)


def protocol(output, setup, device):
    reference = threshold.OUT / "protocol.json"
    locked = json.loads(reference.read_text(encoding="utf-8"))
    assert all(strict.sha(Path(name)) == digest for name, digest in locked["input_sha256"].items())
    files = (Path(__file__), reference, Path(encoder.__file__), *(encoder.checkpoint_path("convgru", seed) for seed in strict.SEEDS))
    payload = {"masks": MASKS, "device": torch.cuda.get_device_name(device), "seeds": strict.SEEDS,
               "input_sha256": {str(path): strict.sha(path) for path in files}, "training_setup": setup,
               "full": "Reuse and replay original three frozen strict 100 J ConvGRU checkpoints.",
               "no_front": "Remove dynamic along-front signed/absolute distances and condition validity; keep transverse centreline channels.",
               "no_production": "Remove D-2 single-day advance, production state, lagged production/stop summaries and associated masks; keep front and transverse geometry.",
               "no_mining": "Disable the entire 20-channel mining block.",
               "no_strata": "Remove the 170-hole layer proxy. Keep the regular XYZ coordinate inputs.",
               "checkpoint_selection": locked["checkpoint_selection"], "evaluation_cohorts": COUNTS,
               "evaluation_policy": "One model per predefined ablation. No holdout tuning; all comparisons use the same keys."}
    path = output / "protocol.json"
    portable = json.loads(json.dumps(payload))
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == portable
    else:
        strict.atomic_json(path, portable)
    return strict.sha(path)


def fit(output, context, values, device, digest):
    ids, counts, target_tensors = strict.targets(context, device)
    front = MaskedModel("no_front", strict.SEEDS[0])
    comparison = MaskedModel("no_strata", strict.SEEDS[0])
    assert all(torch.equal(value, comparison.state_dict()[name]) for name, value in front.state_dict().items())
    with patch.object(strict, "OUT", output), patch.object(strict, "SpatialModel", MaskedModel):
        for seed in strict.SEEDS:
            for name in MASKS:
                strict.train(name, seed, context, ids, counts, target_tensors, values, device, digest)
    strict.atomic_json(output / "training_complete.json", {"fits": len(MASKS) * len(strict.SEEDS), "protocol_sha256": digest})


def load_models(output, name, device, digest):
    if name == "full":
        return encoder.load_ensemble("convgru", device)
    models = []
    for seed in strict.SEEDS:
        path = output / "checkpoints" / f"{name}_seed{seed}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["protocol_sha256"] == digest
        model = MaskedModel(name, seed)
        model.load_state_dict(checkpoint["model"])
        models.append(model.to(device).eval())
    return models


def cases_with_extension(context):
    grid = context["geo"]
    edges = grid.x_edges, grid.y_edges, grid.z_edges
    cases = strict.evaluation_days(edges)
    original = strict.read_csv(strict.EVENTS)
    with patch.object(strict, "OUT", threshold.OUT), patch.object(
        strict, "catalog_by_date", lambda axes: threshold.filtered_catalogue(original, axes),
    ):
        late, _ = extension.attach_extension(context, edges)
    cases.update({("extension", day): events for day, events in late.items()})
    return cases


def report(output, rows):
    by_model = defaultdict(dict)
    for row in rows:
        by_model[row["split"], row["model"]][row["event_id"]] = row
    archived = {(row["split"], row["event_id"]): row for row in strict.read_csv(threshold.OUT / "event_scores.csv")
                if row["model"] == "three_view"}
    archived.update({("extension", row["event_id"]): row for row in strict.read_csv(threshold.OUT / "extension_93days/event_scores.csv")
                     if row["model"] == "three_view"})
    summary, pairs = [], []
    max_reference_error = 0.0
    for split, (n, n_d) in COUNTS.items():
        full = by_model[split, "full"]
        assert (len(full), sum(row["band"] == 3 for row in full.values())) == (n, n_d)
        for event_id, row in full.items():
            original = archived[split, event_id]
            max_reference_error = max(max_reference_error, abs(row["nll"] - float(original["xyz_density_nll"])))
            assert all(row[key] == int(original[key]) for key in ("hit_1pct", "hit_5pct"))
        for name in NAMES:
            predicted = by_model[split, name]
            assert predicted.keys() == full.keys()
            for group, bands in (("C+D", (2, 3)), ("C", (2,)), ("D", (3,))):
                subset = [row for row in predicted.values() if row["band"] in bands]
                record = {"split": split, "model": name, "energy_group": group, "events": len(subset)}
                summary.append({**record, "density_nll": np.mean([row["nll"] for row in subset]),
                                "hit_1pct": sum(row["hit_1pct"] for row in subset),
                                "hit_5pct": sum(row["hit_5pct"] for row in subset)})
                if name == "full":
                    continue
                blocks = defaultdict(list)
                for row in subset:
                    before = full[row["event_id"]]
                    assert (before["date"], before["band"]) == (row["date"], row["band"])
                    blocks[row["date"][:7]].append(row["nll"] - before["nll"])
                sizes = np.array([len(blocks[month]) for month in sorted(blocks)])
                totals = np.array([sum(blocks[month]) for month in sorted(blocks)])
                lower = upper = ""
                if len(blocks) > 1:
                    draw = np.random.default_rng(20261205).integers(len(blocks), size=(3000, len(blocks)))
                    lower, upper = np.quantile(totals[draw].sum(1) / sizes[draw].sum(1), (0.025, 0.975))
                pairs.append({**record, "months": len(blocks), "delta_no_factor_minus_full": totals.sum()/sizes.sum(),
                              "q025": lower, "q975": upper,
                              **{f"delta_hit_{b}pct": sum(row[f"hit_{b}pct"] - full[row["event_id"]][f"hit_{b}pct"]
                                                           for row in subset) for b in (1, 5)}})
    assert max_reference_error < 1e-4
    strict.atomic_csv(output / "event_scores.csv", rows)
    strict.atomic_csv(output / "summary.csv", summary)
    strict.atomic_csv(output / "paired_month_blocks.csv", pairs)
    strict.atomic_json(output / "score_audit.json", {"full_reference_max_abs_nll_error": max_reference_error,
                      "full_reference_budget_mismatches": 0, "cohorts": COUNTS,
                      "table_rows": {"event_scores": len(rows), "summary": len(summary), "paired": len(pairs)}})


def evaluate(output, context, device, digest):
    trained = json.loads((output / "training_complete.json").read_text(encoding="utf-8"))
    assert trained["protocol_sha256"] == digest
    cases = cases_with_extension(context)
    grid = context["geo"]
    values = strict.static(context, device)
    volume = torch.as_tensor(np.diff(grid.z_edges)[:, None, None] * np.diff(grid.y_edges)[None, :, None]
                            * np.diff(grid.x_edges)[None, None, :], device=device)
    ids = {str(day): index for index, day in enumerate(context["xy"].days)}
    rows = []
    for name in NAMES:
        models = load_models(output, name, device, digest)
        for (split, day), events in cases.items():
            probability = encoder.predict_mass(models, context, ids[day], values, device)
            scored = strict.score(probability, events, volume)
            for (key, band, _, _), (nll, h1, h5) in zip(events, scored, strict=True):
                rows.append({"split": split, "date": day, "event_id": key[1], "source_row": key[0], "band": int(band),
                             "model": name, "nll": float(nll), "hit_1pct": int(h1), "hit_5pct": int(h5)})
        print(f"Scored {name}", flush=True)
    report(output, rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=HERE / "results")
    args.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    options = args.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, setup = encoder.make_context()
    digest = protocol(options.out, setup, device)
    if options.stage in ("all", "train"):
        fit(options.out, context, strict.static(context, device), device, digest)
    if options.stage in ("all", "evaluate"):
        evaluate(options.out, context, device, digest)


if __name__ == "__main__":
    main()
