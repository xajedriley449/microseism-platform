"""Fit strict D−2 three-view variants with one added production input block."""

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
WORKSPACE = HERE.parents[1]
REFERENCE = WORKSPACE / "dongtan_environment_extension_20261205" / "ablation"
sys.path.insert(0, str(REFERENCE))
import run_ablation as previous


strict = previous.strict
encoder = previous.encoder
threshold = previous.threshold
BASELINES = ("full", "no_production")
# Every candidate keeps the first five geometry/front channels. Each appended
# mask only restores the specified production values and their validity flags.
KEPT = {
    "front_plus_advance_amount": (5, 6, 10, 11, 12, 15, 16, 17),
    "front_plus_stop_restart": (13, 14, 18, 19),
    "front_plus_production_status": (7, 8, 9),
}
PRODUCTION = tuple(previous.MASKS["no_production"])
MASKS = {name: tuple(sorted(set(PRODUCTION) - set(keep))) for name, keep in KEPT.items()}


def protocol(output, setup):
    locked_path = threshold.OUT / "protocol.json"
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    assert all(strict.sha(Path(name)) == digest for name, digest in locked["input_sha256"].items())
    assert sorted(channel for channels in KEPT.values() for channel in channels) == list(PRODUCTION)
    original = REFERENCE / "results"
    files = [Path(__file__), locked_path, Path(previous.__file__), Path(encoder.__file__),
             original / "protocol.json", original / "event_scores.csv"]
    files.extend(encoder.checkpoint_path("convgru", seed) for seed in strict.SEEDS)
    payload = {
        "training_setup": setup,
        "source_sha256": {str(path): strict.sha(path) for path in files},
        "seeds": strict.SEEDS,
        "device": torch.cuda.get_device_name(0),
        "retained_front_and_geometry_channels": list(range(5)),
        "added_production_channels": KEPT,
        "candidate_mask_channels": MASKS,
        "cohorts": previous.COUNTS,
        "checkpoint_selection": locked["checkpoint_selection"],
        "comparison": "Compare every refitted additive candidate against the archived same-cohort front-only production mask, and secondarily against the full model. Report all; held-out results do not select a model.",
    }
    path = output / "protocol.json"
    serialized = json.loads(json.dumps(payload))
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == serialized
    else:
        strict.atomic_json(path, serialized)
    return strict.sha(path)


def train(output, context, values, device, digest):
    ids, counts, target_tensors = strict.targets(context, device)
    with patch.object(strict, "OUT", output), patch.object(strict, "SpatialModel", previous.MaskedModel), \
            patch.object(previous, "MASKS", MASKS):
        anchor = previous.MaskedModel(next(iter(KEPT)), strict.SEEDS[0]).state_dict()
        for name, channels in KEPT.items():
            candidate = previous.MaskedModel(name, strict.SEEDS[0])
            assert candidate.mining_keep.flatten().nonzero().flatten().tolist() == list(range(5)) + list(channels)
            assert all(torch.equal(base, candidate.state_dict()[key]) for key, base in anchor.items())
        for seed in strict.SEEDS:
            for name in KEPT:
                strict.train(name, seed, context, ids, counts, target_tensors, values, device, digest)
    strict.atomic_json(output / "training_complete.json", {"fits": len(KEPT) * len(strict.SEEDS), "protocol_sha256": digest})


def report(output, scored):
    reference_rows = strict.read_csv(REFERENCE / "results" / "event_scores.csv")
    for row in reference_rows:
        if row["model"] in BASELINES:
            scored.append({**row, **{field: int(row[field]) for field in ("band", "hit_1pct", "hit_5pct")},
                           "nll": float(row["nll"])})
    by_model = defaultdict(dict)
    for row in scored:
        key = row["event_id"], str(row["source_row"])
        group = by_model[row["split"], row["model"]]
        assert key not in group
        group[key] = row
    metrics, pairs = [], []
    for split, expected in previous.COUNTS.items():
        full = by_model[split, "full"]
        for name in (*BASELINES, *KEPT):
            model = by_model[split, name]
            assert model.keys() == full.keys()
            assert (len(model), sum(row["band"] == 3 for row in model.values())) == expected
            for group, bands in (("C+D", (2, 3)), ("C", (2,)), ("D", (3,))):
                subset = [row for row in model.values() if row["band"] in bands]
                count = len(subset)
                header = {"split": split, "model": name, "energy_group": group, "events": count}
                hits = {f"hit_{budget}pct": sum(row[f"hit_{budget}pct"] for row in subset) for budget in (1, 5)}
                metrics.append({**header, "density_nll": np.mean([row["nll"] for row in subset]), **hits})
                for baseline in BASELINES if name in KEPT else ():
                    ref = by_model[split, baseline]
                    blocks = defaultdict(list)
                    delta_hits = {key: 0 for key in hits}
                    for row in subset:
                        old = ref[row["event_id"], str(row["source_row"])]
                        assert (old["date"], old["band"]) == (row["date"], row["band"])
                        blocks[row["date"][:7]].append(row["nll"] - old["nll"])
                        for key in delta_hits:
                            delta_hits[key] += row[key] - old[key]
                    arrays = [blocks[month] for month in sorted(blocks)]
                    sizes = np.array([len(values) for values in arrays])
                    sums = np.array([sum(values) for values in arrays])
                    lower = upper = ""
                    if len(sizes) >= 2:
                        rng = np.random.default_rng(20261205)
                        draw = rng.integers(len(sizes), size=(3000, len(sizes)))
                        lower, upper = np.quantile(sums[draw].sum(1) / sizes[draw].sum(1), (0.025, 0.975))
                    pairs.append({**header, "baseline": baseline, "months": len(sizes),
                                  "delta_nll": sums.sum() / count, "q025": lower, "q975": upper,
                                  **{f"delta_{key}": count for key, count in delta_hits.items()}})
    strict.atomic_csv(output / "event_scores.csv", scored)
    strict.atomic_csv(output / "summary.csv", metrics)
    strict.atomic_csv(output / "paired_month_blocks.csv", pairs)
    strict.atomic_json(output / "score_audit.json", {"cohorts": previous.COUNTS,
                       "matched_unique_keys": True, "matched_label_dates": True, "score_rows": len(scored)})


def evaluate(output, context, values, device, digest):
    complete = json.loads((output / "training_complete.json").read_text(encoding="utf-8"))
    assert complete["protocol_sha256"] == digest
    grid = context["geo"]
    volume = torch.as_tensor(np.diff(grid.z_edges)[:, None, None] * np.diff(grid.y_edges)[None, :, None]
                            * np.diff(grid.x_edges)[None, None, :], device=device)
    cases = previous.cases_with_extension(context)
    ids = {str(date): idx for idx, date in enumerate(context["xy"].days)}
    scored = []
    with patch.object(previous, "MASKS", MASKS):
        for name in KEPT:
            models = previous.load_models(output, name, device, digest)
            for (split, day), events in cases.items():
                mass = encoder.predict_mass(models, context, ids[day], values, device)
                metrics = strict.score(mass, events, volume)
                for (key, band, _, _), (nll, hit1, hit5) in zip(events, metrics, strict=True):
                    scored.append({"split": split, "date": day, "event_id": key[1], "source_row": key[0],
                                   "band": int(band), "model": name, "nll": float(nll),
                                   "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
            print(f"Scored {name}", flush=True)
    report(output, scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "production")
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, setup = encoder.make_context()
    values = strict.static(context, device)
    digest = protocol(args.out, setup)
    if args.stage in ("all", "train"):
        train(args.out, context, values, device, digest)
    if args.stage in ("all", "evaluate"):
        evaluate(args.out, context, values, device, digest)


if __name__ == "__main__":
    main()
