"""Complete a matched production × layer-encoding comparison on the strict 6306 cohort."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABLATION = ROOT / "dongtan_environment_extension_20261205/ablation"
COUPLING = ROOT / "dongtan_multilevel_coupling_20261205/coupling"
ARCHIVE = COUPLING / "results_convgru"
sys.path[:0] = [str(ABLATION), str(COUPLING)]
import run_ablation as ablation
import run_coupling as coupling


strict = ablation.strict


class MinimalModel(strict.SpatialModel):
    def __init__(self, arm, seed):
        super().__init__("three_view", seed)
        keep = torch.zeros(20)
        keep[:5] = 1
        self.register_buffer("keep_conditions", keep.reshape(1, -1, 1, 1), persistent=False)

    def forward(self, batch, values):
        geology, coordinates, log_volume = values
        masked = {view:(history, cond * self.keep_conditions.to(cond)) for view, (history, cond) in batch.items()}
        return super().forward(masked, (torch.zeros_like(geology), coordinates, log_volume))


def cache(output, name, models, context, cohort, values, checkpoint_paths, device):
    final = output / f"mass_{name}.npy"
    receipt = output / f"mass_{name}_receipt.json"
    source = {str(p):strict.sha(p) for p in checkpoint_paths}
    cohort_digest = strict.sha(ARCHIVE / "cohort.json")
    if final.exists() and receipt.exists():
        archived = json.loads(receipt.read_text(encoding="utf-8"))
        if (archived["archive_cohort_sha256"] != cohort_digest or archived["checkpoint_sha256"] != source
                or archived["cache_sha256"] != coupling.cache_digest(final)):
            raise ValueError(f"{name} cache has a different cohort, checkpoint, or probability field")
        return
    shape = context["geo"].shape
    partial = final.with_suffix(".incomplete.npy")
    maps = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(cohort), *shape))
    days = {str(d):i for i,d in enumerate(context["xy"].days)}
    with torch.inference_mode():
        for i, day in enumerate(cohort):
            p = ablation.encoder.predict_mass(models, context, days[day["date"]], values, device).cpu().numpy()
            assert (p > 0).all() and abs(p.sum(dtype=np.float64) - 1) < 2e-5
            maps[i] = p
    maps.flush()
    del maps
    partial.replace(final)
    strict.atomic_json(receipt, {"archive_cohort_sha256":cohort_digest,
                                 "checkpoint_sha256":source,"cache_sha256":coupling.cache_digest(final)})
    print(f"Cached {name} for {len(cohort)} days", flush=True)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, required=True)
    ns = arg.parse_args()
    out = ns.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, setup = ablation.encoder.make_context()
    prediction_context, _ = ablation.encoder.make_context()
    source = ABLATION / "results"
    original = source / "protocol.json"
    cohort = coupling.read_json(ARCHIVE / "cohort.json")
    assert cohort == coupling.serialize_cases(ablation.cases_with_extension(prediction_context))
    for p, digest in json.loads((ablation.threshold.OUT / "protocol.json").read_text(encoding="utf-8"))["input_sha256"].items():
        assert strict.sha(Path(p)) == digest
    values = strict.static(context, device)
    predict_values = strict.static(prediction_context, device)
    checkpoints = [source / "checkpoints" / f"no_production_seed{s}.pt" for s in strict.SEEDS]
    existing = ablation.load_models(source, "no_production", device, strict.sha(original))
    cache(out, "no_production", existing, prediction_context, cohort, predict_values, checkpoints, device)
    path = out / "protocol.json"
    protocol = {"training_setup":setup, "seeds":strict.SEEDS, "drop_daily_production":[5,19],
                "drop_layer_proxy":True, "retain":"D−2 front, transverse geometry, XYZ and training grid",
                "checkpoint_selection":json.loads(original.read_text(encoding="utf-8"))["checkpoint_selection"],
                "prior_protocol_sha256":strict.sha(original), "runner_sha256":strict.sha(Path(__file__))}
    serial = json.loads(json.dumps(protocol))
    if path.exists():
        assert serial == json.loads(path.read_text(encoding="utf-8"))
    else:
        strict.atomic_json(path, serial)
    digest = strict.sha(path)
    ids, counts, labels = strict.targets(context, device)
    with patch.object(strict,"OUT",out), patch.object(strict,"SpatialModel",MinimalModel):
        for seed in strict.SEEDS:
            strict.train("front_only", seed, context, ids, counts, labels, values, device, digest)
    ensemble = []
    checkpoints = [out / "checkpoints" / f"front_only_seed{s}.pt" for s in strict.SEEDS]
    for seed, file in zip(strict.SEEDS, checkpoints, strict=True):
        item = torch.load(file, map_location="cpu", weights_only=True)
        assert item["protocol_sha256"] == digest
        model = MinimalModel("front_only", seed)
        model.load_state_dict(item["model"])
        ensemble.append(model.to(device).eval())
    cache(out, "front_only", ensemble, prediction_context, cohort, predict_values, checkpoints, device)


if __name__ == "__main__":
    main()
