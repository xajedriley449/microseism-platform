"""Four held-out panel experiments for a fixed, engineering-only input contract."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from spatial_net import FLOOR, Scene, load_model, train_model

from analog_kde import available_fronts, prior_field
from evaluate import Evaluator
from faces import load_all
from field_net import features
from fixed_protocol import engineering_inputs, source_count_model, source_priors, threshold_for
from model import physical_uniform
from report_plots import morphology


ROOT = Path(__file__).resolve().parent
FIXED = {"6306": "2023-06-09", "1208": "2023-04-01", "7303": "2023-10-01", "7304": "2025-04-15"}
ARMS = {"unet": False, "unet_ab": True}


def pick_dates(target, threshold):
    fixed = FIXED[target.name]
    selected = target.eligible[target.event_day] & (target.event_energy >= threshold)
    dated = np.unique(np.asarray(target.dates)[target.event_day[selected]])
    second = next(date for date in dated if date != fixed)
    return {fixed, second}


def save_case(output, scene, day, threshold, fields, expected_count, *, target=None):
    if target is None:
        target = scene.site
    date = str(target.dates[day])
    selected = (target.event_day == day) & (target.event_energy >= threshold)
    width = target.y_width[day]
    y = target.y_center[day]
    geometry = scene.geometry
    dated = geometry.raster(date) is geometry.dated
    overlays = {key: geometry.overlays.get(f"dated_{key}", values) if dated else values
                for key, values in geometry.overlays.items() if not key.startswith(("dated_", "reference_"))}
    np.savez_compressed(output / f"{date}.npz", site=target.name, date=date, threshold_j=threshold,
                        x_edges=target.edges[0], y_edges=target.edges[1], observed_xy=target.event_xy[selected, :2],
                        face_x=target.face_x[day], face_y_bounds=np.array([y - width / 2, y + width / 2]),
                        expected_count=expected_count, **overlays, **{f"{arm}_xy": field for arm, field in fields.items()})


@torch.inference_mode()
def evaluate_fold(target, source, models, device, output, evaluator, *, observe=None):
    threshold = threshold_for(target)
    pairs = [(site, site.eligible) for site in source]
    engineering = engineering_inputs(target)
    priors = source_priors(pairs)
    uniform = physical_uniform(engineering.edges)
    moving = available_fronts(engineering) & (priors[1] is not None)
    rates = source_count_model(pairs).forecast(features(engineering))
    contexts = {arm: Scene(engineering, device, loc, scale) for arm, (_, loc, scale) in models.items()}
    reference_scene = next(iter(contexts.values()))
    dates = np.flatnonzero(target.eligible)
    examples = pick_dates(target, threshold)
    snapshots = set(dates[np.rint(np.linspace(0, len(dates) - 1, 25)).astype(int)])
    shape_rows = []
    example_dir = output / "cases"
    example_dir.mkdir(exist_ok=True)
    for batch_start in range(0, len(dates), 16):
        batch = dates[batch_start:batch_start + 16]
        predicted = {}
        for arm, (model, _, _) in models.items():
            scene = contexts[arm]
            nodes = model(*scene.inputs(batch))[:, 0]
            masses = scene.mass(nodes)
            if batch_start == 0:
                assert torch.allclose(masses.sum((-2, -1)), torch.ones(len(batch), device=device), atol=2e-6)
                nx, ny = scene.area.shape
                for p, q in ((0, 0), (nx - 1, ny - 1), (nx // 3, ny // 3), (nx // 2, ny // 2)):
                    ix, iy = scene.ix[p], scene.iy[q]
                    factor = scene.factors(nodes[0])
                    local = (factor[ix[:, None], iy[None, :]] * scene.bx[p, :, None] * scene.by[q, None, :]).sum()
                    exact = scene.area[p, q] * ((1 - FLOOR) * local / (factor * scene.node_area).sum() + FLOOR / scene.total_area)
                    assert torch.isclose(exact, masses[0, p, q], rtol=3e-5, atol=1e-10)
            predicted[arm] = masses.cpu().numpy()
        for index, day in enumerate(batch):
            date = str(target.dates[day])
            rate = rates[day]
            prior = prior_field(engineering, day, priors, moving[day], uniform)
            fields = {"gaussian": prior, **{arm: mass[index] for arm, mass in predicted.items()}}
            for arm, mass in fields.items():
                evaluator.score(target, day, arm, mass, rate)
                if day in snapshots:
                    shape_rows.append({"site": target.name, "date": date, "model": arm,
                                       **morphology(mass, *target.edges[:2])})
            if date in examples:
                save_case(example_dir, reference_scene, day, threshold, fields, rate, target=target)
            if observe is not None:
                observe(day, fields)
    manifest = {"target": target.name, "donors": [s.name for s in source], "threshold_j": threshold,
                "source_thresholds_j": {s.name: threshold_for(s) for s in source},
                "cases": sorted(examples), "fit_targets": "archived source-face event locations only",
                "heldout_inputs": "engineering geometry and chronology; event positions opened for scoring only",
                "count": "same frozen source-face engineering count estimates for all arms",
                "dates_donors": {s.name: [str(s.dates[np.flatnonzero(s.eligible)[i]]) for i in (0, -1)] for s in source},
                "geometry_channels": list(reference_scene.geometry.channels)}
    (output / "fold.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    pd.DataFrame(shape_rows).to_csv(output / "morphology_sample.csv", index=False)


def run(faces, epochs, seed, root, device, reuse):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    sites = list(load_all().values())
    started = time.monotonic()
    for target in sites:
        if target.name not in faces:
            continue
        threshold = threshold_for(target)
        print(f"Held out {target.name} at {threshold} J", flush=True)
        source = [s for s in sites if s.name != target.name]
        source_thresholds = {s.name: threshold_for(s) for s in source}
        output = root / target.name
        output.mkdir(parents=True, exist_ok=True)
        evaluator = Evaluator(output, threshold)
        models = {}
        for arm, aux in ARMS.items():
            checkpoint = output / f"{arm}.pt"
            models[arm] = (load_model(checkpoint, device, source_thresholds) if reuse and checkpoint.is_file()
                           else train_model(source, None, aux, epochs, seed, device, checkpoint))
        evaluate_fold(target, source, models, device, output, evaluator)
        evaluator.finish()
        print(f"  scored {sum(target.eligible)} days", flush=True)
    print(f"Finished in {(time.monotonic() - started) / 60:.2f} minute(s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", choices=FIXED, default=list(FIXED))
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=63077304)
    parser.add_argument("--output", type=Path, default=ROOT / "fixed" / "nn")
    parser.add_argument("--reuse", action="store_true")
    options = parser.parse_args()
    run(options.faces, options.epochs, options.seed, options.output, options.device, options.reuse)
