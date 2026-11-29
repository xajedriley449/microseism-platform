"""Test whether cross-face validated local neural detail improves a broad KDE field."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

from run_spatial import ROOT, pick_dates, save_case
from spatial_net import Scene, chronological_split, energy_masks, features, label_days, train_model
from analog_kde import SourcePool, Projection, Choice, available_fronts, physical_uniform, prior_field
from fixed_protocol import engineering_inputs, threshold_for, source_count_model, source_priors
from evaluate import Evaluator
from faces import load_all
from report_plots import morphology


KDE_WEIGHTS = (0.0, 0.5, 1.0)
DETAIL_WEIGHTS = (0.0, 0.25, 0.5, 1.0)
SMOOTHING_M = 50.0
MIN_VALIDATION_IMPROVEMENT = 0.005


class Fields:
    def __init__(self, site, sources, choice):
        self.site, self.choice = site, choice
        self.front = available_fronts(site)
        self.uniform = physical_uniform(site.edges)
        self.priors = source_priors(sources)
        self.pools = {moving: SourcePool(sources, threshold=None, moving=moving) for moving in (False, True)}
        self.dx, self.dy = (np.diff(edge) for edge in site.edges)
        self.area = self.dx[:, None] * self.dy[None, :]
        self.blur = tuple(SMOOTHING_M / np.median(widths) for widths in (self.dx, self.dy))

    def prior(self, day):
        moving = bool(self.front[day] and self.pools[True].size)
        gaussian = prior_field(self.site, day, self.priors, moving, self.uniform)
        pool = self.pools[moving]
        if not pool.size:
            return gaussian, self.uniform
        project = Projection(self.site, day, pool, moving, self.uniform)
        return gaussian, project.field(pool.pooled_density(self.choice))

    def detail(self, mass):
        density = mass / self.area
        trend = gaussian_filter(density, sigma=self.blur, mode="reflect")
        return np.clip(np.log(density / trend), -np.log(2), np.log(2))


def moved(anchor, detail, weight):
    if weight == 0:
        return anchor
    adjusted = anchor * np.exp(weight * detail)
    return adjusted / adjusted.sum()


@torch.inference_mode()
def forecasts(scene, model, days):
    for start in range(0, len(days), 16):
        batch = days[start:start + 16]
        mass = scene.mass(model(*scene.inputs(batch))[:, 0]).cpu().numpy()
        yield from zip(batch, mass, strict=True)


def validate(sites, choice, epochs, seed, device, inner_models):
    training, validation = chronological_split(sites)
    masks = [np.isin(np.arange(len(s.dates)), days) for s, days in zip(sites, training, strict=True)]
    losses = np.zeros((len(sites), len(KDE_WEIGHTS), len(DETAIL_WEIGHTS)))
    counts = []
    for held, target in enumerate(sites):
        pairs = [(s, masks[i]) for i, s in enumerate(sites) if i != held]
        names = tuple(s.name for s, _ in pairs)
        if names not in inner_models:
            print(f"  train early source pair {' + '.join(names)}", flush=True)
            inner_models[names] = train_model([s for s, _ in pairs], None, False, epochs, seed, device,
                                              None, fixed=True, early_only=True)
        model, loc, scale = inner_models[names]
        inputs = engineering_inputs(target)
        scene = Scene(inputs, device, loc, scale)
        anchor = Fields(inputs, pairs, choice)
        labels = energy_masks(target, threshold_for(target))[0]
        days = label_days(target, validation[held], labels)
        counts.append(int(np.count_nonzero(labels & np.isin(target.event_day, days))))
        for day, raw in forecasts(scene, model, days):
            p, q = anchor.prior(day)
            detail = anchor.detail(raw)
            x, y = target.event_cells[labels & (target.event_day == day), :2].T
            for i, kde in enumerate(KDE_WEIGHTS):
                mixed = (1 - kde) * p + kde * q
                for j, gain in enumerate(DETAIL_WEIGHTS):
                    losses[held, i, j] -= np.log(moved(mixed, detail, gain)[x, y]).sum()
    if sum(counts) == 0:
        raise ValueError("No threshold events in independent source-face validation")
    table = [{"held_source": site.name, "threshold_j": threshold_for(site), "events": counts[k],
              "kde_weight": kde, "detail_weight": gain,
              "nll_sum": losses[k, i, j]}
             for k, site in enumerate(sites) for i, kde in enumerate(KDE_WEIGHTS)
             for j, gain in enumerate(DETAIL_WEIGHTS)]
    average = losses.sum(axis=0) / sum(counts)
    best_anchor = int(np.argmin(average[:, 0]))
    curve = average[best_anchor]
    acceptable = np.flatnonzero(curve <= curve.min() + MIN_VALIDATION_IMPROVEMENT)
    selected_detail = int(acceptable[0])
    return KDE_WEIGHTS[best_anchor], DETAIL_WEIGHTS[selected_detail], pd.DataFrame(table)


def evaluate(target, sources, epochs, seed, device, output, evaluator, inner_models):
    threshold = threshold_for(target)
    fixed_analog = ROOT / "fixed" / "analog" / target.name / "frozen_source.json"
    frozen = json.loads(fixed_analog.read_text(encoding="utf8"))
    donor_thresholds = {s.name: threshold_for(s) for s in sources}
    if frozen["threshold_j"] != threshold or frozen["source_thresholds_j"] != donor_thresholds:
        raise ValueError(f"Frozen analogue cutoff mismatch for {target.name}: {fixed_analog}")
    choice = Choice(0, float(frozen["pooled_kernel_m"]), float(frozen.get("pooled_across_to_along_ratio", 1.0)))
    kde, gain, inner = validate(sources, choice, epochs, seed, device, inner_models)
    inner.to_csv(output / "source_detail_validation.csv", index=False)
    manifest = {"target": target.name, "donors": [s.name for s in sources], "threshold_j": threshold,
                "donor_thresholds_j": donor_thresholds,
                "pooled_bandwidth_m": choice.width, "pooled_across_to_along_ratio": choice.across_ratio,
                "pooled_kde_weight": kde, "detail_weight": gain,
                "detail_smoothing_m": SMOOTHING_M, "log_detail_cap": float(np.log(2)), "training_epochs": epochs,
                "selection": "Inner whole-face holdouts on last 20% dates, fitted with other donors' early 80%. Choose base at zero detail, then smallest detail within 0.005 nats/event of optimum. Target labels used after forecasts only."}
    (output / "selection.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    model_path = output / "detail_source.pt"
    model, loc, scale = train_model(sources, None, False, epochs, seed, device, model_path, fixed=True)
    inputs = engineering_inputs(target)
    scene = Scene(inputs, device, loc, scale)
    pairs = [(s, s.eligible) for s in sources]
    priors = Fields(inputs, pairs, choice)
    rate_model = source_count_model(pairs)
    rates = rate_model.forecast(features(inputs))
    dates = np.flatnonzero(target.eligible)
    examples = pick_dates(target, threshold)
    case_dir = output / "cases"
    case_dir.mkdir(exist_ok=True)
    snapshots = set(dates[np.rint(np.linspace(0, len(dates) - 1, 25)).astype(int)])
    shape = []
    for day, raw in forecasts(scene, model, dates):
        p, q = priors.prior(day)
        base = (1 - kde) * p + kde * q
        fields = {"gaussian": p, "anchored_kde": base, "anchored_nn": moved(base, priors.detail(raw), gain)}
        date = str(target.dates[day])
        rate = rates[day]
        for arm, mass in fields.items():
            evaluator.score(target, day, arm, mass, rate)
            if day in snapshots:
                shape.append({"site": target.name, "date": date, "model": arm,
                              **morphology(mass, *target.edges[:2])})
        if date in examples:
            save_case(case_dir, scene, day, threshold, fields, rate, target=target)
    pd.DataFrame(shape).to_csv(output / "morphology_sample.csv", index=False)
    print(f"heldout {target.name} at {threshold} J: detail={gain} KDE={kde}", flush=True)


def run(faces, epochs, seed, device):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    sites = list(load_all().values())
    directory = ROOT / "fixed" / "anchored"
    inner_models = {}
    for site in sites:
        if site.name not in faces:
            continue
        print(f"anchored fold {site.name}", flush=True)
        output = directory / site.name
        output.mkdir(parents=True, exist_ok=True)
        evaluator = Evaluator(output, threshold_for(site))
        sources = [s for s in sites if s.name != site.name]
        evaluate(site, sources, epochs, seed, device, output, evaluator, inner_models)
        evaluator.finish()
    for name in ("summary", "daily_scores", "event_scores", "paired_14d"):
        paths = [directory / site.name / f"{name}.csv" for site in sites]
        tables = [pd.read_csv(path, dtype={"site": str}) for path in paths if path.is_file()]
        pd.concat(tables, ignore_index=True).to_csv(directory / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", choices=("6306", "1208", "7303", "7304"),
                        default=("6306", "1208", "7303", "7304"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=63077304)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    run(options.faces, options.epochs, options.seed, options.device)
