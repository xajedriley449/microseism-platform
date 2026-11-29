"""Matched additive and automatic fusion fields under chronological combination holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from two_window_design import (HELD_STATE, SPEED_THRESHOLD_M_DAY, STATES, WINDOW_COLUMNS, build_plans,
                               pick_case_days, window_covariates)
from spatial_net import Scene, SpatialUNet, label_days, standardization, validation_nll
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator, compare
from faces import load_all
from field_net import features
from fixed_protocol import engineering_inputs, primary_event_mask, threshold_for
from model import EngineeringCount


OUTPUT = Path(__file__).resolve().parent / "next_experiments" / "two_window_neural"
MODES = ("seen", "withheld")
ARMS = tuple(f"{mode}_{architecture}" for mode in MODES for architecture in ("additive", "fusion"))
ALL_COMPLETE = "all_complete"
BATCH_SIZE = 8
MAX_DAYS_PER_SITE = 64


class WindowScene(Scene):
    def __init__(self, site, design, device, loc, scale):
        super().__init__(site, device, loc, scale)
        # Remove every legacy rate and rate-availability channel from the shared backbone.
        self.context[:, [0, 1, 2, 7, 8, 9]] = 0
        rates = design[list(WINDOW_COLUMNS)].to_numpy()
        self.rates = self.tensor(np.nan_to_num(rates, nan=SPEED_THRESHOLD_M_DAY))

    def inputs(self, days):
        image, context = super().inputs(days)
        return image, context, self.rates[days]


class WindowUNet(SpatialUNet):
    """Both arms use the same weights and geometry pathways, with different fusion order."""

    def __init__(self, channels, fusion):
        super().__init__(channels)
        self.fusion = fusion
        self.width = 8
        self.window_maps = nn.Conv2d(self.main.in_channels, 2 * self.width, 1)
        self.window_readout = nn.Conv2d(self.width, 1, 1, bias=False)
        nn.init.zeros_(self.window_readout.weight)

    def forward(self, geometry, context, rates):
        encoded = self.encode_grid(geometry, context)
        size, _, nx, ny = encoded.shape
        separate = self.window_maps(encoded).reshape(size, 2, self.width, nx, ny)
        centered = torch.log1p(rates) - np.log1p(SPEED_THRESHOLD_M_DAY)
        separate = separate * centered[:, :, None, None, None]
        response = F.silu(separate.sum(1)) if self.fusion else F.silu(separate).sum(1)
        return self.main(encoded) + self.window_readout(response)


def fitting_dates(sites, plan, mode):
    source_masks = plan.train_seen if mode == "seen" else plan.train_withheld
    early, later, full = [], [], []
    for site in sites:
        name = site.name
        timeline = np.flatnonzero(plan.train_seen[name])
        before, after = np.split(timeline, [int(0.8 * len(timeline))])
        early.append(before[source_masks[name][before]])
        later.append(after[source_masks[name][after]])
        full.append(np.flatnonzero(source_masks[name]))
    return early, later, full


def paired_items(sites, days):
    return [(site, np.isin(np.arange(len(site.dates)), selected)) for site, selected in zip(sites, days, strict=True)]


def fit_models(sites, design, plan, arm, epochs, seed, device):
    mode, architecture = arm.split("_")
    early, later, full = fitting_dates(sites, plan, mode)
    masks = [primary_event_mask(site) for site in sites]
    traces = []

    def fit(schedule, n_epochs, choose_epoch):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        loc, scale = standardization(paired_items(sites, schedule))
        scenes = [WindowScene(site, design[site.name], device, loc, scale) for site in sites]
        model = WindowUNet(scenes[0].n_channels, fusion=architecture == "fusion").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.01)
        positives = [label_days(site, dates, labels) for site, dates, labels in zip(sites, schedule, masks, strict=True)]
        best, picked = float("inf"), 0
        for epoch in range(1, n_epochs + 1):
            model.train()
            batches = []
            for index, days in enumerate(positives):
                picked_days = rng.choice(days, min(MAX_DAYS_PER_SITE, len(days)), replace=False)
                batches.extend((index, picked_days[i:i + BATCH_SIZE]) for i in range(0, len(picked_days), BATCH_SIZE))
            rng.shuffle(batches)
            for index, batch in batches:
                scene = scenes[index]
                nodes = model(*scene.inputs(batch))[:, 0]
                nll, _ = scene.event_nll(nodes, scene.event_basis(batch, masks[index]))
                optimizer.zero_grad(set_to_none=True)
                (nll + .001 * nodes.square().mean()).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optimizer.step()
            if choose_epoch:
                score = validation_nll(model, scenes, later, [(mask,) for mask in masks], BATCH_SIZE)
                traces.append(score)
                if score < best - .002:
                    best, picked = score, epoch
                if epoch - picked >= 6:
                    break
        return model.eval(), loc, scale, picked

    _, _, _, epoch = fit(early, epochs, True)
    model, loc, scale, _ = fit(full, epoch, False)
    return model, loc, scale, epoch, traces


def count_features(site, design):
    rates = np.log1p(design[list(WINDOW_COLUMNS)].to_numpy())
    return np.column_stack((rates, features(site)[:, 3:]))


def counts_for_mode(sites, target, design, plan, mode):
    values = count_features(target, design[target.name])
    source_masks = plan.train_seen if mode == "seen" else plan.train_withheld
    x, y = [], []
    for site in sites:
        take = source_masks[site.name]
        events = site.event_day[primary_event_mask(site)]
        labels = np.bincount(events, minlength=len(site.dates))
        x.append(count_features(site, design[site.name])[take])
        y.append(labels[take])
    model = EngineeringCount.fit(np.concatenate(x), np.concatenate(y))
    return model.forecast(values)


def split_fingerprint(sites, design, plan, arm):
    mode = arm.split("_")[0]
    masks = plan.train_seen if mode == "seen" else plan.train_withheld
    parts = []
    for site in sites:
        names = ["date", *WINDOW_COLUMNS]
        parts.append(design[site.name].loc[masks[site.name], names].to_csv(index=False))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def trained_models(sites, design, plan, output, epochs, seed, device, reuse):
    models = {}
    for arm in ARMS:
        checkpoint = output / f"{arm}.pt"
        fingerprint = split_fingerprint(sites, design, plan, arm)
        if reuse and checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu")
            if (state["arm"], state["seed"], state["max_epochs"], state["source_fingerprint"]) != (arm, seed, epochs, fingerprint):
                raise ValueError(f"Checkpoint {checkpoint} belongs to another training protocol")
            model = WindowUNet(state["channels"], fusion=arm.endswith("_fusion")).to(device)
            model.load_state_dict(state["weights"])
            loc, scale = state["loc"], state["scale"]
        else:
            model, loc, scale, epoch, trace = fit_models(sites, design, plan, arm, epochs, seed, device)
            state = {"arm": arm, "seed": seed, "max_epochs": epochs, "source_fingerprint": fingerprint,
                     "epoch": epoch, "source_validation_fine_nll": trace,
                     "source_thresholds_j": {s.name: threshold_for(s) for s in sites},
                     "loc": loc, "scale": scale, "weights": model.state_dict(), "channels": model.at_node[0].in_channels}
            torch.save(state, checkpoint)
            print(f"  {arm}: epoch {epoch}, validation fine NLL {trace[epoch-1]:.4f}", flush=True)
        models[arm] = model.eval(), loc, scale
    return models


def case_packet(scene, target, day, design, plan, fields, rates):
    day_info = design.iloc[day]
    date = day_info.date
    geometry = scene.geometry
    dated = geometry.raster(date) is geometry.dated
    overlays = {name: geometry.overlays.get(f"dated_{name}", value) if dated else value
                for name, value in geometry.overlays.items() if not name.startswith(("dated_", "reference_"))}
    labels = primary_event_mask(target) & (target.event_day == day)
    width = target.y_width[day]
    return {"site": target.name, "date": date, "threshold_j": threshold_for(target), "state": day_info.state,
            "x_edges": target.edges[0], "y_edges": target.edges[1], "observed_xy": target.event_xy[labels],
            "face_x": target.face_x[day], "face_y_bounds": target.y_center[day] + width * np.array([-.5, .5]),
            "early_rate_m_day": day_info.early_rate_m_day, "late_rate_m_day": day_info.late_rate_m_day,
            "target_joint_support": plan.target_joint_support[day],
            **overlays, **{f"{name}_xy": value for name, value in fields.items()},
            **{f"{mode}_expected_count": value[day] for mode, value in rates.items()}}


@torch.inference_mode()
def counterfactuals(models, scenes, target, plan, design, output):
    all_source = np.concatenate([design[name].loc[plan.train_seen[name], list(WINDOW_COLUMNS)].to_numpy()
                                 for name in plan.donors])
    levels = [(np.median(value[value < SPEED_THRESHOLD_M_DAY]), np.median(value[value >= SPEED_THRESHOLD_M_DAY]))
              for value in all_source.T]
    combinations = np.array([(a, b) for a in levels[0] for b in levels[1]])
    if not np.isfinite(combinations).all():
        raise ValueError("Counterfactual levels need source data on both sides of each threshold")
    four = np.array([1., -1., -1., 1.], dtype=np.float32)
    days = np.flatnonzero(plan.target_withheld_mask)
    if not len(days):
        return
    snapshots = days[np.unique(np.rint(np.linspace(0, len(days) - 1, 13)).astype(int))]
    records = []
    for day in snapshots:
        fields = {}
        for arm, (model, _, _) in models.items():
            scene = scenes[arm]
            image, context, _ = scene.inputs(np.repeat(day, 4))
            nodes = model(image, context, scene.tensor(combinations))[:, 0]
            contrast = np.tensordot(four, nodes.cpu().numpy(), axes=1)
            if arm.endswith("_additive") and np.max(np.abs(contrast)) > 5e-5:
                raise AssertionError("The additive control has a cross-window interaction in raw log scores")
            contrast_xy = (scene.wx @ scene.tensor(contrast) @ scene.wy.T).cpu().numpy()
            contrast_xy -= np.average(contrast_xy, weights=scene.area.cpu().numpy())
            fields[f"{arm}_interaction_xy"] = contrast_xy
            fields[f"{arm}_fields_xy"] = scene.mass(nodes).cpu().numpy()
            records.append({"site": target.name, "date": str(target.dates[day]), "arm": arm,
                            "rms_centered_log_score_interaction": np.sqrt(np.mean(contrast_xy ** 2))})
        if day == snapshots[len(snapshots) // 2]:
            reference = scenes[ARMS[0]]
            info = case_packet(reference, target, day, design[target.name], plan, {}, {})
            info.pop("observed_xy")
            np.savez_compressed(output / "fixed_geometry_counterfactual.npz", **info, **fields,
                                rate_levels_m_day=combinations, case_order=np.asarray(STATES))
    pd.DataFrame(records).to_csv(output / "fixed_geometry_interaction.csv", index=False)


def paired_interaction(path):
    events = pd.read_csv(path / "event_scores.csv", dtype={"site": str, "event_id": str})
    if events.empty:
        return
    daily = pd.read_csv(path / "daily_scores.csv")
    event_idx = ["date", "event_id", "ix", "iy"]
    block = (pd.to_datetime(events.date.unique()) - pd.Timestamp(daily.date.min())).days.to_numpy() // BLOCK_LENGTH
    n_blocks = int((pd.Timestamp(daily.date.max()) - pd.Timestamp(daily.date.min())).days // BLOCK_LENGTH + 1)
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(n_blocks, size=(BOOTSTRAP_DRAWS, n_blocks))
    records = []
    for metric in ("mass_nll", "hit_5", "hit_10"):
        wide = events.pivot(index=event_idx, columns="model", values=metric)
        lookup = dict(zip(events.date.unique(), block, strict=True))
        at_blocks = wide.index.get_level_values("date").map(lookup).to_numpy()
        diff_seen = wide.seen_fusion - wide.seen_additive
        diff_withheld = wide.withheld_fusion - wide.withheld_additive
        records.append(compare("seen_fusion_minus_additive", "withheld_fusion_minus_additive", metric,
                               diff_seen, diff_withheld, at_blocks, samples, min_blocks=4, min_records=10))
    pd.DataFrame(records).to_csv(path / "interaction_by_withholding.csv", index=False)


@torch.inference_mode()
def evaluate(target, source, models, design, plan, device, output):
    geometry_only = engineering_inputs(target)
    contexts = {arm: WindowScene(geometry_only, design[target.name], device, loc, scale)
                for arm, (_, loc, scale) in models.items()}
    nparams = {arm: sum(parameter.numel() for parameter in model.parameters()) for arm, (model, _, _) in models.items()}
    if len(set(nparams.values())) != 1:
        raise AssertionError("Fusion and additive models must have identical parameter budgets")
    rates = {mode: counts_for_mode(source, geometry_only, design, plan, mode) for mode in MODES}
    active = np.flatnonzero(plan.target_mask)
    states = design[target.name].state.to_numpy()
    state_names = [state for state in STATES if np.any(states[active] == state)]
    evaluators = {state: Evaluator(output / state, threshold_for(target)) for state in (*state_names, ALL_COMPLETE)}
    examples = {day for state in state_names for day in pick_case_days(target, plan, state=state)}
    reference = contexts[ARMS[0]]
    for start in range(0, len(active), 16):
        batch = active[start:start + 16]
        predictions = {}
        for arm, (model, _, _) in models.items():
            scene = contexts[arm]
            fields = scene.mass(model(*scene.inputs(batch))[:, 0])
            if start == 0:
                torch.testing.assert_close(fields.sum((-2, -1)), torch.ones(len(batch), device=device), atol=2e-6, rtol=0)
            predictions[arm] = fields.cpu().numpy()
        for index, day in enumerate(batch):
            state = states[day]
            fields = {arm: maps[index] for arm, maps in predictions.items()}
            for cohort in (state, ALL_COMPLETE):
                for arm, mass in fields.items():
                    evaluators[cohort].score(target, day, arm, mass, rates[arm.split("_")[0]][day], cohort=cohort)
            if day in examples:
                directory = output / state / "cases"
                directory.mkdir(parents=True, exist_ok=True)
                case = case_packet(reference, target, day, design[target.name], plan, fields, rates)
                np.savez_compressed(directory / f"{case['date']}.npz", **case)
    summaries = []
    for cohort, evaluator in evaluators.items():
        summaries.append(evaluator.finish(reference="seen_additive"))
        paired_interaction(output / cohort)
    counterfactuals(models, contexts, target, plan, design, output)
    meta = {"target": target.name, "sources": plan.donors, "threshold_j": threshold_for(target),
            "source_thresholds_j": {name: threshold_for(name) for name in plan.donors},
            "training_exclusive_cutoff": plan.training_exclusive_cutoff, "first_test_date": plan.test_start,
            "train_seen_days": {name: int(plan.train_seen[name].sum()) for name in plan.donors},
            "train_withheld_days": {name: int(plan.train_withheld[name].sum()) for name in plan.donors},
            "score_cohorts": list(evaluators), "params_per_model": next(iter(nparams.values())),
            "case_dates": sorted(str(target.dates[day]) for day in examples)}
    (output / "fold.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return summaries


def run(targets, epochs, seed, device, output, reuse):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    sites = load_all()
    plans = build_plans(sites)
    design = {name: window_covariates(site) for name, site in sites.items()}
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "epoch_cap": epochs, "held_state": HELD_STATE, "targets": targets,
                "additive": "Geometry base plus independent early and late response channels, activated separately before summation.",
                "fusion": "Same parameterization and window channels, summed before the nonlinear activation so they can interact.",
                "input": "Current survey-derived geometry, panel context, disjoint early and late advance means only. Legacy advancement channels disabled.",
                "model_selection": "Chronological donor validation, last 20% of seen chronology; each mode applies its own training and validation mask first.",
                "rate": "One separate source-only engineering count model per exposure mode, shared across additive and fusion.",
                "inference": "Only dated engineering features. Target events used by scorer and visual overlays."}
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    summaries = []
    for name in targets:
        plan = plans[name]
        path = output / name
        path.mkdir(exist_ok=True)
        source = [sites[donor] for donor in plan.donors]
        print(f"{name} from {', '.join(plan.donors)} before {plan.training_exclusive_cutoff}", flush=True)
        models = trained_models(source, design, plan, path, epochs, seed, device, reuse)
        summaries.extend(evaluate(sites[name], source, models, design, plan, device, path))
        print(f"  scored {plan.target_mask.sum()} matched issues", flush=True)
    pd.concat(summaries, ignore_index=True).to_csv(output / "all_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=("7304", "1208"), default=["7304", "1208"])
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=63077304)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.targets, args.epochs, args.seed, args.device, args.output, args.reuse)
