"""Capacity-matched causal CNN control for sequence-conditioned H7 spatial and count updates."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from run_engineering_additive import FLOOR, load_all
from engineering_scenarios import scenario_table
from evaluate import Evaluator
from fixed_protocol import threshold_for
from run_history_order import (ENGINEERING, OUTPUT as LAG_OUTPUT, SUMMARY, LagGrid, forward_plans,
                               pick_examples, predictors, save_case, whole_face_plans)
from run_temporal_engineering import rate_forecasts


OUTPUT = LAG_OUTPUT.with_name("history_tcn")
ORDERED, UNORDERED = "h7_tcn_ordered", "h7_tcn_unordered"
SEEDS = (6307, 6308, 6309)
EPOCHS = 16
BATCH_SIZE = 64


def encoder_views(grid, days):
    capture = [grid.window(day, spatial=False) for day in days]
    common = np.stack([predictors(window, SUMMARY, spatial=False) for window in capture])
    signal = np.stack([np.column_stack((np.log1p(window.counts).clip(0, 3), window.known)) for window in capture]).astype(np.float32)
    permutation = np.stack([window.order for window in capture])
    reordered = np.take_along_axis(signal, permutation[:, :, None], axis=1)
    return {ORDERED: signal, UNORDERED: reordered}, common


class HistoryTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernels = nn.ModuleList([nn.Conv1d(width, 8, 2, dilation=lag) for width, lag in ((4, 1), (8, 2), (8, 3))])
        self.head = nn.Linear(16, 5)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, sequence, summary):
        encoded = sequence.transpose(1, 2)
        for kernel in self.kernels:
            encoded = F.silu(kernel(F.pad(encoded, (kernel.dilation[0], 0))))
        return .75 * self.head(torch.cat((encoded[..., -1], summary), dim=1)).tanh()


@dataclass
class Source:
    views: dict
    summary: torch.Tensor
    quad: torch.Tensor
    log_quad_mass: torch.Tensor
    events_sum: torch.Tensor
    counts: torch.Tensor
    mean: torch.Tensor


def prepare(grid, retained, beta, base_mean, shape_weight, count_weight, device):
    days = np.flatnonzero(retained & grid.any_known)
    if not len(days):
        return None
    views, summary = encoder_views(grid, days)
    count = grid.tallies[days].astype(np.float32)
    grids = np.zeros((len(days), len(grid.qlog_area), 4), dtype=np.float32)
    log_mass = np.zeros(grids.shape[:2], np.float32)
    event_sums = np.zeros((len(days), 4), np.float32)
    uniform = np.exp(grid.qlog_area) / grid.area.sum()
    for row in np.flatnonzero(count > 0):
        day = days[row]
        logit = grid.spatial_features(day, grid.qindex) @ beta + grid.qlog_area
        prior = (1 - FLOOR) * np.exp(logit - logsumexp(logit)) + FLOOR * uniform
        features = predictors(grid.window(day), SUMMARY, spatial=True)
        design = features.reshape(-1, 4)
        corrected = np.log(prior) + design @ shape_weight
        log_mass[row] = corrected - logsumexp(corrected)
        grids[row] = design
        event_sums[row] = grid.event_features(features, grid.event_cells[grid.event_day == day]).sum(axis=0)
    mean = base_mean[days] * np.exp(summary @ count_weight)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    return Source({key: tensor(value) for key, value in views.items()}, tensor(summary), tensor(grids), tensor(log_mass),
                  tensor(event_sums), tensor(count), tensor(mean))


def fit_head(sources, mode, seed, device):
    torch.manual_seed(seed)
    model = HistoryTCN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.015)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        batches = [(source, part) for source in sources for part in
                   np.array_split(rng.permutation(len(source.counts)), int(np.ceil(len(source.counts) / BATCH_SIZE)))]
        for step in rng.permutation(len(batches)):
            source, part = batches[step]
            idx = torch.as_tensor(part, device=device)
            residual = model(source.views[mode][idx], source.summary[idx])
            count = source.counts[idx]
            shape, rate = residual[:, :4], residual[:, 4]
            posterior = source.log_quad_mass[idx] + (source.quad[idx] * shape[:, None]).sum(dim=-1)
            loc_loss = (count * posterior.logsumexp(dim=1) - (source.events_sum[idx] * shape).sum(dim=1)).mean()
            count_loss = (source.mean[idx] * rate.exp() - count * rate).mean()
            loss = loc_loss + count_loss + .10 * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
    return model.eval()


def target_output(grid, base, rate, features, residuals):
    if features is None:
        return base, rate
    means = rate * np.exp(residuals[:, 4])
    fields = [grid.adjust_field(base, features, shape, (0, 1, 2, 3)) for shape in residuals[:, :4]]
    return sum(weight * field for weight, field in zip(means / means.sum(), fields, strict=True)), float(means.mean())


def run_fold(destination, source_dir, grids, tables, plan, device):
    settings = json.loads((source_dir / "fit.json").read_text(encoding="utf-8"))
    target = grids[plan.target]
    beta = np.asarray(settings["spatial_beta"], dtype=np.float32)
    shape = np.asarray(settings["shape_models"][SUMMARY]["weights"], dtype=np.float32)
    count = np.asarray(settings["count_models"][SUMMARY]["weights"], dtype=np.float32)
    donor_mean, expected, _ = rate_forecasts(plan, grids, tables)
    sources = [batch for name in plan.donors if (batch := prepare(grids[name], plan.train_masks[name], beta,
                                                                 donor_mean[name], shape, count, device)) is not None]
    models = {mode: [fit_head(sources, mode, seed, device) for seed in SEEDS] for mode in (UNORDERED, ORDERED)}
    del sources
    days = np.flatnonzero(plan.target_mask)
    inputs, summary = encoder_views(target, days)
    shared = torch.as_tensor(summary, device=device)
    output = {}
    with torch.inference_mode():
        for mode, view in inputs.items():
            tensor = torch.as_tensor(view, device=device)
            output[mode] = np.stack([model(tensor, shared).cpu().numpy() for model in models[mode]])
    destination.mkdir(parents=True, exist_ok=True)
    cases = destination / "cases"
    cases.mkdir(exist_ok=True)
    examples = pick_examples(target, plan.target_mask)
    evaluator = Evaluator(destination, threshold_for(target.site))
    for index, day in enumerate(days):
        mass, mean = target.mass(beta, day), float(expected[day])
        engineering = (mass, mean)
        h7_full = bool(target.ready[day])
        if target.any_known[day]:
            features = predictors(target.window(day), SUMMARY, spatial=True)
            summary_mass = target.adjust_field(mass, features, shape, (0, 1, 2, 3))
            summary_mean = mean * float(np.exp(summary[index] @ count))
            cohort = "h7_full" if h7_full else "h7_partial"
        else:
            features, (summary_mass, summary_mean), cohort = None, engineering, "h7_none"
        predictions = {ENGINEERING: engineering, SUMMARY: (summary_mass, summary_mean)}
        for mode, coefficients in output.items():
            predictions[mode] = target_output(target, summary_mass, summary_mean, features, coefficients[:, index])
        for mode, (p, mu) in predictions.items():
            if cohort == "h7_none":
                assert p is mass and mu == mean
            for sample in ("all_eligible", cohort):
                evaluator.score(target.site, day, mode, p, mu, cohort=sample)
        if day in examples:
            save_case(cases, target, day, predictions)
    for mode, candidates in models.items():
        torch.save([model.cpu().state_dict() for model in candidates], destination / f"{mode}.pt")
    (destination / "fit.json").write_text(json.dumps({"source_only_lag_fit": str(source_dir / "fit.json"),
        "target": plan.target, "protocol": plan.protocol, "seeds": SEEDS, "epochs": EPOCHS,
        "scope": "Causal dilated CNN on global daily low/high counts and masks. Outputs four coefficients for the same pooled spatial history maps and a count-rate update. Order-neutral comparator uses the same day values, width and training.",
        "empty_history_behavior": "Exact unchanged pure-engineering map and rate.", "pooling": "Average across seed Poisson intensities."},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evaluator.finish(reference=SUMMARY)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lag-root", type=Path, default=LAG_OUTPUT)
    parser.add_argument("--target", nargs="+")
    parser.add_argument("--protocol", nargs="+", choices=("whole_face", "strict_forward"), default=("whole_face", "strict_forward"))
    args = parser.parse_args()
    sites = load_all()
    grids = {name: LagGrid(site) for name, site in sites.items()}
    tables = {name: scenario_table(site) for name, site in sites.items()}
    protocols = {"whole_face": whole_face_plans(sites), "strict_forward": forward_plans(sites)}
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for protocol in args.protocol:
        scope = args.output / protocol
        for name, plan in protocols[protocol].items():
            if args.target and name not in args.target:
                continue
            source = args.lag_root / protocol / name
            if not (source / "summary.csv").is_file():
                continue
            print(f"TCN {protocol} {name} on {device}", flush=True)
            summary = run_fold(scope / name, source, grids, tables, plan, device)
            print(summary.loc[summary.cohort.eq("h7_full"), ["model", "mass_nll", "count_nll"]].to_string(index=False), flush=True)
        summaries = sorted(scope.glob("*/summary.csv"))
        if summaries:
            pd.concat([pd.read_csv(path, dtype={"site": str}) for path in summaries], ignore_index=True).to_csv(scope / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
