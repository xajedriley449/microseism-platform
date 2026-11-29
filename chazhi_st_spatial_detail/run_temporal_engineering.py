"""Matched 14-day engineering-order and count/shape forecasts, without target event inputs."""

from argparse import ArgumentParser
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from engineering_scenarios import scenario_table
from evaluate import Evaluator
from fixed_protocol import engineering_inputs, threshold_for
from geometry_data import REPORT_LAG_DAYS
from run_engineering_additive import FEATURES, FLOOR, OUTPUT as ADDITIVE, SpatialGrid, fit, load_all
from scenario_rate import forecast_rates, observed_counts, rate_options, scenario_columns
from temporal_design import ENGINEERING_DAYS, engineering_history, strict_plans, whole_face_plans


OUTPUT = Path(__file__).resolve().parent / "next_experiments" / "temporal_increment"
BASE, SUMMARY, SEQUENCE = "engineering_base", "engineering_summary", "engineering_sequence"
ARMS = (BASE, SUMMARY, SEQUENCE)
RESIDUALS = ("near_finite_front", "ahead_distance", "behind_distance", "near_front_tip", "near_road", "near_fault")
QUAD_FEATURES = tuple(FEATURES.index(name) for name in RESIDUALS)
TEMPORAL_BLOCKS = ((0, 7), (7, 11), (11, 13), (13, 14))
SEEDS = (6307, 6308, 6309)
EPOCHS = 22
BATCH_SIZE = 64


def temporal_views(history):
    """Keep the complete 14 values and engineering summaries fixed across arms."""
    if history.shape[1] != ENGINEERING_DAYS:
        raise ValueError("Expected one daily engineering value for each of 14 past dates")
    available = np.isfinite(history).all(axis=1)
    velocity = np.log1p(np.where(np.isfinite(history), history, 0.))
    calendar = velocity.astype(np.float32)
    pattern = np.concatenate([np.sort(velocity[:, lo:hi], axis=1) for lo, hi in TEMPORAL_BLOCKS], axis=1).astype(np.float32)
    for width in (1, 3, 7, 14):
        np.testing.assert_allclose(calendar[:, -width:].sum(axis=1), pattern[:, -width:].sum(axis=1), atol=8e-6)
    plain = np.where(np.isfinite(history), history, 0.)
    context = [np.log1p(plain[:, -width:].mean(axis=1)) for width in (1, 3, 7, 14)]
    context += [(plain == 0.).mean(axis=1), np.log1p(plain.std(axis=1)),
                np.log1p(plain[:, -7:].mean(axis=1)) - np.log1p(plain[:, :7].mean(axis=1))]
    return available, {SUMMARY: pattern, SEQUENCE: calendar}, np.column_stack(context).astype(np.float32)


class TemporalField(nn.Module):
    def __init__(self, context_width):
        super().__init__()
        self.kernels = nn.ModuleList([nn.Conv1d(left, 8, 3, dilation=dilation)
                                      for left, dilation in ((1, 1), (8, 2), (8, 4))])
        self.head = nn.Sequential(nn.Linear(8 + context_width, 16), nn.SiLU(), nn.Linear(16, len(RESIDUALS) + 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, sequence, context):
        signal = sequence[:, None]
        for kernel in self.kernels:
            signal = F.silu(kernel(F.pad(signal, (2 * kernel.dilation[0], 0))))
        return self.head(torch.cat((signal[..., -1], context), dim=1)).tanh()


def residual_basis(values):
    # Keep the signed-distance response bounded before fitting a correction.
    return np.minimum(values[..., QUAD_FEATURES], 1.).astype(np.float32)


@dataclass
class Source:
    views: dict
    context: torch.Tensor
    base_quad: torch.Tensor
    quad: torch.Tensor
    log_base_events: torch.Tensor
    events: torch.Tensor
    event_mask: torch.Tensor
    baseline_rate: torch.Tensor
    counts: torch.Tensor

    @property
    def size(self):
        return len(self.counts)


def source_batch(grid, kept, views, beta, rate, device):
    available, patterns, context = views
    days = np.flatnonzero(kept & available)
    if not len(days):
        return None
    cells = len(grid.qlog_area)
    widest = max(1, int(grid.tallies[days].max()))
    quad = np.empty((len(days), cells, len(RESIDUALS)), np.float32)
    base_quad = np.empty((len(days), cells), np.float32)
    events = np.zeros((len(days), widest, len(RESIDUALS)), np.float32)
    log_base_events = np.zeros((len(days), widest), np.float32)
    event_mask = np.arange(widest)[None] < grid.tallies[days, None]
    log_background = np.log(FLOOR / grid.area.sum())
    for row, day in enumerate(days):
        coords = grid.spatial_features(day, grid.qindex)
        linear = coords @ beta + grid.qlog_area
        normalizer = logsumexp(linear)
        quad[row] = residual_basis(coords)
        base_quad[row] = (1 - FLOOR) * np.exp(linear - normalizer) + np.exp(grid.qlog_area) * (FLOOR / grid.area.sum())
        observed = grid.event_cells[grid.event_day == day]
        if len(observed):
            observed_feats = grid.spatial_features(day, tuple(observed.T))
            events[row, :len(observed)] = residual_basis(observed_feats)
            log_base_events[row, :len(observed)] = np.logaddexp(np.log1p(-FLOOR) + observed_feats @ beta - normalizer, log_background)

    def tensor(array):
        return torch.as_tensor(array, device=device)

    return Source({name: tensor(value[days]) for name, value in patterns.items()}, tensor(context[days]),
                  tensor(base_quad), tensor(quad), tensor(log_base_events), tensor(events), tensor(event_mask),
                  tensor(rate[days].astype(np.float32)), tensor(grid.tallies[days].astype(np.float32)))


def training_objective(model, source, arm, rows):
    coefficients = model(source.views[arm][rows], source.context[rows])
    shape, count = coefficients[:, :-1], coefficients[:, -1]
    weights = torch.exp((source.quad[rows] * shape[:, None]).sum(dim=-1))
    log_z = (source.base_quad[rows] * weights).sum(dim=1).log()
    point_log_density = (source.log_base_events[rows] + (source.events[rows] * shape[:, None]).sum(dim=-1)
                         - log_z[:, None])
    spatial_nll = -(point_log_density * source.event_mask[rows]).sum() / len(rows)
    counts, base_rate = source.counts[rows], source.baseline_rate[rows]
    offset = .75 * count
    count_nll = (base_rate * offset.exp() - counts * (base_rate.log() + offset)).mean()
    return spatial_nll + count_nll + .10 * coefficients.square().mean()


def train(sources, arm, seed, device):
    torch.manual_seed(seed)
    model = TemporalField(sources[0].context.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.012)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(EPOCHS):
        batches = [(source, row) for source in sources
                   for row in np.array_split(rng.permutation(source.size), int(np.ceil(source.size / BATCH_SIZE)))]
        for index in rng.permutation(len(batches)):
            source, row = batches[index]
            rows = torch.as_tensor(row, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_objective(model, source, arm, rows)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
    return model.eval()


def source_shape(plan, grids):
    original = all(np.array_equal(plan.train_masks[key], grids[key].site.eligible) for key in plan.donors)
    old = ADDITIVE / plan.target / "shape_fit.json"
    if original and len(plan.donors) == 3 and old.is_file():
        old_fit = json.loads(old.read_text(encoding="utf-8"))
        if (set(old_fit["donors"]) == set(plan.donors) and tuple(old_fit["shape_features"]) == FEATURES
                and all(old_fit["donors"][name]["threshold_j"] == threshold_for(name) and
                        old_fit["donors"][name]["days"] == int(plan.train_masks[name].sum()) for name in plan.donors)):
            return np.asarray(old_fit["coefficients"], dtype=np.float32), {"reused": str(old), "fit": old_fit["fit"]}
    donor_views = []
    for name in plan.donors:
        donor = copy(grids[name])
        donor.site = SimpleNamespace(**{**vars(donor.site), "eligible": plan.train_masks[name]})
        donor_views.append(donor)
    beta, stats = fit(donor_views)
    return beta.astype(np.float32), {"fit": stats}


def rate_forecasts(plan, grids, tables):
    donors = [SimpleNamespace(**{**vars(grids[name].site), "eligible": plan.train_masks[name]}) for name in plan.donors]
    if len(donors) > 1:
        target_rate = forecast_rates(grids[plan.target].site, donors, tables=tables)
        audit = target_rate.manifest
        fit = (audit["source_rate"], np.asarray(audit["coefficients"]), np.asarray(audit["location"]),
               np.asarray(audit["scale"]), np.asarray(audit["source_supported_columns"]))
        donor_rates = {donor.name: rate_options(fit, scenario_columns(tables[donor.name]))[audit["chosen_variant"]]
                       for donor in donors}
        return donor_rates, target_rate.expected, audit
    # A source-face-only validation fold is unavailable for the one-donor forward case.
    donor = donors[0]
    mu = max(float(observed_counts(donor)[donor.eligible].mean()), .01)
    return {donor.name: np.full(len(donor.dates), mu)}, np.full(len(grids[plan.target].dates), mu), {
        "chosen_variant": "constant", "source_rate": mu, "source_faces": {donor.name: threshold_for(donor)}}


def corrections(models, views, device):
    _, patterns, context = views
    context = torch.as_tensor(context, device=device)
    with torch.inference_mode():
        result = {arm: np.stack([model(torch.as_tensor(patterns[arm], device=device), context).cpu().numpy()
                                for model in candidates]) for arm, candidates in models.items()}
    return result


def fields_at_day(target, beta, day, known, coefficient_arrays, mean):
    geometry = target.spatial_features(day, target.full_index)
    linear = geometry @ beta + target.log_area
    base = (1 - FLOOR) * np.exp(linear - logsumexp(linear)).reshape(target.area.shape) + FLOOR * target.area / target.area.sum()
    fields = {BASE: (base.astype(np.float32), mean)}
    if known:
        design = residual_basis(geometry)
        for arm, coeffs in coefficient_arrays.items():
            shape = coeffs[:, day, :-1]
            mass = base.ravel()[:, None] * np.exp(design @ shape.T)
            mass /= mass.sum(axis=0, keepdims=True)
            rates = mean * np.exp(.75 * coeffs[:, day, -1])
            # Pool point intensities so the returned shape and count form one forecast.
            mass = (mass @ (rates / rates.sum())).reshape(target.area.shape)
            fields[arm] = (mass.astype(np.float32), float(rates.mean()))
    else:
        fields.update({arm: fields[BASE] for arm in (SUMMARY, SEQUENCE)})
    return fields


def case_days(target, days, full, table):
    result = set()
    for select in (target.front_known[days], target.front_known[days] & full[days]):
        admissible = days[select]
        if len(admissible):
            result.update(admissible[np.rint(np.linspace(.10, .90, 5) * (len(admissible) - 1)).astype(int)])
    # A known long stop has a different engineering trajectory from isolated zero-advance days.
    for field, states in (("operations_state", ("logged_stop", "logged_active")),
                          ("window_state", tuple(table.window_state.dropna().unique()))):
        for state in states:
            examples = days[full[days] & target.front_known[days] & (table[field].to_numpy()[days] == state)]
            if len(examples):
                result.add(examples[len(examples) // 2])
    return result


def write_case(folder, grid, day, history, fields, table):
    record = grid.case(day, "engineering_temporal")
    observed = grid.geometry.dated_available_from
    cutoff = np.datetime64(grid.dates[day], "D") - np.timedelta64(REPORT_LAG_DAYS, "D")
    use_dated = observed and cutoff >= np.datetime64(observed, "D")
    for key in ("outline_segments", "road_segments", "goaf_segments"):
        overlays = grid.geometry.overlays
        selected = f"dated_{key}" if use_dated and f"dated_{key}" in overlays else key
        record[key] = overlays[selected]
    record.update(history_advance_m=history[day], history_days_known=np.asarray(np.isfinite(history[day]).sum()),
                  operations_state=np.asarray(table.operations_state.iloc[day]), window_state=np.asarray(table.window_state.iloc[day]))
    for arm, (mass, rate) in fields.items():
        record.update({f"{arm}_xy": mass, f"{arm}_expected_count": np.asarray(rate),
                       f"{arm}_prob_any_xy": -np.expm1(-rate * mass)})
    np.savez_compressed(folder / f"{grid.dates[day]}.npz", **record)


def run_fold(plan, output, grids, tables, histories, views, device, previous=None):
    target = grids[plan.target]
    beta, shape_manifest = source_shape(plan, grids)
    donor_rates, target_rate, rate_manifest = rate_forecasts(plan, grids, tables)
    seeds = SEEDS
    if previous is None:
        sources = [value for name in plan.donors if (value := source_batch(grids[name], plan.train_masks[name], views[name], beta,
                                                                            donor_rates[name], device)) is not None]
        models = {arm: [train(sources, arm, seed, device) for seed in seeds] for arm in (SUMMARY, SEQUENCE)}
    else:
        models = previous
    output.mkdir(parents=True, exist_ok=True)
    example_folder = output / "cases"
    example_folder.mkdir(exist_ok=True)
    for arm, candidates in models.items():
        torch.save([model.cpu().state_dict() for model in candidates], output / f"{arm}.pt")
        for model in candidates:
            model.to(device)
    available = views[plan.target][0]
    days = np.flatnonzero(plan.target_mask)
    examples = case_days(target, days, available, tables[plan.target])
    coefficient_arrays = corrections(models, views[plan.target], device)
    evaluator = Evaluator(output, threshold_for(target.site))
    for day in days:
        fields = fields_at_day(target, beta, day, available[day], coefficient_arrays, float(target_rate[day]))
        for arm, (mass, rate) in fields.items():
            evaluator.score(target.site, day, arm, mass, rate, cohort="all_available")
            if available[day]:
                evaluator.score(target.site, day, arm, mass, rate, cohort="full_E14")
        if day in examples:
            write_case(example_folder, target, day, histories[plan.target], fields, tables[plan.target])
    summary = evaluator.finish(reference=SUMMARY)
    (output / "fit.json").write_text(json.dumps({"site": plan.target, "threshold_j": threshold_for(plan.target),
        "protocol": plan.protocol, "test_start": plan.test_start, "training_exclusive_cutoff": plan.training_exclusive_cutoff,
        "donors": {name: {"days": int(plan.train_masks[name].sum()),
                           "first": str(grids[name].dates[plan.train_masks[name]][0]),
                           "last": str(grids[name].dates[plan.train_masks[name]][-1]),
                           "full_E14_days": int((plan.train_masks[name] & views[name][0]).sum())} for name in plan.donors},
        "target_days": len(days), "target_full_E14_days": int(available[days].sum()),
        "target_fallback_days": int((~available[days]).sum()), "source_shape": shape_manifest, "base_beta": beta.tolist(),
        "fixed_rate": rate_manifest, "residual_spatial_features": RESIDUALS, "seeds": seeds, "epochs": EPOCHS,
        "history_policy": "Original engineering daily advance D-15 through D-2, between-block timing and 1/3/7/14-day summaries shared; control sorts within blocks. Partial or missing windows fall back to identical baseline fields and rates. Target seismic records enter only evaluation and overlays.",
        "prediction_pooling": "Three seeds, pooled Poisson intensity with shared rate and shape correction fits; all score dates fixed in advance.",
        "cases": target.dates[sorted(examples)].tolist()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{plan.protocol} {plan.target}: E14 {int(available[days].sum())}/{len(days)}, cases {len(examples)}", flush=True)
    return summary, models


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--targets", nargs="+", choices=("6306", "1208", "7303", "7304"))
    args = parser.parse_args()
    sites = load_all()
    grids = {name: SpatialGrid(site) for name, site in sites.items()}
    tables = {name: scenario_table(site) for name, site in sites.items()}
    histories = {name: engineering_history(engineering_inputs(site)) for name, site in sites.items()}
    views = {name: temporal_views(history) for name, history in histories.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    print(f"Engineering temporal ablation on {device}", flush=True)
    cached = {}
    for dirname, plans in (("engineering", whole_face_plans(sites)), ("engineering_forward", strict_plans(sites))):
        summaries = []
        for name, plan in plans.items():
            if args.targets and name not in args.targets:
                continue
            print(f"Running {plan.protocol} {name} with sources {plan.donors}", flush=True)
            key = (name, tuple(plan.donors), tuple(mask.tobytes() for mask in plan.train_masks.values()))
            summary, models = run_fold(plan, args.output / dirname / name, grids, tables, histories, views, device, cached.get(key))
            cached[key] = models
            summaries.append(summary)
        if summaries:
            pd.concat(summaries, ignore_index=True).to_csv(args.output / dirname / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
