"""Paired XY assessment of a bounded neural correction to a moving Gaussian."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chazhi_st_multiworkface_relative"))
from data import load_site
from evaluate import Scorer
from model import RelativeGaussian, axis_mass, physical_uniform
from run_transfer import frame_on


FLOOR = 0.05
CORRECTION_LIMIT = 0.9
SEEDS = (42, 137)
THRESHOLD = 10_000.0


def interpolation(edges, device):
    centers = (edges[1:] + edges[:-1]) / 2
    knots = centers[np.unique(np.r_[np.arange(0, len(centers), 4), len(centers) - 1])]
    right = np.searchsorted(knots, centers).clip(1, len(knots) - 1)
    left = right - 1
    fraction = ((centers - knots[left]) / (knots[right] - knots[left])).clip(0, 1)
    idx = np.stack((left, right), axis=1)
    weight = np.stack((1 - fraction, fraction), axis=1)
    matrix = np.zeros((len(centers), len(knots)), dtype=np.float32)
    np.put_along_axis(matrix, idx, weight, axis=1)
    return knots, torch.as_tensor(idx, dtype=torch.long, device=device), torch.as_tensor(weight, dtype=torch.float32, device=device), torch.as_tensor(matrix, device=device)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.coordinate = nn.Linear(4, 16)
        self.context = nn.Linear(6, 16, bias=False)
        self.decode = nn.Sequential(nn.SiLU(), nn.Linear(16, 12), nn.SiLU(), nn.Linear(12, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, uv, context):
        u, v = uv.unbind(-1)
        lane = 1 - (2 * v).abs()
        design = torch.stack((u, v, torch.tanh(u), lane), dim=-1)
        value = self.coordinate(design) + self.context(context)[:, None, None, :]
        return CORRECTION_LIMIT * torch.tanh(self.decode(value)[..., 0])


class SiteGrid:
    def __init__(self, site, base, location, scale, device):
        self.site = site
        self.device = device
        self.base = base
        self.frames = [frame_on(site, day) for day in range(len(site.dates))]
        self.ready = np.array([frame is not None for frame in self.frames])
        self.events = {day: np.flatnonzero((site.event_day == day) & (site.event_energy >= THRESHOLD))
                       for day in np.unique(site.event_day[site.event_energy >= THRESHOLD])}
        self.uniform = physical_uniform(site.edges)
        self.dx_dy = np.multiply.outer(np.diff(site.edges[0]), np.diff(site.edges[1]))
        self.x_knots, self.x_idx, self.x_weight, self.wx = interpolation(site.edges[0], device)
        self.y_knots, self.y_idx, self.y_weight, self.wy = interpolation(site.edges[1], device)
        self.y_cols = len(self.y_knots)
        values = features(site.advance)
        known = np.isfinite(values)
        stretch = np.where(known, (values - location) / scale, 0).clip(-3, 3)
        self.context = torch.as_tensor(np.column_stack((stretch, ~known)), dtype=torch.float32, device=device)
        widths = [np.diff(axis) / np.ptp(axis) for axis in site.edges]
        axes_x, axes_y, grid_x, grid_y = [], [], [], []
        for frame in self.frames:
            if frame is None:
                axes_x.append(widths[0]); axes_y.append(widths[1])
                grid_x.append(np.zeros(len(self.x_knots))); grid_y.append(np.zeros(len(self.y_knots)))
                continue
            x, y = frame.axes(*site.edges, base.transverse)
            fine_x = axis_mass(x, base.means[0], base.scales[0])
            fine_y = axis_mass(y, base.means[1], base.scales[1])
            axes_x.append(fine_x / fine_x.sum()); axes_y.append(fine_y / fine_y.sum())
            u, v = frame.axes(self.x_knots, self.y_knots, base.transverse)
            grid_x.append(((u - base.means[0]) / base.scales[0]).clip(-7, 7)); grid_y.append(v.clip(-3, 3))
        self.ax = torch.as_tensor(np.asarray(axes_x), device=device, dtype=torch.float32)
        self.ay = torch.as_tensor(np.asarray(axes_y), device=device, dtype=torch.float32)
        self.u = torch.as_tensor(np.asarray(grid_x), device=device, dtype=torch.float32)
        self.v = torch.as_tensor(np.asarray(grid_y), device=device, dtype=torch.float32)
        self.uniform_tensor = torch.as_tensor(self.uniform, device=device, dtype=torch.float32)

    def residual_knots(self, model, days):
        u, v = self.u[days], self.v[days]
        coordinates = torch.stack((u[:, :, None].expand(-1, -1, v.shape[1]),
                                   v[:, None, :].expand(-1, u.shape[1], -1)), dim=-1)
        return model(coordinates, self.context[days])

    def loss(self, model, days, regularize=False):
        arrays = [self.site.event_cells[self.events[int(day)]] for day in days]
        max_events = max(map(len, arrays))
        cells = np.zeros((len(days), max_events, 2), dtype=np.int64)
        mask = np.zeros((len(days), max_events), dtype=bool)
        for index, values in enumerate(arrays):
            cells[index, :len(values)] = values
            mask[index, :len(values)] = True
        x, y = torch.as_tensor(cells, device=self.device).unbind(-1)
        keep = torch.as_tensor(mask, device=self.device)
        axis_x, axis_y = self.ax[days], self.ay[days]
        weights = (axis_x @ self.wx)[:, :, None] * (axis_y @ self.wy)[:, None, :]
        r = self.residual_knots(model, days)
        factor = r.exp()
        norm = (weights * factor).sum(dim=(1, 2))
        node_idx = self.x_idx[x][..., :, None] * self.y_cols + self.y_idx[y][..., None, :]
        node_w = self.x_weight[x][..., :, None] * self.y_weight[y][..., None, :]
        knot_factors = factor.flatten(1).gather(1, node_idx.flatten(1)).reshape_as(node_idx)
        at_event = (knot_factors * node_w).sum(dim=(-2, -1))
        gaussian = axis_x.gather(1, x) * axis_y.gather(1, y)
        p = (1 - FLOOR) * gaussian * at_event / norm[:, None] + FLOOR * self.uniform_tensor[x, y]
        nll = -p[keep].log()
        penalty = 0.025 * (weights * r.square()).sum(dim=(1, 2)).mean() if regularize else 0
        return nll.mean() + penalty, nll.detach()

    @torch.inference_mode()
    def field(self, day, ensemble=()):
        frame = self.frames[day]
        if frame is None:
            return self.uniform.copy()
        if not ensemble:
            return self.base.field(self.site.edges, frame)
        render = self.ax[day, :, None] * self.ay[day, None, :]
        result = torch.zeros_like(render)
        for model in ensemble:
            residual = self.residual_knots(model, [day])[0].exp()
            adjusted = render * (self.wx @ residual @ self.wy.T)
            result += adjusted / adjusted.sum()
        result = (1 - FLOOR) * result.double() / len(ensemble) + FLOOR * self.uniform_tensor
        return (result / result.sum()).cpu().numpy()


def features(advance):
    values = np.asarray(advance, dtype=float) / np.array([1, 3, 7])
    return np.log1p(np.where(values >= 0, values, np.nan))


def fit_inputs(site, train_mask):
    mask = train_mask[site.event_day] & (site.event_energy >= THRESHOLD)
    samples = []
    for d in np.unique(site.event_day[mask]):
        frame = frame_on(site, d)
        if frame is not None:
            samples.append(frame.transform(site.event_xy[mask & (site.event_day == d)], "width_fraction"))
    relative = np.concatenate(samples)
    values = features(site.advance[train_mask])
    location = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0)
    return RelativeGaussian.fit(relative), location, np.where(scale > 1e-8, scale, 1), len(relative)


def batches(days, n=16):
    return (days[start:start + n] for start in range(0, len(days), n))


def train_model(grid, train, val, seed, epochs, final_epoch=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Residual().to(grid.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    trace = []
    best_iteration, best_score, saved = 0, float("inf"), None
    for epoch in range(1 + (epochs if final_epoch is None else final_epoch)):
        if epoch:
            model.train()
            for group in batches(rng.permutation(train)):
                optimizer.zero_grad(set_to_none=True)
                loss, _ = grid.loss(model, group, regularize=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
        if final_epoch is not None:
            continue
        model.eval()
        with torch.inference_mode():
            losses = [grid.loss(model, group)[1].cpu().numpy() for group in batches(val)]
        score = float(np.concatenate(losses).mean())
        trace.append({"seed": seed, "epoch": epoch, "validation_nll": score})
        if score < best_score - 1e-5:
            best_iteration, best_score, saved = epoch, score, deepcopy(model.state_dict())
        if epoch - best_iteration >= 10:
            break
    if final_epoch is None:
        model.load_state_dict(saved)
    return model.eval(), (best_iteration if final_epoch is None else final_epoch), trace


def positive_with_frame(grid, mask):
    return np.asarray([d for d in sorted(grid.events) if mask[d] and grid.ready[d]], dtype=int)


def footprint(field, grid):
    area = grid.dx_dy.ravel()
    order = np.argsort(-field.ravel() / area, kind="stable")
    cumulative = np.cumsum(field.ravel()[order])
    area_sorted = area[order]
    return [float(area_sorted[:np.searchsorted(cumulative, share) + 1].sum()) for share in (0.5, 0.8)]


def run_case(tag, source, target, train, val, target_masks, tuning, device, output):
    print(f"Training {tag}", flush=True)
    fresh_grid = SiteGrid(source, *fit_inputs(source, train)[:3], device)
    train_days, val_days = positive_with_frame(fresh_grid, train), positive_with_frame(fresh_grid, val)
    if len(val_days) < 2:
        raise ValueError(f"The source validation cohort for {tag} is too small")
    ensembles, chosen, traces = [], [], []
    for seed in SEEDS:
        model, best_epoch, trace = train_model(fresh_grid, train_days, val_days, seed, 42)
        ensembles.append(model)
        chosen.append(best_epoch)
        traces.extend(trace)
    if tuning:
        full = train | val
        base, location, scale, fitting_events = fit_inputs(source, full)
        fresh_grid = SiteGrid(source, base, location, scale, device)
        full_days = positive_with_frame(fresh_grid, full)
        ensembles = [train_model(fresh_grid, full_days, (), seed, 42, epoch)[0] for seed, epoch in zip(SEEDS, chosen, strict=True)]
    else:
        base, location, scale, fitting_events = fit_inputs(source, train)
    case = output / tag
    case.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(traces).to_csv(case / "validation_traces.csv", index=False)
    for seed, model in zip(SEEDS, ensembles, strict=True):
        torch.save(model.state_dict(), case / f"residual_seed{seed}.pt")
    (case / "locked_model.json").write_text(json.dumps({"base": asdict(base), "source": source.name, "target": target.name,
        "source_train_events": fitting_events, "location": location.tolist(), "scale": scale.tolist(),
        "source_training_first": str(source.dates[train][0]), "source_training_last": str(source.dates[train][-1]),
        "source_validation_first": str(source.dates[val][0]), "source_validation_last": str(source.dates[val][-1]),
        "source_validation_c_d": sum(len(fresh_grid.events[d]) for d in val_days), "selected_epochs": chosen,
        "source_refit_at_locked_epochs": tuning, "relative_coordinate": "horizontal X from engineering front, Y ratio of workface width",
        "holdout_labels": "Used only in scoring; never in model fitting, geometry or epoch selection"}, indent=2) + "\n", encoding="utf-8")
    predict = SiteGrid(target, base, location, scale, device)
    scorers = {name: Scorer(target, case / name) for name in target_masks}
    chosen_date = "2023-06-09" if target.name == "6306" else "2023-04-01"
    footprints = []
    for day in np.flatnonzero(np.logical_or.reduce(list(target_masks.values()))):
        mass = {"gaussian": predict.field(day), "neural_residual": predict.field(day, ensembles)}
        for cohort, scorer in scorers.items():
            if not target_masks[cohort][day]:
                continue
            for arm, field in mass.items():
                area_50, area_80 = footprint(field, predict)
                scorer.add(arm, day, field, None)
                footprints.append({"cohort": cohort, "date": target.dates[day], "model": arm,
                                   "area_50pct_probability_m2": area_50, "area_80pct_probability_m2": area_80})
        if target.dates[day] == chosen_date and predict.frames[day] is not None:
            frame = predict.frames[day]
            marks = target.event_xy[(target.event_day == day) & (target.event_energy >= THRESHOLD)]
            np.savez_compressed(case / "example.npz", date=chosen_date, site=target.name, x=target.edges[0], y=target.edges[1],
                face=frame.front_x, y_min=frame.center_y-frame.width/2, y_max=frame.center_y+frame.width/2,
                points=marks, **mass)
    pd.DataFrame(footprints).to_csv(case / "probability_areas.csv", index=False)
    for cohort, scorer in scorers.items():
        scorer.finish(reference="gaussian")
        print(pd.read_csv(case / cohort / "summary.csv")[["model", "events", "mass_nll", "hit_1", "hit_5"]].to_string(index=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "neural")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = load_site("6306")
    target = load_site("1208")
    run_case("6306_local", source, source, source.strict & (source.split == "train"),
             source.strict & (source.split == "validation"), {"heldout": source.strict & (source.split == "evaluation")}, False, device, args.output)
    run_case("1208_local", target, target, target.strict & (target.split == "train"),
             target.strict & (target.split == "validation"), {"heldout": target.strict & (target.split == "evaluation")}, False, device, args.output)
    run_case("6306_to_1208", source, target, source.strict & (source.dates <= "2021-06-30"),
             source.strict & (source.dates > "2021-06-30") & (source.dates <= "2021-12-31"),
             {"full": target.eligible, "standard": target.strict & (target.split == "evaluation")}, True, device, args.output)


if __name__ == "__main__":
    main()
