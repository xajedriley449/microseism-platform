"""Train a standalone next-day energy model from nine historical joule fields."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F

from direct_energy_data import HISTORY_DAYS, THRESHOLDS, VIEWS, load_site
from direct_energy_count_reference import add_count_reference
from train_energy_spatial_head import BUDGETS, budget_hits, uniform_hits


OUTPUT = Path(__file__).resolve().parent / "direct_energy_experiment"
HISTORY_SMOOTH_M = (7., 22., 22.)
REFERENCE_SMOOTH_M = (10., 40., 40.)
ILLUSTRATION_DATES = {"6306": "2023-07-10", "1208": "2023-05-16"}


class Inputs:
    def __init__(self, site):
        self.days = [site.day(day) for day in site.cohort.day]
        self.by_split = {split: np.flatnonzero(site.cohort.split.eq(split)) for split in site.splits}
        self.first = self.days[0].day - HISTORY_DAYS
        length = self.days[-1].day - self.first
        self.frame_index = np.array([day.day - self.first for day in self.days])[:, None] + np.arange(-HISTORY_DAYS, 0)
        self.frames = {name: np.zeros((length, 2, *shape), dtype=np.float16)
                       for name, shape in site.view_shapes.items()}
        self.totals = np.zeros((length, 2), dtype=np.float64)
        self.actual = np.array([day.actual_j for day in self.days])
        self.scale_j = max(self.actual[self.by_split["train"]].mean(), site.threshold_j)
        # The two channels are sums of raw J below and at/above the threshold.
        widths = [np.median(np.diff(axis)) for axis in site.edges_xyz[::-1]]
        sigma = np.asarray(HISTORY_SMOOTH_M) / widths
        for index, (start, stop) in enumerate(zip(*[
            np.searchsorted(site.event_day, np.arange(self.first + offset, self.first + offset + length))
            for offset in (0, 1)
        ], strict=True)):
            if start == stop:
                continue
            energy = site.event_energy_j[start:stop]
            coords = site.event_voxels_zyx[start:stop]
            high = (energy >= site.threshold_j).astype(np.intp)
            self.totals[index] = np.bincount(high, weights=energy, minlength=2)
            for view, axes in VIEWS.items():
                shape = site.view_shapes[view]
                plane = np.zeros((2, *shape), dtype=np.float64)
                np.add.at(plane, (high, coords[:, axes[0]], coords[:, axes[1]]), energy)
                np.testing.assert_allclose(plane.sum(axis=(1, 2)), self.totals[index], rtol=1e-11)
                smoothed = gaussian_filter(plane, sigma=(0., sigma[axes[0]], sigma[axes[1]]), mode="reflect")
                transformed = np.log1p(smoothed / (site.threshold_j / 40.))
                self.frames[view][index] = transformed
        np.testing.assert_allclose(
            self.totals[self.frame_index, 1].mean(axis=1),
            [day.recent9_j for day in self.days], rtol=1e-11, atol=1e-8,
        )

    def features(self, rows, device):
        frames = self.frame_index[rows]
        planes = tuple(
            torch.as_tensor(views[frames].reshape(len(rows), 18, *views.shape[-2:]), device=device)
            .float().contiguous(memory_format=torch.channels_last)
            for views in self.frames.values()
        )
        totals = np.log1p(self.totals[frames] / self.scale_j).reshape(len(rows), 18)
        totals = torch.as_tensor(totals, dtype=torch.float32, device=device)
        return planes, totals

    def batch(self, rows, device):
        planes, totals = self.features(rows, device)
        y = torch.as_tensor(self.actual[rows] / self.scale_j, dtype=torch.float32, device=device)
        positions = np.concatenate([self.days[i].targets_zyx for i in rows])
        owners = np.repeat(np.arange(len(rows)), [self.days[i].n_cd for i in rows])
        shares = np.concatenate([self.days[i].energy_j / self.days[i].actual_j
                                 for i in rows if self.days[i].n_cd]) if len(owners) else np.empty(0)
        index = torch.as_tensor(np.column_stack((owners, positions)), dtype=torch.int64, device=device)
        weights = torch.as_tensor(shares, dtype=torch.float32, device=device)
        positive = sum(bool(self.days[i].n_cd) for i in rows)
        return planes, totals, y, index.T, weights, positive


class EnergyNetwork(nn.Module):
    def __init__(self, edges, mean_j, scale_j):
        super().__init__()
        self.views = nn.ModuleList([
            nn.Sequential(nn.Conv2d(18, 8, 3, padding=1), nn.SiLU(),
                          nn.Conv2d(8, 8, 3, padding=1), nn.SiLU())
            for _ in VIEWS
        ])
        self.readouts = nn.ModuleList([nn.Conv2d(8, 1, 1) for _ in VIEWS])
        self.total = nn.Sequential(nn.Linear(18 + 24, 24), nn.SiLU(), nn.Linear(24, 1))
        for layer in self.readouts:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.total[-1].weight)
        nn.init.constant_(self.total[-1].bias, float(np.log(np.expm1(max(mean_j / scale_j, .01)))))
        for axis, values in zip("xyz", edges, strict=True):
            self.register_buffer(f"d{axis}", torch.tensor(np.diff(values), dtype=torch.float32))
        self.spatial_strength = nn.Parameter(torch.zeros(3))

    def forward(self, planes, totals):
        logits, pooled = [], []
        for spatial, readout, strength, energies in zip(self.views, self.readouts, self.spatial_strength, planes, strict=True):
            values = spatial(energies)
            history = energies.reshape(len(energies), 9, 2, *energies.shape[-2:]).mean(dim=(1, 2))
            logit = readout(values).squeeze(1) + (1 + strength) * history
            logits.append(8. * torch.tanh(logit / 8.))
            pooled.append(values.amax(dim=(2, 3)))
        daily = F.softplus(self.total(torch.cat([totals, *pooled], dim=1)).squeeze(-1))
        return daily, logits

    def event_log_mass(self, logits, index):
        # Exact volume normalization, contracting z before summing over (y,x).
        xy, xz, yz = [plane - plane.amax(dim=(1, 2), keepdim=True) for plane in logits]
        cross = torch.bmm(yz.exp().transpose(1, 2), xz.exp() * self.dz[None, :, None])
        normalization = (xy.exp() * cross * self.dy[None, :, None] * self.dx[None, None, :]).sum(dim=(1, 2))
        batch, z, y, x = index
        return (xy[batch, y, x] + xz[batch, z, x] + yz[batch, z, y]
                + (self.dz[z] * self.dy[y] * self.dx[x]).log() - normalization[batch].log())


def mean_square(actual, predicted):
    return float(np.mean(np.square(actual - predicted)))


def train(inputs, site, device, args, directory):
    train_rows = inputs.by_split["train"]
    val_rows = inputs.by_split["validation"]
    model = EnergyNetwork(site.edges_xyz, inputs.actual[train_rows].mean(), inputs.scale_j).to(
        device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=.005)
    val_reference = mean_square(inputs.actual[val_rows], np.array([inputs.days[i].recent9_j for i in val_rows]))
    rng = np.random.default_rng(args.seed)
    scores = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = rng.permutation(train_rows)
        for start in range(0, len(shuffled), args.batch_size):
            batch = shuffled[start:start + args.batch_size]
            planes, totals, actual, index, weight, positive = inputs.batch(batch, device)
            predicted, logits = model(planes, totals)
            loss = F.mse_loss(predicted, actual)
            if positive:
                loss = loss - .35 * (weight * model.event_log_mass(logits, index)).sum() / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            forecasts, spatial = [], []
            for start in range(0, len(val_rows), args.batch_size):
                planes, totals, _, index, weights, positive = inputs.batch(val_rows[start:start + args.batch_size], device)
                daily, logits = model(planes, totals)
                forecasts.extend(daily.cpu().numpy() * inputs.scale_j)
                if positive:
                    sums = torch.zeros(len(daily), device=device).index_add_(
                        0, index[0], -weights * model.event_log_mass(logits, index)
                    )
                    spatial.extend(sums[sums > 0].cpu().numpy())
        mse = mean_square(inputs.actual[val_rows], np.asarray(forecasts))
        nll = float(np.mean(spatial))
        score = np.sqrt(mse / max(val_reference, 1.)) + .25 * nll
        scores.append({"epoch": epoch, "validation_rmse_j": np.sqrt(mse),
                       "validation_equal_day_nll": nll, "selection_score": score})
        if score < best:
            best = score
            torch.save(model.state_dict(), directory / "model.pt")
        print(f"{site.name} epoch {epoch}/{args.epochs} val RMSE={np.sqrt(mse):.0f} J, energy share NLL={nll:.4f}", flush=True)
    results = pd.DataFrame(scores)
    results.to_csv(directory / "training.csv", index=False)
    model.load_state_dict(torch.load(directory / "model.pt", map_location=device, weights_only=True))
    model.eval()
    return model, int(results.loc[results.selection_score.idxmin(), "epoch"])


def voxel_volumes(site):
    dx, dy, dz = [np.diff(axis) for axis in site.edges_xyz]
    return dz[:, None, None] * dy[None, :, None] * dx[None, None, :]


def dense_mass(logits, volumes):
    xy, xz, yz = [value[0].cpu().numpy() for value in logits]
    score = xz[:, None, :] + yz[:, :, None]
    score += xy[None, :, :]
    np.exp(score, out=score)
    np.multiply(score, volumes, out=score)
    score /= score.sum(dtype=np.float64)
    return score


def history_mass(site, day, volumes):
    points, energy = site.history_events(day, "target")
    unique, assignments = np.unique(points, axis=0, return_inverse=True)
    energy = np.bincount(assignments, weights=energy, minlength=len(unique))
    total = energy.sum()
    mass = (volumes * ((.02 if total else 1.) / volumes.sum())).astype(np.float32)
    if not total:
        return mass
    centers = [(axis[:-1] + axis[1:]) * .5 for axis in site.edges_xyz[::-1]]
    widths = [np.diff(axis) for axis in site.edges_xyz[::-1]]
    for position, amount in zip(unique, energy, strict=True):
        windows, kernels = [], []
        for index, axis, width, sigma in zip(position, centers, widths, REFERENCE_SMOOTH_M, strict=True):
            distance = axis[index]
            start, stop = np.searchsorted(axis, (distance - 3. * sigma, distance + 3. * sigma))
            segment = slice(start, stop)
            kernel = np.exp(-.5 * np.square((axis[segment] - distance) / sigma)) * width[segment]
            windows.append(segment)
            kernels.append(kernel / kernel.sum())
        z, y, x = kernels
        mass[tuple(windows)] += (.98 * amount / total) * z[:, None, None] * y[None, :, None] * x[None, None, :]
    mass /= mass.sum(dtype=np.float64)
    return mass


def records(name, site, day, field, volumes):
    index = tuple(day.targets_zyx.T)
    if not np.isclose(field.sum(dtype=np.float64), 1., atol=1e-6):
        raise ValueError(f"{site.name} {day.date} {name} energy shares do not sum to one")
    if site.name == "6306":
        hits = budget_hits(field, day.targets_zyx, volumes, site.name)
    elif site.name in ("7303", "7304"):
        # The archived Zhao Lou grids rank equal scores in XYZ order.
        field_xyz = field.transpose(2, 1, 0)
        hits = uniform_hits(field_xyz, np.ravel_multi_index(index[::-1], field_xyz.shape))
    else:
        hits = uniform_hits(field, np.ravel_multi_index(index, field.shape))
    return pd.DataFrame({"site": site.name, "date": day.date, "event_id": day.event_ids,
                         "model": name, "observed_j": day.energy_j, "nll_mass": -np.log(field[index]),
                         **{f"hit_{budget:g}": values.astype(int) for budget, values in zip(BUDGETS, hits, strict=True)}})


def save_example(directory, site, day, maps):
    values = {"site": site.name, "date": day.date}
    for axis, edges in zip("xyz", site.edges_xyz, strict=True):
        values[f"{axis}_edges"] = edges
    for name, grid, total in maps:
        for view, axis in (("xy", 0), ("xz", 1), ("yz", 2)):
            projection = grid.sum(axis=axis, dtype=np.float64) * total
            values[f"{name}_{view}_j"] = projection
            np.testing.assert_allclose(projection.sum(), total, rtol=1e-6, atol=1e-8)
    np.savez_compressed(directory / "example_projections.npz", **values)


def export_energy_field(directory, site, date, total_j, share):
    expected = np.multiply(share, total_j, dtype=np.float32)
    np.testing.assert_allclose(expected.sum(dtype=np.float64), total_j, rtol=1e-6, atol=1e-8)
    output = directory / f"forecast_{date}_zyx.npz"
    x, y, z = site.edges_xyz
    np.savez_compressed(output, site=site.name, date=date, threshold_j=site.threshold_j,
                        x_edges=x, y_edges=y, z_edges=z, expected_total_j=total_j,
                        energy_share_zyx=share, expected_energy_j_zyx=expected)
    return output


def evaluate(model, inputs, site, device, args, directory):
    volumes = voxel_volumes(site)
    columns = []
    events = []
    test_positive = [inputs.days[i] for i in inputs.by_split["evaluation"] if inputs.days[i].n_cd]
    example = ILLUSTRATION_DATES.get(site.name, test_positive[len(test_positive) // 2].date)
    for split, indices in inputs.by_split.items():
        if split == "train":
            continue
        for start in range(0, len(indices), args.batch_size):
            block = indices[start:start + args.batch_size]
            planes, totals, _, index, _, _ = inputs.batch(block, device)
            with torch.inference_mode():
                daily, logits = model(planes, totals)
                event_nll = -model.event_log_mass(logits, index).cpu().numpy()
            for offset, row in enumerate(block):
                day = inputs.days[row]
                predicted = float(daily[offset].item() * inputs.scale_j)
                columns.append({"site": site.name, "split": "val" if split == "validation" else "eval",
                                "date": day.date, "actual_j": day.actual_j, "predicted_j": predicted,
                                "history9_j": day.recent9_j, "event_count": day.n_cd})
                if split != "evaluation" or not day.n_cd:
                    continue
                count = day.n_cd
                new = dense_mass([plane[offset:offset + 1] for plane in logits], volumes)
                reference = history_mass(site, day.day, volumes)
                direct = records("direct_energy", site, day, new, volumes)
                first = sum(inputs.days[i].n_cd for i in block[:offset])
                np.testing.assert_allclose(direct.nll_mass, event_nll[first:first + count], atol=4e-4, rtol=0)
                events += [direct, records("history9_energy", site, day, reference, volumes)]
                if day.date == example:
                    save_example(directory, site, day, [
                        ("direct_energy", new, predicted),
                        ("history9_energy", reference, day.recent9_j),
                        ("observed", day.target_energy_grid(dtype=np.float64) / day.actual_j, day.actual_j),
                    ])
                    export_energy_field(directory, site, day.date, predicted, new)
    pd.DataFrame(columns).to_csv(directory / "daily.csv", index=False)
    result = pd.concat(events, ignore_index=True)
    result = add_count_reference(site.name, result).loc[:, result.columns]
    result.to_csv(directory / "spatial_events.csv", index=False)


def forecast(args, directory, site, inputs, device):
    with (directory / "protocol.json").open(encoding="utf-8") as file:
        saved = json.load(file)
    if saved["provenance"] != site.provenance:
        raise ValueError(f"The current {site.name} catalogue differs from the model's training catalogue")
    date = args.date
    rows = np.flatnonzero(site.cohort.date.eq(date))
    if len(rows) != 1:
        raise ValueError(f"Date {date} is outside the frozen {site.name} cohort")
    model = EnergyNetwork(site.edges_xyz, inputs.scale_j, inputs.scale_j).to(
        device, memory_format=torch.channels_last
    )
    model.load_state_dict(torch.load(directory / "model.pt", map_location=device, weights_only=True))
    model.eval()
    with torch.inference_mode():
        frames, totals = inputs.features(rows, device)
        expected, logits = model(frames, totals)
        total_j = float(expected.item() * inputs.scale_j)
        share = dense_mass(logits, voxel_volumes(site))
    print(export_energy_field(directory, site, date, total_j, share), flush=True)


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    site = load_site(args.site)
    directory = args.output / site.name
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Opening {site.name} energy histories on {site.shape}, {device}", flush=True)
    inputs = Inputs(site)
    if args.date:
        forecast(args, directory, site, inputs, device)
        return
    model, epoch = train(inputs, site, device, args, directory)
    evaluate(model, inputs, site, device, args, directory)
    protocol = {"site": site.name, "threshold_j": site.threshold_j, "grid_zyx": site.shape,
                "seed": args.seed, "epochs": args.epochs, "selected_epoch": epoch,
                "input": "9 calendar days D−9 to D−1, two raw-joule sum planes split by site threshold, log1p after smoothing",
                "daily_loss": "mean squared error on train-mean-scaled raw daily J, including zeros",
                "spatial_loss": "energy-share cross entropy within each positive day, equal weight per positive day",
                "validation_score": "RMSE over reference RMSE plus 0.25 times equal-positive-day energy-share NLL",
                "spatial_reference": "9-day past above-threshold joule-weighted spatial kernel, 40×40×10 m, 2% volume floor",
                "split_summary": {name: {"days": len(rows), "events": int(sum(inputs.days[i].n_cd for i in rows)),
                                         "positive_days": int(sum(bool(inputs.days[i].n_cd) for i in rows)),
                                         "from": inputs.days[rows[0]].date, "through": inputs.days[rows[-1]].date}
                                  for name, rows in inputs.by_split.items()},
                "provenance": site.provenance}
    (directory / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{site.name} completed, selected epoch {epoch}: {directory}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=THRESHOLDS)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--date", help="Export a three-dimensional forecast for this cohort date using the saved model")
    main(parser.parse_args())

