"""Engineering-only XY fields, with optional auxiliary event-energy supervision."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SOURCE = Path(__file__).resolve().parents[1] / "chazhi_st_four_face_engineering"
sys.path.insert(0, str(SOURCE))
sys.path.append(str(SOURCE.parent / "chazhi_st_multiworkface_relative"))
from field_net import FLOOR, features, standardization

from fixed_protocol import threshold_for
from geometry_data import load_geometry


def axis_basis(edges):
    centers = (edges[:-1] + edges[1:]) / 2
    take = np.unique(np.r_[np.arange(0, len(centers), 2), len(centers) - 1])
    knots = centers[take]
    right = np.searchsorted(knots, centers).clip(1, len(knots) - 1)
    left = right - 1
    fraction = (centers - knots[left]) / (knots[right] - knots[left])
    indices = np.column_stack((left, right))
    weights = np.column_stack((1 - fraction, fraction))
    matrix = np.zeros((len(centers), len(knots)), dtype=np.float32)
    np.put_along_axis(matrix, indices, weights, axis=1)
    return take, knots, indices, weights, matrix


class Scene:
    def __init__(self, site, device, loc, scale):
        self.site, self.device = site, device
        x, y = site.edges[:2]
        dx, dy = np.diff(x), np.diff(y)
        tx, x_nodes, ix, bx, wx = axis_basis(x)
        ty, y_nodes, iy, by, wy = axis_basis(y)
        self.wx, self.wy = self.tensor(wx), self.tensor(wy)
        self.ix, self.iy = (torch.as_tensor(m, device=device) for m in (ix, iy))
        self.bx, self.by = self.tensor(bx), self.tensor(by)
        self.area = self.tensor(dx[:, None] * dy[None, :])
        self.total_area = float(np.ptp(x) * np.ptp(y))
        self.node_area = self.tensor((dx @ wx)[:, None] * (dy @ wy)[None, :])
        self.x = self.tensor(x_nodes[None, :, None])
        self.y = self.tensor(y_nodes[None, None, :])
        self.shape = len(tx), len(ty)

        geometry = load_geometry(site)
        self.geometry = geometry
        layers = np.asarray(geometry.static, dtype=np.float32)
        if not np.isfinite(layers).all() or layers.shape[1:] != (len(dx), len(dy)):
            raise ValueError(f"Invalid engineering layers for {site.name}: {layers.shape}")
        static = self.tensor(layers[:, tx][:, :, ty])
        start, stop, low, high = site.panel_bounds
        station = 2 * ((self.x - start) / (stop - start) - 0.5)
        lateral = 2 * (self.y - (low + high) / 2) / (high - low)
        panel_coordinates = (station.expand(1, *self.shape), lateral.expand(1, *self.shape))
        self.static = torch.cat((static, *panel_coordinates))
        self.dated_static = None
        if geometry.dated is not None:
            dated = self.tensor(geometry.dated[:, tx][:, :, ty])
            self.dated_static = torch.cat((dated, *panel_coordinates))
            dates = np.asarray(site.dates, dtype="datetime64[D]")
            published = np.datetime64(geometry.dated_available_from, "D")
            self.dated_known = torch.as_tensor(dates >= published + np.timedelta64(2, "D"), device=device)
        self.has_front = torch.as_tensor(np.isfinite(site.face_x + site.y_center + site.y_width)
                                         & (site.y_width > 0), device=device)
        self.front_x = self.tensor(np.nan_to_num(site.face_x))
        self.front_y = self.tensor(np.nan_to_num(site.y_center))
        self.front_width = self.tensor(np.nan_to_num(site.y_width).clip(min=1))
        self.direction = float(np.sign(stop - start))
        raw = features(site)
        known = np.isfinite(raw)
        scaled = np.where(known, (raw - loc) / scale, 0).clip(-3, 3)
        self.context = self.tensor(np.column_stack((scaled, ~known)))

    @property
    def n_channels(self):
        return len(self.static) + 6

    def tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def inputs(self, days):
        have = self.has_front[days, None, None]
        offset_x = self.direction * (self.x - self.front_x[days, None, None])
        offset_y = self.y - self.front_y[days, None, None]
        half_width = self.front_width[days, None, None] / 2
        beyond_tip = (offset_y.abs() - half_width).clamp(min=0)
        line_distance = (offset_x.square() + beyond_tip.square()).sqrt()
        relative_x = torch.asinh(offset_x / 100)
        relative_y = torch.asinh(offset_y / half_width)
        forward = torch.sigmoid(offset_x / 15)
        tip_distance = torch.asinh((half_width - offset_y.abs()) / 60)
        dynamic = torch.stack([v.expand(len(days), *self.shape) for v in
                               (relative_x, relative_y, torch.asinh(line_distance / 50),
                                forward, tip_distance, torch.ones_like(offset_x))], dim=1)
        dynamic = dynamic * have[:, None]
        static = self.static.expand(len(days), -1, -1, -1)
        if self.dated_static is not None:
            static = torch.where(self.dated_known[days, None, None, None], self.dated_static, static)
        return torch.cat((static, dynamic), dim=1), self.context[days]

    def event_basis(self, days, energies):
        rows = [np.flatnonzero(energies & (self.site.event_day == day)) for day in days]
        batch = np.repeat(np.arange(len(days)), [len(row) for row in rows])
        xy = self.site.event_cells[np.concatenate(rows), :2]
        if not len(xy):
            return None
        b, x, y = [torch.as_tensor(v, device=self.device) for v in (batch, *xy.T)]
        indices = self.ix[x, :, None] * self.shape[1] + self.iy[y, None, :]
        weights = self.bx[x, :, None] * self.by[y, None, :]
        return b, x, y, indices, weights

    def factors(self, logits):
        return (logits - logits.amax(dim=(-1, -2), keepdim=True)).exp()

    def event_nll(self, nodes, events):
        b, x, y, index, weights = events
        factor = self.factors(nodes)
        normalizer = (factor * self.node_area).sum(dim=(-1, -2))
        at_event = (weights * factor.flatten(1)[b[:, None, None], index]).sum(dim=(-1, -2))
        density_ratio = (1 - FLOOR) * self.total_area * at_event / normalizer[b] + FLOOR
        return -density_ratio.log().mean(), len(b)

    def mass(self, nodes):
        factor = self.factors(nodes)
        continuous = (self.wx @ factor @ self.wy.T) * self.area
        return (1 - FLOOR) * continuous / continuous.sum(dim=(-1, -2), keepdim=True) + FLOOR * self.area / self.total_area


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU())


class SpatialUNet(nn.Module):
    def __init__(self, channels, aux=False, context_dim=14):
        super().__init__()
        self.aux = aux
        self.at_node = block(channels, 12)
        self.at_20m = block(12, 16)
        self.at_40m = block(16, 24)
        self.context = nn.Sequential(nn.Linear(context_dim, 24), nn.SiLU(), nn.Linear(24, 24))
        self.up_20m = block(24 + 16, 16)
        self.up_node = block(16 + 12, 12)
        self.main = nn.Conv2d(12, 1, 1)
        self.secondary = nn.Conv2d(12, 2, 1) if aux else None
        nn.init.zeros_(self.main.weight)
        nn.init.zeros_(self.main.bias)

    def encode_grid(self, layers, context):
        fine = self.at_node(layers)
        middle = self.at_20m(F.avg_pool2d(fine, 2, ceil_mode=True))
        coarse = self.at_40m(F.avg_pool2d(middle, 2, ceil_mode=True)) + self.context(context)[:, :, None, None]
        middle = self.up_20m(torch.cat((F.interpolate(coarse, size=middle.shape[-2:], mode="bilinear", align_corners=False), middle), dim=1))
        return self.up_node(torch.cat((F.interpolate(middle, size=fine.shape[-2:], mode="bilinear", align_corners=False), fine), dim=1))

    def forward(self, layers, context):
        fine = self.encode_grid(layers, context)
        main = self.main(fine)
        if self.secondary is not None and self.training:
            return torch.cat((main, self.secondary(fine)), dim=1)
        return main


def energy_masks(site, threshold=None):
    threshold = threshold_for(site) if threshold is None else threshold
    energy = site.event_energy
    return energy >= threshold, (energy >= 100) & (energy < 1000), (energy >= 1000) & (energy < threshold)


def label_days(site, days, mask):
    return np.intersect1d(days, site.event_day[mask], assume_unique=False)


def chronological_split(source, fraction=0.8):
    training, validation = [], []
    for site in source:
        eligible = np.flatnonzero(site.eligible)
        split = int(len(eligible) * fraction)
        training.append(eligible[:split])
        validation.append(eligible[split:])
    return training, validation


@torch.inference_mode()
def validation_nll(model, scenes, dates, labels, batch_size):
    model.eval()
    loss, count = 0.0, 0
    for scene, days, arms in zip(scenes, dates, labels, strict=True):
        days = label_days(scene.site, days, arms[0])
        for offset in range(0, len(days), batch_size):
            batch = days[offset:offset + batch_size]
            estimate = model(*scene.inputs(batch))[:, 0]
            nll, n = scene.event_nll(estimate, scene.event_basis(batch, arms[0]))
            loss += float(nll) * n
            count += n
    if not count:
        raise RuntimeError("No primary events in chronological source validation")
    return loss / count


def train_model(sites, threshold, aux, epochs, seed, device, output, batch_size=8, max_main_days=64,
                fixed=False, early_only=False, primary_loss_factory=None,
                scene_factory=None, model_factory=SpatialUNet):
    training, validation = chronological_split(sites)
    all_dates = [np.flatnonzero(s.eligible) for s in sites]
    labels = [energy_masks(s, threshold) for s in sites]

    def fit(days_by_site, max_epochs, select):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        pairs = [(s, np.isin(np.arange(len(s.dates)), days)) for s, days in zip(sites, days_by_site, strict=True)]
        loc, scale = standardization(pairs)
        scenes = ([Scene(s, device, loc, scale) for s in sites] if scene_factory is None
                  else [scene_factory(s, device, loc, scale, pairs) for s in sites])
        primary_losses = [scene.event_nll if primary_loss_factory is None else primary_loss_factory(scene)
                          for scene in scenes]
        model = model_factory(scenes[0].n_channels, aux=aux).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.01)
        eligible = []
        for s, days, masks in zip(sites, days_by_site, labels, strict=True):
            positives = label_days(s, days, masks[0])
            extra = np.setdiff1d(label_days(s, days, masks[1] | masks[2]), positives)
            eligible.append((positives, extra))
        best_nll, best_epoch, trace = float("inf"), 0, []
        for epoch in range(1, max_epochs + 1):
            model.train()
            batches = []
            for index, (positives, extra) in enumerate(eligible):
                selected = rng.choice(positives, min(max_main_days, len(positives)), replace=False)
                if aux:
                    selected = np.r_[selected, rng.choice(extra, min(16, len(extra)), replace=False)]
                    rng.shuffle(selected)
                batches.extend((index, selected[i:i + batch_size]) for i in range(0, len(selected), batch_size))
            rng.shuffle(batches)
            for index, batch in batches:
                scene = scenes[index]
                prediction = model(*scene.inputs(batch))
                losses = []
                for head, mask in enumerate(labels[index][:prediction.shape[1]]):
                    events = scene.event_basis(batch, mask)
                    objective = primary_losses[index] if head == 0 else scene.event_nll
                    losses.append(objective(prediction[:, head], events)[0] if events is not None else None)
                secondary = [value for value in losses[1:] if value is not None]
                loss = prediction.square().mean() * 0.001
                if losses[0] is not None:
                    loss = loss + losses[0]
                if secondary:
                    loss = loss + 0.2 * torch.stack(secondary).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
            if select:
                nll = validation_nll(model, scenes, validation, labels, batch_size)
                trace.append(nll)
                if nll < best_nll - 0.002:
                    best_nll, best_epoch = nll, epoch
                if epoch - best_epoch >= 6:
                    break
        return model.eval(), loc, scale, best_epoch, trace

    selected, history = epochs, []
    if not fixed:
        _, _, _, selected, history = fit(training, epochs, True)
        print(f"  aux={aux} source-selected epoch={selected}, validation relative NLL={history[selected-1]:.4f}", flush=True)
    model, loc, scale, _, _ = fit(training if early_only else all_dates, selected, False)
    if output is not None:
        torch.save({"weights": model.state_dict(), "channels": model.at_node[0].in_channels,
                    "aux": aux, "epoch": selected, "source_validation_nll": history,
                    "source_thresholds_j": {s.name: threshold_for(s) if threshold is None else threshold for s in sites},
                    "seed": seed, "primary_loss": primary_loss_factory.__name__ if primary_loss_factory else "event_nll",
                    "loc": loc, "scale": scale}, output)
    return model, loc, scale


def load_model(path, device, source_thresholds=None, *, seed=None, primary_loss=None):
    package = torch.load(path, map_location="cpu")
    if source_thresholds is not None and package.get("source_thresholds_j") != source_thresholds:
        raise ValueError(f"Checkpoint {path} was trained with a different energy protocol")
    if (seed is not None and package.get("seed") != seed
            or primary_loss is not None and package.get("primary_loss") != primary_loss):
        raise ValueError(f"Checkpoint {path} was trained with a different seed or loss")
    model = SpatialUNet(package["channels"], aux=package["aux"]).to(device)
    model.load_state_dict(package["weights"])
    return model.eval(), package["loc"], package["scale"]
