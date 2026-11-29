"""Train causal 2-D features and compare exact projected residuals for 1208."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
EVENT_PROCESS = WORKSPACE / "chazhi_st_event_process"
MAIN = WORKSPACE / "chazhi_1208_new6"
sys.path[:0] = [str(EVENT_PROCESS), str(EVENT_PROCESS / "results/v4_energy_attribution"),
                str(EVENT_PROCESS / "results/v3_marked_process"),
                str(WORKSPACE / "chazhi_st_adaptive_octree/adaptive_kde")]
from catalog import load_site
from frozen_v3 import FrozenComponents, frozen_mark_grid, load_frozen
from kernel_adaptation import rescale_frozen, scales_from_history
from kernels import KernelLibrary, KernelSetting
from activity import MarkModel
from run_attribution import canonical_index


SEEDS = (42, 43, 44)
VIEWS = ("XY", "XZ", "YZ")
DISPLAY = {"dual": VIEWS[:2], "triple": VIEWS}
AXES = {"XY": (1, 2), "XZ": (0, 2), "YZ": (0, 1)}
BUDGETS = {"1": 0.01, "2p5": 0.025, "5": 0.05, "10": 0.10}
WARM_EPOCHS = 5
ADAPT_EPOCHS = 25
LOG_VOLUME = math.log(125.0)
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(name, payload):
    (HERE / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Prior:
    def __init__(self, site, face, config=None):
        self.site, self.face = site, face
        self.dates = np.array([d.isoformat() for d in site.dates])
        self.events_days = site.times.astype(int)
        base_train = site.strict & (site.split == "train")
        core = base_train & (self.dates <= "2023-01-31")
        feb = base_train & (self.dates >= "2023-02-01") & (self.dates <= "2023-02-28")
        if (int(core.sum()), int(feb.sum())) != (213, 28):
            raise ValueError("Unexpected statistical prior fitting calendar")
        self.library = KernelLibrary(replace(site, split=np.where(feb, "validation", site.split)), core)
        self.counts = np.bincount(self.events_days, minlength=len(site.dates))
        self.cd = np.bincount(self.events_days[site.energy_j >= 10000], minlength=len(site.dates))
        self.x, _, self.z = tuple((edge[1:] + edge[:-1]) / 2 for edge in site.edges)
        if config is None:
            setting, kernel_audit = self.library.choose("energy", feb, "CD")
            mark = MarkModel(site, face, {"all": self.counts, "cd": self.cd}, core, feb)
            self.setting, self.mark = setting, mark.info
            losses = []
            for alpha in (0.15, 0.25, 0.35, 0.5, 0.65):
                loss = 0.0
                for day in np.flatnonzero(feb & (self.cd > 0)):
                    idx = (self.events_days == day) & (site.energy_j >= 10000)
                    loss -= np.log(self.day(day, alpha).at_cells(site.voxels[idx])).sum()
                losses.append((float(loss / self.cd[feb].sum() + LOG_VOLUME), alpha))
            _, self.alpha = min(losses)
            self.config = {"fit_days": int(core.sum()), "fit_events": int(self.cd[core].sum()),
                           "select_days": int(feb.sum()), "select_events": int(self.cd[feb].sum()),
                           "kernel": asdict(self.setting), "kernel_validation": kernel_audit, "mark": self.mark,
                           "alpha": self.alpha, "alpha_candidates_density_nll": [{"alpha": a, "nll": v} for v, a in losses]}
        else:
            self.config = config
            self.setting, self.mark, self.alpha = KernelSetting(**config["kernel"]), config["mark"], config["alpha"]

    def day(self, day, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        base = self.library.components(day, "energy", self.setting)
        ids = base.source_indices[1:]
        if np.any((self.site.times[ids] >= day) | (self.site.times[ids] < day - 9)):
            raise ValueError("Noncausal event in prior history")
        earlier = slice(max(0, day - 9), day)
        h = frozen_mark_grid(self.x, self.z, self.face[day], self.counts[earlier].sum(), self.cd[earlier].sum(), self.mark)
        widths = (self.setting.sigma_xy, self.setting.sigma_xy, self.setting.sigma_z)
        weights = np.exp(-(day - self.site.times[ids]) / self.setting.tau)
        scales = scales_from_history(self.site.xyz[ids], weights, widths, alpha)
        return rescale_frozen(FrozenComponents(base, h, base.integrate_xz(h)), self.site, widths, scales)


def marginals(prior):
    x, y, z, w = prior.base.x, prior.base.y, prior.base.z, prior.base.weight
    h, c = prior.h_xz, prior.normalizer
    projections = {"XY": y.T @ (w[:, None] * x * (z @ h.T)) / c,
                   "XZ": ((z.T * w) @ x) * h.T / c,
                   "YZ": (z * (x @ h)).T @ (w[:, None] * y) / c}
    np.testing.assert_allclose([p.sum() for p in projections.values()], 1, atol=2e-12, rtol=0)
    return projections


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(18, 8, 5, padding=2), nn.SiLU(),
                                      nn.Conv2d(8, 8, 3, dilation=2, padding=2), nn.SiLU())
        self.readout = nn.Conv2d(8, 1, 1)


def input_tensor(data, view, day, device):
    inputs = data.history(day, view, normalize=True).reshape(1, 18, *data.view_shapes[view])
    return torch.as_tensor(inputs, device=device).clamp(-8, 8)


def warm_train(data, dates, seed, device):
    torch.manual_seed(seed)
    encoders = nn.ModuleDict({view: Encoder() for view in VIEWS}).to(device)
    optimizer = torch.optim.AdamW(encoders.parameters(), lr=0.003, weight_decay=1e-4)
    for epoch in range(1, WARM_EPOCHS + 1):
        numerator, total = 0.0, 0
        for day in np.random.default_rng(seed + epoch).permutation(dates):
            events = torch.as_tensor(data.days[day].cd_zyx, device=device)
            optimizer.zero_grad()
            loss = 0.0
            for view, encoder in encoders.items():
                plane = encoder.readout(encoder.features(input_tensor(data, view, day, device))).flatten()
                i, j = events[:, AXES[view]].T
                indices = i * data.view_shapes[view][1] + j
                loss += torch.logsumexp(plane, 0) - plane[indices].mean()
            loss /= len(VIEWS)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoders.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            numerator += float(loss.detach()) * len(events)
            total += len(events)
        print(f"1208 pretrain seed {seed} epoch {epoch}: {numerator / total:.6f}", flush=True)
    return encoders.eval().requires_grad_(False)


@torch.no_grad()
def features(data, encoders, day, device):
    planes = {}
    for view, encoder in encoders.items():
        plane = encoder.features(input_tensor(data, view, day, device))[0].movedim(0, -1).contiguous()
        scale, center = torch.std_mean(plane, dim=(0, 1), correction=0, keepdim=True)
        planes[view] = ((plane - center) / scale.clamp_min(0.02)).clamp(-5, 5)
    return planes


def correction(feats, projected, weights):
    tilt = torch.tanh(feats @ weights).exp()
    return tilt / (tilt * projected).sum()


def residual_loss(day, weights, views):
    p0, planes, projected, cells = day
    factors = []
    for view in views:
        i, j = cells[:, AXES[view]].T
        factors.append(correction(planes[view], projected[view], weights)[i, j])
    mass = p0 * torch.stack(factors).mean(dim=0)
    return -mass.log().sum() + len(p0) * LOG_VOLUME


def train_head(seed, label, fit, valid, device):
    fit_events = sum(len(day[0]) for day in fit)
    valid_events = sum(len(day[0]) for day in valid)
    weights = torch.zeros(8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=0.05)
    best, history = None, []
    for epoch in range(ADAPT_EPOCHS + 1):
        if epoch:
            optimizer.zero_grad()
            for day in fit:
                (residual_loss(day, weights, DISPLAY[label]) / fit_events).backward()
            (0.05 * weights.square().mean()).backward()
            optimizer.step()
        with torch.no_grad():
            score = sum(float(residual_loss(day, weights, DISPLAY[label])) for day in valid) / valid_events
        if not np.isfinite(score):
            raise ValueError("Validation residual score is nonfinite")
        if best is None or score < best[0]:
            best = (score, epoch, weights.detach().cpu().clone())
        history.append({"seed": seed, "arm": label, "epoch": epoch, "validation_density_nll": score})
    print(f"1208 {label} seed {seed}: epoch {best[1]}, March validation {best[0]:.6f}", flush=True)
    return {"validation_nll": best[0], "chosen_epoch": best[1], "weight": best[2]}, history


def data_context():
    site = load_site("1208")
    canonical, _ = canonical_index(site)
    face = load_frozen(site).face  # Reuse only the audited D−2 workface anchors.
    sys.modules.pop("catalog", None)
    sys.path.insert(0, str(MAIN / "src"))
    from spatial_pilot_data import load_spatial_pilot

    data = load_spatial_pilot(MAIN)
    for axis, edges in zip("XYZ", site.edges, strict=True):
        np.testing.assert_array_equal(data.edges[axis], edges)
    dates = {d.isoformat(): i for i, d in enumerate(site.dates)}
    return site, face, canonical, dates, data


def train(device):
    site, face, _, indices, data = data_context()
    prior = Prior(site, face)
    json_write("prior_lock.json", prior.config)
    print(f"1208 prior frozen: {prior.config['kernel']}, alpha {prior.alpha}", flush=True)
    train_days = [day for day in data.splits["train"] if data.days[day].n_cd]
    valid_days = [day for day in data.splits["validation"] if data.days[day].n_cd]
    if (len(train_days), len(valid_days)) != (52, 24) or max(train_days) > "2023-02-28":
        raise ValueError("Unexpected pretraining/adaptation support")
    projected = {}
    for day in valid_days:
        cells = torch.as_tensor(data.days[day].cd_zyx, device=device)
        p0 = prior.day(indices[day])
        mass = p0.at_cells(data.days[day].cd_zyx[:, ::-1])
        projected[day] = (torch.tensor(mass, dtype=torch.float32, device=device),
                          {v: torch.tensor(p, dtype=torch.float32, device=device) for v, p in marginals(p0).items()}, cells)
    models, rows = {}, []
    for seed in SEEDS:
        encoders = warm_train(data, train_days, seed, device)
        fit, valid = [], []
        for day in valid_days:
            mass, marg, cells = projected[day]
            cohort = fit if day <= "2023-03-15" else valid
            cohort.append((mass, features(data, encoders, day, device), marg, cells))
        if sum(len(day[0]) for day in fit) != 34 or sum(len(day[0]) for day in valid) != 22:
            raise ValueError("Unexpected March chronological adaptation split")
        record = {"encoder": {k: p.detach().cpu().clone() for k, p in encoders.state_dict().items()}}
        for label in DISPLAY:
            record[label], history = train_head(seed, label, fit, valid, device)
            rows.extend(history)
        models[seed] = record
    pd.DataFrame(rows).to_csv(HERE / "adaptation_history.csv", index=False)
    torch.save(models, HERE / "frozen_models.pt")
    lock = {"protocol_sha256": sha(HERE / "协议.md"), "script_sha256": sha(Path(__file__)),
            "prior_sha256": sha(HERE / "prior_lock.json"), "models_sha256": sha(HERE / "frozen_models.pt"),
            "catalog_sha256": site.source_hashes}
    json_write("training_lock.json", lock)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for this residual experiment")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train(torch.device("cuda"))
