"""A fixed Deep Sets correction for an existing binary forecast."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


LOOKBACK_DAYS = 3
MAX_POINTS = 96
SEEDS = (20261125, 20261126)
EPOCHS = 45
MAX_RAW_CORRECTION = 0.75
CORRECTION_PENALTY = 0.15


def _historical_points(site, origins: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack subthreshold points in [origin - 3 days, origin) on the fixed XYZ grid."""
    keep = (site.energy_j > 0) & (site.energy_j < 10_000) & ~site.explicit_blast
    times = site.times[keep]
    xyz = site.xyz[keep]
    lower = np.array([axis[0] for axis in site.edges])
    extent = np.array([axis[-1] - axis[0] for axis in site.edges])
    xyz = 2 * (xyz - lower) / extent - 1
    log_energy = np.log1p(site.energy_j[keep]) / np.log1p(10_000)

    left = np.searchsorted(times, origins - LOOKBACK_DAYS)
    right = np.searchsorted(times, origins)
    points = np.zeros((len(origins), MAX_POINTS, 5), dtype=np.float32)
    mask = np.zeros((len(origins), MAX_POINTS), dtype=bool)
    for row, (origin, start, stop) in enumerate(zip(origins, left, right, strict=True)):
        start = max(start, stop - MAX_POINTS)
        n_points = stop - start
        if n_points:
            age_hours = 24 * (origin - times[start:stop])
            points[row, :n_points, :3] = xyz[start:stop]
            points[row, :n_points, 3] = np.log1p(age_hours) / np.log1p(24 * LOOKBACK_DAYS)
            points[row, :n_points, 4] = log_energy[start:stop]
            mask[row, :n_points] = True
    return torch.from_numpy(points), torch.from_numpy(mask)


class _DeepSets(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 12), nn.SiLU())
        self.readout = nn.Linear(24, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1)
        encoded = self.encoder(points)
        mean = encoded.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        maximum = encoded.masked_fill(~valid, -torch.inf).amax(dim=1)
        maximum = torch.where(valid.any(dim=1), maximum, 0)
        pooled = torch.cat((mean, maximum), dim=1)
        return MAX_RAW_CORRECTION * self.readout(pooled).squeeze(-1).tanh()


def probability(
    site, train_indices: np.ndarray, y: np.ndarray, base_logit: np.ndarray,
    predict_indices: np.ndarray,
) -> np.ndarray:
    """Predict by correcting a fixed baseline logit with pre-issue point history.

    Only the outcomes at train_indices enter training. Centering the correction
    over the training origins leaves the baseline's mean training logit intact.
    """
    train_indices = np.asarray(train_indices, dtype=int)
    predict_indices = np.asarray(predict_indices, dtype=int)
    if not len(predict_indices):
        return np.empty(0, dtype=float)
    prediction_offset = torch.as_tensor(base_logit[predict_indices], dtype=torch.float32)
    if not len(train_indices):
        return prediction_offset.sigmoid().numpy()
    if train_indices.max() >= predict_indices.min():
        raise ValueError("Neural training origins must precede every forecast origin.")
    target = torch.as_tensor(y[train_indices], dtype=torch.float32)
    if target.min() == target.max():
        return prediction_offset.sigmoid().numpy()
    training_offset = torch.as_tensor(base_logit[train_indices], dtype=torch.float32)
    training_points, training_mask = _historical_points(site, train_indices)
    prediction_points, prediction_mask = _historical_points(site, predict_indices)

    forecasts = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.random.default_generator.manual_seed(seed)
            model = _DeepSets()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=0.005)
            for _ in range(EPOCHS):
                optimizer.zero_grad()
                correction = model(training_points, training_mask)
                correction = correction - correction.mean()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    training_offset + correction, target
                )
                loss = loss + CORRECTION_PENALTY * correction.square().mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                center = model(training_points, training_mask).mean()
                correction = model(prediction_points, prediction_mask) - center
                forecasts.append((prediction_offset + correction).sigmoid().numpy())
    return np.mean(forecasts, axis=0)
