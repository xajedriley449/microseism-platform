"""Secondary check of point-set learning with nonzero initialization."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from neural import _historical_points


SEEDS = (20261125, 20261126)
EPOCHS = 80
OUTPUT_PENALTY = 0.05


class _PointCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(5, 24), nn.LayerNorm(24), nn.SiLU(),
            nn.Linear(24, 16), nn.LayerNorm(16), nn.SiLU(),
        )
        self.readout = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, points, mask):
        valid = mask.unsqueeze(-1)
        encoded = self.encode(points)
        mean = encoded.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        maximum = encoded.masked_fill(~valid, -torch.inf).amax(dim=1)
        maximum = torch.where(valid.any(dim=1), maximum, 0)
        return self.readout(torch.cat((mean, maximum), dim=1)).squeeze(-1).tanh()


def probability(site, train_indices, y, base_logit, predict_indices):
    """Fit bounded, training-centered logit residuals to the supplied baseline."""
    train_indices = np.asarray(train_indices, dtype=int)
    predict_indices = np.asarray(predict_indices, dtype=int)
    if not len(predict_indices):
        return np.empty(0, dtype=float)
    test_base = torch.as_tensor(base_logit[predict_indices], dtype=torch.float32)
    if not len(train_indices):
        return test_base.sigmoid().numpy()
    if train_indices.max() >= predict_indices.min():
        raise ValueError("Neural training origins must precede every forecast origin.")
    train_target = torch.as_tensor(y[train_indices], dtype=torch.float32)
    if train_target.min() == train_target.max():
        return test_base.sigmoid().numpy()

    train_base = torch.as_tensor(base_logit[train_indices], dtype=torch.float32)
    train_points = _historical_points(site, train_indices)
    test_points = _historical_points(site, predict_indices)
    forecasts = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            torch.random.default_generator.manual_seed(seed)
            model = _PointCorrection()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            for _ in range(EPOCHS):
                optimizer.zero_grad()
                correction = model(*train_points)
                correction = correction - correction.mean()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    train_base + correction, train_target
                )
                loss = loss + OUTPUT_PENALTY * correction.square().mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                correction = model(*test_points) - model(*train_points).mean()
                forecasts.append((test_base + correction).sigmoid().numpy())
    return np.mean(forecasts, axis=0)
