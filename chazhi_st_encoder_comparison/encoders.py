"""Spatially aligned nine-day history encoders for the paired XYZ experiment."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


HISTORY_DAYS = 9
HISTORY_CHANNELS = 2
VIEW_FEATURES = 16


class ConvGRUEncoder(nn.Module):
    """Encode each day with the 6306 recurrent cell and read its final state."""

    def __init__(self):
        super().__init__()
        hidden = 8
        self.stem = nn.Conv2d(HISTORY_CHANNELS, hidden, 3, padding=1)
        self.gates = nn.Conv2d(2 * hidden, 2 * hidden, 3, padding=1)
        self.candidate = nn.Conv2d(2 * hidden, hidden, 3, padding=1)
        self.projection = nn.Conv2d(hidden, VIEW_FEATURES, 1)

    def forward(self, history):
        days = F.silu(self.stem(history.flatten(0, 1))).unflatten(0, history.shape[:2])
        state = torch.zeros_like(days[:, 0])
        for frame in days.unbind(1):
            reset, update = self.gates(torch.cat((frame, state), dim=1)).sigmoid().chunk(2, dim=1)
            candidate = self.candidate(torch.cat((frame, reset * state), dim=1)).tanh()
            state = state + update * (candidate - state)
        return self.projection(state)


class StackedCNNEncoder(nn.Module):
    """Apply the 1208 two-layer spatial CNN to day-major channels."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(HISTORY_DAYS * HISTORY_CHANNELS, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, VIEW_FEATURES, 3, padding=1),
            nn.SiLU(),
        )

    def forward(self, history):
        return self.layers(history.flatten(1, 2))


class TemporalConvEncoder(nn.Module):
    """Mix three three-day groups, then combine them with a second time kernel."""

    def __init__(self):
        super().__init__()
        features = VIEW_FEATURES
        self.stem = nn.Conv2d(HISTORY_CHANNELS, features, 3, padding=1)
        self.three_day = nn.Conv3d(features, features, (3, 1, 1), stride=(3, 1, 1))
        self.nine_day = nn.Conv3d(features, features, (3, 1, 1))
        self.projection = nn.Conv2d(features, VIEW_FEATURES, 1)

    def forward(self, history):
        days = F.silu(self.stem(history.flatten(0, 1))).unflatten(0, history.shape[:2])
        groups = F.silu(self.three_day(days.transpose(1, 2)))
        context = F.silu(self.nine_day(groups)).squeeze(2)
        return self.projection(context)


ENCODERS = {
    "convgru": ConvGRUEncoder,
    "stack_cnn": StackedCNNEncoder,
    "temporal_conv": TemporalConvEncoder,
}


def build_encoder(name: str) -> nn.Module:
    """Create a fresh encoder mapping [B, 9, 2, H, W] to [B, 16, H, W]."""
    return ENCODERS[name]()
