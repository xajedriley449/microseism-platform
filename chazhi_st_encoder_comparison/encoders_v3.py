"""Per-view temporal attention and diagonal state space over nine observed dates."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from encoders import HISTORY_CHANNELS, HISTORY_DAYS, VIEW_FEATURES


class TemporalAttentionEncoder(nn.Module):
    """Use only the newest observed day's query to read the known history."""

    def __init__(self):
        super().__init__()
        features, self.heads = 25, 5
        self.head_width = features // self.heads
        self.stem = nn.Conv2d(HISTORY_CHANNELS, features, 3, padding=1)
        self.position = nn.Parameter(torch.empty(HISTORY_DAYS, features))
        nn.init.normal_(self.position, std=0.02)
        self.norm = nn.LayerNorm(features)
        self.query = nn.Linear(features, features)
        self.keys_values = nn.Linear(features, 2 * features)
        self.output = nn.Linear(features, features)
        self.projection = nn.Linear(features, VIEW_FEATURES)

    def forward(self, history):
        frames = F.silu(self.stem(history.flatten(0, 1)))
        frames = frames.unflatten(0, history.shape[:2]).movedim(2, -1)
        tokens = self.norm(frames + self.position.to(frames.dtype)[None, :, None, None])
        newest = tokens[:, -1]
        query = self.query(newest).unflatten(-1, (self.heads, self.head_width))
        keys, values = self.keys_values(tokens).unflatten(-1, (2, self.heads, self.head_width)).unbind(-3)
        score = (keys * query[:, None]).sum(dim=-1, dtype=torch.float32) / math.sqrt(self.head_width)
        weight = score.softmax(dim=1).to(values.dtype)
        context = (values * weight[..., None]).sum(dim=1).flatten(-2)
        return self.projection(frames[:, -1] + self.output(context)).movedim(-1, 1).contiguous()


class DiagonalStateSpaceEncoder(nn.Module):
    """Independently propagate a stable real diagonal state at each spatial cell."""

    def __init__(self):
        super().__init__()
        features, modes = 24, 56
        self.stem = nn.Conv2d(HISTORY_CHANNELS, features, 3, padding=1)
        self.norm = nn.LayerNorm(features)
        self.drive = nn.Linear(features, modes, bias=False)
        # Initialise time constants on daily half-lives from 0.75 to 20 days.
        half_lives = torch.logspace(math.log10(0.75), math.log10(20.0), modes)
        decay = torch.exp(-math.log(2.0) / half_lives)
        self.decay_logit = nn.Parameter(torch.logit((decay - 0.001) / 0.997))
        self.readout = nn.Linear(modes, features)
        self.skip = nn.Parameter(torch.ones(features))
        self.projection = nn.Linear(features, VIEW_FEATURES)

    def forward(self, history):
        frames = F.silu(self.stem(history.flatten(0, 1)))
        inputs = self.norm(frames.unflatten(0, history.shape[:2]).movedim(2, -1))
        drives = self.drive(inputs)
        # The same input-independent transition is applied oldest to newest.
        decay = 0.001 + 0.997 * self.decay_logit.float().sigmoid()
        state = torch.zeros_like(drives[:, 0], dtype=torch.float32)
        for drive in drives.unbind(1):
            state = decay * state + drive.float()
        output = self.readout(state) + self.skip.to(inputs.dtype) * inputs[:, -1]
        return self.projection(F.silu(output)).movedim(-1, 1).contiguous()


TEMPORAL_ENCODERS = {
    "attention": TemporalAttentionEncoder,
    "diagonal_ssm": DiagonalStateSpaceEncoder,
}


def build_temporal_encoder(name: str) -> nn.Module:
    return TEMPORAL_ENCODERS[name]()
