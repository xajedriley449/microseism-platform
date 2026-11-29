"""Sequence encoders for mining features available by forecast issue time."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DailyContext(nn.Module):
    """Use the same daily engineering covariates as the sequence models."""

    def __init__(self, daily_dim: int):
        super().__init__()
        self.output_dim = daily_dim

    def forward(self, daily: Tensor, sequence: Tensor) -> Tensor:
        return daily


class GRUContext(nn.Module):
    """Encode oldest-to-newest records or their order-invariant mean control."""

    def __init__(self, daily_dim: int, sequence_dim: int, hidden_dim: int, *, mean_only: bool = False):
        super().__init__()
        self.encoder = nn.GRU(sequence_dim, hidden_dim, batch_first=True)
        self.mean_only = mean_only
        self.output_dim = daily_dim + hidden_dim

    def forward(self, daily: Tensor, sequence: Tensor) -> Tensor:
        if self.mean_only:
            sequence = sequence.mean(dim=1, keepdim=True).expand_as(sequence).contiguous()
        _, hidden = self.encoder(sequence)
        return torch.cat((daily, hidden[-1]), dim=-1)


class TCNContext(nn.Module):
    """Summarize ordered records with a nine-step receptive field."""

    def __init__(self, daily_dim: int, sequence_dim: int, hidden_dim: int):
        super().__init__()
        self.short = nn.Conv1d(sequence_dim, hidden_dim, kernel_size=3)
        self.long = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=3)
        self.output_dim = daily_dim + hidden_dim

    def forward(self, daily: Tensor, sequence: Tensor) -> Tensor:
        history = sequence.transpose(1, 2)
        hidden = F.silu(self.short(F.pad(history, (2, 0))))
        hidden = F.silu(self.long(F.pad(hidden, (6, 0))))
        return torch.cat((daily, hidden[:, :, -1]), dim=-1)


def make_context(daily_dim: int, sequence_dim: int, mode: str = "daily", hidden_dim: int = 12) -> nn.Module:
    """Build a conditioner for batch-aligned ``[B,F]`` and ``[B,T,C]`` inputs."""
    if mode == "daily":
        return DailyContext(daily_dim)
    if mode in {"gru", "gru_mean"}:
        return GRUContext(daily_dim, sequence_dim, hidden_dim, mean_only=mode == "gru_mean")
    if mode == "tcn":
        return TCNContext(daily_dim, sequence_dim, hidden_dim)
    raise ValueError(f"Unknown engineering context mode: {mode!r}")
