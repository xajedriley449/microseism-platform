"""Frozen count-head and factorized count-field runtime.

No training helpers live here.  Probability mass, density, expected count and
expected-count density are deliberately separate concepts.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CountHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(134, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return F.softplus(self.net(x.float()).squeeze(-1)) + 1e-6


def factorized_count_field(mu: float, probability_mass: np.ndarray, voxel_volume: np.ndarray):
    p = np.asarray(probability_mass, np.float64)
    volume = np.asarray(voxel_volume, np.float64)
    if p.shape != volume.shape or np.any(p < 0) or np.any(volume <= 0):
        raise ValueError("invalid probability/volume arrays")
    mass_sum = float(p.sum())
    if not np.isclose(mass_sum, 1.0, atol=2e-6):
        raise ValueError(f"probability mass sum {mass_sum} outside declared tolerance")
    lam = float(mu) * p
    return {"probability_mass": p, "probability_density": p / volume,
            "expected_count": lam, "expected_count_density": lam / volume}


def poisson_full(mu, n):
    mu = np.asarray(mu, np.float64); n = np.asarray(n, np.float64)
    return mu - n * np.log(np.maximum(mu, 1e-300)) + np.vectorize(np.math.lgamma)(n + 1)


def joint_voxel_poisson(mu: float, p: np.ndarray, counts: np.ndarray) -> float:
    p = np.asarray(p, np.float64); n = np.asarray(counts, np.float64)
    return float(mu - n.sum() * np.log(max(mu, 1e-300))
                 - (n * np.log(np.maximum(p, 1e-300))).sum()
                 + np.vectorize(np.math.lgamma)(n + 1).sum())
