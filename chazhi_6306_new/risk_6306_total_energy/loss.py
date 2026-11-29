"""Original band losses plus ONE cross-band, whole-day energy mean score."""
import numpy as np
import torch
from ._base.loss import objective as base_objective, normalizers as base_normalizers
from .utils import require


def total_energy_scale(stage):
    """Use training target days only, including zero-observation days."""
    total = 0.0
    for start in range(0, len(stage.train), 32):
        _, energy = stage.targets(stage.train[start:start+32])
        require(np.isfinite(energy).all() and (energy >= 0).all(), 'Invalid training energy')
        total += np.asarray(energy, dtype=np.float64).sum()
    require(len(stage.train) > 0, 'Empty training dates')
    mean = float(total / len(stage.train))
    return dict(scale_J=max(mean, 1.0), training_mean_daily_energy_J=mean,
                training_days=len(stage.train), floor_J=1.0,
                definition='mean whole-day sum over raw-J energy bands and XYZ; training targets only')


def normalizers(stage, stats):
    return dict(base_normalizers(stage, stats), total_energy=total_energy_scale(stage))


def daily_energy(energy):
    # Keep raw joules until all bands AND spatial cells have been summed.
    return energy.to(torch.float64).sum((1, 2, 3, 4))


def tweedie_mean_deviance(mu, y):
    """p=1.5 mean deviance, evaluated stably; no distributional likelihood claim."""
    mu = mu.clamp_min(1e-12)
    root_mu = mu.sqrt()
    return 4 * (root_mu - y.clamp_min(0).sqrt()).square() / root_mu


def total_energy_loss(pred_energy, observed_energy, scale_J):
    require(np.isfinite(scale_J) and scale_J > 0, 'Positive training-only energy scale required')
    predicted = daily_energy(pred_energy) / scale_J
    observed = daily_energy(observed_energy) / scale_J
    return tweedie_mean_deviance(predicted, observed).mean()


def objective(pred, count, energy, arm, norms, alpha=0.0):
    require(arm == 'coupled' and np.isfinite(alpha) and alpha >= 0, 'Invalid total-energy ablation')
    base, parts = base_objective(pred, count, energy, arm, norms)
    auxiliary = total_energy_loss(pred['energy'], energy, norms['total_energy']['scale_J'])
    # Exact original arithmetic at alpha=0, including original parameter gradients.
    value = base if alpha == 0 else base + alpha * auxiliary
    return value, dict(parts, total_energy=auxiliary, weighted_total_energy=alpha*auxiliary)


def daily_log_probabilities(count):
    """Evaluation diagnostics only: this probability is NOT a training loss here."""
    rates = count.to(torch.float64).sum((2, 3, 4)).clamp_min(1e-12)
    x, y, z = rates.unbind(1)
    occupied = torch.log(-torch.expm1(-rates))
    return torch.stack((-x-y-z, -y-z+occupied[:, 0],
                        -z+occupied[:, 1], occupied[:, 2]), 1)
