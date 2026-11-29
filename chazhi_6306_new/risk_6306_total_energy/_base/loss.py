"""Train-only normalized mean scores, not a claimed joint energy-count likelihood."""
import numpy as np
import torch
from torch.nn import functional as F
from .data import LOWER

SCALES = (1, 2, 4, 'day')


def aggregate(x, scale):
    if scale == 'day':
        return x.sum((2, 3, 4), keepdim=True)
    if scale == 1:
        return x
    z, y, xx = x.shape[-3:]
    padded = F.pad(x, (0, (-xx) % scale, 0, (-y) % scale, 0, (-z) % scale))
    return F.avg_pool3d(padded, scale, scale) * (scale ** 3)


def poisson_deviance(mu, y):
    mu = mu.clamp_min(1e-12)
    return 2 * (mu - y + torch.where(y > 0, y * (y.clamp_min(1e-12).log() - mu.log()), torch.zeros_like(y)))


def energy_deviance(mu, y):
    # Tweedie p=1.5 mean deviance: permits y=0, and has conditional mean as optimum.
    # Only a mean score. Band-bounded marks do not have an unrestricted Gamma law.
    mu = mu.clamp_min(1e-12)
    return 4 * (mu.sqrt() + y / mu.sqrt() - 2 * y.clamp_min(0).sqrt())


def normalizers(stage, stats):
    prior = torch.as_tensor(stage.volume / stage.volume.sum(), dtype=torch.float64)[None, None]
    count_mu = torch.tensor(stats['mean_daily_count'], dtype=torch.float64)[None, :, None, None, None] * prior
    energy_mu = torch.tensor(np.asarray(stats['mean_daily_energy_J']) / LOWER)[None, :, None, None, None] * prior
    total = {'count': np.zeros((len(SCALES), 3)), 'energy': np.zeros((len(SCALES), 3))}
    lower = torch.tensor(LOWER)[None, :, None, None, None]
    for start in range(0, len(stage.train), 32):
        ids = stage.train[start:start+32]; c, e = stage.targets(ids)
        targets = {'count': torch.tensor(c, dtype=torch.float64), 'energy': torch.tensor(e) / lower}
        for kind, mu, func in [('count', count_mu, poisson_deviance), ('energy', energy_mu, energy_deviance)]:
            for k, scale in enumerate(SCALES):
                d = func(aggregate(mu, scale), aggregate(targets[kind], scale))
                total[kind][k] += d.sum((0, 2, 3, 4)).numpy()
    return {k: np.maximum(v / len(stage.train), 1e-7).tolist() for k, v in total.items()}


def objective(pred, count, energy, arm, norms):
    parts = {}; lower = energy.new_tensor(LOWER)[None, :, None, None, None]
    for kind, truth, func in [('count', count, poisson_deviance), ('energy', energy / lower, energy_deviance)]:
        if (kind == 'count' and arm == 'energy_only') or (kind == 'energy' and arm == 'count_fixed'):
            continue
        mu = pred[kind] if kind == 'count' else pred[kind] / lower
        terms = []
        for k, scale in enumerate(SCALES):
            term = func(aggregate(mu, scale), aggregate(truth, scale)).sum((2, 3, 4)).mean(0)
            terms.append((term / term.new_tensor(norms[kind][k])).mean())
        parts[kind] = torch.stack(terms).mean()
    # Sum preserves each task's coefficient in single-task vs multi-task comparisons.
    return sum(parts.values()), parts
