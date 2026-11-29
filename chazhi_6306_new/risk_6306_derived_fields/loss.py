"""Deterministic derived-field scores. No new output head; train-only scaling."""
import numpy as np
import torch
from ._base.loss import aggregate, poisson_deviance, normalizers as base_normalizers, objective as base_objective

FIELDS = ('total_count', 'total_energy', 'high_occupancy', 'max_grade')
SCOPES = {'voxel': 1, 'block2': 2, 'block4': 4, 'day': 'day'}
ENERGY_UNIT_J = 1000.0


def log_probabilities(rates):
    """Input [batch,3,...]; output [batch,4,...]. Stable at small/large rates."""
    a, b, c = rates.unbind(1)
    log_present = lambda x: torch.log(-torch.expm1(-x.clamp_min(1e-12)))
    return torch.stack((-a-b-c, -b-c+log_present(a), -c+log_present(b), log_present(c)), 1)


def daily_log_probabilities(count):
    return log_probabilities(count.sum((2, 3, 4)))


def energy_deviance(mu, y):
    root = mu.clamp_min(1e-12).sqrt()
    return 4 * (root-y.clamp_min(0).sqrt()).square() / root


def grade_labels(count):
    levels = count.new_tensor([1, 2, 3]).reshape(1, 3, *([1]*(count.ndim-2)))
    return ((count > 0)*levels).max(1).values.long()


def score_arrays(pred, count, energy, scale=1, energy_unit=ENERGY_UNIT_J):
    """Per-unit scores, after spatial aggregation BEFORE deriving probabilities."""
    r, n = aggregate(pred['count'], scale), aggregate(count, scale)
    q, e = aggregate(pred['energy'], scale), aggregate(energy, scale)
    logp = log_probabilities(r)
    truth = grade_labels(n)
    return dict(total_count=poisson_deviance(r.sum(1), n.sum(1)),
                total_energy=energy_deviance(q.sum(1)/energy_unit, e.sum(1)/energy_unit),
                high_occupancy=torch.where(n[:, 2] > 0, -logp[:, 3], r[:, 2]),
                max_grade=-logp.gather(1, truth.unsqueeze(1)).squeeze(1))


def spatial_mask(volume, scale, device=None):
    v = torch.as_tensor(volume, dtype=torch.float64, device=device)[None, None]
    return aggregate(v, scale)[0, 0] > 0


def normalizers(stage, stats, scope='voxel'):
    norms = base_normalizers(stage, stats)
    scale = SCOPES[scope]; active = spatial_mask(stage.volume, scale)
    prior = torch.as_tensor(stage.volume/stage.volume.sum(), dtype=torch.float64)[None, None]
    pred = {kind: torch.tensor(stats[key], dtype=torch.float64)[None, :, None, None, None]*prior
            for kind, key in [('count', 'mean_daily_count'), ('energy', 'mean_daily_energy_J')]}
    totals = dict.fromkeys(FIELDS, 0.)
    for start in range(0, len(stage.train), 32):
        c, e = stage.targets(stage.train[start:start+32])
        # Expand a static reference across the batch for gather in categorical NLL.
        p = {k: v.expand(len(c), -1, -1, -1, -1) for k, v in pred.items()}
        scores = score_arrays(p, torch.as_tensor(c, dtype=torch.float64), torch.as_tensor(e), scale)
        for k, value in scores.items():
            totals[k] += float(value[:, active].sum())
    norms['derived'] = dict(scope=scope, scale=scale, active=active.tolist(),
        units=int(active.sum()), energy_unit_J=ENERGY_UNIT_J,
        reference='training mean daily band masses spread in proportion to physical volume',
        denominators={k: max(v/len(stage.train), 1e-7) for k, v in totals.items()})
    return norms


def auxiliary_terms(pred, count, energy, norms):
    config = norms['derived']
    active = torch.as_tensor(config['active'], dtype=torch.bool, device=count.device)
    scores = score_arrays(pred, count, energy, config['scale'], config['energy_unit_J'])
    return {k: value[:, active].sum(1).mean()/config['denominators'][k] for k, value in scores.items()}


def objective(pred, count, energy, arm, norms, weights=None):
    base, parts = base_objective(pred, count, energy, arm, norms)
    weights = weights or {}
    # This branch preserves the original arithmetic AND gradient path at alpha=0.
    if not any(weights.values()):
        return base, parts
    terms = auxiliary_terms(pred, count, energy, norms)
    value = base
    for name, weight in weights.items():
        if weight:
            value = value + weight*terms[name]
            parts['aux_'+name] = terms[name]
    return value, parts
