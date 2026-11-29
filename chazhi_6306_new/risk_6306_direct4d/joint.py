"""Sparse hard counts and a strictly joint, unweighted Poisson training objective.

Storage/compute axes are D,T,Z,Y,X (not D,T,X,Y,Z). Zero-event voxels are
included through the integral/sum of rates; no positive oversampling or smoothing.
"""
import hashlib
import numpy as np
import pandas as pd
import torch
from scipy.special import gammaln
from ._snapshot._legacy._vendor.data import require, time_bins, VIEWS
from ._snapshot._legacy._vendor.model import project_field


class JointCounts:
    def __init__(self, days, shape, coordinates, counts, active):
        self.days, self.shape = int(days), tuple(map(int, shape))
        self.coordinates = np.asarray(coordinates, dtype=np.int64).reshape(-1, 5)
        self.counts = np.asarray(counts, dtype=np.float32)
        self.active = np.asarray(active, dtype=bool)
        require(self.active.shape == self.shape[-2:] and self.active.any(), 'Invalid joint active domain')
        require(len(self.counts) == len(self.coordinates), 'Joint count length mismatch')
        require(np.isfinite(self.counts).all() and (self.counts > 0).all()
                and (self.counts == np.floor(self.counts)).all(), 'Joint labels must be positive integer counts')
        if len(self.coordinates):
            require((self.coordinates >= 0).all() and
                    (self.coordinates < np.array((self.days, *self.shape))).all(), 'Joint index out of bounds')
            require(self.active[self.coordinates[:, 3], self.coordinates[:, 4]].all(), 'Events outside active domain')
            require(len(np.unique(self.coordinates, axis=0)) == len(self.coordinates), 'Unaggregated duplicate voxels')
        h = hashlib.sha256()
        for a in (np.array((self.days, *self.shape), dtype=np.int64), self.coordinates, self.counts, self.active):
            h.update(a.tobytes())
        self.digest = h.hexdigest()

    def batch(self, ids):
        ids = np.asarray(ids, dtype=int)
        require(ids.ndim == 1 and len(ids) and len(np.unique(ids)) == len(ids), 'Invalid joint batch IDs')
        require(ids.min() >= 0 and ids.max() < self.days, 'Joint date out of range')
        result = np.zeros((len(ids), *self.shape), dtype=np.float32)
        for j, day in enumerate(ids):
            selected = self.coordinates[:, 0] == day
            c = self.coordinates[selected, 1:]
            if len(c): result[(np.full(len(c), j), *c.T)] = self.counts[selected]
        return result

    def save(self, path):
        np.savez_compressed(path, coordinates=self.coordinates, counts=self.counts,
                            shape=np.array((self.days, *self.shape)), active=self.active)


def make_joint_counts(ctx, stage):
    e, arr = ctx['events'], ctx['arr']
    ze = np.asarray(stage['audit']['z_edges'], dtype=float)
    selected = e.energy_J.to_numpy() >= 1e5
    tb = time_bins(e, stage['bins'])
    zi = np.clip(np.searchsorted(ze, e.z, side='right') - 1, 0, stage['z_bins'] - 1)
    coordinates = np.stack([e.day_index.to_numpy(int), tb, zi,
                            e.y_index.to_numpy(int), e.x_index.to_numpy(int)], axis=1)[selected]
    unique, counts = np.unique(coordinates, axis=0, return_counts=True)
    joint = JointCounts(len(arr['dates']), (stage['bins'], stage['z_bins'], *stage['area'].shape),
                        unique, counts, stage['masks']['xy'])
    # Check all dates, not just total counts: every projected voxel must match.
    for start in range(0, joint.days, 32):
        ids = np.arange(start, min(start + 32, joint.days))
        p = project_field(torch.from_numpy(joint.batch(ids)))
        for name in VIEWS: np.testing.assert_array_equal(p[name].numpy(), stage['labels'][name][ids])
    return joint


def fit_joint_stats(joint, train_ids, area):
    """One fixed positive scalar, estimated only from training-target labels.

    Normalize mean daily half-deviance by the training half-deviance of an
    area-weighted spatial / uniform time-depth constant count model. Scaling
    changes optimization scale, not the Poisson optimum. No A/B tuning.
    """
    train_ids = np.asarray(train_ids, dtype=int)
    require(len(train_ids) and len(np.unique(train_ids)) == len(train_ids), 'Invalid training IDs')
    sel = np.isin(joint.coordinates[:, 0], train_ids)
    c, n = joint.coordinates[sel], joint.counts[sel].astype(np.float64)
    mean = max(float(n.sum() / len(train_ids)), 1e-6)
    a = np.asarray(area, dtype=np.float64)
    prior = (a / a.sum()) / (joint.shape[0] * joint.shape[1])
    rate = mean * prior[c[:, 3], c[:, 4]]
    dev = mean + float((-n + n * (np.log(n) - np.log(np.maximum(rate, 1e-12)))).sum()) / len(train_ids)
    return dict(normalizer=max(dev, 1e-7), reference_daily_half_deviance=dev,
                mean_daily_count=mean, training_days=len(train_ids), training_events=int(n.sum()),
                valid_voxels=int(joint.active.sum()) * joint.shape[0] * joint.shape[1],
                normalization='training-only area-weighted constant mean daily half-Poisson-deviance',
                epsilon=1e-12, axes='B,T,Z,Y,X')


def joint_objective(field, target, active, stats):
    require(field.shape == target.shape and field.ndim == 5, 'Joint field/label shape mismatch')
    # Boolean mask has only Y,X axes, broadcasting across B,T,Z.
    r, n = field[..., active], target[..., active]
    positive = n > 0
    dev = r.sum() + (-n[positive] + n[positive] *
            (torch.log(n[positive]) - torch.log(r[positive].clamp_min(stats['epsilon'])))).sum()
    per_day = dev / field.shape[0]
    return per_day / stats['normalizer'], dict(joint_half_deviance_per_day=per_day)


def evaluate_field(field, target, stage, ids, dates, meta):
    """Exact finite-grid Poisson scores; aggregate afterwards across every date."""
    r, n = np.asarray(field, dtype=np.float64), np.asarray(target, dtype=np.float64)
    require(r.shape == n.shape and np.isfinite(r).all() and (r >= 0).all(), 'Invalid evaluated joint field')
    active = stage['masks']['xy']
    require((r[..., ~active] == 0).all(), 'Joint rate outside domain')
    daily, events = [], []
    for j, day in enumerate(ids):
        counts, rate = n[j], r[j]
        idx = np.argwhere(counts > 0)
        total = float(rate.sum()); observed = float(counts.sum())
        pp = rate[tuple(idx.T)] if len(idx) else np.empty(0)
        nn = counts[tuple(idx.T)] if len(idx) else np.empty(0)
        log_rate = np.log(np.maximum(pp, 1e-12))
        nll = total + float((-nn * log_rate + gammaln(nn + 1)).sum())
        dev = total + float((-nn + nn * (np.log(nn) - log_rate)).sum())
        q = pp / total if total > 0 else np.full(len(pp), 1 / (int(active.sum()) * stage['bins'] * stage['z_bins']))
        joint_nll = float(-(nn * np.log(np.maximum(q, 1e-12))).sum())
        z_rate = rate.sum((0, 2, 3)); z_count = counts.sum((0, 2, 3))
        z_q = z_rate / total if total > 0 else np.full(stage['z_bins'], 1 / stage['z_bins'])
        z_nll = float(-(z_count * np.log(np.maximum(z_q, 1e-12))).sum())
        daily.append(dict(**meta, date=str(dates[day]), events=int(observed),
                          predicted_count=total, poisson_nll=nll, half_deviance=dev,
                          conditional_joint_nll_sum=joint_nll, conditional_z_nll_sum=z_nll))
        for k, (t, z, y, x) in enumerate(idx):
            events.append(dict(**meta, date=str(dates[day]), time_bin=int(t), z_bin=int(z),
                               row=int(y), col=int(x), events=int(nn[k]), predicted_voxel_count=float(pp[k]),
                               conditional_joint_probability=float(q[k])))
    return daily, events


def summarize_joint(rows):
    f = pd.DataFrame(rows); events = float(f.events.sum())
    return dict(joint_poisson_nll_per_day=float(f.poisson_nll.mean()),
                joint_half_deviance_per_day=float(f.half_deviance.mean()),
                conditional_joint_event_nll=float(f.conditional_joint_nll_sum.sum() / events) if events else None,
                conditional_z_event_nll=float(f.conditional_z_nll_sum.sum() / events) if events else None,
                predicted_total_count=float(f.predicted_count.sum()), observed_total_count=int(events))
