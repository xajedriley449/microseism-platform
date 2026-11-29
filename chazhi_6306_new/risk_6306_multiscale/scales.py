"""Count-preserving nested aggregation. Axes are (..., T, Z, Y, X).

Boundary groups keep their actual size; clipped mine cells keep their physical
area. Counts are summed, never interpolated or averaged.
"""
import numpy as np
import torch
from ._engine._compat.adapter import dump
from ._engine._compat._frozen.common import require

TIME_FACTORS = (1, 2, 4)
SPACE_FACTORS = ((1, 1, 1), (1, 2, 2), (2, 4, 4))
SCALES = tuple(dict(name=f't{6*t:02d}_s{s}', time_hours=6*t,
                    space_level=s, factors=(t, *xyz))
               for t in TIME_FACTORS for s, xyz in enumerate(SPACE_FACTORS))
FINE = SCALES[0]['name']


def aggregate(a, factors):
    """Sum consecutive groups, supporting odd sizes and autograd."""
    require(a.ndim >= len(factors), 'Aggregation axes exceed array dimensions')
    require(all(isinstance(f, (int, np.integer)) and f > 0 for f in factors),
            'Aggregation factors must be positive integers')
    result = a
    for axis, factor in zip(range(a.ndim-len(factors), a.ndim), factors):
        if factor == 1:
            continue
        size = result.shape[axis]
        if torch.is_tensor(result):
            result = torch.stack([part.sum(axis) for part in result.split(int(factor), axis)], axis)
        else:
            result = np.add.reduceat(result, np.arange(0, size, factor), axis=axis)
    return result


def merged_edges(edges, factor):
    e = np.asarray(edges, float)
    indices = np.r_[np.arange(0, len(e)-1, factor), len(e)-1]
    return e[indices]


def geometry(stage, scale):
    from ._engine._compat.metrics import physical_weights
    t, z, y, x = scale['factors']
    area = aggregate(np.asarray(stage['area'], float), (y, x))
    ze = merged_edges(stage['audit']['z_edges'], z)
    te = merged_edges(stage['audit']['time_bin_edges_hours'], t)
    return physical_weights(area, ze, te)


def describe(stage):
    rows = []
    for s in SCALES:
        area, volume, measure = geometry(stage, s)
        rows.append(dict(**s, shape=list(measure.shape), active_cells=int((measure>0).sum()),
            effective_area_m2=float(area.sum()), volume_m3=float(volume.sum()),
            spacetime_measure_m3_h=float(measure.sum()),
            z_edges=merged_edges(stage['audit']['z_edges'], s['factors'][1]).tolist(),
            time_edges_hours=merged_edges(stage['audit']['time_bin_edges_hours'], s['factors'][0]).tolist(),
            time_localization_informative=bool(measure.shape[0]>1)))
    return rows


def fit_normalizers(joint, train_ids, area):
    """Training-only, area/time/depth-uniform reference half-deviances.

The scalar changes optimization scale, never the count aggregation. Repeated
labels across resolutions define a composite objective, not independent data.
"""
    from ._engine._compat._frozen.joint import fit_joint_stats
    from ._engine._compat.evaluate import sparse_sum
    ids = np.asarray(train_ids, int)
    require(len(ids)>0 and len(np.unique(ids))==len(ids), 'Invalid training IDs')
    nsum = sparse_sum(joint, ids)
    mean = max(float(nsum.sum()/len(ids)), 1e-6)
    prior = np.broadcast_to(np.asarray(area, float)/np.sum(area)/(joint.shape[0]*joint.shape[1]), joint.shape)
    ref = mean*prior
    result = {}
    for s in SCALES:
        r = aggregate(ref, s['factors'])
        n = aggregate(nsum, s['factors'])
        # The n*log(n) term is per DAY, not the log of the summed counts.
        constant = 0.
        for start in range(0, len(ids), 32):
            batch = aggregate(joint.batch(ids[start:start+32]).astype(float), s['factors'])
            pos = batch > 0
            constant += float((batch[pos]*np.log(batch[pos])-batch[pos]).sum())
        pos = n > 0
        dev = float(r.sum()+(constant-(n[pos]*np.log(np.maximum(r[pos],1e-12))).sum())/len(ids))
        result[s['name']] = dict(normalizer=max(dev,1e-7), reference_daily_half_deviance=dev)
    original = fit_joint_stats(joint, ids, area)
    np.testing.assert_allclose(result[FINE]['normalizer'], original['normalizer'], rtol=1e-7)
    return dict(scales=result, training_days=len(ids), training_events=int(nsum.sum()),
                mean_daily_count=mean, epsilon=1e-12,
                definition='training-only mean daily half-Poisson-deviance of fixed spatial-area/uniform-TZ reference')


def half_deviance(rate, counts, eps=1e-12):
    positive = counts > 0
    return (rate.sum()+(-counts[positive]+counts[positive]*(torch.log(counts[positive])-
            torch.log(rate[positive].clamp_min(eps)))).sum())/rate.shape[0]


def loss(field, target, active, stats, arm):
    require(arm in ('fine', 'multiscale'), 'Unknown arm')
    require(field.shape == target.shape and field.ndim == 5, 'Expected B,T,Z,Y,X')
    mask = active.to(device=field.device, dtype=field.dtype)
    r, n = field*mask, target*mask
    values = {}
    chosen = SCALES if arm == 'multiscale' else SCALES[:1]
    for s in chosen:
        dev = half_deviance(aggregate(r,s['factors']),aggregate(n,s['factors']),stats['epsilon'])
        values[s['name']] = dev/stats['scales'][s['name']]['normalizer']
    # Equal total weight for fine and the mean of eight coarser targets.
    # No extra projection term: this isolates multiresolution supervision.
    total = values[FINE] if arm == 'fine' else .5*values[FINE]+.5*torch.stack([v for k,v in values.items() if k!=FINE]).mean()
    return total, values
