"""Causal daily clock-time projections, using the frozen spatial kernels.

Arrays are [calendar day, channel, clock bin, spatial axis]. History batching
adds a separate 10-day axis. Clock bins are Asia/Shanghai [0,6,12,18,24).
"""
import hashlib
import numpy as np
from scipy.special import ndtr
from ._compat._frozen._snapshot._legacy._vendor.data import HISTORY, time_bins, require

KEYS = ('tx', 'ty', 'tz')


def array_digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def raw_projections(ctx, stage):
    e, arr = ctx['events'], ctx['arr']
    bins = stage['bins']
    require(bins == 4, 'This fixed experiment requires four 6-hour clock bins')
    ze = np.asarray(stage['audit']['z_edges'], float)
    edges = dict(tx=np.asarray(arr['x_edges']), ty=np.asarray(arr['y_edges']), tz=ze)
    raw = {k: np.zeros((len(arr['dates']), 3, bins, len(v)-1), np.float64) for k,v in edges.items()}
    tb = time_bins(e, bins)
    expected = np.zeros((len(arr['dates']), 3, bins), np.float64)
    require(len(ctx['wx']) == len(e) == len(ctx['wy']), 'Event/kernel row alignment changed')
    for j, row in enumerate(e.itertuples(index=False)):
        z = np.clip(row.z, ze[0], ze[-1])
        wz = np.diff(ndtr((ze-z)/ctx['sigma']))
        require(np.isfinite(wz).all() and wz.sum()>0, 'Invalid Z kernel')
        wz /= wz.sum()
        channels = np.array([1., row.energy_J if row.energy_J<1e5 else 0.,
                             row.energy_J if row.energy_J>=1e5 else 0.])
        day, clock = int(row.day_index), int(tb[j])
        expected[day,:,clock] += channels
        for key, kernel in zip(KEYS, (ctx['wx'][j], ctx['wy'][j], wz)):
            np.testing.assert_allclose(np.sum(kernel), 1., rtol=1e-6, atol=1e-8)
            raw[key][day,:,clock] += channels[:,None] * kernel[None,:]
    # Integrals are counts / energy; density is per spatial metre and hour.
    errors = {}
    for key in KEYS:
        errors[key] = float(np.max(np.abs(raw[key].sum(-1)-expected)))
        np.testing.assert_allclose(raw[key].sum(-1), expected, rtol=2e-6, atol=1e-6)
        raw[key] *= 10000. / (6. * np.diff(edges[key])[None,None,None,:])
    return raw, errors


def prepare_intraday(ctx, stage, train_ids):
    train_ids = np.asarray(train_ids, int)
    require(len(train_ids)>0 and train_ids.min()>=HISTORY, 'Insufficient training history')
    hist = np.unique(np.concatenate([np.arange(d-HISTORY,d) for d in train_ids]))
    raw, mass_errors = raw_projections(ctx, stage)
    actual, flat, scales, hashes = {}, {}, {}, {}
    for key, a in raw.items():
        # Average BEFORE log, preserve each day's mass, remove clock allocation.
        daily_mean = a.mean(axis=2, keepdims=True)
        # Fit the SAME scalar per channel from training daily means only. Even
        # the scaler does not depend on the training within-day allocation.
        scale = np.maximum(np.log1p(daily_mean[hist]).max(axis=(0,2,3)), 1e-6)
        scales[key] = scale.tolist()
        actual[key] = (np.log1p(a)/scale[None,:,None,None]).astype(np.float32)
        flat[key] = np.repeat(np.log1p(daily_mean)/scale[None,:,None,None], stage['bins'], axis=2).astype(np.float32)
        require(np.isfinite(actual[key]).all() and np.isfinite(flat[key]).all(), 'Invalid normalized input')
        # >1 is allowed: no evaluation clipping or evaluation-fitted normalization.
        hashes[key] = dict(intraday=array_digest(actual[key]), clock_flat=array_digest(flat[key]))
    audit = dict(clock_edges_hours=[0,6,12,18,24], timezone='Asia/Shanghai',
        axes='calendar_day, channel, clock_bin, spatial_axis; batch adds preceding 10-day sequence',
        channels=['all_event_frequency','energy_below_1e5_J','energy_at_least_1e5_J'],
        density='integrated spatial kernels * 10000 / (axis_bin_metres * 6_hours)',
        normalization='log1p / training-history maximum of log1p(raw daily mean), one scale per channel',
        flat_control='raw mean across four clock bins, repeat four times, then SAME normalization',
        fit_history_ids=hist.tolist(), fit_history_start=str(ctx['arr']['dates'][hist[0]]),
        fit_history_end=str(ctx['arr']['dates'][hist[-1]]), scales=scales, input_hashes=hashes,
        raw_mass_max_abs_errors=mass_errors, high_event_threshold_J=1e5,
        causality='Target D only reads D-10 through D-1; held-out earlier days may enter later rolling histories',
        timestamp_note='Uses catalogue times; instrument/reporting time accuracy is not independently verified')
    return dict(intraday=actual, clock_flat=flat), audit


def attach(stage, extra):
    require(set(extra)==set(KEYS), 'Expected three clock-space inputs')
    return {**stage, 'views': {**stage['views'], **extra}}
