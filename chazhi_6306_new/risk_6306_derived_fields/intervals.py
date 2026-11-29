"""Paired, period-stratified calendar block bootstrap; no pseudoreplication of seeds."""
import numpy as np
import pandas as pd
from ._base.metrics import moving_blocks
from .utils import require, table


def paired_intervals(frame, groups, specifications, arms, repeats=2000):
    rows = []
    periods = sorted(frame.period.unique()); pools = [(p, [p]) for p in periods]
    if set(periods) == {'A', 'B'}: pools.append(('AB', periods))
    for keys, subset in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        meta = dict(zip(groups, keys))
        print('Paired block intervals:', meta, 'draws=', repeats, flush=True)
        for arm in arms:
            if arm == 'base': continue
            for period, names in pools:
                paired = []
                for name in names:
                    f = subset[subset.period == name]
                    left = f[f.arm == arm].set_index(['date', 'seed']).sort_index()
                    right = f[f.arm == 'base'].set_index(['date', 'seed']).sort_index()
                    require(len(left) > 0 and left.index.equals(right.index), 'Paired dates/seeds differ')
                    # Same seed receives the same weight; days, NOT seed-event copies, are sampled.
                    paired.append((left.groupby(level='date').mean(numeric_only=True), right.groupby(level='date').mean(numeric_only=True)))
                draws = {}
                for block in (7, 14, 28):
                    rng = np.random.default_rng(20261104+block)
                    draws[block] = []
                    for l, _ in paired:
                        n = len(l)
                        starts = rng.integers(0, n, size=(repeats, int(np.ceil(n/block))))
                        indices = ((starts[:, :, None]+np.arange(block)) % n).reshape(repeats, -1)[:, :n]
                        draws[block].append(indices)
                for metric, column, denom, direction in specifications:
                    diffs = [(l[column]-r[column]).to_numpy() for l, r in paired]
                    dens = [np.ones(len(l)) if denom is None else l[denom].to_numpy() for l, r in paired]
                    if not all(np.isfinite(d).all() for d in diffs): continue
                    denominator = sum(d.sum() for d in dens)
                    point = sum(d.sum() for d in diffs)/denominator if denominator > 0 else np.nan
                    for block in (7, 14, 28):
                        indices = draws[block]
                        den = sum(d[ix].sum(1) for d, ix in zip(dens, indices))
                        numerator = sum(d[ix].sum(1) for d, ix in zip(diffs, indices))
                        values = numerator[den > 0]/den[den > 0]
                        lo, hi = np.quantile(values, [.025, .975]) if len(values) else (np.nan, np.nan)
                        rows.append(dict(**meta, period=period, left=arm, right='base', metric=metric,
                            difference_left_minus_right=point, lower=lo, upper=hi, block_days=block, direction=direction,
                            requested_draws=repeats, valid_draws=len(values), excluded_zero_denominator_draws=repeats-len(values),
                            interpretation='conditional on fitted models and DEV selection; seeds averaged; AB stratified; exploratory, unadjusted intervals'))
    return pd.DataFrame(rows)


def generate(out, daily, fields, derived, arms, repeats):
    specs = [('energy_daily_MAE_J', 'energy_daily_abs_error_J', None, 'lower'),
             ('energy_voxel_deviance', 'energy_tweedie_deviance_Jhalf', None, 'lower'),
             ('count_NLL', 'count_NLL', None, 'lower'),
             ('spatial_NLL', 'count_spatial_NLL_sum', 'events', 'lower')]
    for b in (.01, .025, .05, .1, .2):
        specs += [(f'event_coverage_{b:g}', f'events_covered_{b:g}', 'events', 'higher'),
                  (f'energy_coverage_{b:g}', f'energy_covered_{b:g}_J', 'energy_J', 'higher')]
    table(out, 'paired_spatial_intervals', paired_intervals(daily, ['group'], specs, arms, repeats))
    specs = [(k, k, None, 'lower') for k in ('total_count', 'total_energy', 'high_occupancy', 'max_grade', 'high_Brier', 'grade_Brier', 'count_abs_error', 'energy_abs_error_J')]
    table(out, 'paired_field_intervals', paired_intervals(fields, ['scope'], specs, arms, repeats))
    derived = derived.copy(); derived['scope'] = 'day'
    specs = [('total_energy_daily_MAE_J', 'total_energy_abs_error_J', None, 'lower'),
             ('total_energy_daily_deviance', 'total_energy_daily_deviance_Jhalf', None, 'lower'),
             ('grade_NLL', 'grade_NLL', None, 'lower'), ('grade_Brier', 'grade_Brier', None, 'lower'),
             ('high_occupancy_NLL', 'high_occupancy_NLL', None, 'lower'),
             ('high_occupancy_Brier', 'high_occupancy_Brier', None, 'lower'),
             ('grade3_recall', 'high_day_true_positive', 'observed_high_day', 'higher')]
    table(out, 'paired_daily_intervals', paired_intervals(derived, ['scope'], specs, arms, repeats))
