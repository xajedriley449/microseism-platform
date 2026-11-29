"""Whole-day cross-band energy scores, distinct from sums of voxel scores."""
import numpy as np
import pandas as pd
from ._base.metrics import moving_blocks
from .utils import require, table

PRIMARY = 'total_energy_daily_deviance_Jhalf'


def energy_daily_columns(predicted, observed):
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    require(predicted.shape == observed.shape and np.isfinite(predicted).all()
            and np.isfinite(observed).all() and (predicted >= 0).all() and (observed >= 0).all(),
            'Invalid daily energy totals')
    root = np.sqrt(np.maximum(predicted, 1e-12))
    error = predicted-observed
    return {PRIMARY: 4*(root-np.sqrt(observed))**2/root,
            'total_energy_signed_error_J': error,
            'total_energy_squared_error_J2': error**2,
            'total_energy_abs_error_J': np.abs(error)}


def summarize_energy(frame):
    observed = float(frame.observed_energy_total_J.sum())
    predicted = float(frame.predicted_energy_total_J.sum())
    bias = float(frame.total_energy_signed_error_J.mean())
    return dict(days=len(frame), total_energy_daily_deviance_Jhalf=float(frame[PRIMARY].mean()),
                total_energy_daily_MAE_J=float(frame.total_energy_abs_error_J.mean()),
                total_energy_daily_RMSE_J=float(np.sqrt(frame.total_energy_squared_error_J2.mean())),
                total_energy_daily_bias_J=bias, total_energy_absolute_bias_J=abs(bias),
                total_energy_observed_sum_J=observed, total_energy_predicted_sum_J=predicted,
                total_energy_predicted_observed_ratio=predicted/observed if observed > 0 else np.nan,
                total_energy_relative_bias=predicted/observed-1 if observed > 0 else np.nan,
                zero_observation_days=int((frame.observed_energy_total_J == 0).sum()))


def summarize_energy_records(frame):
    rows=[]
    for (period,arm,seed),f in frame.groupby(['period','arm','seed']):
        rows.append(dict(period=period,arm=arm,seed=seed,**summarize_energy(f)))
    if set(frame.period)=={'A','B'}:
        for (arm,seed),f in frame.groupby(['arm','seed']):
            rows.append(dict(period='AB',arm=arm,seed=seed,**summarize_energy(f)))
    return pd.DataFrame(rows)


def paired_energy_intervals(frame, out, repeats=2000):
    """Pair seeds before resampling; AB resamples blocks WITHIN each period."""
    periods=sorted(frame.period.unique()); groups=[(p,[p]) for p in periods]
    if set(periods)=={'A','B'}: groups.append(('AB',periods))
    rows=[]
    for name,names in groups:
        paired=[]
        for period in names:
            part=frame[frame.period==period]
            left=part[part.arm=='coupled_total'];right=part[part.arm=='coupled_base']
            li=left.set_index(['date','seed']).sort_index();ri=right.set_index(['date','seed']).sort_index()
            require(li.index.equals(ri.index) and len(li)>0,'Paired energy dates/seeds differ')
            np.testing.assert_allclose(li.observed_energy_total_J,ri.observed_energy_total_J)
            l=li.groupby(level='date').mean(numeric_only=True)
            r=ri.groupby(level='date').mean(numeric_only=True)
            paired.append((l,r))
        metrics=[(PRIMARY,PRIMARY,None,'lower'),
                 ('total_energy_daily_MAE_J','total_energy_abs_error_J',None,'lower'),
                 ('total_energy_daily_bias_J','total_energy_signed_error_J',None,'signed; zero bias preferred'),
                 ('total_energy_predicted_observed_ratio','predicted_energy_total_J','observed_energy_total_J','ratio; one preferred')]
        for metric,column,denom,direction in metrics:
            diffs=[(l[column]-r[column]).to_numpy() for l,r in paired]
            dens=[np.ones(len(l)) if denom is None else l[denom].to_numpy() for l,r in paired]
            denominator=sum(x.sum() for x in dens)
            if denominator<=0:continue
            point=sum(x.sum() for x in diffs)/denominator
            for block in (7,14,28):
                rng=np.random.default_rng(20261104+block);values=[]
                for _ in range(repeats):
                    samples=[moving_blocks(len(d),rng,block) for d in diffs]
                    den=sum(d[ids].sum() for d,ids in zip(dens,samples))
                    if den>0:values.append(sum(d[ids].sum() for d,ids in zip(diffs,samples))/den)
                lo,hi=np.quantile(values,[.025,.975]) if values else (np.nan,np.nan)
                rows.append(dict(period=name,left='coupled_total',right='coupled_base',metric=metric,
                    block_days=block,difference_left_minus_right=point,lower=lo,upper=hi,
                    requested_draws=repeats,valid_draws=len(values),excluded_zero_denominator_draws=repeats-len(values),
                    score_direction=direction,
                    interpretation='Seeds averaged before paired block resampling; AB stratified by A/B; conditional on fitted models and selected alpha; no multiplicity correction'))
    return table(out,'paired_day_total_energy_intervals',rows)
