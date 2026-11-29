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

