"""Export deterministic daily fields and grade scores, including all zero days."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, average_precision_score
from .loss import daily_log_probabilities
from .energy_diagnostics import energy_daily_columns
from ._base.metrics import grade_truth, moving_blocks
from .utils import require, table


def daily_records(stage, path, arm, seed):
    ids = stage.evaluation
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ids'], ids)
        cp = f['count'].astype(np.float64); ep = f['energy'].astype(np.float64)
    count, energy = stage.targets(ids)
    c = cp.sum((2, 3, 4)); q = ep.sum((2, 3, 4))
    n = count.sum((2, 3, 4)); actual_q = energy.sum((2, 3, 4))
    truth = grade_truth(n); logp = daily_log_probabilities(torch.from_numpy(cp)).numpy()
    probs = np.exp(logp); pred = probs.argmax(1)
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-10)
    require(np.isfinite(logp).all(), 'Nonfinite derived log probabilities')
    rows = dict(period=stage.name, arm=arm, seed=seed, date=stage.dates[ids],
        index=ids, observed_grade=truth, predicted_grade=pred,
        grade_NLL=-logp[np.arange(len(ids)), truth],
        grade_Brier=((probs-np.eye(4)[truth])**2).sum(1),
        grade_absolute_error=np.abs(truth-pred),
        observed_high_day=(n[:, 2]>0).astype(int), predicted_high_day=(pred==3).astype(int),
        high_day_true_positive=((n[:, 2]>0)&(pred==3)).astype(int),
        high_day_false_positive=((n[:, 2]==0)&(pred==3)).astype(int),
        high_occupancy_NLL=np.where(n[:, 2]>0, -logp[:, 3], c[:, 2]),
        high_occupancy_Brier=(probs[:, 3]-(n[:, 2]>0))**2,
        predicted_count_total=c.sum(1), observed_count_total=n.sum(1),
        predicted_energy_total_J=q.sum(1), observed_energy_total_J=actual_q.sum(1),
        predicted_domain_average_density_J_per_m3=q.sum(1)/stage.volume.sum(),
        total_energy_abs_error_J=np.abs(q.sum(1)-actual_q.sum(1)),
        high_energy_abs_error_J=np.abs(q[:, 2]-actual_q[:, 2]),
        predicted_mean_event_energy_J=np.divide(q.sum(1),c.sum(1),out=np.full(len(ids),np.nan),where=c.sum(1)>1e-8),
        observed_mean_event_energy_J=np.divide(actual_q.sum(1),n.sum(1),out=np.full(len(ids),np.nan),where=n.sum(1)>0))
    for j in range(3):
        rows[f'lambda{j+1}']=c[:, j]; rows[f'Q{j+1}_J']=q[:, j]
        rows[f'observed_N{j+1}']=n[:, j]; rows[f'observed_Q{j+1}_J']=actual_q[:, j]
    for j in range(4): rows[f'P_grade{j}']=probs[:, j]
    rows.update(energy_daily_columns(q.sum(1),actual_q.sum(1)))
    return pd.DataFrame(rows)


def summarize(frame):
    truth=frame.observed_grade.to_numpy(int); pred=frame.predicted_grade.to_numpy(int)
    result=dict(days=len(frame), grade_NLL=frame.grade_NLL.mean(), grade_Brier=frame.grade_Brier.mean(),
        macro_F1=float(f1_score(truth,pred,labels=[0,1,2,3],average='macro',zero_division=0)),
        ordinal_MAE=frame.grade_absolute_error.mean(), high_occupancy_Brier=frame.high_occupancy_Brier.mean(),
        high_occupancy_NLL=frame.high_occupancy_NLL.mean(),
        high_day_AP=float(average_precision_score(frame.observed_high_day,frame.P_grade3)) if frame.observed_high_day.sum() else np.nan,
        high_energy_daily_MAE_J=frame.high_energy_abs_error_J.mean(),
        total_energy_daily_MAE_J=frame.total_energy_abs_error_J.mean(),
        high_false_positive_days=int(frame.high_day_false_positive.sum()),
        high_predicted_days=int(frame.predicted_high_day.sum()))
    for j in range(4):
        mask=truth==j
        result[f'grade{j}_support']=int(mask.sum())
        result[f'grade{j}_recall']=float((pred[mask]==j).mean()) if mask.any() else np.nan
    return result


def summarize_records(frame):
    records=[]
    for (period,arm,seed),f in frame.groupby(['period','arm','seed']):
        records.append(dict(period=period,arm=arm,seed=seed,**summarize(f)))
    if set(frame.period)=={'A','B'}:
        for (arm,seed),f in frame.groupby(['arm','seed']):
            # Compute pooled AP from actual concatenated day predictions, never average per-period AP.
            records.append(dict(period='AB',arm=arm,seed=seed,**summarize(f)))
    return pd.DataFrame(records)


def paired_day_intervals(frame, out, repeats=2000):
    rows=[]
    for period,part in frame.groupby('period'):
        l=part[part.arm=='coupled_total'].groupby('date').mean(numeric_only=True)
        r=part[part.arm=='coupled_base'].groupby('date').mean(numeric_only=True)
        require(l.index.equals(r.index),'Paired grade calendars differ')
        metrics=[('grade_NLL','grade_NLL',None),('grade_Brier','grade_Brier',None),
                 ('high_occupancy_Brier','high_occupancy_Brier',None),
                 ('high_occupancy_NLL','high_occupancy_NLL',None),
                 ('ordinal_MAE','grade_absolute_error',None),
                 ('grade3_recall','high_day_true_positive','observed_high_day')]
        for metric,column,denom in metrics:
            difference=(l[column]-r[column]).to_numpy()
            denominator=np.ones(len(l)) if denom is None else l[denom].to_numpy()
            if denominator.sum()==0: continue
            point=difference.sum()/denominator.sum()
            for block in (7,14,28):
                rng=np.random.default_rng(20261104+block);values=[]
                for _ in range(repeats):
                    ids=moving_blocks(len(l),rng,block);den=denominator[ids].sum()
                    if den>0:values.append(difference[ids].sum()/den)
                lo,hi=np.quantile(values,[.025,.975])
                rows.append(dict(period=period,left='coupled_total',right='coupled_base',metric=metric,
                    block_days=block,difference_left_minus_right=point,lower=lo,upper=hi,
                    requested_draws=repeats,valid_draws=len(values),excluded_zero_denominator_draws=repeats-len(values),
                    higher_is_better=metric=='grade3_recall',
                    interpretation='Paired seeds averaged first; conditional on fitted models and chosen alpha; no multiplicity correction'))
    return table(out,'paired_day_grade_intervals',rows)
