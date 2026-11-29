from pathlib import Path
import numpy as np
import pandas as pd
from .data import BANDS, LOWER, UPPER
from .metrics import ap, field_scores, summarize_daily, classify, BUDGETS, moving_blocks
from .utils import require, read_json, sha, table, dump

GROUPS = {'band1': (0,), 'band2': (1,), 'band3': (2,), 'ge1e3': (0,1,2), 'ge1e4': (1,2)}


def evaluate(stages, out, seeds):
    out = Path(out)
    all_daily = []; summaries = []; events = []; classes = []; confusion = []; calibrations = []; consistency = []
    for stage in stages:
        ids = stage.evaluation; truth_c, truth_e = stage.targets(ids); active = stage.volume > 0
        cases = stage.events[stage.events.day_index.isin(ids) & (stage.events.band >= 0)]
        index = {int(x): i for i,x in enumerate(ids)}
        names = [(arm, seed, f'{stage.name}_{arm}_seed{seed}') for seed in seeds
                 for arm in ('count_fixed','energy_only','independent','coupled')]
        names += [(name, -1, f'{stage.name}_{name}') for name in ('uniform','static','recent10')]
        for arm, seed, name in names:
            print('Evaluating', name, flush=True)
            path = out / 'predictions' / (name + '.npz')
            metadata = read_json(path.with_suffix('.json'))
            require(sha(path) == metadata['sha256'], 'Prediction cache hash mismatch: ' + name)
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f['ids'], ids)
                pc = f['count'].astype(float) if 'count' in f.files else None
                pe = f['energy'].astype(float)
            meta = dict(period=stage.name, arm=arm, seed=seed)
            require(pe.shape == truth_e.shape and np.isfinite(pe).all() and (pe >= 0).all(), 'Energy shape/value mismatch')
            if pc is not None:
                require(pc.shape == truth_c.shape and np.isfinite(pc).all() and (pc >= 0).all(), 'Count shape/value mismatch')
                low = pc * LOWER[None,:,None,None,None]
                high = pc[:,:2] * UPPER[None,:2,None,None,None]
                lower_gap = np.maximum(low-pe,0)[:,:,active]
                upper_gap = np.maximum(pe[:,:2]-high,0)[:,:,active]
                tolerance = 1e-5 * np.maximum(pe[:,:,active], 1)
                consistency.append(dict(**meta,
                    lower_violation_fraction=float((lower_gap>tolerance).mean()),
                    upper_violation_fraction=float((upper_gap>tolerance[:,:2]).mean()),
                    lower_violation_total_J=float(lower_gap.sum()), upper_violation_total_J=float(upper_gap.sum())))
                if arm in ('coupled','count_fixed'):
                    require(not (lower_gap>tolerance).any() and not (upper_gap>tolerance[:,:2]).any(), 'Structural energy-band bound failed')
                for unit, c, r in [('day',truth_c.sum((2,3,4)),pc.sum((2,3,4))),
                    ('xy_cell_day',truth_c.sum(2)[:,:,stage.area>0],pc.sum(2)[:,:,stage.area>0]),
                    ('xyz_voxel_day',truth_c[:,:,active],pc[:,:,active])]:
                    row, matrix, calibration = classify(c, r, unit)
                    classes.append(dict(**meta, **row))
                    calibrations.extend(dict(**meta, **q) for q in calibration)
                    for a in range(4):
                        for b in range(4):
                            confusion.append(dict(**meta, unit=unit, truth=a, predicted=b, count=int(matrix[a,b])))
            for group, bands in GROUPS.items():
                c = truth_c[:,bands].sum(1); e = truth_e[:,bands].sum(1)
                cp = None if pc is None else pc[:,bands].sum(1); ep = pe[:,bands].sum(1)
                rows, alarms = field_scores(c,e,cp,ep,stage.volume,ids,stage.dates)
                frame = pd.DataFrame(rows)
                for key,value in dict(**meta,group=group).items():
                    frame[key] = value
                all_daily.append(frame)
                subsets = {'full_calendar': np.ones(len(ids),bool), 'legacy_usable': np.isin(ids,stage.legacy)}
                for scope, mask in subsets.items():
                    if not mask.any():
                        continue
                    grid_ap = ap(c[mask][:,active]>0,cp[mask][:,active]) if cp is not None else np.nan
                    day_ap = ap(c[mask].sum((1,2,3))>0, cp[mask].sum((1,2,3))) if cp is not None else np.nan
                    summary = summarize_daily(frame[mask],grid_ap,day_ap)
                    summaries.append(dict(**meta,group=group,scope=scope,**summary))
                if group in BANDS:
                    band = BANDS.index(group)
                    for r in cases[cases.band==band].itertuples(index=False):
                        i = index[int(r.day_index)]; pos = (int(r.z_index),int(r.y_index),int(r.x_index))
                        ac,ae = alarms[i]
                        record = dict(**meta, band=group, event_id=str(r.event_id), date=str(r.date),
                            energy_J=float(r.energy_J), x=float(r.x), y=float(r.y), z=float(r.z),
                            predicted_voxel_energy_J=float(ep[(i,*pos)]))
                        if cp is not None:
                            record.update(predicted_voxel_count=float(cp[(i,*pos)]),
                                spatial_NLL=float(-np.log(max(cp[(i,*pos)]/max(cp[i].sum(),1e-12),1e-12))))
                        for k,b in enumerate(BUDGETS):
                            record[f'energy_alarm_{b:g}'] = float(ae[(k,*pos)])
                            if ac is not None:
                                record[f'count_alarm_{b:g}'] = float(ac[(k,*pos)])
                        events.append(record)
                del alarms
    daily = pd.concat(all_daily,ignore_index=True)
    if {s.name for s in stages} == {'A','B'}:
        for (arm,seed,group), frame in daily.groupby(['arm','seed','group'],sort=False):
            summaries.append(dict(period='AB',arm=arm,seed=seed,group=group,scope='full_calendar',
                                  **summarize_daily(frame)))
    summary = table(out,'metrics',summaries)
    table(out,'daily_metrics',daily); table(out,'event_metrics',events)
    table(out,'high_energy_events',[r for r in events if r['band']=='band3'])
    table(out,'grade_metrics',classes); table(out,'confusion_matrices',confusion)
    table(out,'probability_reliability',calibrations); table(out,'structural_consistency',consistency)
    group_columns = ['period','arm','group','scope']
    numeric = [c for c in summary.select_dtypes(include='number').columns if c!='seed']
    grouped = summary.groupby(group_columns,dropna=False)[numeric].agg(['mean','std'])
    grouped.columns = ['_'.join(c) for c in grouped.columns]
    table(out,'seed_summary',grouped.reset_index())
    return daily,summary


def paired_intervals(daily,out,repeats=2000):
    """Average paired seeds first, then paired circular calendar-day block bootstrap."""
    rows=[]
    comparisons=[('coupled','independent'),('coupled','count_fixed'),('coupled','energy_only'),('coupled','recent10')]
    metrics=[('energy_daily_MAE_J','energy_daily_abs_error_J',None),
             ('energy_deviance','energy_tweedie_deviance_Jhalf',None),
             ('count_NLL','count_NLL',None),
             ('spatial_NLL','count_spatial_NLL_sum','events'),
             ('event_coverage_0.01','events_covered_0.01','events'),
             ('event_coverage_0.05','events_covered_0.05','events'),
             ('energy_coverage_0.05','energy_covered_0.05_J','energy_J')]
    # Each stage separately: contiguous natural-day evaluation, no joining A/B at bootstrap boundaries.
    for (period,group),part in daily.groupby(['period','group']):
        for left,right in comparisons:
            l=part[part.arm==left].groupby('date').mean(numeric_only=True)
            r=part[part.arm==right].groupby('date').mean(numeric_only=True)
            common=l.index.intersection(r.index)
            if not len(common):
                continue
            l=l.loc[common];r=r.loc[common]
            for metric,column,denom in metrics:
                if column not in l or column not in r or not np.isfinite(l[column]).all() or not np.isfinite(r[column]).all():
                    continue
                lv=l[column].to_numpy();rv=r[column].to_numpy()
                den=np.ones(len(common)) if denom is None else l[denom].to_numpy()
                if den.sum()==0:
                    continue
                point=(lv.sum()-rv.sum())/den.sum()
                for block in (7,14,28):
                    rng=np.random.default_rng(20261104+block);values=[]
                    for _ in range(repeats):
                        indices=moving_blocks(len(common),rng,block)
                        d=den[indices].sum()
                        if d>0:
                            values.append((lv[indices].sum()-rv[indices].sum())/d)
                    lo,hi=np.quantile(values,[.025,.975]) if values else (np.nan,np.nan)
                    rows.append(dict(period=period,group=group,left=left,right=right,metric=metric,
                        difference_left_minus_right=point,block_days=block,lower=lo,upper=hi,
                        requested_draws=repeats,valid_draws=len(values),excluded_zero_denominator_draws=repeats-len(values),
                        higher_is_better='coverage' in metric,
                        interpretation='conditional on fitted models; seeds averaged, not independent events; no multiple-comparison correction'))
    table(out,'paired_block_intervals',rows)
