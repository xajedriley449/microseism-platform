"""All-calendar evaluation, exact spatial budgets, frozen temporal thresholds."""
import numpy as np
import pandas as pd
from scipy.special import gammaln
from ._base.data import LOWER,UPPER
from ._base.metrics import alarm_weights,grade_probabilities,grade_truth,ap,BUDGETS
from ._base.utils import require
from .calibration import poisson,tweedie,totals

TIME_BUDGETS=(.05,.10,.20)
KNOWN_DEEP_EVENT='ev_a778945cc425ef5dcfed121d'

def blocks(x,k):
    z,y,w=x.shape[-3:]; pad=[(0,0)]*(x.ndim-3)+[(0,(-z)%k),(0,(-y)%k),(0,(-w)%k)]
    x=np.pad(x,pad); z,y,w=x.shape[-3:]
    return x.reshape(*x.shape[:-3],z//k,k,y//k,k,w//k,k).sum(axis=(-1,-3,-5))

def grade_nll(c,y):
    level=grade_truth(y[None])[0]
    # -log(1-exp(-rate)) is stable for tiny as well as large rates.
    nll=np.zeros_like(level,dtype=float)
    nll[level==0]=c.sum(0)[level==0]
    for j in range(3):
        select=level==j+1
        nll[select]=(c[j+1:].sum(0)-np.log(np.maximum(-np.expm1(-c[j]),1e-300)))[select]
    return nll

def depth_audit(stage):
    train=stage.events[stage.events.day_index.isin(stage.train)&(stage.events.band>=0)]
    target=stage.events[stage.events.day_index.isin(stage.evaluation)&(stage.events.band>=0)].copy()
    layers=train.groupby('z_index').size().to_dict()
    voxels=train.groupby(['z_index','y_index','x_index']).size().to_dict()
    target['training_events_in_z_layer']=[layers.get(int(z),0) for z in target.z_index]
    target['training_events_in_voxel']=[voxels.get((int(z),int(y),int(x)),0) for z,y,x in
                                      zip(target.z_index,target.y_index,target.x_index)]
    target['novel_depth']=target.training_events_in_z_layer.eq(0)
    target['known_deep_event']=target.event_id.eq(KNOWN_DEEP_EVENT)
    target['quality_conclusion']='unverified; coordinate rarity is not evidence of bad data'
    target['period']=stage.name
    return target

def evaluate_one(stage,pred,raw,identity,thresholds):
    c,e=stage.targets(stage.evaluation)
    p=np.asarray(pred['count'],float) if 'count' in pred else None
    q=np.asarray(pred['energy'],float)
    active=stage.volume>0; rows=[]; event_rows=[]; structural=[]
    audit=depth_audit(stage); unusual_days=set(audit.loc[audit.novel_depth,'day_index'])
    annotated=audit[audit.band.eq(2)|audit.novel_depth|audit.known_deep_event]
    for i,idx in enumerate(stage.evaluation):
        y=c[i]; t=e[i]; energy=q[i]; count=None if p is None else p[i]
        row=dict(**identity,date=str(stage.dates[idx]),index=int(idx),days=1,
                 novel_depth_day=int(idx in unusual_days),known_deep_day=int(str(stage.dates[idx])=='2023-05-26'),
                 high_events=float(y[2].sum()),high_day=int(y[2].sum()>0),
                 events=float(y.sum()),energy_J=float(t.sum()),predicted_energy_J=float(energy.sum()),
                 energy_daily_abs_error_J=float(abs(energy.sum()-t.sum())),
                 energy_daily_deviance=float(tweedie(energy.sum(),t.sum())),
                 energy_voxel_deviance=float(tweedie(energy[:,active],t[:,active]).sum()),
                 energy_voxel_abs_error_J=float(np.abs(energy[:,active]-t[:,active]).sum()),
                 energy_total_voxel_deviance=float(tweedie(energy.sum(0)[active],t.sum(0)[active]).sum()),
                 active_voxels=int(active.sum()))
        for k in (2,4):
            row[f'energy_block{k}_deviance']=float(tweedie(blocks(energy,k),blocks(t,k)).sum())
        # High-energy coverage also evaluates the energy-only baseline without inventing counts.
        ae=alarm_weights(energy[2],stage.volume)
        # Calibration mathematically preserves per-band count ordering. Use raw ranking to
        # avoid floating-point multiplication breaking exact physical-density ties.
        ac=alarm_weights(raw['count'][i,2],stage.volume) if count is not None else None
        for k,b in enumerate(BUDGETS):
            row[f'high_events_energy_rank_{b:g}']=float((ae[k]*y[2]).sum())
            row[f'high_energy_covered_{b:g}_J']=float((ae[k]*t[2]).sum())
            if ac is not None:row[f'high_events_count_rank_{b:g}']=float((ac[k]*y[2]).sum())
        for j in range(3):
            row[f'band{j+1}_observed_energy_J']=float(t[j].sum())
            row[f'band{j+1}_predicted_energy_J']=float(energy[j].sum())
            row[f'band{j+1}_observed_count']=float(y[j].sum())
            if count is not None:row[f'band{j+1}_predicted_count']=float(count[j].sum())
        if count is not None:
            dc=count.sum((1,2,3)); yc=y.sum((1,2,3)); probs=grade_probabilities(dc[None])[0]
            label=int(grade_truth(yc[None])[0]); probability=-np.expm1(-count[2,active])
            mu=np.maximum(count[:,active],1e-12)
            high_raw=np.asarray(raw['count'][i,2,active],float)
            normalized=high_raw/max(high_raw.sum(),1e-300)
            row.update(predicted_count=float(dc.sum()),count_daily_abs_error=float(abs(dc.sum()-yc.sum())),
                       count_daily_deviance=float(poisson(dc.sum(),yc.sum())),
                       count_band_daily_deviance=float(poisson(dc,yc).sum()),
                       count_voxel_NLL=float((mu-y[:,active]*np.log(mu)+gammaln(y[:,active]+1)).sum()),
                       high_spatial_NLL_sum=float(-(y[2,active]*np.log(normalized.clip(1e-12))).sum()),
                       high_day_probability=float(-np.expm1(-dc[2])),high_day_Brier=float((probs[3]-(yc[2]>0))**2),
                       high_voxel_Brier=float(((probability-(y[2,active]>0))**2).mean()),
                       grade_day_NLL=float(grade_nll(dc,yc)),grade_day_Brier=float(((probs-np.eye(4)[label])**2).sum()),
                       grade_voxel_NLL=float(grade_nll(count,y)[active].mean()),
                       grade_truth=label,grade_prediction=int(probs.argmax()),
                       mean_event_energy_J=float(energy.sum()/dc.sum()) if dc.sum()>0 else np.nan)
            for b in TIME_BUDGETS:
                # Threshold was frozen on DEV; test workload can differ from requested budget.
                # Evaluate the equivalent RAW-scale inequality to keep exact threshold ties
                # intact despite floating-point multiplication/summation order.
                alert=int(np.asarray(raw['count'][i,2],float).sum()>thresholds['raw_'+str(b)])
                row[f'alert_{b:g}']=alert; row[f'true_alert_{b:g}']=alert*row['high_day']
                row[f'false_alert_{b:g}']=alert*(1-row['high_day'])
                for spatial in BUDGETS:
                    row[f'joint_high_covered_t{b:g}_s{spatial:g}']=alert*row[f'high_events_count_rank_{spatial:g}']
            lo=count*LOWER[:,None,None,None]; hi=count[:2]*UPPER[:2,None,None,None]
            structural.append(dict(**identity,date=row['date'],
                lower_violations=int((energy[:,active]<lo[:,active]-1e-6*np.maximum(lo[:,active],1)).sum()),
                upper_violations=int((energy[:2,active]>hi[:,active]+1e-6*np.maximum(hi[:,active],1)).sum()),
                zero_count_positive_energy=int(((count[:,active]==0)&(energy[:,active]>0)).sum()),
                tested_lower=3*int(active.sum()),tested_upper=2*int(active.sum())))
        for event in annotated[annotated.day_index.eq(idx)].itertuples():
            z,yy,x,j=int(event.z_index),int(event.y_index),int(event.x_index),int(event.band)
            er=dict(**identity,event_id=event.event_id,date=row['date'],energy_J=event.energy_J,z=float(event.z),band=j+1,
                    novel_depth=bool(event.novel_depth),known_deep_event=bool(event.known_deep_event),
                    predicted_band_energy_J=float(energy[j,z,yy,x]),effective_voxel_volume_m3=float(stage.volume[z,yy,x]),
                    training_events_in_z_layer=int(event.training_events_in_z_layer),
                    energy_deviance_at_voxel=float(tweedie(energy[j,z,yy,x],t[j,z,yy,x])))
            if count is not None:
                er['predicted_band_count']=float(count[j,z,yy,x])
                if j==2:
                    for k,b in enumerate(BUDGETS):er[f'count_rank_coverage_{b:g}']=float(ac[k,z,yy,x])
            event_rows.append(er)
        rows.append(row)
    day=pd.DataFrame(rows)
    ap_rows=[dict(**identity,high_day_AP=ap(day.high_day,day.band3_predicted_count),
                  high_voxel_AP=ap(c[:,2,active]>0,p[:,2,active])) ] if p is not None else []
    return day,event_rows,structural,ap_rows

def summarize(frame):
    """AB is recomputed over concatenated DAYS per seed, never mean(A,B)."""
    out=[]; temporal=[]; probability=[]
    grouping=['method','variant','seed']
    for keys,g in frame.groupby(grouping,sort=False):
        for period in ('A','B','AB'):
            f=g if period=='AB' else g[g.period.eq(period)]
            if not len(f):continue
            identity=dict(zip(grouping,keys));identity['period']=period
            for sensitivity in ('all_days','exclude_known_deep_day_diagnostic','exclude_novel_depth_days_diagnostic'):
                a=f if sensitivity=='all_days' else f[f.known_deep_day.eq(0) if sensitivity.startswith('exclude_known') else f.novel_depth_day.eq(0)]
                if not len(a):continue
                r=dict(**identity,sensitivity=sensitivity,days=len(a),events=a.events.sum(),high_events=a.high_events.sum(),
                       observed_energy_J=a.energy_J.sum(),predicted_energy_J=a.predicted_energy_J.sum(),
                       energy_daily_MAE_J=a.energy_daily_abs_error_J.mean(),energy_daily_deviance=a.energy_daily_deviance.mean(),
                       energy_voxel_deviance=a.energy_voxel_deviance.mean(),energy_block2_deviance=a.energy_block2_deviance.mean(),
                       energy_block4_deviance=a.energy_block4_deviance.mean(),energy_voxel_MAE_J=a.energy_voxel_abs_error_J.sum()/a.active_voxels.sum()/3)
                for j in range(1,4):
                    r[f'band{j}_energy_ratio']=a[f'band{j}_predicted_energy_J'].sum()/max(a[f'band{j}_observed_energy_J'].sum(),1e-300)
                counted='predicted_count' in a and a.predicted_count.notna().all()
                if counted:
                    for col in ['count_daily_abs_error','count_daily_deviance','count_band_daily_deviance','count_voxel_NLL',
                                'high_day_Brier','high_voxel_Brier','grade_day_NLL','grade_day_Brier','grade_voxel_NLL']:
                        r[col]=a[col].mean()
                    r.update(predicted_count=a.predicted_count.sum(),count_ratio=a.predicted_count.sum()/max(a.events.sum(),1),
                             high_spatial_NLL=a.high_spatial_NLL_sum.sum()/a.high_events.sum() if a.high_events.sum() else np.nan,
                             high_day_AP=ap(a.high_day,a.band3_predicted_count))
                    for grade in range(4):
                        gt=a.grade_truth.eq(grade);r[f'grade{grade}_recall']=a.loc[gt,'grade_prediction'].eq(grade).mean()
                for b in BUDGETS:
                    for rank in ('energy','count'):
                        col=f'high_events_{rank}_rank_{b:g}'
                        if col in a and a[col].notna().all():
                            r[f'high_coverage_{rank}_{b:g}']=a[col].sum()/a.high_events.sum() if a.high_events.sum() else np.nan
                out.append(r)
            if 'predicted_count' not in f or not f.predicted_count.notna().all():continue
            for b in TIME_BUDGETS:
                alerts=f[f'alert_{b:g}'].sum(); tp=f[f'true_alert_{b:g}'].sum(); pos=f.high_day.sum()
                for spatial in BUDGETS:
                    temporal.append(dict(**identity,dev_temporal_budget=b,spatial_volume_budget=spatial,days=len(f),
                        alarm_days=int(alerts),realized_alarm_fraction=alerts/len(f),false_alarm_days=int(f[f'false_alert_{b:g}'].sum()),
                        high_event_days=int(pos),day_precision=tp/alerts if alerts else np.nan,
                        day_recall=tp/pos if pos else np.nan,
                        joint_event_coverage=f[f'joint_high_covered_t{b:g}_s{spatial:g}'].sum()/f.high_events.sum() if f.high_events.sum() else np.nan,
                        expected_space_time_fraction=alerts/len(f)*spatial))
            bins=np.minimum((f.high_day_probability.to_numpy()*10).astype(int),9)
            for b in range(10):
                a=f[bins==b];probability.append(dict(**identity,bin=b,days=len(a),
                    mean_probability=a.high_day_probability.mean(),observed_frequency=a.high_day.mean()))
    return pd.DataFrame(out),pd.DataFrame(temporal),pd.DataFrame(probability)
