"""Evaluate immutable inferred fields; no optimization or model selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import physical_weights,fit_priors,reference_fields,evaluate_day,ap,METHODS,BUDGETS
from .adapter import dump,event_table


def sparse_sum(joint,ids):
    result=np.zeros(joint.shape,float)
    selected=np.isin(joint.coordinates[:,0],ids)
    c=joint.coordinates[selected,1:];n=joint.counts[selected]
    if len(c): np.add.at(result,tuple(c.T),n)
    return result


def evaluate_task(ctx,task,fields,out,budgets=BUDGETS):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    stage=task['stage'];joint=task['joint'];ids=task['ev'];dates=ctx['arr']['dates']
    measures=physical_weights(stage['area'],stage['audit']['z_edges'],stage['audit']['time_bin_edges_hours'])
    prior=fit_priors(sparse_sum(joint,task['train']),measures[2],len(task['train']))
    dump(out/'prior.json',{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in prior.items() if k!='q'})
    true_events=event_table(ctx,task)
    true_events.to_csv(out/'catalogue_events.csv',index=False,encoding='utf-8-sig')
    daily=[];events=[];summary=[]
    # One model at a time. No full dense label tensor over the entire catalogue.
    for arm,field in fields.items():
        cache={k:dict(xy=[],xyz=[],time=[]) for k in METHODS};targets=dict(xy=[],xyz=[],time=[])
        for j,day in enumerate(ids):
            n=joint.batch([day])[0];recent=sparse_sum(joint,np.arange(max(0,day-10),day))
            targets['xy'].append(n.sum((0,1))[measures[0]>0])
            targets['xyz'].append(n.sum(0)[measures[1]>0]);targets['time'].append(n.sum((1,2,3)))
            for method,r in reference_fields(field[j],prior,recent):
                row,erows=evaluate_day(r,n,measures,budgets)
                meta=dict(period=task['period'],seed=int(task['seed']),arm=arm,method=method,date=str(dates[day]),target_index=int(day))
                daily.append({**meta,**row});events.extend({**meta,**e} for e in erows)
                cache[method]['xy'].append(r.sum((0,1))[measures[0]>0])
                cache[method]['xyz'].append(r.sum(0)[measures[1]>0]);cache[method]['time'].append(r.sum((1,2,3)))
        for method in METHODS:
            f=pd.DataFrame([d for d in daily if d['arm']==arm and d['method']==method]);ne=int(f.events.sum())
            row=dict(period=task['period'],seed=int(task['seed']),arm=arm,method=method,days=len(ids),events=ne,
                     day_ap=ap(f.events,f.predicted_count),day_brier=float(f.day_brier.mean()),
                     poisson_nll_per_day=float(f.poisson_nll.mean()),predicted_events=float(f.predicted_count.sum()))
            for dim in targets: row[dim+'_ap']=ap(np.concatenate(targets[dim]),np.concatenate(cache[method][dim]))
            for key in ('joint','xyz','time','z','time_given_xyz','xyz_given_time'):
                row[key+'_conditional_nll']=float(f[key+'_nll_sum'].sum()/ne) if ne else np.nan
            row['time_top1_recall']=float(f.time_top1_hits.sum()/ne) if ne else np.nan
            for dim in ('xy','xyz','txyz'):
                for b in budgets: row[f'{dim}_coverage_{b:g}']=float(f[f'{dim}_hits_{b:g}'].sum()/ne) if ne else np.nan
            summary.append(row)
    pd.DataFrame(daily).to_csv(out/'daily.csv',index=False,encoding='utf-8-sig')
    ef=pd.DataFrame(events);ef.to_csv(out/'event_voxels.csv',index=False,encoding='utf-8-sig')
    if not ef.empty:
        # Expand voxel records to original event identities without treating repeated seeds as new events.
        details=ef.merge(true_events,on=['date','t_bin','z_bin','y_bin','x_bin'],how='left',validate='many_to_many',suffixes=('','_catalogue'))
        if details.event_id.isna().any():raise ValueError('Event identity mapping failed')
        details.rename(columns={'events':'events_in_same_voxel'}).to_csv(out/'event_details.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    return summary
