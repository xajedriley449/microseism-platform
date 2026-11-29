"""Evaluate all predeclared models after the entire fitting budget is complete."""
from pathlib import Path
import numpy as np
import pandas as pd
from .model import BANDS,ARMS
from .data import unit_counts,grade_from_counts
from .metrics import (grade_probabilities,training_prior,high_plus_prior,classification,unit_rates,
                      cumulative_scores,calibration)
from ._eval.core import table,dump,score_group,probability,alarm_weights,require
from ._eval.context import load_prediction

GROUP_BANDS=dict(band1=BANDS[:1],band2=BANDS[1:2],band3=BANDS[2:],ge1e3=BANDS,ge1e4=BANDS[1:],ge1e5=BANDS[2:])
UNITS=('day','cell_day','time_bin')


def counts_for_group(stage,ids,group):
    bands=GROUP_BANDS[group]
    return (sum(stage['band_labels'][b]['xy'][ids] for b in bands),
            sum(stage['band_labels'][b]['tx'][ids].sum(2) for b in bands))


def evaluate(ctx,out,predictions,seeds=(42,43,44),compare_old=True):
    ec=ctx['ec'];class_rows=[];perclass=[];confusions=[];reliability=[];daily_probs=[];spatial=[];consistency=[]
    class_cache={};spatial_cache={};old_differences=[];events=[]
    area=ec['area'];active=area>0;fractions=ec['fractions']
    def classify(meta,truth,p,dates=None):
        row,pc,cm,labels=classification(truth,p)
        class_rows.append(dict(**meta,**row));perclass.extend(dict(**meta,**r) for r in pc)
        for y in range(4):
            for pred in range(4):confusions.append(dict(**meta,true_grade=y,predicted_grade=pred,count=int(cm[y,pred])))
        reliability.extend(dict(**meta,**r) for r in calibration(truth,p))
        if meta['period']!='AB':
            class_cache[tuple(meta[k] for k in ('period','method','seed','unit'))]=(truth,p)
        if dates is not None and meta['unit']=='day':
            for i,date in enumerate(dates):daily_probs.append(dict(**meta,date=str(date),true_grade=int(truth[i]),
                predicted_grade=int(labels[i]),**{'p'+str(k):float(p[i,k]) for k in range(4)}))
    def spatial_score(meta,scores,xy,tc):
        row,_=score_group(scores,xy,tc,area,fractions)
        learned=meta['method']=='multilevel' or (meta['method']=='high_only' and meta['group'] in ('band3','ge1e5'))
        row['probabilities_trained_for_target']=learned
        row['cell_Brier']=float(np.mean((scores['xy'][:,active]-(xy[:,active]>0))**2)) if learned else None
        row['day_Brier']=float(np.mean((scores['day']-(xy.sum((1,2))>0))**2)) if learned else None
        spatial.append(dict(**meta,**row))
        if meta['period']!='AB':spatial_cache[tuple(meta[k] for k in ('period','method','seed','group'))]=(scores,xy,tc)
    for period,stage in ctx['stages'].items():
        train,ids=ec['periods'][period];dates=ec['dates'][ids]
        for unit in UNITS:
            counts=unit_counts(stage,ids,unit);truth=grade_from_counts(counts)
            training=unit_counts(stage,train,unit);prior=training_prior(grade_from_counts(training))
            for seed in seeds:
                hp=predictions[(period,'high_only',seed)];mp=predictions[(period,'multilevel',seed)]
                learned_rates=np.stack([unit_rates(mp,stage,unit,b) for b in BANDS],1)
                p=grade_probabilities(learned_rates)
                classify(dict(period=period,method='multilevel',seed=seed,unit=unit),truth,p,dates)
                p=high_plus_prior(unit_rates(hp,stage,unit,'band3'),prior)
                classify(dict(period=period,method='high_plus_train_prior',seed=seed,unit=unit),truth,p,dates)
            p=np.broadcast_to(prior,(*truth.shape,4))
            classify(dict(period=period,method='train_grade_prior',seed=-1,unit=unit),truth,p,dates)
            mean=training.mean(0);rates=np.broadcast_to(mean,(len(ids),*mean.shape))
            classify(dict(period=period,method='history_band_counts',seed=-1,unit=unit),truth,grade_probabilities(rates),dates)
        for arm in ARMS:
            for seed in seeds:
                pred=predictions[(period,arm,seed)]
                for band in (BANDS if arm=='multilevel' else ('band3',)):
                    totals={k:pred[band+'__'+k].sum((1,2)) for k in stage['labels']}
                    day=pred[band+'__day'];scale=np.maximum(day,1e-12)
                    err=max(float(np.max(np.abs(v-day)/scale)) for v in totals.values())
                    consistency.append(dict(period=period,arm=arm,seed=seed,band=band,
                                            max_relative_total_error=err))
                for group in GROUP_BANDS:
                    scores=cumulative_scores(pred,group if arm=='multilevel' else 'ge1e5')
                    xy,tc=counts_for_group(stage,ids,group)
                    spatial_score(dict(period=period,method=arm,seed=seed,group=group),scores,xy,tc)
                # Event-level records use each event's own band. E<1e3 is outside the three event tasks.
                e=ec['events'][ec['events'].day_index.isin(ids) & (ec['events'].energy_J>=1e3)]
                indices={d:i for i,d in enumerate(ids)}
                w={b:{k:np.stack([alarm_weights(s,area,f) for s in cumulative_scores(pred,b if arm=='multilevel' else 'ge1e5')['xy']])
                       for k,f in fractions.items()} for b in BANDS}
                for event in e.itertuples(index=False):
                    band='band'+str(int(np.searchsorted([1e3,1e4,1e5],event.energy_J,side='right')))
                    i=indices[event.day_index]
                    events.append(dict(period=period,arm=arm,seed=seed,event_id=event.event_id,date=event.date,
                        energy_J=event.energy_J,band=band,row=event.y_index,col=event.x_index,
                        **{'expected_hit_top'+k:float(a[i,event.y_index,event.x_index]) for k,a in w[band].items()}))
                if compare_old and arm=='high_only':
                    original=load_prediction(ec,period,'common_engineering',seed)
                    for view in (*stage['labels'],'day','time'):
                        now=pred['band3__'+view];old=original[view]
                        old_differences.append(dict(period=period,seed=seed,view=view,
                            max_absolute_rate_difference=float(np.abs(now-old).max()),
                            within_rtol_2e_minus5_atol_1e_minus7=bool(np.allclose(now,old,rtol=2e-5,atol=1e-7))))
        for group in GROUP_BANDS:
            xy,tc=counts_for_group(stage,ids,group);trainxy,traintc=counts_for_group(stage,train,group)
            for method in ('uniform_area','history_matched_band'):
                s=np.ones_like(area) if method=='uniform_area' else probability(trainxy.mean(0))
                ts=np.ones(4) if method=='uniform_area' else probability(traintc.mean(0))
                ds=1. if method=='uniform_area' else float(probability(trainxy.sum((1,2)).mean()))
                scores=dict(xy=np.broadcast_to(s,xy.shape),time=np.broadcast_to(ts,tc.shape),day=np.full(len(ids),ds))
                spatial_score(dict(period=period,method=method,seed=-1,group=group),scores,xy,tc)
    # A/B pooling recomputes metrics per seed; seeds never multiply sample size.
    for method,seed,unit in sorted({key[1:] for key in class_cache}):
        items=[class_cache[(p,method,seed,unit)] for p in ('A','B')]
        classify(dict(period='AB',method=method,seed=seed,unit=unit),np.concatenate([v[0] for v in items]),
                 np.concatenate([v[1] for v in items]))
    arrays=out/'evaluation_arrays';arrays.mkdir(exist_ok=True)
    for period,method,seed in sorted({key[:3] for key in class_cache}):
        payload={}
        for unit in UNITS:
            truth,p=class_cache[(period,method,seed,unit)]
            payload[unit+'_truth']=truth;payload[unit+'_probabilities']=p
        payload['dates']=ec['dates'][ec['periods'][period][1]]
        payload['active_mask']=active
        np.savez_compressed(arrays/f'{period}_{method}_seed{seed}.npz',**payload)
    for method,seed,group in sorted({key[1:] for key in spatial_cache}):
        items=[spatial_cache[(p,method,seed,group)] for p in ('A','B')]
        scores={k:np.concatenate([v[0][k] for v in items]) for k in ('xy','day','time')}
        spatial_score(dict(period='AB',method=method,seed=seed,group=group),scores,
                      np.concatenate([v[1] for v in items]),np.concatenate([v[2] for v in items]))
    c=table(out,'classification_metrics',class_rows);s=table(out,'spatial_metrics',spatial)
    table(out,'per_class_metrics',perclass);table(out,'confusion_matrices',confusions)
    table(out,'probability_reliability',reliability);table(out,'daily_grade_probabilities',daily_probs)
    table(out,'event_coverage',events);table(out,'field_consistency',consistency)
    table(out/'audit','old_high_reference_comparison',old_differences)
    cm=c.groupby(['period','method','unit'],sort=False)[['macro_F1_4','accuracy','balanced_accuracy_present','ordinal_MAE',
                                                      'multiclass_NLL','multiclass_Brier']].agg(['mean','std'])
    cm.columns=['_'.join(x) for x in cm.columns];table(out,'classification_seed_summary',cm.reset_index())
    sm=s.groupby(['period','method','group'],sort=False)[['cell_AP','day_AP','time_bin_AP','recall_top5','recall_top10','recall_top20',
                                                        'cell_Brier','day_Brier']].agg(['mean','std'])
    sm.columns=['_'.join(x) for x in sm.columns];table(out,'spatial_seed_summary',sm.reset_index())
    paired=[]
    for period in ('A','B','AB'):
        for seed in seeds:
            for unit in UNITS:
                rows=c[(c.period==period)&(c.seed==seed)&(c.unit==unit)].set_index('method')
                for metric in ('macro_F1_4','accuracy','ordinal_MAE','multiclass_NLL','multiclass_Brier'):
                    left=rows.loc['multilevel',metric];right=rows.loc['high_plus_train_prior',metric]
                    paired.append(dict(period=period,seed=seed,scope=unit,metric=metric,multilevel=left,
                                       comparator=right,delta_multilevel_minus_comparator=left-right))
            for group in GROUP_BANDS:
                rows=s[(s.period==period)&(s.seed==seed)&(s.group==group)].set_index('method')
                for metric in ('cell_AP','day_AP','recall_top5','recall_top10','recall_top20'):
                    left=rows.loc['multilevel',metric];right=rows.loc['high_only',metric]
                    paired.append(dict(period=period,seed=seed,scope=group,metric=metric,multilevel=left,
                                       comparator=right,delta_multilevel_minus_comparator=left-right))
    table(out,'paired_comparisons',paired)
    return c,s
