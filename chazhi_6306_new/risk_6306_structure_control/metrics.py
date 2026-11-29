"""All pairwise shared-axis checks; frozen forecast metrics; descriptive paired deltas."""
import itertools
import numpy as np
import pandas as pd
import torch
from ._vendor.data import VIEWS
from ._vendor.model import objective
from ._vendor.evaluate import evaluate,probability,ap


def consistency(pred, meta, dates=None):
    """Each row is one day and one equality. Relative error range [0,2].
    X: XY/XZ/TX; Y: XY/YZ/TY; Z: XZ/YZ/TZ; T: TX/TY/TZ.
    These necessary marginal conditions are not sufficient for joint compatibility.
    """
    p={k:np.asarray(pred[k],dtype=np.float64) for k in VIEWS}
    groups={
        'total':{k:v.sum((1,2))[:,None] for k,v in p.items()},
        'x':dict(xy=p['xy'].sum(1),xz=p['xz'].sum(1),tx=p['tx'].sum(1)),
        'y':dict(xy=p['xy'].sum(2),yz=p['yz'].sum(1),ty=p['ty'].sum(1)),
        'z':dict(xz=p['xz'].sum(2),yz=p['yz'].sum(2),tz=p['tz'].sum(1)),
        't':dict(tx=p['tx'].sum(2),ty=p['ty'].sum(2),tz=p['tz'].sum(2)),
        'day_vs_time':dict(day=np.asarray(pred['day'])[:,None],time=np.asarray(pred['time']).sum(1)[:,None]),
    }
    rows=[]
    for axis,views in groups.items():
        for left,right in itertools.combinations(views,2):
            a,b=views[left],views[right]
            absolute=np.abs(a-b).sum(1); scale=.5*(np.abs(a).sum(1)+np.abs(b).sum(1))
            relative=absolute/np.maximum(scale,1e-12)
            for i in range(len(a)):
                rows.append(dict(**meta,date=str(dates[i]) if dates is not None else str(i),
                    axis=axis,left=left,right=right,absolute_l1=float(absolute[i]),relative_l1=float(relative[i]),
                    max_absolute_component=float(np.abs(a[i]-b[i]).max())))
    return rows


def conditional_time(counts,rate):
    count=np.asarray(counts,dtype=np.float64); r=np.asarray(rate,dtype=np.float64)
    total=r.sum(1,keepdims=True)
    q=np.divide(r,total,out=np.full_like(r,1/r.shape[1]),where=total>0)
    events=float(count.sum()); positive=count.sum(1)>0
    return dict(conditional_time_event_nll=float(-(count*np.log(np.maximum(q,1e-12))).sum()/events) if events else None,
                conditional_time_uniform_nll=float(np.log(r.shape[1])),
                positive_days=int(positive.sum()),events=int(events))


def score(pred,stage,ids,ctx,period,seed,arm,stats,weights):
    row,daily,events,times,views=evaluate(pred,stage,ids,ctx,period,seed,arm)
    meta=dict(period=period,seed=seed,arm=arm)
    counts=stage['labels']['tx'][ids].sum(2)
    row.update(conditional_time(counts,pred['time']))
    # Fixed checkpoint loss on the complete evaluation split, not online batch loss.
    masks={k:torch.as_tensor(v) for k,v in stage['masks'].items()}
    targets={k:torch.as_tensor(v[ids],dtype=torch.float64) for k,v in stage['labels'].items()}
    outputs={k:torch.as_tensor(v,dtype=torch.float64) for k,v in pred.items() if k!='ids'}
    loss,parts=objective(outputs,targets,masks,stats,*weights)
    row.update({'evaluation_'+k:float(v) for k,v in dict(objective=loss,**parts).items()})
    time_heads=[]
    for k in ('tx','ty','tz'):
        rate=pred[k].sum(2); prob=probability(rate)
        time_heads.append(dict(**meta,source_view=k,primary_time_source=k=='tx',
            time_bin_AP=ap(counts>0,prob),time_bin_brier=float(np.mean((prob-(counts>0))**2)),
            **conditional_time(counts,rate)))
    details=consistency(pred,meta,ctx['arr']['dates'][ids])
    frame=pd.DataFrame(details); relevant=frame[frame.axis.isin(['x','y','z','t'])]
    row['marginal_relative_l1_mean']=float(relevant.relative_l1.mean())
    row['marginal_absolute_l1_max']=float(relevant.absolute_l1.max())
    row['total_relative_l1_mean']=float(frame[frame.axis=='total'].relative_l1.mean())
    row['day_time_relative_l1_mean']=float(frame[frame.axis=='day_vs_time'].relative_l1.mean())
    return row,daily,events,times,views,time_heads,details


DIRECTIONS=dict(cell_AP=1,day_AP=1,cell_brier=-1,day_brier=-1,recall_top5=1,recall_top10=1,
    recall_top20=1,time_bin_AP=1,time_bin_brier=-1,event_time_top1_recall=1,conditional_time_event_nll=-1,
    evaluation_primary=-1,evaluation_objective=-1,evaluation_spatial=-1,evaluation_temporal=-1,
    marginal_relative_l1_mean=-1,total_relative_l1_mean=-1,day_time_relative_l1_mean=-1)


def pair_tables(rows):
    frame=pd.DataFrame(rows); records=[]
    for (period,seed),g in frame.groupby(['period','seed']):
        idx=g.set_index('arm')
        for metric,direction in DIRECTIONS.items():
            a=idx.loc['common',metric]; b=idx.loc['independent',metric]
            records.append(dict(period=period,seed=seed,metric=metric,common=a,independent=b,
                delta_common_minus_independent=a-b,common_better_direction=direction,
                signed_advantage=direction*(a-b)))
    paired=pd.DataFrame(records)
    groups=[]
    for (period,metric),g in paired.groupby(['period','metric']):
        valid=g.dropna(subset=['signed_advantage'])
        groups.append(dict(period=period,metric=metric,seeds=len(valid),
            common_mean=valid.common.mean(),common_sd=valid.common.std(ddof=1),
            independent_mean=valid.independent.mean(),independent_sd=valid.independent.std(ddof=1),
            delta_mean=valid.delta_common_minus_independent.mean(),
            signed_advantage_mean=valid.signed_advantage.mean(),
            common_better_seeds=int((valid.signed_advantage>1e-12).sum()),
            common_worse_seeds=int((valid.signed_advantage < -1e-12).sum())))
    return paired,pd.DataFrame(groups)
