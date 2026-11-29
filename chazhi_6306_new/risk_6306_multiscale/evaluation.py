"""Evaluate joint/marginal scores and physical budgets at nine fixed scales."""
from pathlib import Path
import numpy as np
import pandas as pd
from .scales import SCALES, aggregate, geometry
from ._engine._compat.adapter import dump, event_table
from ._engine._compat.evaluate import sparse_sum
from ._engine._compat.metrics import fit_priors, reference_fields, evaluate_day, ap
from ._engine._compat._frozen.common import require, table

BUDGETS=(.01,.025,.05,.10,.20)
METHODS=('learned','fixed_time','independent_time')
SCORES=('joint','xyz','time','z','time_given_xyz','xyz_given_time')


def case_plot(folder, date, counts, rates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,len(rates),figsize=(4.3*len(rates),7.0),squeeze=False)
    actual_xy=counts.sum((0,1));iy,ix=np.nonzero(actual_xy)
    actual_t=counts.sum((1,2,3))/counts.sum()
    vmax=max(float((r/r.sum()).sum((0,1)).max()) for r in rates.values())
    for col,(name,rate) in enumerate(rates.items()):
        q=rate/rate.sum();xy=q.sum((0,1));qt=q.sum((1,2,3))
        im=axes[0,col].imshow(xy,origin='lower',cmap='viridis',vmin=0,vmax=vmax)
        axes[0,col].scatter(ix,iy,marker='*',s=90,c='red',edgecolor='white',linewidth=.5,label='Observed event')
        axes[0,col].set(title=f'{name}: XY marginal',xlabel='Rotated X grid index',ylabel='Rotated Y grid index')
        fig.colorbar(im,ax=axes[0,col],fraction=.046,pad=.04,label='Conditional probability per XY cell')
        x=np.arange(4)
        axes[1,col].bar(x-.18,qt,width=.36,label='Predicted')
        axes[1,col].bar(x+.18,actual_t,width=.36,label='Observed event fraction',alpha=.65)
        axes[1,col].set(xticks=x,xticklabels=['00-06','06-12','12-18','18-24'],ylim=(0,1.05),
            title='6 h time marginal',xlabel='Asia/Shanghai',ylabel='Conditional probability')
        axes[1,col].legend(fontsize=8)
    fig.suptitle(f'{date} / seed 42 / all high-event dates retained; XY map marginalizes Z and T',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.96));dest=Path(folder)/'cases';dest.mkdir(exist_ok=True)
    fig.savefig(dest/f'{date}.png',dpi=160);plt.close(fig)


def summarize(daily):
    rows=[]
    for key,f in daily.groupby(['period','seed','model','method','scale'],sort=False):
        ne=int(f.events.sum());rowsum=dict(zip(['period','seed','model','method','scale'],key))
        rowsum.update(time_hours=int(f.time_hours.iloc[0]),space_level=int(f.space_level.iloc[0]),
            days=len(f),events=ne,predicted_events=float(f.predicted_count.sum()),
            poisson_nll_per_day=float(f.poisson_nll.mean()),day_brier=float(f.day_brier.mean()),
            day_ap=ap(f.events,f.predicted_count),time_informative=int(f.time_hours.iloc[0])<24)
        for score in SCORES:
            rowsum[score+'_conditional_nll']=float(f[score+'_nll_sum'].sum()/ne) if ne else np.nan
        rowsum['time_top1_recall']=float(f.time_top1_hits.sum()/ne) if ne else np.nan
        for dim in ('xy','xyz','txyz'):
            for b in BUDGETS:rowsum[f'{dim}_coverage_{b:g}']=float(f[f'{dim}_hits_{b:g}'].sum()/ne) if ne else np.nan
        rows.append(rowsum)
    result=pd.DataFrame(rows)
    refs=result[(result.model=='reference')&(result.method=='train_static')]
    keys=['period','seed','scale']
    base=refs[keys+['joint_conditional_nll','poisson_nll_per_day','time_conditional_nll']].rename(columns={
        'joint_conditional_nll':'reference_joint_nll','poisson_nll_per_day':'reference_poisson_nll',
        'time_conditional_nll':'reference_time_nll'})
    result=result.merge(base,on=keys,how='left',validate='many_to_one')
    result['joint_information_gain_bits']=(result.reference_joint_nll-result.joint_conditional_nll)/np.log(2)
    result['time_information_gain_bits']=(result.reference_time_nll-result.time_conditional_nll)/np.log(2)
    result['poisson_nll_gain_per_day']=result.reference_poisson_nll-result.poisson_nll_per_day
    return result


def evaluate_task(ctx, task, fields, folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    stage=task['stage'];joint=task['joint'];days=task['ev'];dates=ctx['arr']['dates']
    geometry_by_scale={s['name']:geometry(stage,s) for s in SCALES}
    fine_measure=geometry_by_scale[SCALES[0]['name']][2]
    prior=fit_priors(sparse_sum(joint,task['train']),fine_measure,len(task['train']))
    prior['mean']=max(prior['mean'],1e-6)
    dump(folder/'prior.json',{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in prior.items() if k!='q'})
    catalogue=event_table(ctx,task)
    table(folder,'catalogue_events',catalogue)
    daily=[];events=[];coherence=[];time_rows=[]
    for j,day in enumerate(days):
        counts=joint.batch([day])[0]
        recent=sparse_sum(joint,np.arange(max(0,int(day)-10),int(day)))
        predictions={('reference','train_static'):prior['mean']*prior['q'],
                     ('reference','recent10'):(recent+prior['mean']*prior['q'])/11.}
        for model,field in fields.items():
            r=np.asarray(field[j],float)
            require(r.shape==joint.shape and np.isfinite(r).all() and (r>=0).all(),'Invalid source field')
            require((r[...,~joint.active]==0).all(),'Source field puts mass outside active domain')
            for method,rr in reference_fields(r,prior,recent):
                if method in METHODS:predictions[(model,method)]=rr
        day_events=catalogue[catalogue.day_index==day]
        for model,field in fields.items():
            qt=np.asarray(field[j],float).sum((1,2,3));qt/=qt.sum()
            nt=counts.sum((1,2,3))
            for factor in (1,2,4):
                for ti,(p,n) in enumerate(zip(aggregate(qt,(factor,)),aggregate(nt,(factor,)))):
                    time_rows.append(dict(period=task['period'],seed=int(task['seed']),model=model,
                        date=str(dates[day]),hours=6*factor,time_bin=ti,probability=float(p),events=int(n)))
        if len(day_events) and task['seed']==42:
            case_plot(folder,str(dates[day]),counts,{k:np.asarray(v[j],float) for k,v in fields.items()})
        for scale in SCALES:
            measures=geometry_by_scale[scale['name']]
            target=aggregate(counts,scale['factors'])
            np.testing.assert_equal(target.sum(),counts.sum())
            for (model,method),rate in predictions.items():
                r=aggregate(rate,scale['factors'])
                row,erows=evaluate_day(r,target,measures,BUDGETS)
                meta=dict(period=task['period'],seed=int(task['seed']),model=model,method=method,
                    scale=scale['name'],time_hours=scale['time_hours'],space_level=scale['space_level'],
                    date=str(dates[day]),target_index=int(day))
                daily.append({**meta,**row})
                if method=='learned':
                    # This is a structural check, not a forecast accuracy score.
                    mass_error=abs(float(r.sum()-rate.sum()))
                    require(mass_error<=1e-9*max(1.,float(rate.sum())),'Aggregation lost mass')
                    t,z,y,x=scale['factors']
                    other=aggregate(aggregate(rate,(1,z,y,x)),(t,1,1,1))
                    order_error=float(np.max(np.abs(r-other)))
                    require(order_error<=1e-9*max(1.,float(rate.sum())),'Aggregation order mismatch')
                    coherence.append(dict(**meta,mass_absolute_error=mass_error,order_absolute_error=order_error))
                lookup={(a['t_bin'],a['z_bin'],a['y_bin'],a['x_bin']):a for a in erows}
                for e in day_events.itertuples(index=False):
                    raw=(e.t_bin,e.z_bin,e.y_bin,e.x_bin)
                    key=tuple(int(k)//f for k,f in zip(raw,scale['factors']))
                    detail=lookup[key].copy();detail['events_in_cell']=detail.pop('events')
                    events.append(dict(**meta,**detail,event_id=str(e.event_id),energy_J=float(e.energy_J),
                        z_outside_train_bounds=bool(e.z_outside_train_bounds)))
        if j%40==0 or j==len(days)-1:
            print('Evaluate',task['period'],task['seed'],j+1,'/',len(days),'days at 9 scales',flush=True)
    daily=pd.DataFrame(daily)
    table(folder,'daily',daily);table(folder,'metrics',summarize(daily))
    table(folder,'event_details',events);table(folder,'coherence',coherence);table(folder,'time_probabilities',time_rows)
    return summarize(daily)
