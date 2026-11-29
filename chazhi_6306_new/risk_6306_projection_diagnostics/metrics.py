"""Counterfactual marginals: preserve count totals, never add occupancy probabilities."""
import numpy as np
from risk_6306_projection_supervision.evaluate import ap,probability
from risk_6306_projection_supervision.geometry import alarm_weights
from .common import require


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    require(np.isfinite(x).all() and (x>=0).all(),'Invalid count distribution')
    total=x.sum(axis=1,keepdims=True)
    return np.divide(x,total,out=np.full_like(x,1/x.shape[1]),where=total>0)


def priors(stage,train,alpha=.5):
    count=stage['labels']['xy'][train];tc=stage['labels']['tx'][train].sum(2)
    active=stage['masks']['xy'];area=stage['area'][active].astype(float)
    spatial=count[:,active].sum(0)
    # alpha pseudo-event per active cell, and per time bin; all fitted on TRAIN TARGETS.
    return dict(time=(tc.sum(0)+alpha)/(tc.sum()+alpha*tc.shape[1]),
                xy=(spatial+alpha)/(spatial.sum()+alpha*len(spatial)),
                area=area/area.sum(),mean_rate=float(count.sum()/len(train)),
                prevalence=float((count.sum((1,2))>0).mean()),
                train_events=int(count.sum()),train_days=len(train),
                time_counts=tc.sum(0).astype(int).tolist(),alpha=alpha)


def conditional(count,q):
    count=np.asarray(count,dtype=float);q=normalize(q)
    total=count.sum()
    if not total:return dict(event_nll=None,event_brier=None,event_top1=None,event_rank=None)
    # Multiclass Brier of each observed event, weighted by multiplicity; NOT occupancy Brier.
    best=q==q.max(1,keepdims=True)
    rank=1+(q[:,None,:]>q[:,:,None]).sum(2)+.5*((q[:,None,:]==q[:,:,None]).sum(2)-1)
    return dict(event_nll=float(-(count*np.log(np.maximum(q,1e-15))).sum()/total),
                event_brier=float((count*(1-2*q+(q*q).sum(1,keepdims=True))).sum()/total),
                event_top1=float((count*best/best.sum(1,keepdims=True)).sum()/total),
                event_rank=float((count*rank).sum()/total))


def time_metrics(count,rate,q):
    q=normalize(q);lam=np.asarray(rate)[:,None]*q;p=probability(lam);y=count>0
    result=dict(time_bin_AP=ap(y,p),time_bin_brier=float(((p-y)**2).mean()),**conditional(count,q))
    result.update(q_day_std_mean=float(q.std(0).mean()),q_entropy_mean=float(-(q*np.log(np.maximum(q,1e-15))).sum(1).mean()))
    return result


def day_metrics(count,rate,train_prior):
    y=np.asarray(count)>0;p=probability(rate);constant=train_prior['prevalence']
    constp=probability(train_prior['mean_rate']);eps=1e-15
    def brier(v):return float(np.mean((v-y)**2))
    def nll(v):return float(-np.mean(y*np.log(np.maximum(v,eps))+(1-y)*np.log(np.maximum(1-v,eps))))
    return dict(day_AP=ap(y,p),day_brier=brier(p),day_nll=nll(p),all_zero_brier=brier(0.),
                train_prevalence_brier=brier(constant),train_poisson_brier=brier(constp),
                train_prevalence_nll=nll(constant),eval_prevalence=float(y.mean()),
                mean_predicted_count=float(np.mean(rate)),mean_actual_count=float(np.mean(count)),
                constant_AP=float(y.mean()) if y.any() else None)


def time_scenarios(pred,prior,other=None):
    n=len(pred['day']);bins=pred['time'].shape[1];q=normalize(pred['time'])
    fixed=np.broadcast_to(prior['time'],(n,bins));uniform=np.full((n,bins),1/bins)
    scenarios={'model':(pred['day'],q),'same_day_train_time':(pred['day'],fixed),
               'same_day_uniform_time':(pred['day'],uniform),
               'train_day_train_time':(np.full(n,prior['mean_rate']),fixed)}
    if other is not None:
        scenarios['space_day_six_time']=(other['day'],q)
        scenarios['six_day_space_time']=(pred['day'],normalize(other['time']))
    return scenarios


def analyze_predictions(pred,stage,ids,ctx,train_prior,meta,other=None):
    xy=stage['labels']['xy'][ids];tc=stage['labels']['tx'][ids].sum(2)
    active=stage['masks']['xy'];area=stage['area'];dates=ctx['arr']['dates'][ids]
    metrics=[];times=[];events=[];spatial=[];daily=[];profiles=[]
    dm=day_metrics(xy.sum((1,2)),pred['day'],train_prior)
    for name,(rate,q) in time_scenarios(pred,train_prior,other).items():
        q=normalize(q);p=probability(np.asarray(rate)[:,None]*q)
        metrics.append(dict(**meta,scenario=name,days=len(ids),events=int(tc.sum()),**time_metrics(tc,rate,q),
                            q_TV_from_train=float((np.abs(q-train_prior['time']).sum(1)/2).mean())))
        winner=q==q.max(1,keepdims=True)
        for t in range(stage['bins']):
            profiles.append(dict(**meta,scenario=name,time_bin=t,q_mean=float(q[:,t].mean()),q_std=float(q[:,t].std()),
                winning_fraction=float((winner[:,t]/winner.sum(1)).mean()),train_frequency=float(train_prior['time'][t]),
                observed_events=int(tc[:,t].sum()),train_events=train_prior['time_counts'][t]))
        for i,date in enumerate(dates):
            for t in range(stage['bins']):
                r=dict(**meta,scenario=name,date=str(date),time_bin=t,events=int(tc[i,t]),q=float(q[i,t]),
                       lambda_day=float(rate[i]),occupancy_p=float(p[i,t]))
                times.append(r)
                if tc[i,t]:events.append(dict(**r,nll=float(-np.log(max(q[i,t],1e-15))),
                    top1_credit=float(winner[i,t]/winner[i].sum()),
                    rank=float(1+(q[i]>q[i,t]).sum()+.5*((q[i]==q[i,t]).sum()-1))))
    qs={'model':normalize(pred['xy'][:,active]),'train_hotspot':np.broadcast_to(train_prior['xy'],(len(ids),active.sum())),
        'uniform_physical_area':np.broadcast_to(train_prior['area'],(len(ids),active.sum()))}
    for name,q in qs.items():
        q=normalize(q);score=np.zeros_like(pred['xy'],dtype=float);score[:,active]=q
        row=dict(**meta,scenario=name,**conditional(xy[:,active],q))
        for budget in (5,10,20):
            w=np.stack([alarm_weights(s,area,ctx['fractions'][str(budget)]) for s in score])
            row['coverage_'+str(budget)]=float((w*xy).sum()/xy.sum()) if xy.sum() else None
            row['area_'+str(budget)]=float((w*area).sum()/len(ids)/area.sum())
            for i,y,x in np.argwhere(xy>0):
                spatial.append(dict(**meta,scenario=name,date=str(dates[i]),row=int(y),col=int(x),
                    events=int(xy[i,y,x]),budget=budget,coverage=float(w[i,y,x]),q=float(score[i,y,x]),
                    rank_best=int((score[i,active]>score[i,y,x]).sum())+1,
                    rank_worst=int((score[i,active]>=score[i,y,x]).sum())))
        metrics.append(dict(**row,kind='spatial'))
    for i,date in enumerate(dates):
        daily.append(dict(**meta,date=str(date),events=int(xy[i].sum()),lambda_day=float(pred['day'][i]),p=float(probability(pred['day'][i]))))
    return dict(metrics=metrics,time_details=times,event_time=events,event_space=spatial,daily=daily,profiles=profiles,
                day_metrics=[dict(**meta,**dm)])
