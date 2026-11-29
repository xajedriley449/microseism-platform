import math
import numpy as np
import pandas as pd
from .utils import *
from .metrics import ap,view_metrics,complete_or_counterfactual,consistency_metrics,coverage
from .training import predict

def probabilities(mu):return -np.expm1(-np.maximum(np.asarray(mu,dtype=np.float64),0))

def alarm_metrics(y,p,threshold):
    y=np.asarray(y)>0;alarm=np.zeros(len(y),bool) if threshold is None else np.asarray(p)>=threshold
    tp=int(np.sum(y&alarm));fp=int(np.sum(~y&alarm));fn=int(np.sum(y&~alarm));tn=int(np.sum(~y&~alarm))
    return {'alarm_days':int(alarm.sum()),'alarm_fraction':float(alarm.mean()),'TP':tp,'FP':fp,'FN':fn,'TN':tn,
      'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,
      'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}

def freeze_thresholds(count,mu,budgets):
    y=np.asarray(count)>0;p=probabilities(mu);values=np.unique(p)
    if not np.isfinite(p).all():raise ValueError('阈值输入非法')
    candidates=[(None,alarm_metrics(y,p,None))]+[(float(t),alarm_metrics(y,p,t)) for t in values]
    best=max(candidates,key=lambda a:((a[1]['F1'] or 0),-a[1]['alarm_days'],float('inf') if a[0] is None else a[0]))
    result={'val_F1':{'threshold':best[0],'validation':best[1]}}
    for budget in budgets:
        cap=math.floor(len(y)*budget);ok=[a for a in candidates if a[1]['alarm_days']<=cap]
        item=max(ok,key=lambda a:a[1]['alarm_days'])
        result[f'val_alarm_{budget:g}']={'threshold':item[0],'validation':item[1],'validation_max_alarm_fraction':budget}
    return result

def daily_metrics(count,mu):
    count=np.asarray(count,dtype=np.float64);mu=np.asarray(mu,dtype=np.float64);y=count>0;p=probabilities(mu);safe=np.clip(p,1e-12,1-1e-12)
    return {'days':len(count),'events':int(count.sum()),'positive_days':int(y.sum()),'daily_AP':ap(y,p),
      'Brier':float(np.mean((p-y)**2)),'binary_log_loss':float(-np.mean(y*np.log(safe)+(1-y)*np.log1p(-safe))),
      'count_poisson_NLL_without_constant':float(np.mean(mu-count*np.log(np.maximum(mu,1e-30)))),
      'count_MAE':float(np.mean(np.abs(mu-count))),'predicted_events':float(mu.sum())}

def simple_baseline(ctx,split,window=None):
    if window is None:return np.broadcast_to(ctx.counts[ctx.indices['train']].mean(0),(len(ctx.indices[split]),4)).copy()
    out=[]
    for i in ctx.indices[split]:
        ids=np.arange(max(0,i-window),i);ids=ids[ctx.valid_history[ids]>0]
        out.append(ctx.counts[ids].mean(0) if len(ids) else ctx.means)
    return np.array(out)


def time_counterfactual(pred, prior):
    out=dict(pred)
    prior=np.asarray(prior)
    if prior.ndim==2:prior=np.broadcast_to(prior,(len(pred['mu']),*prior.shape))
    for k in VIEWS[3:]:out[k]=pred[k].sum(2)[:,:,None,:]*prior[:,:,:,None]
    return out


def recent_time_prior(ctx,split):
    a=np.load(ctx.cache_dir/'TX.npy',mmap_mode='r');result=[]
    for i in ctx.indices[split]:
        ids=np.arange(max(0,i-28),i);ids=ids[ctx.valid_history[ids]>0]
        counts=a[ids].sum((0,3),dtype=np.float64)
        result.append((counts+8*ctx.prior)/(counts.sum(1,keepdims=True)+8))
    return np.array(result)


def evaluate_all(ctx,cache,execution):
    dest=ctx.out/'evaluation';dest.mkdir(exist_ok=True)
    models=[(v,s) for v in ctx.variants for s in ctx.cfg['seeds']]
    simple=[('Historical_mean',-1),('Recent7',-1),('Recent28',-1)]
    def obtain(variant,seed,split):
        if seed==-1:return {'mu':simple_baseline(ctx,split,{'Recent7':7,'Recent28':28}.get(variant))}
        return predict(ctx,cache,execution,variant,seed,split)
    val={};thresholds={};weights={}
    for variant,seed in models+simple:
        key=f'{variant}_seed{seed}'
        if seed!=-1:
            done=read_json(ctx.out/'models'/key/'completed.json')
            if done['identity']!=ctx.identity or done['execution_identity']!=identity(execution):raise ValueError('模型尚未按本协议训练完成')
            if done['best_sha256']!=sha(checkpoint_path(ctx.out/'models'/key/'best.pt')):raise ValueError('最佳权重已改变')
            weights[key]=done
        val[key]=obtain(variant,seed,'validation')
        thresholds[key]={str(c):freeze_thresholds(ctx.counts[ctx.indices['validation'],c],val[key]['mu'][:,c],ctx.cfg['alarm_budgets']) for c in range(4)}
    frozen={'identity':ctx.identity,'weights':weights,'thresholds':thresholds,
            'visualization_seed':ctx.cfg['seeds'][len(ctx.cfg['seeds'])//2],
            'selection':'统一验证期高能计数/空间/条件时间目标最小；不以测试期挑模型、先验或权重',
            'validation_prediction_sha256':{f'{v}_seed{s}':sha(ctx.out/'predictions'/f'{v}_seed{s}'/'validation'/'views.npz') for v,s in models}}
    path=ctx.out/'selection_frozen_before_test.json'
    if path.exists() and read_json(path)!=frozen:raise ValueError('已冻结权重/阈值变化，拒绝覆盖测试评价')
    write_json(path,frozen)
    daily=[];alarms=[];views=[];predictions=[];consistency={};resolution=[];subsets=[]
    for split in ['validation','test']:
        truth=ctx.truth(split);count=ctx.counts[ctx.indices[split]];recent=recent_time_prior(ctx,split)
        for variant,seed in models+simple:
            key=f'{variant}_seed{seed}';pred=val[key] if split=='validation' else obtain(variant,seed,split)
            for c in range(4):
                meta={'split':split,'variant':variant,'seed':seed,'band':c};mu=pred['mu'][:,c];p=probabilities(mu)
                daily.append({**meta,**daily_metrics(count[:,c],mu)})
                ids=ctx.indices[split]
                for subset,mask in [('latest_activity_available',ctx.activity[ids,-1,5]>0),
                                    ('complete_seven_activity_days',ctx.activity[ids,-1,7]>0)]:
                    if mask.any():subsets.append({**meta,'subset':subset,**daily_metrics(count[mask,c],mu[mask])})
                resolution.append({**meta,'unique_daily_rates':int(len(np.unique(mu))),'total_days':len(mu)})
                for rule,record in thresholds[key][str(c)].items():
                    alarms.append({**meta,'rule':rule,'threshold':record['threshold'],**alarm_metrics(count[:,c],p,record['threshold'])})
                t=thresholds[key][str(c)]['val_F1']['threshold']
                for i,d in enumerate(ctx.splits[split]):
                    predictions.append({**meta,'day':str(d.date()),'true_count':int(count[i,c]),'mu':float(mu[i]),
                                        'p_event':float(p[i]),'alarm_val_F1':bool(t is not None and p[i]>=t)})
            if 'XY' not in pred:continue
            meta={'split':split,'variant':variant,'seed':seed}
            views+=view_metrics(pred,truth,meta,ctx.cfg['coverage_budgets'])
            consistency[f'{split}/{key}']=consistency_metrics(pred)
            for name,prior in [('uniform_time',np.ones((4,4))/4),('fixed_time',ctx.prior),('recent28_time',recent)]:
                # 只替换条件时间，保留该模型的日总量与时间图空间边缘。
                rows=view_metrics(time_counterfactual(pred,prior),truth,{**meta,'variant':variant+'__'+name},ctx.cfg['coverage_budgets'])
                views.extend(r for r in rows if r['view'].startswith('T'))
    for name,rows in [('daily_metrics',daily),('alarm_metrics',alarms),('view_metrics',views),('daily_predictions',predictions),('rate_resolution',resolution)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
    pd.DataFrame(subsets).to_csv(dest/'daily_metrics_by_availability.csv',index=False,encoding='utf-8-sig')
    write_json(dest/'consistency.json',consistency)
    d=pd.DataFrame(daily);v=pd.DataFrame(views);metrics=[]
    for variant,seed in models:
        for split in ['validation','test']:
            for c in range(4):
                row=d[(d.variant==variant)&(d.seed==seed)&(d.split==split)&(d.band==c)].iloc[0].to_dict()
                sub=v[(v.variant==variant)&(v.seed==seed)&(v.split==split)&(v.band==c)]
                spatial=sub[sub.view.isin(VIEWS[:3])];temporal=sub[sub.view.isin(VIEWS[3:])]
                row.update(spatial_projection_AP=float(spatial.grid_AP.mean()),
                  spatial_projection_coverage_5pct=float(spatial['coverage_0.05'].mean()),
                  conditional_time_NLL=float(temporal.conditional_time_NLL_per_event.mean()))
                metrics.append(row)
    frame=pd.DataFrame(metrics);frame.to_csv(dest/'model_metrics_per_seed.csv',index=False,encoding='utf-8-sig')
    comparisons=[]
    for aux in ('N','ACT'):
        comparisons.append((f'P6_{aux}',f'P3_{aux}','同信息下六视图增量'))
    for projection in ('P3','P6'):
        comparisons.append((f'{projection}_ACT',f'{projection}_N','生产活动信息增量'))
    pairs=[];fields=['daily_AP','Brier','spatial_projection_AP','spatial_projection_coverage_5pct','conditional_time_NLL']
    for a,b,kind in comparisons:
        if a not in ctx.variants or b not in ctx.variants:continue
        for split in ['validation','test']:
            for c in range(4):
                for seed in ctx.cfg['seeds']:
                    sel=frame[(frame.split==split)&(frame.band==c)&(frame.seed==seed)].set_index('variant')
                    pairs.append({'split':split,'band':c,'seed':seed,'comparison':a+' - '+b,'kind':kind,
                                  **{'delta_'+f:float(sel.loc[a,f]-sel.loc[b,f]) for f in fields}})
    pd.DataFrame(pairs).to_csv(dest/'paired_differences.csv',index=False,encoding='utf-8-sig')
    interactions=[]
    for split in ['validation','test']:
        for c in range(4):
            for seed in ctx.cfg['seeds']:
                sel=frame[(frame.split==split)&(frame.band==c)&(frame.seed==seed)].set_index('variant')
                interactions.append({'split':split,'band':c,'seed':seed,'comparison':'(P6_ACT-P6_N)-(P3_ACT-P3_N)',
                    **{'delta_'+f:float(sel.loc['P6_ACT',f]-sel.loc['P6_N',f]-sel.loc['P3_ACT',f]+sel.loc['P3_N',f]) for f in fields}})
    pd.DataFrame(interactions).to_csv(dest/'interaction_effect.csv',index=False,encoding='utf-8-sig')
    diagnostic=[]
    for variant,seed in models:
        if not variant.endswith('_ACT'):continue
        altered=predict(ctx,cache,execution,variant,seed,'test','activity_values_zero')
        original=predict(ctx,cache,execution,variant,seed,'test')
        for c in range(4):
            diagnostic.append({'split':'test','variant':variant,'seed':seed,'band':c,
                'diagnostic':'活动数值置零，保留掩码；同权重推理扰动，非重训对照或物理停产情景',
                'mean_abs_mu_change':float(np.abs(altered['mu'][:,c]-original['mu'][:,c]).mean()),
                **daily_metrics(ctx.counts[ctx.indices['test'],c],altered['mu'][:,c])})
    pd.DataFrame(diagnostic).to_csv(dest/'activity_use_diagnostic.csv',index=False,encoding='utf-8-sig')
    write_json(dest/'completed.json',{'identity':ctx.identity,'forecast_scoring':'仅未知次日',
      'spatial_coverage':'三个二维空间投影各自固定面积预算后平均；不是三维体积覆盖率',
      'conditional_time':'仅在真实事件对应轴位置评价日内条件分布；不是全日误报控制指标'})

