import math
import numpy as np
import pandas as pd
from .utils import *
from .metrics import ap,view_metrics,complete_or_counterfactual,consistency_metrics,coverage
from .training import predict
from .dataset import mask_slots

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

def evaluate_all(ctx,cache,execution):
    dest=ctx.out/'evaluation';dest.mkdir(exist_ok=True)
    models=[(v,s) for v in ctx.cfg['variants'] for s in ctx.cfg['seeds']]
    references=[(v,s) for v in ['P3_reference','P6_reference'] for s in ctx.cfg['seeds']]
    simple=[('Historical_mean',-1),('Recent7',-1),('Recent28',-1)]
    def obtain(variant,seed,split):
        if variant.endswith('_reference'):
            pred=ctx.source_prediction(variant[:2],seed,split)
            return complete_or_counterfactual(pred,ctx.prior) if variant.startswith('P3') else pred
        if seed==-1:return {'mu':simple_baseline(ctx,split,{'Recent7':7,'Recent28':28}.get(variant))}
        return predict(ctx,cache,execution,variant,seed,split)
    # 阈值和新模型权重先固定，后读取测试预测；不按测试成绩调整重建权重。
    val={};thresholds={};weights={}
    for variant,seed in models+references+simple:
        key=f'{variant}_seed{seed}';val[key]=obtain(variant,seed,'validation')
        thresholds[key]={str(c):freeze_thresholds(ctx.counts[ctx.indices['validation'],c],val[key]['mu'][:,c],ctx.cfg['alarm_budgets']) for c in range(4)}
        if (variant,seed) in models:weights[key]=read_json(ctx.out/'models'/key/'completed.json')
    frozen={'identity':ctx.identity,'weights':weights,'thresholds':thresholds,'visualization_seed':ctx.cfg['seeds'][len(ctx.cfg['seeds'])//2],
      'selection':'仅验证期高能日级AP/Brier选模；三组与种子全部报告；重建权重预设0.1；无测试期调参',
      'old_reference_note':'旧P3/P6沿用Stage09自己的选模方式，机制归因以本轮R0/R1/R2为准',
      'validation_prediction_sha256':{f'{v}_seed{s}':sha(ctx.out/'predictions'/f'{v}_seed{s}'/'validation'/'views.npz') for v,s in models}}
    frozen_path=ctx.out/'selection_frozen_before_test.json'
    if frozen_path.exists() and read_json(frozen_path)!=frozen:raise ValueError('冻结阈值/权重发生变化；不覆盖原测试评价')
    write_json(frozen_path,frozen)
    days=[];alarms=[];ranking=[];views=[];consistency={};prediction_rows=[]
    for split in ['validation','test']:
        truth=ctx.truth(split);count=ctx.counts[ctx.indices[split]]
        for variant,seed in models+references+simple:
            key=f'{variant}_seed{seed}';pred=val[key] if split=='validation' else obtain(variant,seed,split)
            for c in range(4):
                meta={'split':split,'variant':variant,'seed':seed,'band':c};mu=pred['mu'][:,c];p=probabilities(mu)
                days.append({**meta,**daily_metrics(count[:,c],mu)})
                for rule,record in thresholds[key][str(c)].items():
                    alarms.append({**meta,'rule':rule,'threshold':record['threshold'],**alarm_metrics(count[:,c],p,record['threshold'])})
                for budget in ctx.cfg['alarm_budgets']:
                    event=coverage(p[None,:],count[:,c][None,:],budget);positive=coverage(p[None,:],(count[:,c]>0)[None,:],budget)
                    ranking.append({**meta,'requested_alarm_budget':budget,'actual_alarm_fraction':event['actual_budget'],
                      'positive_day_recall_expected':positive['coverage'],'event_coverage_expected':event['coverage'],
                      'note':'事后整段排名诊断；同分随机期望；不是预先可部署的阈值'})
                t=thresholds[key][str(c)]['val_F1']['threshold']
                for i,d in enumerate(ctx.splits[split]):
                    prediction_rows.append({**meta,'day':str(d.date()),'true_count':int(count[i,c]),'mu':float(mu[i]),'p_event':float(p[i]),
                      'alarm_val_F1':bool(t is not None and p[i]>=t)})
            if 'XY' in pred:
                meta={'split':split,'variant':variant,'seed':seed}
                views+=view_metrics(pred,truth,meta,ctx.cfg['coverage_budgets'])
                consistency[f'{split}/{key}']=consistency_metrics(pred)
                if variant=='R2_reconstruct':
                    for name,prior in [('uniform_time',np.ones((4,4))/4),('fixed_time_prior',ctx.prior)]:
                        views+=view_metrics(complete_or_counterfactual(pred,prior),truth,{**meta,'variant':variant+'_'+name},ctx.cfg['coverage_budgets'])
    for name,rows in [('daily_metrics',days),('alarm_metrics',alarms),('retrospective_ranking',ranking),('view_metrics',views),('daily_predictions',prediction_rows)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
    write_json(dest/'consistency.json',consistency)
    # 固定验证掩码重建诊断。只在隐藏单元评估，单列，不合入日级预测成绩。
    rec_rows=[];ids=ctx.indices['validation'];slots=mask_slots(ids,ctx.cfg['validation_mask_seed'],0);hidden=ids-7+slots;valid=ctx.valid_history[hidden]>0
    rec_truth={k:np.asarray(np.load(ctx.cache_dir/(k+'.npy'),mmap_mode='r')[hidden[valid]]) for k in VIEWS}
    for variant,seed in models:
        pred=predict(ctx,cache,execution,variant,seed,'validation',True);pred={k:v[valid] for k,v in pred.items()}
        if len(pred['mu']):rec_rows+=view_metrics(pred,rec_truth,{'task':'masked_history_reconstruction_only','variant':variant,'seed':seed},ctx.cfg['coverage_budgets'])
    pd.DataFrame(rec_rows).to_csv(dest/'reconstruction_diagnostic.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'forecast_target_day':[str(d.date()) for d in ctx.splits['validation']],
      'hidden_history_day':[str(ctx.calendar[i].date()) for i in hidden],'valid':valid}).to_csv(dest/'reconstruction_mask_days.csv',index=False,encoding='utf-8-sig')
    write_json(dest/'completed.json',{'identity':ctx.identity,'forecast_scoring':'仅未知次日','reconstruction_scoring':'验证期固定掩码，独立辅助诊断'})
