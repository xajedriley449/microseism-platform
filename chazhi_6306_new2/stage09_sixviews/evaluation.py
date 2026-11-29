import itertools, math
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .utils import *
from .training import predict

def ap(y,p):
    y=np.asarray(y)>0
    return float(average_precision_score(y.ravel(),np.asarray(p).ravel())) if y.any() else None

def binary_metrics(y,p,threshold):
    y=np.asarray(y)>0;a=np.asarray(p)>=threshold
    tp=int((y&a).sum());fp=int((~y&a).sum());fn=int((y&~a).sum());tn=int((~y&~a).sum())
    return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
            'F1':2*tp/max(2*tp+fp+fn,1),'alarm_days':int(a.sum()),'AP':ap(y,p)}

def threshold(y,p):
    candidates=np.unique(np.r_[p,np.nextafter(np.max(p),np.inf)])
    best=max(((binary_metrics(y,p,t)['F1'],float(t)) for t in candidates),key=lambda x:(x[0],x[1]))
    return {'mu_threshold':best[1],'validation':binary_metrics(y,p,best[1])}

def complete_or_counterfactual(pred,prior):
    out={k:v.copy() for k,v in pred.items()}
    margins={'X':(pred['XY'].sum(2)+pred['XZ'].sum(2))/2,
             'Y':(pred['XY'].sum(3)+pred['YZ'].sum(2))/2,
             'Z':(pred['XZ'].sum(3)+pred['YZ'].sum(3))/2}
    for axis in 'XYZ':
        k='T'+axis;spatial=pred[k].sum(2) if k in pred else margins[axis]
        out[k]=prior[None,:,:,None]*spatial[:,:,None,:]
    return out

def coverage(a,y,budget):
    """逐日等单元预算，边界同分采用随机打破平局的期望覆盖，避免索引偏置。"""
    a=a.reshape(len(a),-1);y=y.reshape(len(y),-1);V=a.shape[1];k=max(1,math.ceil(V*budget))
    cut=-np.partition(-a,k-1,axis=1)[:,k-1]
    above=a>cut[:,None];equal=a==cut[:,None]
    fraction=(k-above.sum(1))/equal.sum(1)
    captured=(y*above).sum(1)+fraction*(y*equal).sum(1)
    return {'coverage':float(captured.sum()/y.sum()) if y.sum()>0 else None,
            'selected_cells_per_day':k,'actual_budget':k/V,'events_covered_expected':float(captured.sum())}

def consistency_metrics(pred):
    margins={a:[] for a in 'TXYZ'};mass=[]
    for k in VIEWS:
        a=pred[k].astype(np.float64);total=a.sum((2,3));q=a/np.maximum(total[:,:,None,None],1e-30)
        row,col=AXES[k];margins[row].append(q.sum(3));margins[col].append(q.sum(2))
        mass.append(np.abs(total-pred['mu'])/np.maximum(pred['mu'],1e-30))
    pairs={}
    for axis,arrays in margins.items():
        tv=np.stack([np.abs(a-b).sum(-1)/2 for a,b in itertools.combinations(arrays,2)])
        pairs[axis]={'TV_mean':float(tv.mean()),'TV_max':float(tv.max())}
    return {'total_relative_error_max':float(np.max(mass)),'common_axis_marginals':pairs}

def view_metrics(pred,truth,metadata,budgets):
    rows=[]
    for view in VIEWS:
        for c in range(4):
            a=pred[view][:,c].astype(np.float64);y=truth[view][:,c].astype(np.float64)
            total=a.sum((1,2));count=y.sum((1,2));q=a/np.maximum(total[:,None,None],1e-30)
            row={**metadata,'view':view,'band':c,'days':len(a),'events':int(count.sum()),
              'positive_cells':int((y>0).sum()),'grid_AP':ap(y,a),
              'poisson_NLL_per_day':float((a-y*np.log(np.maximum(a,1e-30))).sum()/len(a)),
              'conditional_projection_NLL_per_event':float(-(y*np.log(np.maximum(q,1e-30))).sum()/count.sum()) if count.sum() else None}
            for budget in budgets:
                cov=coverage(a,y,budget)
                row.update({f'{k}_{budget:g}':v for k,v in cov.items()})
            if view.startswith('T'):
                temporal=a/np.maximum(a.sum(1,keepdims=True),1e-30)
                row['conditional_time_NLL_per_event']=float(-(y*np.log(np.maximum(temporal,1e-30))).sum()/count.sum()) if count.sum() else None
                best=temporal==temporal.max(1,keepdims=True)
                row['time_top1_expected_hit']=float((y*best/best.sum(1,keepdims=True)).sum()/count.sum()) if count.sum() else None
            rows.append(row)
    return rows

def event_rows(ctx,pred,name,seed):
    rows=[]
    for i,d in enumerate(ctx.splits['test']):
        g=ctx.cat.group(d)
        for r in g[g.band==3].itertuples():
            t=r.timestamp.hour//6
            cells={'XY':(r.iy_new,r.ix_new),'XZ':(r.iz_new,r.ix_new),'YZ':(r.iz_new,r.iy_new),
                   'TX':(t,r.ix_new),'TY':(t,r.iy_new),'TZ':(t,r.iz_new)}
            for view,(a,b) in cells.items():
                field=pred[view][i,3];score=field[a,b]
                row={'model':name,'seed':seed,'event_id':r.event_id,'source_row':r.source_row,
                  'day':str(d.date()),'timestamp':str(r.timestamp),'energy_j':r.energy_j,'view':view,
                  'cell_row':int(a),'cell_col':int(b),'lambda':float(score),'mu':float(pred['mu'][i,3]),
                  'rank_best_fraction':float((field>score).sum()/field.size),
                  'rank_worst_fraction':float((field>=score).sum()/field.size)}
                if view.startswith('T'):
                    cond=field[:,b]/max(float(field[:,b].sum()),1e-30)
                    row['true_time_bin']=t;row['p_true_time_given_axis']=float(cond[t])
                    row['conditional_time_nll']=float(-np.log(max(float(cond[t]),1e-30)))
                    row['static_time_nll']=float(-np.log(ctx.prior[3,t]))
                    row['time_nll_gain_over_fixed']=row['static_time_nll']-row['conditional_time_nll']
                rows.append(row)
    return rows

def truth_for(ctx,split):
    return {k:np.asarray(np.load(ctx.out/'cache'/f'{k}.npy',mmap_mode='r')[ctx.indices[split]]) for k in VIEWS}

def historical(ctx,split):
    result={'mu':np.tile(ctx.means,(len(ctx.splits[split]),1))}
    for k in VIEWS:
        a=np.load(ctx.out/'cache'/f'{k}.npy',mmap_mode='r')[ctx.indices['train']].sum(0,dtype=np.float64)
        a+=.5/(a.shape[1]*a.shape[2]);q=a/a.sum((1,2),keepdims=True)
        result[k]=np.repeat((q*ctx.means[:,None,None])[None],len(ctx.splits[split]),axis=0).astype(np.float32)
    return result

def evaluate_all(ctx,cache,execution):
    val_truth=truth_for(ctx,'validation');val_counts=val_truth['XY'].sum((2,3))
    thresholds={};visual={};vmax=np.zeros(6);selections={}
    # 先完成全部验证预测与阈值选择，再读取测试预测。
    for variant in ctx.cfg['variants']:
        scores=[]
        for seed in ctx.cfg['seeds']:
            name=f'{variant}_seed{seed}';pred=predict(ctx,cache,execution,variant,seed,'validation')
            if variant=='P3':pred=complete_or_counterfactual(pred,ctx.prior)
            thresholds[name]=[threshold(val_counts[:,c],pred['mu'][:,c]) for c in range(4)]
            done=read_json(ctx.out/'models'/name/'completed.json');scores.append((done['best_score'],seed))
            selections[name]={'weight_sha256':done['best_sha256'],'validation_score':done['best_score']}
        visual[variant]=min(scores)[1]
        pred=predict(ctx,cache,execution,variant,visual[variant],'validation')
        if variant=='P3':pred=complete_or_counterfactual(pred,ctx.prior)
        for j,k in enumerate(VIEWS):vmax[j]=max(vmax[j],float(np.quantile(pred[k][:,3],.999)))
    hist=historical(ctx,'validation')
    thresholds['Historical6']=[threshold(val_counts[:,c],hist['mu'][:,c]) for c in range(4)]
    frozen={'identity':ctx.identity,'execution_identity':identity(execution),'thresholds':thresholds,
            'visual_seed':visual,'color_vmax_band3':np.maximum(vmax,1e-8).tolist(),'weights':selections,
            'current_test_used_for_selection':False,'previous_test_was_used_in_development':True}
    freeze=ctx.out/'selection_frozen_before_test.json'
    if freeze.exists() and read_json(freeze)!=frozen:raise ValueError('验证冻结结果变化；拒绝覆盖')
    write_json(freeze,frozen)
    truth=truth_for(ctx,'test');actual=truth['XY'].sum((2,3));rows=[];days=[];events=[];diag={};visual_preds={}
    variants=[]
    for variant in ctx.cfg['variants']:
        for seed in ctx.cfg['seeds']:
            pred=predict(ctx,cache,execution,variant,seed,'test')
            name=variant
            if variant=='P3':pred=complete_or_counterfactual(pred,ctx.prior);name='P3_fixed_time'
            variants.append((name,variant,seed,pred))
            if variant!='P3':variants.append((variant+'_fixed_time',variant,seed,complete_or_counterfactual(pred,ctx.prior)))
            if seed==visual[variant]:visual_preds[name]=pred
    variants.append(('Historical6','Historical6',-1,historical(ctx,'test')))
    for name,source,seed,pred in variants:
        metadata={'model':name,'seed':seed,'split':'test'}
        rows.extend(view_metrics(pred,truth,metadata,ctx.cfg['coverage_budgets']))
        key='Historical6' if seed==-1 else f'{source}_seed{seed}'
        for c in range(4):
            mu=pred['mu'][:,c];y=actual[:,c];limit=thresholds[key][c]['mu_threshold']
            days.append({**metadata,'band':c,'actual_count':float(y.sum()),'predicted_count':float(mu.sum()),
              'MAE':float(np.abs(mu-y).mean()),'RMSE':float(np.sqrt(((mu-y)**2).mean())),
              'threshold_mu':limit,**binary_metrics(y,mu,limit)})
        events.extend(event_rows(ctx,pred,name,seed));diag[f'{name}_seed{seed}']=consistency_metrics(pred)
        print(f'评价完成 {name}/{seed}：六图×四能级',flush=True)
    out=ctx.out/'evaluation';out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(out/'view_metrics_per_seed.csv',index=False,encoding='utf-8-sig')
    numeric=[c for c in df.select_dtypes(include='number').columns if c not in ['seed','band']]
    summary=df.groupby(['model','view','band'])[numeric].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(out/'view_metrics_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(days).to_csv(out/'daily_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(events).to_csv(out/'high_event_details.csv',index=False,encoding='utf-8-sig')
    write_json(out/'consistency.json',diag)
    write_json(out/'complete.json',{'identity':ctx.identity,'rows':len(rows),'days':len(ctx.splits['test'])})
    return df,pd.DataFrame(days),visual_preds,truth,frozen
