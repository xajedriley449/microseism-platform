import numpy as np
import pandas as pd
from .utils import *
from .metrics import complete_or_counterfactual,view_metrics,consistency_metrics,ap
from .training import predict

def conditional(pred,lengths):
    n=len(pred['mu']);out=np.zeros((n,3,4,4,max(lengths)),np.float32)
    for a,k in enumerate(VIEWS[3:]):
        z=pred[k].astype(np.float64);den=z.sum(2,keepdims=True)
        out[:,a,:,:,:lengths[a]]=np.divide(z,den,out=np.full_like(z,.25),where=den>0)
    return out

def combine(source,p,lengths):
    result={k:source[k].copy() for k in (*VIEWS[:3],'mu')}
    for a,k in enumerate(VIEWS[3:]):
        q=p[:,a,:,:,:lengths[a]]
        if not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(2),1,atol=2e-6):raise ValueError('时间分配非法')
        margin=source[k].sum(2)
        result[k]=(margin[:,:,None,:]*q).astype(np.float32)
        if not np.allclose(result[k].sum(2),margin,rtol=2e-6,atol=1e-10):raise ValueError('时间改造改变了空间边缘')
    for k in (*VIEWS[:3],'mu'):
        if not np.array_equal(result[k],source[k]):raise ValueError('固定空间/总量检查失败')
    return result

def mixture(p,prior,alpha):
    a=np.asarray(alpha,np.float32)[None,None,:,None,None]
    pi=np.asarray(prior,np.float32)[None,None,:,:,None]
    return ((1-a)*pi+a*p).astype(np.float32)

def temperature(p,taus,lengths):
    out=np.zeros_like(p)
    for a,l in enumerate(lengths):
        logits=np.log(np.maximum(p[:,a,:,:,:l],1e-30))/np.asarray(taus)[None,:,None,None]
        logits-=logits.max(2,keepdims=True);q=np.exp(logits);q/=q.sum(2,keepdims=True)
        out[:,a,:,:,:l]=q
    return out

def nll_by_class(p,y):
    totals=-(y.astype(np.float64)*np.log(np.maximum(p,1e-30))).sum((0,1,3,4))/3
    counts=y.sum((0,1,3,4),dtype=np.float64)/3
    return totals,counts

def select_parameter(candidates,predictions,y,transform,default):
    records=[];counts=None
    for candidate in candidates:
        totals=np.zeros(4)
        for p in predictions:
            score,counts=nll_by_class(transform(p,[candidate]*4),y);totals+=score
        scores=np.divide(totals,counts*len(predictions),out=np.zeros(4),where=counts>0)
        records.append({'parameter':float(candidate),'nll':scores.tolist()})
    chosen=[]
    for c in range(4):
        if counts[c]==0:chosen.append(float(default));continue
        best=min(r['nll'][c] for r in records)
        # 数值同分时按输入顺序保守选择：alpha=0，温度候选优先1。
        chosen.append(next(r['parameter'] for r in records if r['nll'][c]<=best+1e-10))
    return {'selected':chosen,'candidates':records,'validation_events':counts.tolist()}

def freeze_selection(ctx,cache,execution):
    path=ctx.out/'selection_frozen_before_test.json'
    if path.exists():
        frozen=read_json(path)
        if frozen['identity']!=ctx.identity or frozen['execution_identity']!=identity(execution):raise ValueError('评价冻结身份不符')
        for rel,h in frozen['time_weights'].items():
            if sha(checkpoint_path(ctx.out/rel/'last.pt'))!=h:raise ValueError('冻结时间权重已改变')
        return frozen
    stats=ctx.stats(ctx.indices['train']);prior=stats['prior'];truth=np.asarray(ctx.raw[ctx.indices['validation'],:,:4])
    raw={};frozen={'identity':ctx.identity,'execution_identity':identity(execution),'prior':prior,'mixture':{},'visual_seed':{},'time_weights':{},
      'selection_split':'validation only','test_used_this_selection':False,'previous_test_used_in_development':True,
      'warning':'最终验证仅6个高能事件（正式）；本轮已知历史测试结果，不宣称新盲测'}
    for variant in ctx.cfg['variants']:
        ps=[]
        for seed in ctx.cfg['seeds']:
            ps.append(predict(ctx,cache,execution,variant,seed,'validation'))
            rel=f'models/{variant}_seed{seed}';frozen['time_weights'][rel]=read_json(ctx.out/rel/'completed.json')['weight_sha256']
        raw[variant]=ps
        frozen['mixture'][variant]=select_parameter(ctx.cfg['mixture_candidates'],ps,truth,lambda p,a:mixture(p,prior,a),0.)
        alpha=frozen['mixture'][variant]['selected'];scores=[]
        for seed,p in zip(ctx.cfg['seeds'],ps):
            total,n=nll_by_class(mixture(p,prior,alpha),truth);scores.append((float(total[3]/n[3]),seed))
        frozen['visual_seed'][variant]=min(scores)[1]
        frozen['mixture'][variant]['validation_high_nll_mean']=float(np.mean([s[0] for s in scores]))
    ps=[conditional(ctx.source_prediction('P6',seed,'validation'),ctx.lengths) for seed in ctx.cfg['seeds']]
    temps=[1.]+[v for v in ctx.cfg['temperature_candidates'] if v!=1.]
    frozen['temperature']=select_parameter(temps,ps,truth,lambda p,a:temperature(p,a,ctx.lengths),1.)
    frozen['selected_variant']=min(ctx.cfg['variants'],key=lambda v:frozen['mixture'][v]['validation_high_nll_mean'])
    write_json(path,frozen)
    return frozen

def recent_prior(ctx,ids,prior):
    pri=np.array(prior,np.float64);out=[]
    for i in ids:
        # 测试期按日滚动，允许使用已经发生的历史事件；从不使用目标日及未来事件。
        counts=np.asarray(ctx.raw[max(0,i-ctx.cfg['recent_days']):i,0,:4]).sum((0,3),dtype=np.float64)
        q=counts+ctx.cfg['recent_prior_events']*pri;q/=q.sum(1,keepdims=True);out.append(q)
    return np.array(out,np.float32)[:,None,:,:,None]

def variants_for(ctx,cache,execution,frozen,seed,split):
    p3=ctx.source_prediction('P3',seed,split);p6=ctx.source_prediction('P6',seed,split)
    yield 'P3_fixed_time',complete_or_counterfactual(p3,np.asarray(ctx.parent['time_prior'],np.float32))
    yield 'P6_raw',p6
    n=len(ctx.indices[split]);shape=(n,3,4,4,ctx.L)
    for name,p in [('P6_train_prior',np.array(frozen['prior'])[None,None,:,:,None]),('P6_uniform',np.full((1,1,4,4,1),.25)),
                   ('P6_recent28',recent_prior(ctx,ctx.indices[split],frozen['prior']))]:
        yield name,combine(p6,np.broadcast_to(p,shape),ctx.lengths)
    yield 'P6_temperature',combine(p6,temperature(conditional(p6,ctx.lengths),frozen['temperature']['selected'],ctx.lengths),ctx.lengths)
    for variant in ctx.cfg['variants']:
        p=predict(ctx,cache,execution,variant,seed,split)
        yield variant+'_raw',combine(p6,p,ctx.lengths)
        selected=combine(p6,mixture(p,frozen['prior'],frozen['mixture'][variant]['selected']),ctx.lengths)
        path=ctx.out/'sixviews'/f'{variant}_seed{seed}'/(split+'.npz')
        save_npz(path,**selected)
        write_json(path.with_suffix('.json'),{'identity':ctx.identity,'sha256':sha(path),'source':'frozen P6 + selected time mixture',
          'spatial_and_mu_exactly_unchanged':True,'alpha':frozen['mixture'][variant]['selected']})
        yield variant+'_selected',selected

def daily_time_metrics(pred,truth):
    # 每个视图自身先归一化，再平均；不使用真实事件坐标，供日内值守判别评价。
    q=[]
    for k in VIEWS[3:]:
        a=pred[k].astype(np.float64);t=a.sum(3);den=t.sum(2,keepdims=True)
        q.append(np.divide(t,den,out=np.full_like(t,.25),where=den>0))
    q=np.mean(q,axis=0);y=truth['TX'].sum(3);rows=[]
    for c in range(4):
        z=q[:,c];actual=y[:,c];n=actual.sum();best=z==z.max(1,keepdims=True)
        rows.append({'band':c,'events':int(n),'daily_time_NLL':float(-(actual*np.log(np.maximum(z,1e-30))).sum()/n) if n else None,
          'daily_time_top1_expected_hit':float((actual*best/best.sum(1,keepdims=True)).sum()/n) if n else None,
          'daily_time_Brier':float((actual*((z*z).sum(1,keepdims=True)-2*z+1)).sum()/n) if n else None,
          'day_AP':ap(actual.sum(1),pred['mu'][:,c]),'daily_count_MAE':float(np.abs(pred['mu'][:,c]-actual.sum(1)).mean())})
    return rows,q

def event_rows(ctx,pred,q,name,seed,split):
    lookup={d:i for i,d in enumerate(ctx.days[split])};rows=[]
    events=ctx.events[(ctx.events.band==3)&ctx.events.inside&ctx.events.day.isin(lookup)]
    for e in events.itertuples():
        i=lookup[e.day];t=e.time_bin
        for a,(k,pos) in enumerate(zip(VIEWS[3:],[e.ix_new,e.iy_new,e.iz_new])):
            field=pred[k][i,3];p=field[:,pos]/max(float(field[:,pos].sum()),1e-30)
            rows.append({'model':name,'seed':seed,'split':split,'event_id':e.event_id,'day':e.day,'timestamp':str(e.timestamp),'energy_j':e.energy_j,
              'view':k,'time_bin':t,'p_true_given_axis':float(p[t]),'conditional_time_NLL':float(-np.log(max(float(p[t]),1e-30))),
              'p_true_daily':float(q[i,3,t]),'daily_time_NLL':float(-np.log(max(float(q[i,3,t]),1e-30)))})
    return rows

def evaluate_all(ctx,cache,execution):
    frozen=freeze_selection(ctx,cache,execution)
    rows=[];daily=[];events=[];diags={};summary=[]
    for split in ['validation','test']:
        truth=ctx.truth(split)
        for seed in ctx.cfg['seeds']:
            for name,pred in variants_for(ctx,cache,execution,frozen,seed,split):
                meta={'split':split,'model':name,'seed':seed};viewrows=view_metrics(pred,truth,meta,ctx.cfg['coverage_budgets']);rows.extend(viewrows)
                d,q=daily_time_metrics(pred,truth);daily.extend([{**meta,**r} for r in d]);events.extend(event_rows(ctx,pred,q,name,seed,split))
                diags[f'{split}/{name}/{seed}']=consistency_metrics(pred)
                for c in range(4):
                    vr=[r for r in viewrows if r['band']==c];tr=[r for r in vr if r['view'].startswith('T')];sr=[r for r in vr if not r['view'].startswith('T')]
                    avg=lambda rs,key:float(np.mean([r[key] for r in rs])) if all(r[key] is not None for r in rs) else None
                    summary.append({**meta,'band':c,'events':d[c]['events'],
                      'six_projection_composite_NLL':avg(vr,'poisson_NLL_per_day'),
                      'conditional_time_NLL':avg(tr,'conditional_time_NLL_per_event'),
                      'spatial_AP':avg(sr,'grid_AP'),'temporal_AP':avg(tr,'grid_AP'),
                      'temporal_5pct_coverage':avg(tr,'coverage_0.05'),
                      'spatial_5pct_coverage':avg(sr,'coverage_0.05'),**{k:v for k,v in d[c].items() if k not in ['band','events']}})
                print(f'评价 {split}: {name}/{seed}',flush=True)
    dest=ctx.out/'evaluation';dest.mkdir(exist_ok=True)
    for filename,values in [('view_metrics_per_seed',rows),('daily_time_metrics',daily),('high_event_details',events),('model_metrics_per_seed',summary)]:
        pd.DataFrame(values).to_csv(dest/(filename+'.csv'),index=False,encoding='utf-8-sig')
    frame=pd.DataFrame(summary);numeric=[c for c in frame.select_dtypes('number') if c not in ['seed','band']]
    agg=frame.groupby(['split','model','band'])[numeric].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns]
    agg.reset_index().to_csv(dest/'model_metrics_summary.csv',index=False,encoding='utf-8-sig')
    write_json(dest/'consistency.json',diags)
    write_json(dest/'complete.json',{'identity':ctx.identity,'rows':len(rows),'summary_rows':len(summary),'smoke':ctx.smoke,
      'score_note':'六投影复合评分，不是四维联合似然；同一事件在三时间轴的成绩取均值，不扩大样本数',
      'files':{p.name:sha(p) for p in dest.glob('*.csv')}})
    return frozen
