"""Reconstruct, verify and diagnose the 18 frozen final checkpoints."""
import gc
import numpy as np
import pandas as pd
import torch
from .common import (read_json,dump,sliced_table,completed,finish,select_period,prepare_stage,
    load_checkpoint,predict,checkpoint_losses,state_digest,require)
from .metrics import priors,analyze_predictions
from .gradients import diagnose_gradients


def execute(ctx,baseline,out,protocol,device,batch=4,gradient_days=128):
    out.mkdir(parents=True,exist_ok=True)
    if completed(out):
        print('Verified completed frozen diagnostics:',out,flush=True);return
    tables={};rechecks=[]
    for period in ('A','B'):
        train,ev=select_period(ctx['samples'],period)
        stage=prepare_stage(ctx,train,protocol['future_time_bins'],protocol['z_bins'])
        saved=baseline/'prepared'/f'{period}_final'
        require(read_json(saved/'audit.json')==stage['audit'],'Original preprocessing audit mismatch')
        with np.load(saved/'labels.npz',allow_pickle=False) as z:
            for k,v in stage['labels'].items():np.testing.assert_array_equal(z[k],v)
            np.testing.assert_array_equal(z['train_ids'],train);np.testing.assert_array_equal(z['eval_ids'],ev)
        prior=priors(stage,train)
        dump(out/(period+'_train_prior.json'),{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in prior.items()})
        cat=ctx['events'];cat=cat[(cat.energy_J>=1e5)&cat.day_index.isin(np.r_[train,ev])].copy()
        cat['partition']=np.where(cat.day_index.isin(train),'train','evaluation')
        sliced_table(out,period+'_event_catalogue',cat)
        for seed in protocol['seeds']:
            # Cross-swaps use original saved SPACE predictions, whose hash was checked upstream.
            with np.load(baseline/'models'/f'{period}_space_seed{seed}'/'predictions.npz',allow_pickle=False) as z:
                space={k:z[k].copy() for k in z.files}
            for arm in protocol['arms']:
                name=f'{period}_{arm}_seed{seed}';folder=out/'models'/name
                if completed(folder):
                    result=read_json(folder/'compact.json');print('Reusing',name,flush=True)
                else:
                    print('Frozen diagnostic',name,flush=True)
                    model,cfg,savedpred=load_checkpoint(baseline/'models'/name,stage,train,ev,device)
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                    digest = state_digest(model)
                    rep = predict(model, stage, ev, device, cfg['settings']['batch_size'])
                    check={}
                    for k,v in savedpred.items():
                        if k=='ids':continue
                        # Batch-size changes can change float32 reduction/Conv2d round-off.
                        np.testing.assert_allclose(rep[k],v,rtol=5e-4,atol=1e-7,err_msg=name+' '+k)
                        check[k]=dict(max_abs=float(np.abs(rep[k]-v).max()),
                            max_relative=float((np.abs(rep[k]-v)/np.maximum(np.abs(v),1e-8)).max()))
                    pred_train=predict(model,stage,train,device,batch)
                    result=dict(tables={},reproduction=dict(model=name,checks=check,state_sha256=digest))
                    for split,ids,pred in [('train',train,pred_train),('evaluation',ev,savedpred)]:
                        meta=dict(period=period,seed=seed,arm=arm,split=split)
                        vals=analyze_predictions(pred,stage,ids,ctx,prior,meta,space if arm=='six' and split=='evaluation' else None)
                        # Train full day/time rows are unnecessary; retain train summaries and all event rows.
                        if split=='train':vals.pop('time_details');vals.pop('daily')
                        vals['checkpoint_losses']=[dict(**meta,**checkpoint_losses(pred,stage,ids,cfg['stats']))]
                        for key,rows in vals.items():result['tables'].setdefault(key,[]).extend(rows)
                    gr,audit=diagnose_gradients(model,stage,train,cfg['stats'],cfg['weights'],device,batch,gradient_days)
                    result['tables']['gradients']=[dict(period=period,seed=seed,arm=arm,**r) for r in gr]
                    require(state_digest(model)==digest,'Frozen diagnostics mutated model')
                    folder.mkdir(parents=True,exist_ok=True)
                    dump(folder/'gradient_sampling.json',audit)
                    # Compact metadata carries summaries; large details stay in independently hashed CSVs.
                    detail={k:result['tables'].pop(k) for k in ['time_details','daily','event_time','event_space']}
                    for key,rows in detail.items():sliced_table(folder,key,rows)
                    dump(folder/'compact.json',result);finish(folder)
                    del model,rep,pred_train;gc.collect()
                    if torch.cuda.is_available():torch.cuda.empty_cache()
                rechecks.append(result['reproduction'])
                for k,rows in result['tables'].items():tables.setdefault(k,[]).extend(rows)
                for key in ['time_details','daily','event_time','event_space']:
                    tables.setdefault(key,[]).extend(pd.read_csv(folder/(key+'.csv')).to_dict('records'))
    for k,rows in tables.items():sliced_table(out,k,rows)
    dump(out/'prediction_reproduction.json',rechecks)
    build_summary(out,tables)
    finish(out,dict(final_models=len(rechecks),optimizer_steps=0))


def clean(obj):
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):return [clean(v) for v in obj]
    if isinstance(obj,(np.floating,float)) and not np.isfinite(obj):return None
    if isinstance(obj,np.generic):return obj.item()
    return obj


def build_summary(out,tables):
    t=pd.DataFrame(tables['metrics']);tem=t[t.kind.isna()].copy();spa=t[t.kind=='spatial'].copy()
    metrics=['time_bin_AP','event_nll','event_brier','event_top1','q_day_std_mean','q_TV_from_train']
    means=tem.groupby(['period','split','arm','scenario'])[metrics].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means=means.reset_index()
    sliced_table(out,'time_mean_sd',means)
    paired=[]
    for (period,seed,split),g in tem.groupby(['period','seed','split']):
        idx=g.set_index(['arm','scenario'])
        comparisons=[('six_model_minus_space_model',('six','model'),('space','model')),
                     ('six_model_minus_same_day_train_time',('six','model'),('six','same_day_train_time')),
                     ('six_model_minus_same_day_uniform_time',('six','model'),('six','same_day_uniform_time'))]
        if split=='evaluation':comparisons += [('six_time_with_space_day_minus_space',('six','space_day_six_time'),('space','model')),
            ('six_day_with_space_time_minus_space',('six','six_day_space_time'),('space','model'))]
        for name,l,r in comparisons:
            paired.append(dict(period=period,seed=seed,split=split,comparison=name,
                **{'delta_'+k:float(idx.loc[l,k]-idx.loc[r,k]) for k in metrics}))
    sliced_table(out,'time_paired',paired)
    e=pd.DataFrame(tables['event_space']);e=e[(e.split=='evaluation')&(e.scenario=='model')]
    keys=['period','seed','date','row','col','budget']
    left=e[e.arm=='six'].set_index(keys);right=e[e.arm=='space'].set_index(keys)
    delta=left[['coverage','rank_best','events']].join(right[['coverage','rank_best']],lsuffix='_six',rsuffix='_space')
    delta['coverage_delta']=delta.coverage_six-delta.coverage_space
    sliced_table(out,'event_spatial_paired',delta.reset_index())
    daily=pd.DataFrame(tables['day_metrics']);loss=pd.DataFrame(tables['checkpoint_losses'])
    daymean=daily.groupby(['period','split','arm']).mean(numeric_only=True).drop(columns='seed').reset_index()
    sliced_table(out,'day_mean',daymean)
    spamean=spa.groupby(['period','split','arm','scenario'])[['coverage_5','coverage_10','coverage_20','event_nll']].mean().reset_index()
    sliced_table(out,'spatial_mean',spamean)
    flags=[]
    pairedf=pd.DataFrame(paired)
    for period in ('A','B'):
        g=pairedf[(pairedf.period==period)&(pairedf.split=='evaluation')&(pairedf.comparison=='six_model_minus_same_day_train_time')]
        flags.append(dict(period=period,seeds_beating_train_time_in_event_nll=int((g.delta_event_nll<0).sum()),seeds=len(g),
            mean_event_nll_delta=float(g.delta_event_nll.mean()),
            dynamic_timing_evidence='Only exploratory: require improvement over the train-only prior with the same daily rate; few independent events.'))
    gradients=pd.DataFrame(tables['gradients'])
    gg=gradients[(gradients.stratum=='prevalence_weighted')&(gradients.scope=='shared_encoder_fusion')&
                 (gradients.left=='primary')&(gradients.right=='temporal')]
    gradient_summary=gg.groupby(['period','arm']).agg(mean_cosine=('cosine','mean'),
        opposing_seeds=('opposing','sum'),seeds=('seed','count'),
        mean_weighted_temporal_norm_ratio=('weighted_right_over_primary','mean')).reset_index()
    sliced_table(out,'gradient_summary',gradient_summary)
    regressions=delta.reset_index().groupby(['period','budget']).agg(
        event_seed_rows=('coverage_delta','size'),worse_rows=('coverage_delta',lambda x:int((x<0).sum())),
        better_rows=('coverage_delta',lambda x:int((x>0).sum())),mean_coverage_delta=('coverage_delta','mean')).reset_index()
    sliced_table(out,'spatial_regression_summary',regressions)
    summary=clean(dict(status='frozen_diagnostics_complete',flags=flags,
        gradient_summary=gradient_summary.to_dict('records'),spatial_regressions=regressions.to_dict('records'),
        evaluation_time_summary=means[means.split=='evaluation'].to_dict('records'),
        day_summary=daymean.to_dict('records'),spatial_summary=spamean.to_dict('records'),
        limitations=['A/B previously inspected; exploratory only.','Three seeds do not multiply independent event counts.',
            'Six projections do not identify a unique joint T-Z-Y-X distribution.',
            'Brier improvement alone can follow rare-event shrinkage; compare all-zero and TRAIN-prior baselines.',
            'Spatial total-rate swaps do not change within-day spatial coverage: positive scalar multiplication preserves ranking.',
            'Frozen train losses are final-checkpoint losses; original epoch logs mix successive checkpoints.']))
    dump(out/'SUMMARY.json',summary)
    notes=['# 固定模型诊断完成','',
        '18 个原模型只前向计算及求导，没有执行优化器更新。先看 SUMMARY.json、time_paired.csv、event_spatial_paired.csv。',
        '时间 AP 混合了日期排序和日内分配；event_nll 越低越好，event_top1 越高越好。',
        'same_day_train_time 固定该模型每天的总强度，只把时段比例替换为训练目标日期的高能事件频率（每格加 0.5）。',
        'space_day_six_time 和 six_day_space_time 分开检验总风险与时段比例；它们是边际分布反事实，不是重新训练的模型。',
        '空间指标使用原物理面积预算、并列分数分摊。train_hotspot 是训练期位置频率基线，uniform_physical_area 是面积先验。',
        'event_spatial_paired 列出全部测试事件及面积预算的 six-space 变化，负 coverage_delta 表示退化。',
        'gradients.csv 分别汇总正样本日、负样本日、按训练实际正例比例混合后的梯度；负余弦只是局部冲突线索。',
        '原训练在线损失不能直接和固定检查点损失作同口径比较。收敛由独立的内部重训曲线判断。',
        '大表的 readable_parts 子目录提供小于 90 KB 的独立 CSV 分片。CSV 空白表示指标未定义。',
        '训练和测试汇总分列；训练期先验不使用测试事件。每个种子仍是同一批事件，不按三个独立样本集解释。','']
    notes+=['- '+r['period']+'：'+str(r['seeds_beating_train_time_in_event_nll'])+'/'+str(r['seeds'])+' 个种子的条件时间 NLL 优于同日强度的训练时段先验；平均差 '+format(r['mean_event_nll_delta'],'.6f') for r in flags]
    (out/'READ_ME_FIRST.md').write_text('\n'.join(notes),encoding='utf-8')
    plots(out,tem,loss,delta.reset_index())


def plots(out,tem,loss,delta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,period in zip(axes,['A','B']):
        g=tem[(tem.period==period)&(tem.split=='evaluation')&(tem.arm=='six')]
        names=['model','same_day_train_time','same_day_uniform_time']
        for seed in sorted(g.seed.unique()):
            v=g[g.seed==seed].set_index('scenario');ax.plot(range(3),[v.loc[n,'event_nll'] for n in names],'o-',label=str(seed))
        ax.set_xticks(range(3),['Model','Train time prior','Uniform']);ax.set_title(period+' conditional time NLL');ax.legend();ax.set_ylabel('Lower is better')
    fig.tight_layout();fig.savefig(out/'conditional_time.png',dpi=150);plt.close(fig)
    g=delta[delta.budget==5].copy();g['label']=g.period+' '+g.date+' s'+g.seed.astype(str)
    fig,ax=plt.subplots(figsize=(12,5));ax.bar(range(len(g)),g.coverage_delta,color=np.where(g.coverage_delta<0,'#ba4940','#32846b'))
    ax.set_xticks(range(len(g)),g.label,rotation=90,fontsize=7);ax.axhline(0,color='black',lw=.6)
    ax.set_title('All evaluation event cells: SIX minus SPACE coverage, original ~5% area');ax.set_ylabel('Fractional coverage change')
    fig.tight_layout();fig.savefig(out/'spatial_regressions.png',dpi=150);plt.close(fig)
