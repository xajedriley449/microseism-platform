"""Internal chronological controls, immutable per-epoch checkpoints and verified resume."""
import gc
import random
import numpy as np
import pandas as pd
import torch
from .common import (setup,completed,finish,dump,read_json,require,state_digest,ProjectionNet,
    fit_loss_stats,objective,history_batch,predict,checkpoint_losses,select_period,inner_split,prepare_stage,sliced_table)
from .metrics import priors,time_metrics,day_metrics,normalize
from .diagnose import clean


def candidate_weights(name,spatial,temporal,epoch,ramp_epochs=15):
    if name=='base':return (0.,0.)
    if name=='space':return (spatial,0.)
    if name=='six_weak':return (spatial,min(.1,temporal/3))
    if name=='six':return (spatial,temporal)
    if name=='six_ramp':return (spatial,temporal*min(1.,max(0.,(epoch-1)/max(1,ramp_epochs-1))))
    raise ValueError(name)


def fit(folder,stage,train,val,seed,name,spatial,temporal,settings,device,eval_epochs=(1,5,10,15,20,30,45)):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    stats=fit_loss_stats(stage,train);prior=priors(stage,train)
    model=ProjectionNet(stage['area'],stage['z_bins'],stage['bins'],stats['mean_daily_count'],settings['hidden']).to(device)
    cfg=dict(seed=seed,candidate=name,spatial=spatial,temporal=temporal,settings=settings,
        eval_epochs=sorted(set(eval_epochs)|{settings['epochs']}),train_ids=train.tolist(),val_ids=val.tolist(),
        preprocessing=stage['audit'],stats=stats,initial_state_sha256=state_digest(model),
        torch_version=str(torch.__version__),device=str(device),ramp_epochs=15)
    setup(folder,cfg)
    if completed(folder):return read_json(folder/'result.json'),True
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng=np.random.default_rng(seed);start_epoch=1;logs=[];scores=[]
    # Every completed epoch is immutable. A partial next epoch may be recomputed from the last complete one.
    for epoch in range(1,settings['epochs']+1):
        ep=folder/'epochs'/f'{epoch:03}'
        if not completed(ep):break
        record=read_json(ep/'record.json');logs.append(record['online']);scores+=record['scores'];start_epoch=epoch+1
    if start_epoch>1:
        previous=folder/'epochs'/f'{start_epoch-1:03}'
        blob=torch.load(previous/'checkpoint.pth',map_location='cpu',weights_only=True)
        require(blob['config']==cfg,'Resume configuration changed')
        model.load_state_dict(blob['model']);optimizer.load_state_dict(blob['optimizer'])
        # torch moves Adam state onto the destination parameter device in load_state_dict.
        rng.bit_generator.state=blob['numpy_generator_state'];torch.set_rng_state(blob['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(blob['cuda_rng'])
        print('Resume',folder.name,'from epoch',start_epoch,flush=True)
    masks={k:torch.as_tensor(v,device=device) for k,v in stage['masks'].items()}
    for epoch in range(start_epoch,settings['epochs']+1):
        model.train();totals={};weights=candidate_weights(name,spatial,temporal,epoch);ids=rng.permutation(train)
        for start in range(0,len(ids),settings['batch_size']):
            ix=ids[start:start+settings['batch_size']]
            x={k:torch.from_numpy(v).to(device) for k,v in history_batch(stage['views'],ix).items()}
            y={k:torch.from_numpy(v[ix]).to(device) for k,v in stage['labels'].items()}
            optimizer.zero_grad(set_to_none=True)
            loss,parts=objective(model(x),y,masks,stats,*weights)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            for k,v in dict(objective=loss,**parts).items():totals[k]=totals.get(k,0.)+float(v.detach().cpu())*len(ix)/len(ids)
        online=dict(epoch=epoch,spatial_weight=weights[0],temporal_weight=weights[1],**totals);new_scores=[]
        if epoch in cfg['eval_epochs']:
            for split,ix in [('train',train),('inner_validation',val)]:
                pred=predict(model,stage,ix,device,settings['inference_batch'])
                losses=checkpoint_losses(pred,stage,ix,stats);tc=stage['labels']['tx'][ix].sum(2)
                new_scores.append(dict(epoch=epoch,split=split,days=len(ix),events=int(tc.sum()),
                    **losses,**day_metrics(tc.sum(1),pred['day'],prior),
                    **time_metrics(tc,pred['day'],normalize(pred['time']))))
        ep=folder/'epochs'/f'{epoch:03}';ep.mkdir(parents=True,exist_ok=True)
        tmp=ep/'checkpoint.pth.pending'
        torch.save(dict(config=cfg,model=model.state_dict(),optimizer=optimizer.state_dict(),
            numpy_generator_state=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),tmp)
        tmp.replace(ep/'checkpoint.pth')
        dump(ep/'record.json',clean(dict(online=online,scores=new_scores)));finish(ep)
        logs.append(online);scores+=new_scores
        print(folder.name,'epoch',epoch,'primary',round(totals['primary'],6),'wt',round(weights[1],4),flush=True)
    result=dict(initial_state_sha256=cfg['initial_state_sha256'],scores=scores,online=logs)
    dump(folder/'result.json',clean(result));sliced_table(folder,'online_loss',logs);sliced_table(folder,'fixed_checkpoint_scores',scores)
    finish(folder,dict(epochs=settings['epochs'],stage='inner_only',evaluation_predictions_made=False))
    del model,optimizer;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return result,False


def execute(ctx,baseline,out,protocol,device,epochs=45,batch=16,inference_batch=4):
    out.mkdir(parents=True,exist_ok=True)
    if completed(out):print('Verified completed inner controls:',out,flush=True);return
    selected=read_json(baseline/'selected_weights.json');all_scores=[];all_online=[];counts=dict(new=0,reused=0)
    settings={**protocol['settings'],'epochs':epochs,'batch_size':batch,'inference_batch':inference_batch}
    for period in ('A','B'):
        train,_=select_period(ctx['samples'],period);inner,val=inner_split(train)
        stage=prepare_stage(ctx,inner,protocol['future_time_bins'],protocol['z_bins'])
        require(read_json(baseline/'prepared'/f'{period}_inner'/'audit.json')==stage['audit'],'Inner split/preprocessing changed')
        initials={}
        for seed in protocol['seeds']:
            for name in ['base','space','six_weak','six','six_ramp']:
                meta=dict(period=period,seed=seed,candidate=name)
                result,reuse=fit(out/'runs'/f'{period}_{name}_seed{seed}',stage,inner,val,seed,name,
                    selected[period]['spatial'],selected[period]['temporal'],settings,device)
                counts['reused' if reuse else 'new']+=1
                initials.setdefault(seed,set()).add(result['initial_state_sha256'])
                all_scores += [dict(**meta,**r) for r in result['scores']]
                all_online += [dict(**meta,**r) for r in result['online']]
        require(all(len(v)==1 for v in initials.values()),'Paired initializations differ')
    sliced_table(out,'fixed_checkpoint_scores',all_scores);sliced_table(out,'online_losses',all_online)
    frame=pd.DataFrame(all_scores);val=frame[frame.split=='inner_validation']
    group=val.groupby(['period','candidate','epoch'])[['primary','spatial','temporal','day_AP','day_brier','time_bin_AP','event_nll']].agg(['mean','std'])
    group.columns=['_'.join(c) for c in group.columns];group=group.reset_index();sliced_table(out,'inner_mean_sd',group)
    recommended=[]
    for period,g in group.groupby('period'):
        win=g.sort_values(['primary_mean','epoch','candidate']).iloc[0]
        recommended.append(dict(period=period,candidate=str(win.candidate),epoch=int(win.epoch),
            mean_primary=float(win.primary_mean),selection_criterion='mean common normalized XY/day BCE across seeds',
            status='exploratory inner-validation recommendation; no automatic A/B evaluation'))
    # Explicitly retain zero-time-weight SPACE at matched epochs, including epoch 15.
    pairs=[]
    for (period,seed,epoch),g in val.groupby(['period','seed','epoch']):
        idx=g.set_index('candidate')
        for name in ('six_weak','six','six_ramp'):
            pairs.append(dict(period=period,seed=seed,epoch=epoch,candidate=name,
                **{'delta_'+k:float(idx.loc[name,k]-idx.loc['space',k]) for k in ['primary','spatial','temporal','day_brier','event_nll']}))
    sliced_table(out,'paired_against_zero_time_weight',pairs)
    dump(out/'SUMMARY.json',clean(dict(status='inner_controls_complete',runs=counts,recommendations=recommended,
        independent_validation_events={p:int(val[val.period==p].events.iloc[0]) for p in ('A','B')},
        no_A_B_evaluation=True,all_candidates_retained=True,
        limitations='Validation is small and previously used; selected minimum is optimistic. Seeds are repeated fits, not independent event catalogues.')))
    plot(out,frame)
    (out/'READ_ME_FIRST.md').write_text('\n'.join(['# 内部对照完成','',
        '只训练内部训练段，并在既定内部验证段评分，没有生成新的 A/B 测试预测。',
        'base、space、six_weak、six、six_ramp 共五组；每期三个相同种子，默认每组45轮。',
        '每个检查点同时评估完整训练和验证分割，避免把在线训练损失误当成最终模型损失。',
        'SUMMARY.json 的候选/轮次按跨种子共同主损失均值选择，包含零时间权重；该最小值存在选择乐观偏差。',
        'paired_against_zero_time_weight.csv 提供相同轮次、相同种子与 space 的比较；不能只看最终推荐的一行。',
        'convergence.png 区分训练和验证曲线；损失不下降或两者分离需要结合各分量和稀少事件数判断。',
        '每个 epochs/NNN/checkpoint.pth 保存模型、优化器和随机状态。中断后用完全相同参数和 -Output 续跑。']),encoding='utf-8')
    finish(out,dict(runs=sum(counts.values()),epochs=epochs,no_A_B_evaluation=True))


def plot(out,frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    colors=dict(zip(sorted(frame.candidate.unique()),plt.rcParams['axes.prop_cycle'].by_key()['color']))
    for row,period in enumerate(('A','B')):
        for col,metric in enumerate(('primary','spatial','temporal')):
            ax=axes[row,col]
            for name,g in frame[frame.period==period].groupby('candidate'):
                for split,style in [('train','--'),('inner_validation','-')]:
                    values=g[g.split==split].groupby('epoch')[metric].mean()
                    ax.plot(values.index,values.values,style,color=colors[name],label=name+' '+split)
            ax.set_title(period+' '+metric);ax.set_xlabel('Epoch');ax.set_ylabel('Frozen-checkpoint loss')
    axes[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'convergence.png',dpi=150);plt.close(fig)
