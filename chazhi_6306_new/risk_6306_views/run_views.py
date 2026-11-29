"""Frozen exploratory three-arm six-view experiment; no test-set model selection."""
import argparse
from datetime import datetime
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
from data_views import HERE,PROJECT,HISTORY,old,sha,dump,read_events,build_period,window

MODES=['xy','xyz','six']
FILES=['data_views.py','network.py','run_views.py']


def require_scores(scores,target):
    old.require(scores.shape==target.shape and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),
                'Invalid predicted shape/range')


def train_run(folder,ctx,views,period,seed,mode,protocol,device_name):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from network import SixViewNet,binary_entropy,multitask_loss
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate existing env2; do not replace dependencies.')
    arr=ctx['arr'];ti,ei=old.select_period(ctx['samples'],period)
    target=arr['target'][:,1:2].astype(np.float32)
    pc=float(target[ti].mean()); pdaily=float(target[ti].reshape(len(ti),-1).any(1).mean())
    old.require(0<pc<1 and 0<pdaily<1,'Training needs positive and negative examples')
    entropies=[binary_entropy(pc),binary_entropy(pdaily)]
    model=SixViewNet(pc,pdaily).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    cfg=dict(protocol=protocol,period=period,seed=seed,mode=mode,train_ids=ti.tolist(),eval_ids=ei.tolist(),
        parameters=sum(p.numel() for p in model.parameters()),train_cell_prevalence=pc,
        train_day_prevalence=pdaily,loss_entropies=entropies,
        device=str(device),torch_version=str(torch.__version__),epochs=15)
    folder.mkdir(parents=True,exist_ok=False);dump(folder/'run_config.json',cfg)
    loader=DataLoader(TensorDataset(torch.as_tensor(ti)),batch_size=16,shuffle=True,num_workers=0)
    logs=[]
    for epoch in range(1,16):
        model.train();loss_sum=np.zeros(3);num=0
        for (ids,) in loader:
            ids=ids.numpy();x={k:torch.from_numpy(v).to(device) for k,v in window(views,ids,mode).items()}
            y=torch.from_numpy(target[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            spatial,day=model(x);loss,cl,dl=multitask_loss(spatial,day,y,entropies)
            old.require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            loss_sum+=np.array([loss.item(),cl.item(),dl.item()])*len(ids);num+=len(ids)
        row=dict(epoch=epoch,objective=loss_sum[0]/num,cell_bce=loss_sum[1]/num,day_bce=loss_sum[2]/num)
        logs.append(row);pd.DataFrame(logs).to_csv(folder/'loss_log.csv',index=False)
        print(period,seed,mode,row,flush=True)
    torch.save(dict(model=model.state_dict(),config=cfg),folder/'last_model.pth')
    model.eval();scores=[];day_scores=[]
    with torch.no_grad():
        for start in range(0,len(ei),16):
            ids=ei[start:start+16]
            x={k:torch.from_numpy(v).to(device) for k,v in window(views,ids,mode).items()}
            spatial,day=model(x);scores.append(spatial.sigmoid().cpu().numpy()[:,0]);day_scores.append(day.sigmoid().cpu().numpy())
    scores=np.concatenate(scores);day_scores=np.concatenate(day_scores)
    np.savez_compressed(folder/'predictions.npz',scores=scores,day_scores=day_scores,
        targets=arr['target'][ei,1],event_counts=arr['event_counts'][ei,1],dates=arr['dates'][ei],
        x_edges=arr['x_edges'],y_edges=arr['y_edges'])
    dump(folder/'completed.json',dict(status='trained_fixed_final_epoch',epochs=15,
        hashes={n:sha(folder/n) for n in ['run_config.json','loss_log.csv','last_model.pth','predictions.npz']}))


def load_run(folder,ctx,period,seed,mode,protocol):
    cfg=old.read_json(folder/'run_config.json');end=old.read_json(folder/'completed.json')
    for key,value in dict(protocol=protocol,period=period,seed=seed,mode=mode,epochs=15).items():
        old.require(cfg.get(key)==value,'Completed-run protocol mismatch: '+key)
    old.require(end.get('status')=='trained_fixed_final_epoch' and end.get('epochs')==15,'Incomplete run; keep evidence and use new output')
    old.require(set(end['hashes'])=={'run_config.json','loss_log.csv','last_model.pth','predictions.npz'},'Incomplete artifact hashes')
    for n,h in end['hashes'].items():old.require(sha(folder/n)==h,'Changed model artifact: '+str(folder/n))
    ti,ei=old.select_period(ctx['samples'],period)
    np.testing.assert_array_equal(cfg['train_ids'],ti);np.testing.assert_array_equal(cfg['eval_ids'],ei)
    log=pd.read_csv(folder/'loss_log.csv')
    np.testing.assert_array_equal(log.epoch,np.arange(1,16))
    old.require(np.isfinite(log[['objective','cell_bce','day_bce']]).all().all(),'Invalid loss log')
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:
        for k in ['x_edges','y_edges']:np.testing.assert_array_equal(z[k],ctx['arr'][k])
        np.testing.assert_array_equal(z['dates'],ctx['arr']['dates'][ei])
        np.testing.assert_array_equal(z['targets'],ctx['arr']['target'][ei,1])
        np.testing.assert_array_equal(z['event_counts'],ctx['arr']['event_counts'][ei,1])
        score=z['scores'].copy();day=z['day_scores'].copy()
    require_scores(score,ctx['arr']['target'][ei,1]);require_scores(day,np.zeros(len(ei)))
    return score,day,cfg


def ranks(x,value):
    return int((x>value).sum())+1,int((x>=value).sum())


def summarize(out,ctx,results,configs):
    from sklearn.metrics import average_precision_score
    rows=[];days=[];events=[]
    for (period,seed,mode),(scores,day_scores) in results.items():
        _,ids=old.select_period(ctx['samples'],period);arr=ctx['arr']
        target=arr['target'][ids,1];count=arr['event_counts'][ids,1]
        yd=target.reshape(len(ids),-1).any(1).astype(int);maxima=scores.max((1,2))
        m=old.metrics(scores,target,count,True)
        row=dict(period=period,seed=seed,mode=mode,days=len(ids),events=int(count.sum()),
            cell_AP=m['cell_average_precision'],daily_max_AP=float(average_precision_score(yd,maxima)),
            day_head_AP=float(average_precision_score(yd,day_scores)) if day_scores is not None else None,
            day_head_brier=float(np.mean((day_scores-yd)**2)) if day_scores is not None else None,
            cell_brier=m['brier'])
        for f in [5,10,20]:
            row[f'recall_top{f}']=m[f'top{f}']['event_recall'];row[f'area_top{f}']=m[f'top{f}']['mean_alarm_area']
        rows.append(row)
        for j,index in enumerate(ids):
            days.append(dict(period=period,seed=seed,mode=mode,date=str(arr['dates'][index]),
                high_events=int(count[j].sum()),day_positive=int(yd[j]),max_grid_score=float(maxima[j]),
                day_head_score=float(day_scores[j]) if day_scores is not None else None))
            for r,c in np.argwhere(count[j]>0):
                best,worst=ranks(scores[j],scores[j,r,c]);db,dw=ranks(maxima,maxima[j])
                hb,hw=ranks(day_scores,day_scores[j]) if day_scores is not None else (None,None)
                events.append(dict(period=period,seed=seed,mode=mode,date=str(arr['dates'][index]),row=int(r),col=int(c),
                    event_count=int(count[j,r,c]),spatial_rank_best=best,spatial_rank_worst=worst,
                    daily_max_rank_best=db,daily_max_rank_worst=dw,day_head_rank_best=hb,day_head_rank_worst=hw))
    table=pd.DataFrame(rows);table.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(days).to_csv(out/'daily_scores.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(events).to_csv(out/'event_cell_ranks.csv',index=False,encoding='utf-8-sig')
    columns=['cell_AP','daily_max_AP','day_head_AP','day_head_brier','recall_top5','recall_top10','recall_top20']
    summary=table.groupby(['period','mode'])[columns].agg(['mean','std'])
    summary.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    comparisons=[]
    for (period,seed),g in table.groupby(['period','seed']):
        g=g.set_index('mode')
        for left,right in [('xyz','xy'),('six','xyz'),('six','xy')]:
            if left not in g.index or right not in g.index:continue
            comparisons.append(dict(period=period,seed=int(seed),left=left,right=right,
                **{'delta_'+col:float(g.loc[left,col]-g.loc[right,col]) for col in ['cell_AP','daily_max_AP','day_head_AP','recall_top10']}))
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame([dict(period=p,seed=s,mode=m,parameters=c['parameters']) for (p,s,m),c in configs.items()]).to_csv(out/'parameter_counts.csv',index=False)
    lines=['# 6306 Z与六视图探索实验','',
        '内部对照：xy、xyz、six共用同一模型、总参数量、双输出目标和训练规则，仅屏蔽不同视图输入。',
        '屏蔽分支输入为0而非移除参数；有效输入信息及可利用的函数容量仍不同，不能声称所有有效容量相同。',
        'reference复用原三通道单输出模型，仅作历史参照；新xy组才是本轮严格结构对照。',
        'XY/XZ/YZ分别编码，按物理轴对齐：XZ沿Z汇聚后沿Y广播，YZ反之，二者另做共享Z交互。',
        'TX/TY/TZ编码10天历史，不含预测日；它们是边缘投影，不是额外观测，也不能完整重建四维联合分布。',
        '增加独立次日高能事件发生头；day_head_AP直接评价日期排序，daily_max_AP保留旧最大网格分数指标。',
        '两任务BCE各除以训练标签基率的二元熵后等权，不使用A/B选权重。所有组固定15轮末模型。',
        '输出仍为次日XY网格及次日是否发生事件，不预测精确发生时刻或三维震源位置；评分未经过独立校准。',
        'Z是目录原坐标，不能直接称埋深、煤层厚度、顶底板位置。范围和缩放只从实际训练历史拟合。',
        'Z越界保持原样本，用固定边界值表示并记录；不以未来事件扩展Z轴；缺Z直接停止，不悄悄删除日期。',
        '本轮不混入采动几何和地质辅助量，以便检验视图信息；不自动择优融合。',
        'A/B已经被查看，只能称探索性回测；种子重复同一批事件，标准差不是置信区间。',
        '无测试集阈值搜索；固定面积覆盖率不是日期预警准确率。','', '```',summary.to_string(),'```']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','run'])
    p.add_argument('--data',type=Path,default=PROJECT/'input_6306_levels')
    p.add_argument('--source',type=Path,default=PROJECT/'input_6306_daily_xy')
    p.add_argument('--reports',type=Path,default=PROJECT/'risk_6306_mining/source/reports_raw.csv')
    p.add_argument('--references',type=Path,default=PROJECT/'output_6306_levels')
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--seed42-only',action='store_true',help='Smoke test; not the full three-seed experiment')
    a=p.parse_args();seeds=[42] if a.seed42_only else [42,43,44]
    ctx=old.prepare(a.data,a.reports);events=read_events(a.source,ctx)
    out=a.output or PROJECT/'output_6306_views_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    results={};reference_records={};views={};audits={};daily={}
    # All data checks and reused references pass before new training.
    for period in ['A','B']:
        views[period],audits[period],daily[period]=build_period(ctx,events,period)
        for seed in seeds:
            folder=a.references/f'train_{period}_high_all_seed{seed}'
            score,hashes=old.validate_reference(folder,ctx,period,seed)
            results[(period,seed,'reference')]=(score,None)
            reference_records[f'{period}_{seed}']=dict(path=str(folder.resolve()),hashes=hashes)
    protocol=dict(version=1,base=ctx['protocol'],seeds=seeds,modes=MODES,history=HISTORY,device=a.device,
        implementation={n:sha(HERE/n) for n in FILES},source_hashes=ctx['cfg']['source_hashes'],
        representation_audit=audits,reference_artifacts=reference_records,
        settings=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4),
        loss='0.5*(cell_BCE/train_cell_entropy + day_BCE/train_day_entropy)',
        study_status='exploratory; A/B already inspected; no test-based model/threshold selection')
    if (out/'protocol.json').exists():
        old.require(old.read_json(out/'protocol.json')==protocol,'Output protocol changed; use NEW session')
    elif out.exists() and any(out.iterdir()):raise FileExistsError('Nonempty unrelated output')
    if (out/'completed.json').exists():
        old.require(a.action=='run','Completed experiment; use NEW output for audit')
        end=old.read_json(out/'completed.json')
        old.require(end.get('status')=='six_view_experiment_complete','Invalid completion record')
        for n,h in end['hashes'].items():old.require(sha(out/n)==h,'Changed completed report: '+n)
        for period in ['A','B']:
            for seed in seeds:
                for mode in MODES:load_run(out/f'{period}_{mode}_seed{seed}',ctx,period,seed,mode,protocol)
    out.mkdir(parents=True,exist_ok=True);dump(out/'protocol.json',protocol)
    for period in ['A','B']:
        dump(out/f'z_audit_{period}.json',audits[period]);daily[period].to_csv(out/f'z_daily_audit_{period}.csv',index=False)
    dump(out/'audit_completed.json',dict(status='source_identity_xy_reproduction_and_train_only_Z_checks_passed',
        source_events=len(events),training_executed=False))
    if a.action=='audit':
        print('Audit complete; no new training:',out,flush=True);return
    configs={};new=0;resumed=0
    for period in ['A','B']:
        for seed in seeds:
            for mode in MODES:
                folder=out/f'{period}_{mode}_seed{seed}'
                if folder.exists():resumed+=1
                else:train_run(folder,ctx,views[period],period,seed,mode,protocol,a.device);new+=1
                score,day,cfg=load_run(folder,ctx,period,seed,mode,protocol)
                results[(period,seed,mode)]=(score,day);configs[(period,seed,mode)]=cfg
    old.require(len({c['parameters'] for c in configs.values()})==1,'Internal parameter counts differ')
    for item in reference_records.values():
        for n,h in item['hashes'].items():old.require(sha(Path(item['path'])/n)==h,'Original reference changed during run')
    summarize(out,ctx,results,configs)
    files=['metrics.csv','metrics_mean_sd.csv','paired_comparisons.csv','parameter_counts.csv','event_cell_ranks.csv','daily_scores.csv','REPORT.md']
    dump(out/'completed.json',dict(status='six_view_experiment_complete',new_runs=new,resumed_runs=resumed,
        total_new_model_runs=6*len(seeds),reused_original_runs=2*len(seeds),seeds=seeds,
        hashes={n:sha(out/n) for n in files}))
    print('Completed:',out,flush=True)


if __name__=='__main__':main()
