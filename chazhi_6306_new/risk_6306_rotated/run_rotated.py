"""Face-aligned six-view version. Default wrapper audits; training is explicit."""
import argparse
from datetime import datetime
from pathlib import Path
import random
import numpy as np
import pandas as pd
from prepare_rotated import HERE,PROJECT,old,original,sha,dump,prepare,build_views
from geometry import alarm_weights,to_cad,ORIGIN,ANGLE_DEG

MODES=['xy','xyz','six']
FILES=['geometry.py','prepare_rotated.py','rotated_network.py','run_rotated.py']


def verify_hashes(root,hashes):
    for n,h in hashes.items():old.require(sha(Path(root)/n)==h,'Artifact changed: '+str(Path(root)/n))


def save_prepared(out,ctx,matched,events,grid,identity,audits):
    if (out/'prepared_completed.json').exists():
        manifest=old.read_json(out/'prepared_completed.json');verify_hashes(out,manifest['hashes']);return
    arr=ctx['arr']
    np.savez_compressed(out/'prepared_dataset.npz',**arr)
    ctx['samples'].to_csv(out/'sample_manifest.csv',index=False,encoding='utf-8-sig')
    matched.to_csv(out/'event_alignment.csv',index=False,encoding='utf-8-sig')
    dump(out/'coordinate_audit.json',identity)
    coverage=[]
    for p,a in audits.items():
        dump(out/f'z_audit_{p}.json',a)
        coverage.append(dict(period=p,train_samples=a['train_samples'],eval_samples=a['eval_samples'],
            eval_high_events=a['eval_high_events'],eval_positive_days=a['eval_positive_days']))
    pd.DataFrame(coverage).to_csv(out/'sample_coverage.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,7))
    area=arr['cell_area_m2'];full=np.outer(np.diff(arr['y_edges']),np.diff(arr['x_edges']))
    ax.pcolormesh(arr['x_edges'],arr['y_edges'],area/full,cmap='Greys',vmin=0,vmax=2,alpha=.35,edgecolors='lightgray',linewidth=.25)
    poly=arr['domain_polygon'];closed=np.vstack([poly,poly[0]])
    ax.plot(closed[:,0],closed[:,1],color='black',label='Same physical evaluation domain')
    ax.scatter(events.x,events.y,s=2,color='steelblue',alpha=.2,label='Matched catalog (geometry audit only)')
    high=events[events.energy_J>=1e5];ax.scatter(high.x,high.y,s=14,color='firebrick',label='Catalog E >= 1e5 J')
    ax.scatter([0],[0],color='black',marker='x',s=45)
    ax.annotate('Advance +X',xy=(450,-90),xytext=(50,-90),arrowprops=dict(arrowstyle='->'),va='center')
    ax.set(xlabel='X: advance from cut-eye (m)',ylabel='Y: transverse from cut-eye (m)',
           title='Rotated CSV coordinates; clipped physical-domain grid',aspect='equal')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'geometry_audit.png',dpi=160);plt.close(fig)
    names=['prepared_dataset.npz','sample_manifest.csv','event_alignment.csv','coordinate_audit.json',
           'z_audit_A.json','z_audit_B.json','sample_coverage.csv','geometry_audit.png']
    dump(out/'prepared_completed.json',dict(status='rotated_data_verified_and_rebuilt',training_executed=False,
        hashes={n:sha(out/n) for n in names}))


def train_one(folder,ctx,views,period,seed,mode,protocol,device_name):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from rotated_network import RotatedNet,binary_entropy,masked_loss
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; activate original env2')
    arr=ctx['arr'];ti,ei=old.select_period(ctx['samples'],period);active=arr['active_mask']
    target=arr['target'][:,1:2].astype(np.float32)
    pc=float(target[ti,0][:,active].mean());pdaily=float(target[ti].reshape(len(ti),-1).any(1).mean())
    old.require(0<pc<1 and 0<pdaily<1,'Positive/negative training examples required')
    entropies=[binary_entropy(pc),binary_entropy(pdaily)]
    model=RotatedNet(pc,pdaily,arr['cell_area_m2']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    cfg=dict(protocol=protocol,period=period,seed=seed,mode=mode,epochs=15,train_ids=ti.tolist(),eval_ids=ei.tolist(),
        parameters=sum(p.numel() for p in model.parameters()),train_cell_prevalence=pc,train_day_prevalence=pdaily,
        loss_entropies=entropies,device=str(device),torch_version=str(torch.__version__))
    folder.mkdir(parents=True,exist_ok=False);dump(folder/'run_config.json',cfg)
    loader=DataLoader(TensorDataset(torch.as_tensor(ti)),batch_size=16,shuffle=True,num_workers=0);logs=[]
    for epoch in range(1,16):
        model.train();total=np.zeros(3);num=0
        for (ids,) in loader:
            ids=ids.numpy();xx={k:torch.from_numpy(v).to(device) for k,v in original.window(views,ids,mode).items()}
            yy=torch.from_numpy(target[ids]).to(device);optimizer.zero_grad(set_to_none=True)
            cell,day=model(xx);loss,cl,dl=masked_loss(cell,day,yy,model.active_mask,entropies)
            old.require(bool(torch.isfinite(loss)),'Nonfinite loss');loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            total+=np.array([loss.item(),cl.item(),dl.item()])*len(ids);num+=len(ids)
        logs.append(dict(epoch=epoch,objective=total[0]/num,cell_bce=total[1]/num,day_bce=total[2]/num))
        pd.DataFrame(logs).to_csv(folder/'loss_log.csv',index=False);print(period,seed,mode,logs[-1],flush=True)
    torch.save(dict(model=model.state_dict(),config=cfg),folder/'last_model.pth')
    scores=[];days=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(ei),16):
            xx={k:torch.from_numpy(v).to(device) for k,v in original.window(views,ei[start:start+16],mode).items()}
            cell,day=model(xx);scores.append(cell.sigmoid().cpu().numpy()[:,0]*active);days.append(day.sigmoid().cpu().numpy())
    np.savez_compressed(folder/'predictions.npz',scores=np.concatenate(scores),day_scores=np.concatenate(days),
        dates=arr['dates'][ei],targets=arr['target'][ei,1],event_counts=arr['event_counts'][ei,1],
        x_edges=arr['x_edges'],y_edges=arr['y_edges'],cell_area_m2=arr['cell_area_m2'],active_mask=active,
        domain_polygon=arr['domain_polygon'])
    dump(folder/'completed.json',dict(status='trained_fixed_final_epoch',epochs=15,
        hashes={n:sha(folder/n) for n in ['run_config.json','loss_log.csv','last_model.pth','predictions.npz']}))


def load_run(folder,ctx,period,seed,mode,protocol):
    cfg=old.read_json(folder/'run_config.json');end=old.read_json(folder/'completed.json')
    for k,v in dict(protocol=protocol,period=period,seed=seed,mode=mode,epochs=15).items():old.require(cfg.get(k)==v,'Run protocol mismatch: '+k)
    old.require(end.get('status')=='trained_fixed_final_epoch' and end.get('epochs')==15,'Incomplete child run; preserve it and use a new output')
    old.require(set(end['hashes'])=={'run_config.json','loss_log.csv','last_model.pth','predictions.npz'},'Missing model hashes')
    verify_hashes(folder,end['hashes']);ti,ei=old.select_period(ctx['samples'],period)
    np.testing.assert_array_equal(cfg['train_ids'],ti);np.testing.assert_array_equal(cfg['eval_ids'],ei)
    log=pd.read_csv(folder/'loss_log.csv');np.testing.assert_array_equal(log.epoch,np.arange(1,16))
    old.require(np.isfinite(log[['objective','cell_bce','day_bce']]).all().all(),'Nonfinite log')
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:
        for n in ['x_edges','y_edges','cell_area_m2','active_mask','domain_polygon']:np.testing.assert_array_equal(z[n],ctx['arr'][n])
        np.testing.assert_array_equal(z['dates'],ctx['arr']['dates'][ei])
        np.testing.assert_array_equal(z['targets'],ctx['arr']['target'][ei,1]);np.testing.assert_array_equal(z['event_counts'],ctx['arr']['event_counts'][ei,1])
        score=z['scores'].copy();day=z['day_scores'].copy()
    old.require(score.shape==ctx['arr']['target'][ei,1].shape and day.shape==(len(ei),),'Prediction shape mismatch')
    old.require(np.isfinite(score).all() and np.isfinite(day).all() and ((score>=0)&(score<=1)).all() and ((day>=0)&(day<=1)).all(),'Invalid scores')
    old.require((score[:,~ctx['arr']['active_mask']]==0).all(),'Outside-domain score must be zero')
    return score,day,cfg


def summarize(out,ctx,results,configs,fractions):
    from sklearn.metrics import average_precision_score
    arr=ctx['arr'];active=arr['active_mask'];area=arr['cell_area_m2'];rows=[];daily=[];events=[]
    for (period,seed,mode),(score,day_score) in results.items():
        _,ids=old.select_period(ctx['samples'],period);y=arr['target'][ids,1];n=arr['event_counts'][ids,1]
        yd=y[:,active].any(1);maximum=score[:,active].max(1)
        r=dict(period=period,seed=seed,mode=mode,days=len(ids),events=int(n.sum()),
            cell_AP=float(average_precision_score(y[:,active].ravel(),score[:,active].ravel())),
            daily_max_AP=float(average_precision_score(yd,maximum)),day_head_AP=float(average_precision_score(yd,day_score)),
            day_head_brier=float(np.mean((day_score-yd)**2)),cell_brier=float(np.mean((score[:,active]-y[:,active])**2)))
        for f in [5,10,20]:
            w=np.stack([alarm_weights(s,area,fractions[str(f)]) for s in score])
            r[f'recall_top{f}']=float((w*n).sum()/n.sum());r[f'area_top{f}']=float((w*area).sum()/len(ids)/area.sum())
        rows.append(r)
        for j,index in enumerate(ids):
            daily.append(dict(period=period,seed=seed,mode=mode,date=str(arr['dates'][index]),
                high_events=int(n[j].sum()),day_positive=int(yd[j]),max_grid_score=float(maximum[j]),day_head_score=float(day_score[j])))
            for iy,ix in np.argwhere(n[j]>0):
                x=float((arr['x_edges'][ix]+arr['x_edges'][ix+1])/2);yy=float((arr['y_edges'][iy]+arr['y_edges'][iy+1])/2)
                cx,cy=to_cad(x,yy)
                events.append(dict(period=period,seed=seed,mode=mode,date=str(arr['dates'][index]),row=int(iy),col=int(ix),
                    event_count=int(n[j,iy,ix]),local_x=x,local_y=yy,cad_x=float(cx),cad_y=float(cy),
                    spatial_rank_best=int((score[j,active]>score[j,iy,ix]).sum())+1,
                    spatial_rank_worst=int((score[j,active]>=score[j,iy,ix]).sum()),
                    day_head_rank_best=int((day_score>day_score[j]).sum())+1,day_head_rank_worst=int((day_score>=day_score[j]).sum())))
    table=pd.DataFrame(rows);table.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(daily).to_csv(out/'daily_scores.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(events).to_csv(out/'event_cell_ranks.csv',index=False,encoding='utf-8-sig')
    columns=['cell_AP','daily_max_AP','day_head_AP','recall_top5','recall_top10','recall_top20']
    grouped=table.groupby(['period','mode'])[columns].agg(['mean','std']);grouped.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    delta=[]
    for (p,s),g in table.groupby(['period','seed']):
        g=g.set_index('mode')
        for left,right in [('xyz','xy'),('six','xyz'),('six','xy')]:
            delta.append(dict(period=p,seed=int(s),left=left,right=right,**{'delta_'+c:float(g.loc[left,c]-g.loc[right,c]) for c in columns}))
    pd.DataFrame(delta).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame([dict(period=p,seed=s,mode=m,parameters=c['parameters']) for (p,s,m),c in configs.items()]).to_csv(out/'parameter_counts.csv',index=False)
    lines=['# 6306 工作面坐标六视图版本','',
        '实际输入为6306_xyzet_rotated.csv；文件已旋转，仅读取后减去切眼原点，不重复旋转。',
        'X为推进方向，Y为横向；Z保留目录坐标，T为目标日前10个自然日。',
        '旋转事件与冻结目录按时间、坐标、Z、能量逐事件核对，保留事件ID，不按行顺序拼接。',
        '重新生成XY/XZ/YZ/TX/TY/TZ及XY标签；保留原可用日期、每日高能事件数和原物理评价范围。',
        '原评价矩形在新坐标下为多边形。网格与其求交，域外格不进入损失、AP、日期池化或面积预算。',
        '报警预算按有效平方米计算，沿用旧网格floor规则的实际面积比例。截断格和并列分数按分数权重表示期望覆盖。',
        '网格重新划分，网格AP不能直接视为与旧模型仅改变旋转角度的严格对照；日期标签和物理面积保持一致。',
        '边界高斯质量用5阶三角形求积，完整格使用解析积分。16格Z范围和各视图缩放仅由实际训练历史拟合。',
        '相同三组网络、双输出任务及15轮末模型；本轮不加载旧坐标模型，不加入日报/地质辅助量。',
        '原坐标与工作面坐标的模型还包含边界处理和日期池化实现差异，应如实报告。',
        'A/B已查看，是探索性回测。AP不是准确率，覆盖率不是日期预警准确率。','', '```',grouped.to_string(),'```']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','run'])
    p.add_argument('--rotated',type=Path,default=PROJECT/'data/6306_xyzet_rotated.csv')
    p.add_argument('--raw',type=Path,default=PROJECT/'data/6306_all.csv')
    p.add_argument('--data',type=Path,default=PROJECT/'input_6306_levels')
    p.add_argument('--source',type=Path,default=PROJECT/'input_6306_daily_xy')
    p.add_argument('--reports',type=Path,default=PROJECT/'risk_6306_mining/source/reports_raw.csv')
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--seed42-only',action='store_true')
    a=p.parse_args();seeds=[42] if a.seed42_only else [42,43,44]
    ctx,events,matched,grid,mass,identity=prepare(a.data,a.source,a.rotated,a.raw,a.reports)
    views={};audits={}
    for period in ['A','B']:views[period],audits[period]=build_views(ctx,events,mass,period)
    dependencies={str(p.relative_to(PROJECT)):sha(p) for p in [PROJECT/'risk_6306_views/network.py',
        PROJECT/'risk_6306_views/data_views.py',PROJECT/'risk_6306_mining/core.py',PROJECT/'risk_6306_mining/run_mining.py',
        PROJECT/'risk_6306_levels/common.py',PROJECT/'risk_6306_levels/run_6306_levels.py']}
    protocol=dict(version=1,coordinate_frame='cut-eye local X advance / Y transverse / catalog Z',
        origin_cad=ORIGIN.tolist(),clockwise_angle_deg=ANGLE_DEG,identity=identity,view_audits=audits,
        implementation={n:sha(HERE/n) for n in FILES},dependencies=dependencies,seeds=seeds,modes=MODES,device=a.device,
        settings=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4),
        loss='equal entropy-normalized cell/day BCE; cell loss only on active cells',day_pooling='physical clipped-cell-area weighted',
        evaluation='same physical domain and original usable dates; new grid cells, no old checkpoint reuse',
        study_status='exploratory follow-up; no test-directed threshold or epoch selection')
    out=a.output or PROJECT/'output_6306_rotated_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if (out/'protocol.json').exists():old.require(old.read_json(out/'protocol.json')==protocol,'Protocol changed; use a new output')
    elif out.exists() and any(out.iterdir()):raise FileExistsError('Nonempty unrelated output')
    if (out/'completed.json').exists():
        old.require(a.action=='run','Completed training output; use a new output for audit')
        end=old.read_json(out/'completed.json');old.require(end.get('status')=='rotated_experiment_complete','Invalid completion record')
        verify_hashes(out,end['hashes'])
        for period in ['A','B']:
            for seed in seeds:
                for mode in MODES:load_run(out/f'{period}_{mode}_seed{seed}',ctx,period,seed,mode,protocol)
    out.mkdir(parents=True,exist_ok=True);dump(out/'protocol.json',protocol)
    save_prepared(out,ctx,matched,events,grid,identity,audits)
    if a.action=='audit':print('Rotated data audit complete; NO real model training:',out,flush=True);return
    results={};configs={};new=0;resumed=0
    for period in ['A','B']:
        for seed in seeds:
            for mode in MODES:
                folder=out/f'{period}_{mode}_seed{seed}'
                if folder.exists():resumed+=1
                else:train_one(folder,ctx,views[period],period,seed,mode,protocol,a.device);new+=1
                score,day,cfg=load_run(folder,ctx,period,seed,mode,protocol);results[(period,seed,mode)]=(score,day);configs[(period,seed,mode)]=cfg
    old.require(len({c['parameters'] for c in configs.values()})==1,'Parameter-count mismatch')
    old.require(sha(a.rotated)==identity['rotated_csv_sha256'],'Rotated input changed during execution')
    old.require(sha(a.raw)==identity['raw_catalog_sha256'],'Raw catalog changed during execution')
    old.require(sha(a.source/'summary.json')==identity['summary_sha256'],'Source summary changed during execution')
    verify_hashes(PROJECT,dependencies);verify_hashes(a.data,identity['original_dataset']);verify_hashes(a.source,identity['clean_source_hashes'])
    summarize(out,ctx,results,configs,identity['grid_audit']['area_budget_fractions'])
    names=['metrics.csv','metrics_mean_sd.csv','paired_comparisons.csv','parameter_counts.csv','event_cell_ranks.csv','daily_scores.csv','REPORT.md']
    dump(out/'completed.json',dict(status='rotated_experiment_complete',new_runs=new,resumed_runs=resumed,total_model_runs=6*len(seeds),
        seeds=seeds,old_checkpoints_reused=0,hashes={n:sha(out/n) for n in names}))
    print('Completed:',out,flush=True)


if __name__=='__main__':main()
