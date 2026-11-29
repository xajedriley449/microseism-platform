"""Fixed auxiliary-feature supplement; no changes to frozen risk_6306_levels files."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
from core import (HERE, ORIGIN, ANGLE_DEG, WIDTH_M, AUX_NAMES, sha, dump, clean_reports,
                  build_aux, scale_advance, sequence_input, daily_ap, to_world, to_local)

PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT/'risk_6306_levels'))
from common import load_data, fit_scales, metrics, alarm_weights
from run_6306_levels import select_period, identity, code_identity, validate_arrays

SETTINGS = dict(epochs=15, batch_size=16, hidden=16, lr=.001, weight_decay=.0001, threads=4)
IMPLEMENTATION = ['core.py', 'run_mining.py']


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def require(ok, msg):
    if not ok: raise ValueError(msg)


def prepare(data, reports, lag_days=1):
    cfg, arr, samples, _ = load_data(data)
    validate_arrays(arr)
    require(cfg.get('thresholds_J') == [10000., 100000.] and cfg.get('seq_len') == 10,
            'Only the frozen 10-day high-energy task is supported')
    require(cfg['source_config']['input'] == ['data/6306_all.csv'], 'Expected original CAD XY source')
    require(cfg['source_config']['row_zero'] == 'smallest_y', 'Unexpected row orientation')
    require(cfg['channels'] == ['all_event_count_per_ha','low_energy_J_per_ha','high_energy_J_per_ha'],
            'Unexpected historical microseismic channels')
    require(np.all(np.diff(arr['x_edges']) > 0) and np.all(np.diff(arr['y_edges']) > 0), 'Invalid grid')
    source = read_json(Path(reports).parent/'source.json')
    require(sha(reports) == source['reports_sha256'], 'Report extract changed; re-extract with provenance')
    raw = pd.read_csv(reports, keep_default_na=False, dtype={'date_raw':str})
    clean, audit = clean_reports(raw)
    aux, lineage = build_aux(clean, arr['dates'], arr['x_edges'], arr['y_edges'], lag_days)
    require(np.isfinite(aux).all(), 'Nonfinite auxiliary tensor')
    protocol = dict(version=1, settings=SETTINGS, task='high', source_frame='original CAD XY',
                    dataset_identity=identity(data), core_identity=code_identity(),
                    implementation={n:sha(HERE/n) for n in IMPLEMENTATION},
                    reports_sha256=sha(reports), source_workbook_sha256=source['source_sha256'],
                    lag_days=lag_days, target_day_latest_report='D-2' if lag_days==1 else f'D-{lag_days+1}',
                    origin=ORIGIN.tolist(), clockwise_angle_deg=ANGLE_DEG, width_m=WIDTH_M,
                    auxiliary_channels=AUX_NAMES,
                    geometry='approximate straight face using report chainage; not independently surveyed daily coal wall',
                    temporal_score='max raw grid score; ranking score, not full-domain event probability',
                    sample_policy='all original usable dates retained; report uncertainty encoded by masks',
                    study_status='exploratory follow-up after A/B outcomes were already inspected; no independent test claim',
                    availability='report assumed available by end of following calendar day; actual publication timestamps unknown',
                    no_inputs_from=['PNG year/month boundaries','same-day target report','event outcomes','risk grades','future mining boundaries'])
    return dict(cfg=cfg, arr=arr, samples=samples, aux=aux, clean=clean, lineage=lineage,
                audit=audit, protocol=protocol, source=source)


def write_audit(out, ctx):
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'protocol.json', ctx['protocol'])
    dump(out/'report_audit.json', ctx['audit'])
    dump(out/'source.json', ctx['source'])
    ctx['clean'].to_csv(out/'reports_clean.csv', index=False, encoding='utf-8-sig')
    ctx['lineage'].to_csv(out/'frame_report_lineage.csv', index=False, encoding='utf-8-sig')
    arr, samples = ctx['arr'], ctx['samples']
    rows=[]
    for period in ['A','B']:
        ti, ei=select_period(samples,period)
        require(np.all(ti < ei.min()), 'Nonchronological split')
        for label, ids in [('train',ti),('evaluation',ei)]:
            h=np.unique(np.concatenate([np.arange(i-10,i) for i in ids]))
            rows.append(dict(period=period, partition=label, samples=len(ids),
                positive_days=int(arr['target'][ids,1].any((1,2)).sum()), events=int(arr['event_counts'][ids,1].sum()),
                start=str(arr['dates'][ids[0]]), end=str(arr['dates'][ids[-1]]),
                history_advance_valid=float(ctx['aux'][h,2,0,0].mean()),
                history_position_valid=float(ctx['aux'][h,6,0,0].mean())))
    pd.DataFrame(rows).to_csv(out/'sample_coverage.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(figsize=(9,5))
    for u in [0., 1473.]:
        x,y=to_world(np.array([u,u]),np.array([0.,WIDTH_M]));ax.plot(x,y,'k-',lw=1)
    for v in [0.,WIDTH_M]:
        x,y=to_world(np.array([0.,1473.]),np.array([v,v]));ax.plot(x,y,'k-',lw=1)
    good=ctx['clean'].query('position_valid == 1')
    chosen=np.unique(np.linspace(0,len(good)-1,4).astype(int))
    for j in chosen:
        r=good.iloc[j];x,y=to_world(np.repeat(r.cumulative_m,2),np.array([0.,WIDTH_M]))
        ax.plot(x,y,label=f'{r.date}: {r.cumulative_m:.1f} m')
    ax.set(xlim=(arr['x_edges'][0],arr['x_edges'][-1]),ylim=(arr['y_edges'][0],arr['y_edges'][-1]),
           aspect='equal',xlabel='CAD X (m)',ylabel='CAD Y (m)',title='Geometry audit: approximate face positions on the unchanged grid')
    ax.ticklabel_format(useOffset=False,style='plain');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'geometry_audit.png',dpi=150);plt.close(fig)
    dump(out/'audit_completed.json',dict(status='data_and_geometry_checks_complete',
        note='Geometric consistency checked; exact PNG registration and measured daily coal wall not independently validated'))


def validate_reference(folder, ctx, period, seed):
    """Only reuse the original all-channel final-epoch result on exactly matching dates and labels."""
    folder=Path(folder)
    cfg=read_json(folder/'run_config.json'); tr=read_json(folder/'training_summary.json')
    complete=read_json(folder/'completed.json')
    require(complete.get('action')=='train' and complete.get('period')==period, 'Incomplete original baseline')
    for key,value in dict(SETTINGS,task='high',input_mode='all',period=period,seed=seed,action='train').items():
        require(cfg.get(key)==value, f'Original baseline setting mismatch: {key}')
    for obj in [cfg,tr]:
        require(obj['identity']==ctx['protocol']['dataset_identity'], 'Original baseline dataset mismatch')
        require(obj['code_identity']==ctx['protocol']['core_identity'], 'Original baseline code mismatch')
    ti,ei=select_period(ctx['samples'],period)
    np.testing.assert_array_equal(tr['train_ids'],ti);np.testing.assert_array_equal(tr['eval_ids'],ei)
    np.testing.assert_allclose(tr['scales'],fit_scales(ctx['arr']['inputs'],ti,10),rtol=1e-6)
    log=pd.read_csv(folder/'loss_log.csv')
    np.testing.assert_array_equal(log.epoch,np.arange(1,16))
    require(np.isfinite(log.train_bce).all(),'Invalid baseline loss log')
    with np.load(folder/'evaluation/predictions.npz',allow_pickle=False) as z:
        for key in ['x_edges','y_edges']:
            np.testing.assert_array_equal(z[key],ctx['arr'][key])
        np.testing.assert_array_equal(z['dates'],ctx['arr']['dates'][ei])
        np.testing.assert_array_equal(z['level_names'],['ge1e5'])
        np.testing.assert_array_equal(z['targets'],ctx['arr']['target'][ei,1:2])
        np.testing.assert_array_equal(z['event_counts'],ctx['arr']['event_counts'][ei,1:2])
        scores=z['scores'][:,0].copy()
    require(scores.shape==ctx['arr']['target'][ei,1].shape,'Baseline score shape mismatch')
    require(np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),'Invalid reference scores')
    hashes={n:sha(folder/n) for n in ['run_config.json','training_summary.json','loss_log.csv','completed.json','evaluation/predictions.npz']}
    return scores,hashes


def train_one(folder, ctx, period, seed, mode, device_name):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset,DataLoader
    from model import ConvLSTM
    torch.set_num_threads(SETTINGS['threads'])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate the existing env2; do not replace PyTorch.')
    arr=ctx['arr'];ti,ei=select_period(ctx['samples'],period)
    scales=fit_scales(arr['inputs'],ti,10);adv_scale=scale_advance(ctx['aux'],ti,10)
    xx=sequence_input(arr['inputs'],ctx['aux'],ti,10,scales,adv_scale,mode)
    yy=arr['target'][ti,1:2].astype(np.float32)
    prevalence=arr['target'][ti].mean((0,2,3))
    require(prevalence[1]>0,'No positive training labels')
    model=ConvLSTM(xx.shape[2],16,prevalence,'high').to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loader=DataLoader(TensorDataset(torch.from_numpy(xx),torch.from_numpy(yy)),batch_size=16,shuffle=True,num_workers=0)
    run_cfg=dict(period=period,seed=seed,mode=mode,protocol=ctx['protocol'],
                 train_ids=ti.tolist(),eval_ids=ei.tolist(),micro_scales=scales.tolist(),advance_scale=adv_scale,
                 input_channels=xx.shape[2],parameters=sum(p.numel() for p in model.parameters()))
    folder.mkdir(parents=True,exist_ok=False);dump(folder/'run_config.json',run_cfg)
    logs=[]
    for epoch in range(1,16):
        model.train();total=0.;num=0
        for bx,by in loader:
            bx,by=bx.to(device),by.to(device);opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(bx),by)
            require(bool(torch.isfinite(loss)), 'Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            total+=loss.item()*len(bx);num+=len(bx)
        logs.append(dict(epoch=epoch,train_bce=total/num))
        pd.DataFrame(logs).to_csv(folder/'loss_log.csv',index=False)
        print(period,mode,seed,logs[-1],flush=True)
    torch.save(dict(model=model.state_dict(),**run_cfg),folder/'last_model.pth')
    model.eval();scores=[]
    with torch.no_grad():
        for start in range(0,len(ei),16):
            x=sequence_input(arr['inputs'],ctx['aux'],ei[start:start+16],10,scales,adv_scale,mode)
            scores.append(torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()[:,0])
    scores=np.concatenate(scores)
    np.savez_compressed(folder/'predictions.npz',scores=scores,targets=arr['target'][ei,1],
                        event_counts=arr['event_counts'][ei,1],dates=arr['dates'][ei],x_edges=arr['x_edges'],y_edges=arr['y_edges'])
    dump(folder/'completed.json',dict(status='trained_fixed_final_epoch',epochs=15,
         hashes={n:sha(folder/n) for n in ['run_config.json','loss_log.csv','last_model.pth','predictions.npz']}))
    return scores


def load_completed(folder,ctx,period,seed,mode):
    cfg=read_json(folder/'run_config.json');end=read_json(folder/'completed.json')
    require(cfg['protocol']==ctx['protocol'] and cfg['period']==period and cfg['seed']==seed and cfg['mode']==mode,
            'Resume protocol mismatch; use a NEW session')
    require(end.get('status')=='trained_fixed_final_epoch' and end.get('epochs')==15,'Incomplete run; retain folder and use a NEW session')
    require(all(sha(folder/n)==h for n,h in end['hashes'].items()),'Completed run changed')
    ti,ei=select_period(ctx['samples'],period)
    np.testing.assert_array_equal(cfg['train_ids'],ti);np.testing.assert_array_equal(cfg['eval_ids'],ei)
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['dates'],ctx['arr']['dates'][ei])
        np.testing.assert_array_equal(z['targets'],ctx['arr']['target'][ei,1])
        np.testing.assert_array_equal(z['event_counts'],ctx['arr']['event_counts'][ei,1])
        for k in ['x_edges','y_edges']:np.testing.assert_array_equal(z[k],ctx['arr'][k])
        return z['scores'].copy()


def summarize(out,ctx,all_scores):
    rows=[];daily=[]
    for (period,seed,mode),score in all_scores.items():
        _,ei=select_period(ctx['samples'],period)
        arr=ctx['arr'];y=arr['target'][ei,1];n=arr['event_counts'][ei,1]
        m=metrics(score,y,n,True)
        row=dict(period=period,seed=seed,mode=mode,days=len(ei),events=int(n.sum()),
                 cell_AP=m['cell_average_precision'],daily_AP=daily_ap(score,y),brier=m['brier'])
        for f in [5,10,20]:
            row[f'recall_top{f}']=m[f'top{f}']['event_recall'];row[f'area_top{f}']=m[f'top{f}']['mean_alarm_area']
        rows.append(row)
        for j,i in enumerate(ei):
            daily.append(dict(period=period,seed=seed,mode=mode,date=str(arr['dates'][i]),
                high_events=int(n[j].sum()),day_positive=int(y[j].any()),day_score=float(score[j].max()),
                hit_top5=float((alarm_weights(score[j],.05)*n[j]).sum()),
                hit_top10=float((alarm_weights(score[j],.10)*n[j]).sum())))
    table=pd.DataFrame(rows);table.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(daily).to_csv(out/'daily_scores.csv',index=False,encoding='utf-8-sig')
    columns=['cell_AP','daily_AP','recall_top5','recall_top10','recall_top20']
    grouped=table.groupby(['period','mode'])[columns].agg(['mean','std'])
    grouped.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    delta=[]
    for r in table.itertuples():
        if r.mode=='reference':continue
        ref=table[(table.period==r.period)&(table.seed==r.seed)&(table['mode']=='reference')].iloc[0]
        delta.append(dict(period=r.period,seed=r.seed,mode=r.mode,
                          delta_cell_AP=r.cell_AP-ref.cell_AP,delta_daily_AP=r.daily_AP-ref.daily_AP,
                          delta_recall_top10=r.recall_top10-ref.recall_top10))
    pd.DataFrame(delta).to_csv(out/'paired_differences.csv',index=False)
    text=['# 6306采动辅助特征补充实验','',
          '固定未来一天 E>=1e5 J、原始坐标网格、10天历史、A/B时段、15轮及三个随机种子。',
          'reference复用原三通道模型；production新增日报推进量、生产意见及有效掩码；face进一步增加近似工作面距离和前后位置。',
          '本轮是已查看A/B结果后的探索性补充，不是新的独立测试集。',
          '日报额外滞后1天；预测D日最多使用D-2日报。发布时间尚未逐条核实。',
          '250m巷中间距、固定切眼起点和累计进尺形成近似直线工作面，距离不是实测煤壁精确位置。',
          '所有组保留相同日期、网格和标签。未用未来日报插值；缺失与歧义用掩码表示。',
          '各组因辅助通道数不同参数量略有增加，run_config保留参数量；本轮不是参数量完全匹配试验。',
          '主指标仍为约10%面积覆盖；5%/20%和网格AP补充。日级AP使用当日最大网格评分，不能称全域概率或100%准确率。',
          '未在A/B选择报警阈值；本报告不声称通过日期报警的误报率验证。',
          '三个种子复用同一批事件；均值±标准差反映训练随机性，不是置信区间或显著性检验。',
          '', '```',grouped.to_string(),'```', '',
          '请结合metrics.csv、paired_differences.csv、daily_scores.csv以及sample_coverage.csv报告所有结果，不选择性保留有利种子。']
    (out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit','run'])
    p.add_argument('--data',type=Path,default=PROJECT/'input_6306_levels')
    p.add_argument('--reports',type=Path,default=HERE/'source/reports_raw.csv')
    p.add_argument('--references',type=Path,default=PROJECT/'output_6306_levels')
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--seed42-only',action='store_true')
    a=p.parse_args()
    ctx=prepare(a.data,a.reports)
    seeds=[42] if a.seed42_only else [42,43,44]
    out=a.output or PROJECT/'output_6306_mining_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if (out/'protocol.json').exists():
        require(read_json(out/'protocol.json')==ctx['protocol'],'Session protocol changed; use a NEW output directory')
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError('Nonempty unrelated output; use a new directory')
    out.mkdir(parents=True,exist_ok=True)
    # Validate every reference BEFORE expensive new training.
    scores={};references={}
    for period in ['A','B']:
        for seed in seeds:
            ref=a.references/f'train_{period}_high_all_seed{seed}'
            scores[(period,seed,'reference')],h=validate_reference(ref,ctx,period,seed)
            references[f'{period}_{seed}']=dict(path=str(ref),hashes=h)
    write_audit(out,ctx);dump(out/'references.json',references)
    if a.action=='audit':
        print(f'Audit complete; NO new training: {out}');return
    for period in ['A','B']:
        for seed in seeds:
            for mode in ['production','face']:
                folder=out/f'{period}_{mode}_seed{seed}'
                if folder.exists():
                    result=load_completed(folder,ctx,period,seed,mode)
                else:
                    result=train_one(folder,ctx,period,seed,mode,a.device)
                scores[(period,seed,mode)]=result
    # Ensure reference artifacts were not changed during the run.
    for item in references.values():
        require(all(sha(Path(item['path'])/n)==h for n,h in item['hashes'].items()),'Original reference changed during run')
    summarize(out,ctx,scores)
    dump(out/'completed.json',dict(status='verified_postprocessing_complete',seeds=seeds,
         new_runs=4*len(seeds),reused_runs=2*len(seeds),
         report_hashes={n:sha(out/n) for n in ['metrics.csv','daily_scores.csv','metrics_mean_sd.csv','paired_differences.csv','REPORT.md']},
         coordinate_frame='original CAD XY',test_status='exploratory follow-up'))
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':main()
