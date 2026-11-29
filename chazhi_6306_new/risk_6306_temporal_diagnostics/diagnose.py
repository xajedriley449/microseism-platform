"""Diagnose trained TX/TY/TZ branches without any optimizer or model fitting."""
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score
from probes import HERE,PROJECT,prep,ProbeNet,RotatedNet,cases,intervention,input_audit,activation_probe
import run_rotated as previous
from geometry import alarm_weights


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):prep.dump(p,obj)
def require(ok,msg):
    if not ok:raise ValueError(msg)


def verify(root,hashes):
    for name,h in hashes.items():
        p=Path(root).joinpath(*name.replace('\\','/').split('/'))
        require(prep.sha(p)==h,'Source/artifact changed: '+str(p))


def latest_baseline():
    valid=[]
    for p in (PROJECT/'output_6306_rotated_v1').glob('session_*'):
        if (p/'completed.json').exists() and read(p/'completed.json').get('status')=='rotated_experiment_complete':valid.append(p)
    require(bool(valid),'No completed rotated experiment; pass --baseline explicitly')
    return sorted(valid)[-1]


def scores(cell_logits,day_logits,arr,ids,fraction):
    mask=arr['active_mask'];p=expit(cell_logits);d=expit(day_logits)
    y=arr['target'][ids,1][:,mask];n=arr['event_counts'][ids,1];yd=y.any(1).astype(float)
    require(y.any() and (yd==0).any(),'Diagnostic subset needs positive and negative dates')
    loss=np.logaddexp(0,day_logits)-yd*day_logits
    w=np.stack([alarm_weights(q,arr['cell_area_m2'],fraction) for q in p])
    return dict(days=len(ids),positive_days=int(yd.sum()),high_events=int(n.sum()),
        day_AP=float(average_precision_score(yd,d)),cell_AP=float(average_precision_score(y.ravel(),p[:,mask].ravel())),
        daily_max_AP=float(average_precision_score(yd,p[:,mask].max(1))),
        day_brier=float(np.mean((d-yd)**2)),day_BCE=float(loss.mean()),
        positive_day_BCE=float(loss[yd==1].mean()),negative_day_BCE=float(loss[yd==0].mean()),
        area_top5=float(np.mean((w*arr['cell_area_m2']).sum((1,2)))/arr['cell_area_m2'].sum()),
        recall_top5=float((w*n).sum()/n.sum()))


def predict_cases(model,views,ids,device,case_list,batch_size=16):
    buffers=[([],[]) for _ in case_list];equivalence=0.
    with torch.no_grad():
        for start in range(0,len(ids),batch_size):
            batch_ids=ids[start:start+batch_size]
            x={k:torch.from_numpy(v).to(device) for k,v in prep.original.window(views,batch_ids,'six').items()}
            encoded=model.encode(x)
            if start==0:
                plain=RotatedNet.forward(model,x);exposed=model.decode(encoded)
                for a,b in zip(plain,exposed):
                    require(torch.allclose(a,b,rtol=1e-6,atol=1e-6),'Probe forward differs from original model')
                    equivalence=max(equivalence,float((a-b).abs().max()))
            for j,case in enumerate(case_list):
                cell,day=intervention(model,x,encoded,case,batch_ids)
                buffers[j][0].append(cell[:,0].cpu().numpy());buffers[j][1].append(day.cpu().numpy())
    return [(np.concatenate(a),np.concatenate(b)) for a,b in buffers],equivalence


def inner_plan(ctx):
    samples=ctx['samples'];usable=samples[samples.usable]
    train=usable[usable.target_date<'2022-01-01'].target_index.to_numpy(int)
    val=usable[(usable.target_date>='2022-01-11')&(usable.target_date<'2023-01-01')].target_index.to_numpy(int)
    arr=ctx['arr'];groups={}
    for name,ids in [('inner_train',train),('inner_validation',val)]:
        groups[name]=dict(samples=len(ids),first=str(arr['dates'][ids[0]]) if len(ids) else None,
            last=str(arr['dates'][ids[-1]]) if len(ids) else None,
            positive_days=int(arr['target'][ids,1].any((1,2)).sum()),high_events=int(arr['event_counts'][ids,1].sum()))
    return dict(status='DESIGN ONLY; no inner models trained by this command',cutoff='2022-01-01',
        purge='Validation targets begin 2022-01-11, so their ten-day histories do not overlap inner training target dates.',
        counts=groups,arms=['xyz','xyz_plus_tx','xyz_plus_ty','xyz_plus_tz','six','six_temporal_time_mean'],
        seeds=[42,43,44],epochs=15,primary_metric='inner-validation day_AP',
        secondary_metrics=['cell_AP','day_BCE','day_brier','recall_top5'],
        fit_policy='Train models from scratch; refit Z bounds and all normalization on INNER training histories only; do not reuse A/B-fitted preprocessing.',
        selection_policy='Do not select architecture/epoch using A/B; no claim that a fresh unseen external test exists.',
        temporal_time_mean='Replace normalized TX/TY/TZ histories by each window temporal mean repeated ten times, consistently in training and validation.',
        interpretation='Retraining contrasts estimate incremental utility; frozen interventions below measure dependence of existing models.')


def plot_inputs(out,ctx,views,period,ids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    i=int(ids[len(ids)//2]);x=prep.original.window(views,[i],'six');fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,k in zip(axes.ravel(),['xy','xz','yz','tx','ty','tz']):
        v=x[k][0,-1,0] if k in ['xy','xz','yz'] else x[k][0,0]
        im=ax.imshow(v,origin='lower',aspect='auto',cmap='magma')
        ax.set_title(k.upper()+(' at D-1' if k in ['xy','xz','yz'] else ': D-10 through D-1'))
        ax.set_xlabel(dict(xy='X bin (advance)',xz='X bin (advance)',yz='Y bin (transverse)',tx='X bin',ty='Y bin',tz='Z bin')[k])
        ax.set_ylabel(dict(xy='Y bin',xz='Z bin',yz='Z bin',tx='Historical day index',ty='Historical day index',tz='Historical day index')[k])
        fig.colorbar(im,ax=ax,fraction=.045)
    fig.suptitle(f'{period}: training example, target {ctx["arr"]["dates"][i]}; count channel; view-specific normalization')
    fig.tight_layout();fig.savefig(out/f'input_views_{period}.png',dpi=150);plt.close(fig)


def summarize(out,metrics,activation):
    table=pd.DataFrame(metrics);table.to_csv(out/'interventions.csv',index=False,encoding='utf-8-sig',float_format='%.9g')
    pd.DataFrame(activation).to_csv(out/'branch_activity.csv',index=False,encoding='utf-8-sig',float_format='%.9g')
    keys=['period','seed','subset','condition'];numeric=['day_AP','cell_AP','day_BCE','day_brier','recall_top5',
        'delta_day_AP','delta_cell_AP','delta_day_BCE','delta_day_brier','delta_recall_top5','mean_abs_day_logit_change','mean_abs_cell_logit_change']
    # Average permutation repeats WITHIN each checkpoint before summarizing seeds.
    per_seed=table.groupby(keys)[numeric].mean();per_seed.to_csv(out/'per_seed_effects.csv',encoding='utf-8-sig',float_format='%.9g')
    summary=per_seed.reset_index().groupby(['period','subset','condition'])[numeric].agg(['mean','std'])
    summary.to_csv(out/'effects_mean_sd.csv',encoding='utf-8-sig',float_format='%.9g')
    baseline=table.query('condition=="baseline"')[['period','seed','subset','day_AP','cell_AP','day_BCE','day_brier']]
    baseline.to_csv(out/'baseline_train_eval.csv',index=False)
    lines=['# 时序投影分支诊断','',
        '本命令只读取冻结模型并推理/计算梯度，没有优化器、参数更新或新训练。',
        'train_in_sample 为模型训练集上的拟合表现，不是独立验证。eval_previously_seen 为已经查看过的 A/B 评估集，仅作失效分析，不用于筛选新模型。',
        'delta = 干预后 - 原模型；AP/覆盖率的负值表示干预后变差，BCE/Brier 的正值表示干预后变差。',
        'input_zero 保留编码器偏置响应，feature_zero 直接关闭编码后的分支输出；二者不能互相替代。关闭分支也不等同于重新训练 XYZ 模型。',
        'reverse/shuffle 只在原有十天历史内部操作，不取未来事件。只扰动时序投影会破坏其与空间序列的对齐；all_views 对照同步扰动六个视图，用于区分顺序与跨视图对齐敏感性。',
        'time_mean 在归一化值上取历史均值并重复，消除窗口内时间变化。它也改变输入分布，不能直接等同于实际部署策略。',
        '单分支和联合干预一起报告：相关视图可以相互替代，因此单分支低敏感性不能证明该物理变量无用。',
        'branch_activity 记录编码输出、饱和比例和输出梯度；非零梯度说明存在局部依赖，不等于具有预测收益或物理因果作用。',
        '三次置乱先在同一 checkpoint 内平均，再统计三个种子的均值和标准差；不是新增独立矿震事件。',
        'internal_validation_plan.json 只是固定的训练期内部对照设计，本命令未训练这些模型。',
        '', '## 原模型训练集/既有评估集表现','```',baseline.to_string(index=False),'```','',
        '## 读取顺序','先看 input_audit.json 与 baseline_reproduction.json，再看 branch_activity.csv、per_seed_effects.csv 和 effects_mean_sd.csv。',
        '1. 输入/激活/梯度近零且干预输出不变：检查分支未有效使用或饱和。',
        '2. 干预使训练表现下降，既有评估不下降或改善：提示训练关联未泛化，仍需内部重训练对照确认。',
        '3. 反转/置乱影响很小但置零影响大：模型可能主要利用强度或空间边际，而非历史顺序。',
        '4. 只扰动时序投影与全视图同步扰动差异大：检查跨视图一致性，不把差异全部归因于时间顺序。',
        '这些是解释线索；不能将某一次 AP 的升降自动解释为因果结论。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--data',type=Path,default=PROJECT/'input_6306_levels')
    p.add_argument('--source',type=Path,default=PROJECT/'input_6306_daily_xy')
    p.add_argument('--raw',type=Path,default=PROJECT/'data/6306_all.csv')
    p.add_argument('--rotated',type=Path,default=PROJECT/'data/6306_xyzet_rotated.csv')
    p.add_argument('--reports',type=Path,default=PROJECT/'risk_6306_mining/source/reports_raw.csv')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--shuffle-repeats',type=int,default=3)
    a=p.parse_args();require(a.shuffle_repeats>=1,'At least one shuffle repeat required')
    torch.set_num_threads(4);torch.manual_seed(6306);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device(a.device)
    require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; use original env2 or explicitly --device cpu')
    base=a.baseline or latest_baseline();end=read(base/'completed.json');protocol=read(base/'protocol.json')
    require(end['status']=='rotated_experiment_complete' and end['total_model_runs']==6*len(protocol['seeds']),'Incomplete source experiment')
    verify(base,end['hashes']);prepared=read(base/'prepared_completed.json');verify(base,prepared['hashes'])
    verify(PROJECT/'risk_6306_rotated',protocol['implementation']);verify(PROJECT,protocol['dependencies'])
    ctx,events,matched,grid,mass,identity=prep.prepare(a.data,a.source,a.rotated,a.raw,a.reports)
    require(identity==protocol['identity'],'Rebuilt data identity differs from trained model')
    case_list=cases(a.shuffle_repeats);out=a.output or PROJECT/'output_6306_temporal_diagnostics_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    require(not out.exists(),'Use a fresh diagnostic output; existing results are preserved')
    out.mkdir(parents=True)
    code={n:prep.sha(HERE/n) for n in ['probes.py','diagnose.py']}
    dump(out/'protocol.json',dict(baseline=str(base.resolve()),baseline_protocol_sha256=prep.sha(base/'protocol.json'),
        source_completed_sha256=prep.sha(base/'completed.json'),implementation=code,cases=case_list,
        device=str(device),training_executed=False,parameter_updates=0,seeds=protocol['seeds'],
        interpretation='Frozen-model dependence; previously seen evaluation; not new model selection or causal feature attribution'))
    dump(out/'internal_validation_plan.json',inner_plan(ctx))
    metrics=[];activity=[];reproduction=[];input_checks={};state_checks=[];positive_rows=[]
    for period in ['A','B']:
        views,audit=prep.build_views(ctx,events,mass,period)
        require(audit==protocol['view_audits'][period],'Preprocessing does not reproduce original fitting')
        input_checks[period]=input_audit(views,audit,ctx['arr'])
        ti,ei=prep.old.select_period(ctx['samples'],period);plot_inputs(out,ctx,views,period,ti)
        for seed in protocol['seeds']:
            folder=base/f'{period}_six_seed{seed}';ref_cell,ref_day,cfg=previous.load_run(folder,ctx,period,seed,'six',protocol)
            model=ProbeNet(cfg['train_cell_prevalence'],cfg['train_day_prevalence'],ctx['arr']['cell_area_m2']).to(device)
            checkpoint=torch.load(folder/'last_model.pth',map_location=device,weights_only=True)
            require(checkpoint['config']==cfg,'Checkpoint configuration mismatch')
            model.load_state_dict(checkpoint['model'],strict=True);model.eval()
            before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            selected=ti[np.linspace(0,len(ti)-1,min(64,len(ti)),dtype=int)]
            for r in activation_probe(model,views,selected,device):activity.append(dict(period=period,seed=seed,subset='training_evenly_spaced',samples=len(selected),**r))
            for subset,ids in [('train_in_sample',ti),('eval_previously_seen',ei)]:
                print(f'Diagnosing {period} seed={seed} {subset}: {len(ids)} days, {len(case_list)} conditions; no training',flush=True)
                pred,equiv=predict_cases(model,views,ids,device,case_list)
                bc,bd=pred[0];base_metric=scores(bc,bd,ctx['arr'],ids,identity['grid_audit']['area_budget_fractions']['5'])
                if subset=='eval_previously_seen':
                    c=expit(bc)*ctx['arr']['active_mask'];d=expit(bd)
                    np.testing.assert_allclose(c,ref_cell,rtol=2e-4,atol=2e-7,err_msg='Cannot reproduce saved spatial predictions')
                    np.testing.assert_allclose(d,ref_day,rtol=2e-4,atol=2e-7,err_msg='Cannot reproduce saved daily predictions')
                    reproduction.append(dict(period=period,seed=seed,probe_forward_max_logit_error=equiv,
                        stored_cell_max_probability_error=float(np.abs(c-ref_cell).max()),stored_day_max_probability_error=float(np.abs(d-ref_day).max())))
                mask=ctx['arr']['active_mask']
                for case,(cell,day) in zip(case_list,pred):
                    stat=scores(cell,day,ctx['arr'],ids,identity['grid_audit']['area_budget_fractions']['5'])
                    row=dict(period=period,seed=seed,subset=subset,condition=case['name'],repeat=case['repeat'],**stat)
                    for k in ['day_AP','cell_AP','day_BCE','day_brier','recall_top5']:row['delta_'+k]=stat[k]-base_metric[k]
                    row.update(mean_abs_day_logit_change=float(np.abs(day-bd).mean()),
                        mean_abs_cell_logit_change=float(np.abs(cell[:,mask]-bc[:,mask]).mean()),
                        max_abs_day_probability_change=float(np.abs(expit(day)-expit(bd)).max()))
                    metrics.append(row)
                    if subset=='eval_previously_seen':
                        yd=ctx['arr']['target'][ids,1].any((1,2));prob=expit(day)
                        for j in np.flatnonzero(yd):positive_rows.append(dict(period=period,seed=seed,
                            condition=case['name'],repeat=case['repeat'],date=str(ctx['arr']['dates'][ids[j]]),
                            day_probability=float(prob[j]),rank_best=int((prob>prob[j]).sum())+1,
                            rank_worst=int((prob>=prob[j]).sum())))
                del pred
            require(all(torch.equal(before[k],v.detach().cpu()) for k,v in model.state_dict().items()),'Frozen model was modified')
            state_checks.append(dict(period=period,seed=seed,all_weights_and_buffers_unchanged=True))
            del model
    verify(base,end['hashes']);verify(base,prepared['hashes']);verify(PROJECT,protocol['dependencies']);verify(HERE,code)
    verify(PROJECT/'risk_6306_rotated',protocol['implementation'])
    require(prep.sha(a.rotated)==identity['rotated_csv_sha256'],'Input changed during diagnosis')
    require(prep.sha(a.raw)==identity['raw_catalog_sha256'],'Raw source changed during diagnosis')
    require(prep.sha(a.source/'summary.json')==identity['summary_sha256'],'Cleaning summary changed during diagnosis')
    verify(a.data,identity['original_dataset']);verify(a.source,identity['clean_source_hashes'])
    for period in ['A','B']:
        for seed in protocol['seeds']:
            folder=base/f'{period}_six_seed{seed}';verify(folder,read(folder/'completed.json')['hashes'])
    dump(out/'input_audit.json',input_checks);dump(out/'baseline_reproduction.json',reproduction);dump(out/'frozen_state_checks.json',state_checks)
    pd.DataFrame(positive_rows).to_csv(out/'positive_day_ranks.csv',index=False,encoding='utf-8-sig',float_format='%.9g')
    summarize(out,metrics,activity)
    files=[p for p in out.rglob('*') if p.is_file()]
    dump(out/'completed.json',dict(status='temporal_branch_diagnostics_complete',training_executed=False,parameter_updates=0,
        frozen_models=2*len(protocol['seeds']),conditions_per_subset=len(case_list),metric_rows=len(metrics),
        hashes={str(p.relative_to(out)):prep.sha(p) for p in files}))
    print('Temporal diagnostics complete; no model training:',out,flush=True)


if __name__=='__main__':main()
