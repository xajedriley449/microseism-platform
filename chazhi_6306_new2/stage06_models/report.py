"""不依据测试成绩挑选模型；统一导出表、图与可回传的小结果包。"""
from pathlib import Path
import html,json,zipfile
import numpy as np
import pandas as pd
from common import load_json,atomic_json

def choose_by_validation(run,cfg,identity):
    rows=[]
    for kind in cfg['models']:
        for seed in cfg['seeds']:
            p=Path(run)/f'{kind}_seed{seed}'/'completed.json'
            if not p.exists():raise RuntimeError('必须完成所有预定模型/种子后才能按验证集选择')
            r=load_json(p)
            if r['identity']!=identity:raise ValueError('模型身份不符')
            rows.append(r)
    t=pd.DataFrame(rows);mean=t.groupby('model').best_validation_loss.mean().sort_values()
    result={'criterion':'各预定种子的平均验证损失，越小越好；不使用测试集选择',
      'selected_model':str(mean.index[0]),'validation_mean':{k:float(v) for k,v in mean.items()},'identity':identity}
    p=Path(run)/'selection_validation_only.json'
    if p.exists() and load_json(p)!=result:raise ValueError('已有选择记录与当前完成模型不符')
    atomic_json(p,result);t.to_csv(Path(run)/'training_summary.csv',index=False,encoding='utf-8-sig')
    return result

def feedback_zip(run):
    run=Path(run);dst=run.parent/(run.name+'_feedback.zip')
    allowed={'.json','.csv','.md','.html','.png','.txt','.log'}
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p.suffix in allowed and p.stat().st_size<25*2**20:
                if 'forecasts' in p.relative_to(run).parts:continue
                z.write(p,Path(run.name)/p.relative_to(run))
    return dst

def make_report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run=Path(run);protocol=load_json(run/'protocol.json');cfg=protocol['config'];smoke=protocol['smoke']
    audit=load_json(run/'audit/data_audit.json');allrows=[]
    for p in sorted(run.glob('*/test/metrics.json'))+sorted(run.glob('baselines/*/metrics.json')):allrows.extend(load_json(p))
    title='流程小样本测试：不能作为模型性能结论' if smoke else '6306 A/B/C 次日分能级三维计数预测'
    intro=[title,'',f"输入：过去{cfg['history_days']}天；输出：次日4个互斥能级的三维期望计数。辅助变量：{cfg['auxiliary']}。",
      '本轮保留微震的三维位置；未预测日内发生时段。分能级能量是输入，输出不是能量回归。',
      '研究域是6306及邻近区域的固定观测外框，不能称为已核实的6306工程因果影响范围。',
      f"目录共{audit['events_all']}条，域内{audit['events_inside']}条，域外{audit['outside_events']}条；域外清单单独保留。",
      f"监测有效日证据：{audit['monitoring_verified_days']}日。默认将目录计数作为代理标签，有记录也不证明全天监测完整。",
      '无记录日仍保留unknown状态；record_present_days仅为条件子集敏感性分析，不能代替全期评价。','']
    if (run/'selection_validation_only.json').exists():
        s=load_json(run/'selection_validation_only.json');intro.append(f"按验证损失选定编码器：{s['selected_model']}（仅代表当前预设配置的验证选择，不由测试结果决定）。")
    tables=[];images=[]
    split=pd.DataFrame([dict(split=k,**v) for k,v in audit['splits'].items()]);tables.append(('时间划分',split))
    train_path=run/'training_summary.csv'
    if train_path.exists():
        tr=pd.read_csv(train_path);cols=['model','seed','parameters','best_epoch','best_validation_loss','training_seconds_excluding_validation','peak_cuda_allocated_mb'];tables.append(('训练记录',tr[cols]))
    if allrows:
        t=pd.DataFrame(allrows);t.to_csv(run/'comparison_all_seeds.csv',index=False,encoding='utf-8-sig')
        value=['grid_AP','day_AP','day_Brier','count_MAE','poisson_deviance_half_per_day']+[f'coverage_{b:g}' for b in cfg['coverage_budgets']]
        grouped=t.groupby(['model','subset','band'],sort=False)
        summary=grouped[value].agg(['mean','std']).reset_index();summary.columns=['_'.join(x).strip('_') for x in summary.columns]
        summary.to_csv(run/'comparison_mean_std.csv',index=False,encoding='utf-8-sig')
        h=t[(t.band==3)&(t.subset=='all_catalog_days')]
        cols=['model','seed','days','events','positive_days','grid_AP','day_AP']+[f'coverage_{b:g}' for b in cfg['coverage_budgets']]
        tables.append(('高能级 E≥10^5 J：逐种子结果',h[cols]));tables.append(('所有能级：均值及种子间标准差',summary))
        fig,axes=plt.subplots(1,2,figsize=(11,4.3))
        for ax,key,label in zip(axes,['grid_AP','coverage_0.05'],['Grid average precision','Event coverage at 5% volume']):
            if key not in h:ax.axis('off');continue
            stat=h.groupby('model',sort=False)[key].agg(['mean','std']);x=np.arange(len(stat))
            ax.bar(x,stat['mean'].fillna(0),color='#42768e');ax.errorbar(x,stat['mean'].fillna(0),yerr=stat['std'].fillna(0),fmt='none',ecolor='#222222',capsize=3)
            ax.set_xticks(x,stat.index,rotation=25,ha='right');ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
            if not h[key].notna().any():ax.text(.5,.5,'No positive events: undefined',transform=ax.transAxes,ha='center')
        fig.suptitle('SMOKE TEST ONLY' if smoke else 'High-energy band: mean and seed variation');fig.tight_layout();fig.savefig(run/'high_energy_comparison.png',dpi=160);plt.close(fig);images.append('high_energy_comparison.png')
    curves=list(run.glob('*/training_history.csv'))
    if curves:
        fig,ax=plt.subplots(figsize=(8,4))
        for p in curves:
            t=pd.read_csv(p);ax.plot(t.epoch,t.validation_loss,marker='.',label=p.parent.name)
        ax.set(xlabel='Epoch',ylabel='Validation objective');ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(run/'validation_curves.png',dpi=160);plt.close(fig);images.append('validation_curves.png')
    # 同一天比较各模型；日期按最早高能日预先固定，不择优挑图。
    casefiles=sorted(run.glob('*/test/case_*.npz'))
    if casefiles:
        name=min(p.name for p in casefiles);files=[p for p in casefiles if p.name==name and p.parent.parent.name.endswith(f"seed{cfg['seeds'][0]}" )]
        if files:
            fig,axes=plt.subplots(1,len(files)+1,figsize=(4*(len(files)+1),4),squeeze=False);extent=[audit['domain']['min_xyz_m'][0],audit['domain']['max_xyz_m'][0],audit['domain']['min_xyz_m'][1],audit['domain']['max_xyz_m'][1]]
            truth=None;vmax=0.
            for p in files:
                with np.load(p) as z:vmax=max(vmax,float(z['prediction'][3].sum(0).max()))
            vmax=max(vmax,1e-12)
            for ax,p in zip(axes[0],files):
                with np.load(p) as z:lam=z['prediction'][3].sum(0);truth=z['target'][3].sum(0)
                im=ax.imshow(lam,origin='lower',extent=extent,aspect='auto',cmap='magma',vmin=0,vmax=vmax);ax.set_title(p.parent.parent.name);fig.colorbar(im,ax=ax,shrink=.7)
                ys,xs=np.nonzero(truth);dx=audit['domain']['cell_xyz_m'][0];dy=audit['domain']['cell_xyz_m'][1]
                ax.scatter(extent[0]+(xs+.5)*dx,extent[2]+(ys+.5)*dy,s=35,facecolors='none',edgecolors='cyan');ax.set_xlabel('u (m)');ax.set_ylabel('v (m)')
            ax=axes[0,-1];im=ax.imshow(truth,origin='lower',extent=extent,aspect='auto',cmap='Blues');ax.set_title('Observed count / XY');fig.colorbar(im,ax=ax,shrink=.7)
            fig.suptitle(('SMOKE / ' if smoke else '')+name[5:-4]+' / high-energy XY projections');fig.tight_layout();fig.savefig(run/'first_high_energy_case.png',dpi=150);plt.close(fig);images.append('first_high_energy_case.png')
    notes=['A为8通道固定网格，B为逐事件编码后聚合到共享隐网格，C结合二者；B不是完全无网格的点过程模型。',
      '所有模型共享时间窗、目标、三维输出头、三空间投影损失、划分与评价；参数量并不相同，应联合参数量和耗时比较。',
      '投影计数直接由三维共同场求和得到；本轮仅XY/XZ/YZ，没有声称实现日内TXYZ六视角。',
      '空间覆盖按每日固定体积预算计算；同分采用期望覆盖，避免坐标排序造成虚假高覆盖。高能事件总数见表。',
      '种子间标准差不是地震样本不确定性的置信区间；小样本高能结果不宜只看一个百分数。',
      '静态历史与最近7日历史是无需训练的参照，不额外增加神经网络实验组。',
      '耗时包含当前实现的数据准备和实际执行开销；训练记录不含验证，推理耗时含批次数据构造与输出拷贝。',
      '静态地质仍受Z基准与钻孔假设限制；默认不启用，不将软岩或既有高能事件位置设为绝对禁区。']
    content=['# '+title,'',*intro]
    for title_,table in tables:content+=['## '+title_,'','```text',table.to_string(index=False,na_rep='NA',float_format=lambda x:f'{x:.6g}'),'```','']
    content+=['## 解读边界','',*['- '+x for x in notes]]
    (run/'report.md').write_text('\n'.join(content),encoding='utf-8')
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>6306 A/B/C</title><style>body{max-width:1250px;margin:32px auto;padding:0 20px;font:16px/1.65 system-ui;color:#1c2b36}h1{font-size:27px}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf2f5}section{overflow:auto;margin:30px 0}img{max-width:100%}.notice{background:#eef5fa;padding:18px;border-left:4px solid #42768e}</style>',f'<h1>{html.escape(title)}</h1><div class="notice">']
    parts += ['<p>'+html.escape(x)+'</p>' for x in intro if x];parts+=['</div>']
    for title_,table in tables:parts+=['<section><h2>'+html.escape(title_)+'</h2>',table.to_html(index=False,border=0,na_rep='NA',float_format=lambda x:f'{x:.6g}'),'</section>']
    parts += ['<img src="'+p+'" alt="'+p+'">' for p in images]
    parts+=['<h2>解读边界</h2><ul>']+['<li>'+html.escape(x)+'</li>' for x in notes]+['</ul></html>']
    (run/'report.html').write_text('\n'.join(parts),encoding='utf-8');return feedback_zip(run)
