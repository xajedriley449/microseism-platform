"""Neutral reports, matched-scale skill, paired calendar-block intervals."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from ._engine._compat.adapter import dump, read, sha
from ._engine._compat.metrics import paired_block_interval
from ._engine._compat._frozen.common import table, require, completed, finish
from .evaluation import summarize
from .scales import SCALES

PAIR_METRICS=('poisson_nll_per_day','joint_conditional_nll','time_conditional_nll',
              'xyz_conditional_nll','time_given_xyz_conditional_nll','txyz_coverage_0.05',
              'joint_information_gain_bits')


def paired_outputs(metrics, daily, folder, repeats=2000):
    raw=metrics[metrics.method=='learned'];keys=['period','seed','scale']
    a=raw[raw.model=='fine'];b=raw[raw.model=='multiscale']
    if a.empty or b.empty:return
    pair=a.merge(b,on=keys,suffixes=('_fine','_multiscale'),validate='one_to_one')
    require(len(pair)==len(a)==len(b),'Incomplete paired metric rows')
    rows=[]
    for p in pair.to_dict('records'):
        r={k:p[k] for k in keys};r['events']=p['events_fine']
        require(p['events_fine']==p['events_multiscale'],'Paired event denominators differ')
        for metric in PAIR_METRICS:r['delta_'+metric]=p[metric+'_multiscale']-p[metric+'_fine']
        rows.append(r)
    table(folder,'paired_deltas',rows)
    d=daily[daily.method=='learned'];keys=['period','seed','scale','date','target_index']
    x=d[d.model=='fine'].merge(d[d.model=='multiscale'],on=keys,suffixes=('_fine','_multiscale'),validate='one_to_one')
    require(len(x)==len(d[d.model=='fine'])==len(d[d.model=='multiscale']),'Unpaired daily rows')
    np.testing.assert_array_equal(x.events_fine,x.events_multiscale)
    intervals=[]
    for (period,scale),group in x.groupby(['period','scale']):
        # Average repeated seed predictions at each date BEFORE bootstrapping.
        # Seeds never multiply the number of independent events/days.
        for score in ('joint_nll_sum','time_nll_sum','time_given_xyz_nll_sum','xyz_nll_sum','poisson_nll'):
            temp=group[['date','events_fine']].copy()
            temp['difference']=group[score+'_multiscale']-group[score+'_fine']
            avg=temp.groupby('date',sort=True).mean(numeric_only=True).reset_index()
            denom=np.ones(len(avg)) if score=='poisson_nll' else avg.events_fine.to_numpy()
            for block in (7,14,28):
                interval=paired_block_interval(avg.date,avg.difference,denom,block_days=block,repeats=repeats)
                intervals.append(dict(period=period,scale=scale,score=score,**interval,
                    resampling='paired calendar blocks after averaging seed losses; exploratory; no multiplicity correction',
                    unique_events=int(avg.events_fine.sum()),unique_days=len(avg)))
    table(folder,'paired_block_intervals',intervals)


def figures(metrics, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(folder)/'figures';root.mkdir(exist_ok=True)
    f=metrics[metrics.method=='learned']
    if f.empty:return
    for (period,model),g in f.groupby(['period','model']):
        matrix=g.groupby(['time_hours','space_level']).joint_information_gain_bits.mean().unstack().reindex(index=[6,12,24],columns=[0,1,2])
        values=matrix.to_numpy();limit=max(.01,float(np.nanmax(np.abs(values)))) if np.isfinite(values).any() else 1.
        fig,ax=plt.subplots(figsize=(6.2,4.6))
        im=ax.imshow(values,cmap='RdBu',vmin=-limit,vmax=limit)
        ax.set(xticks=range(3),xticklabels=['S0 (1,1,1)','S1 (1,2,2)','S2 (2,4,4)'],
            yticks=range(3),yticklabels=['6 h','12 h','24 h'],xlabel='Spatial factors (Z,Y,X)',ylabel='Time resolution',
            title=f'{period} / {model}\nJoint information gain over train prior (bits/event)')
        for iy in range(3):
            for ix in range(3):ax.text(ix,iy,f'{values[iy,ix]:.3f}',ha='center',va='center',fontsize=10)
        fig.colorbar(im,ax=ax,label='Positive: better than same-scale baseline')
        fig.tight_layout();fig.savefig(root/f'{period}_{model}_skill.png',dpi=180);plt.close(fig)
    for period,g in f.groupby('period'):
        fig,ax=plt.subplots(figsize=(6.6,4.5))
        for model,h in g[(g.space_level==0)&(g.time_hours<24)].groupby('model'):
            z=h.groupby('time_hours').time_information_gain_bits.agg(['mean','std'])
            ax.errorbar(z.index,z['mean'],yerr=z['std'].fillna(0),marker='o',capsize=3,label=model)
        ax.axhline(0,color='black',lw=.8);ax.set(xticks=[6,12],xlabel='Time resolution (h)',
            ylabel='Time information gain (bits/event)',title=f'{period}: mean +/- SD across seeds; not independent events')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/f'{period}_time_skill.png',dpi=180);plt.close(fig)


def aggregate(folder, repeats=2000):
    folder=Path(folder);tasks=sorted((folder/'tasks').glob('*'))
    require(bool(tasks),'No evaluated tasks')
    for task in tasks:require(completed(task),'Incomplete task: '+str(task))
    daily=pd.concat([pd.read_csv(t/'daily.csv') for t in tasks],ignore_index=True)
    expected=[(p,s) for p in ('A','B') for s in (42,43,44)]
    pairs=sorted(set(zip(daily.period,daily.seed)))
    # Smoke fixtures deliberately use fewer tasks and are explicitly labeled.
    root_spec=read(folder.parent/'protocol.json')
    if not root_spec.get('synthetic',False):require(pairs==expected,'Expected A/B and seeds 42/43/44')
    metrics=summarize(daily)
    table(folder,'daily',daily);table(folder,'metrics',metrics)
    event_frames=[];catalogues=[];coherence=[]
    for t in tasks:
        for filename,dest in [('event_details.csv',event_frames),('catalogue_events.csv',catalogues),('coherence.csv',coherence)]:
            try:dest.append(pd.read_csv(t/filename))
            except pd.errors.EmptyDataError:pass
    table(folder,'event_details',pd.concat(event_frames,ignore_index=True) if event_frames else [])
    table(folder,'time_probabilities',pd.concat([pd.read_csv(t/'time_probabilities.csv') for t in tasks],ignore_index=True))
    cat=pd.concat(catalogues,ignore_index=True).drop_duplicates('event_id') if catalogues else pd.DataFrame()
    table(folder,'unique_events',cat)
    if coherence:table(folder,'coherence',pd.concat(coherence,ignore_index=True))
    numeric=metrics.select_dtypes('number').columns.difference(['seed','time_hours','space_level','days','events'])
    mean_sd=metrics.groupby(['period','model','method','scale'])[list(numeric)].agg(['mean','std']).reset_index()
    mean_sd.columns=['_'.join(str(x) for x in c if x) if isinstance(c,tuple) else c for c in mean_sd.columns]
    table(folder,'metrics_mean_sd',mean_sd)
    paired_outputs(metrics,daily,folder,repeats)
    figures(metrics,folder)
    lines=['# 多分辨率评价报告','',
        '本报告为预先查看过 A/B 数据后的探索性研究；没有使用 A/B 挑选尺度、权重或训练轮数。',
        f'本阶段包含 {len(pairs)} 个时期—种子组合；独立目录事件共 {len(cat)} 个，不能乘以随机种子数。','',
        '## 阅读顺序','',
        '1. metrics.csv：先看 joint_information_gain_bits 与 poisson_nll_gain_per_day，再看日内时间和覆盖率。',
        '2. paired_deltas.csv（训练阶段）：multiscale 减 fine；NLL 的负值为改善，覆盖率的正值为改善。',
        '3. paired_block_intervals.csv：先按日期平均种子损失，再按 7/14/28 天块重采样；事件很少，区间仅作描述。',
        '4. figures：信息增益热图、日内时间信息增益曲线。误差条为种子间标准差。',
        '5. tasks/*/cases：固定 seed42，保留所有高能事件日期的预测—实况对照；XY 图对 Z/T 求和。',
        '6. time_probabilities.csv：每个模型每天各时段的条件概率，便于识别是否长期固定选择同一时段。','',
        '## 固定解释规则','',
        '- 所有目标仍覆盖未来同一天；6/12/24 小时是分辨率，不是三个预测范围。',
        '- 24 小时只有一个时间格，时间定位 NLL=0、Top1=1 是平凡结果，不能称为时间预测改善。',
        '- 不跨尺度比较原始定位 NLL、网格 AP 或命中率。信息增益始终相对同一尺度的训练期先验。',
        '- 物理预算使用体积×时间。分数相同的格子均分预算，边界格按实际有效面积计量。',
        '- 部分格子选择表示随机化选择的期望覆盖率；并不表示掌握格内事件精确位置。',
        '- day_ap 只评价哪些日期更可能有事件，不评价日内发生时间。',
        '- fixed_time 保留预测空间分布并使用训练期时间先验；independent_time 保留时间/空间边缘但去除二者依赖。',
        '- 每个尺度的粗目标来自同一批事件，不能作为新增独立样本。',
        '- 两个新训练组都由共同场聚合而严格一致；本对照检验共同监督的作用，不单独识别一致性的因果增益。',
        '- 空间 Z 是目录坐标；分辨率细于定位误差时的工程解释需要另行证据。','',
        '## 输出说明','',
        '完整定义见脚本目录 METRICS.md；运行身份、输入哈希、尺度边界见根目录 protocol.json、audit.json、scale_geometry_*.json。',
        '所有结论应同时检查 A/B、各随机种子、空间与时间分解。程序不会自动写“显著提升”或选择最佳尺度。','']
    (folder/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    dump(folder/'summary.json',dict(unique_events=len(cat),tasks=len(pairs),metric_rows=len(metrics),daily_rows=len(daily),
        scales=len(SCALES),status='exploratory',synthetic=bool(root_spec.get('synthetic',False))))


def archive(out, phases=None):
    out=Path(out);phases=phases or [p for p in ('frozen','training') if (out/p/'REPORT.md').exists()]
    require(phases,'No reports to package')
    names=[]
    for name in ('protocol.json','audit.json','runtime.json','scale_geometry_A.json','scale_geometry_B.json',
                 'normalizers_A.json','normalizers_B.json','input_audit_A.json','input_audit_B.json'):
        if (out/name).is_file():names.append(out/name)
    for phase in phases:
        for path in (out/phase).rglob('*'):
            if path.is_file() and path.suffix in ('.csv','.json','.md','.png') and 'readable_parts' not in path.parts:
                names.append(path)
    # Keep training recipes and logs, omit large weights, full fields and epoch states.
    if 'training' in phases:
        for model in (out/'models').glob('*'):
            for name in ('run_config.json','loss_log.csv'):
                if (model/name).is_file():names.append(model/name)
    manifest={p.relative_to(out).as_posix():sha(p) for p in sorted(set(names))}
    name='multiscale_results.zip' if 'training' in phases else 'multiscale_frozen_results.zip'
    pending=out/(name+'.pending')
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_DEFLATED) as z:
        for rel in manifest:z.write(out/rel,rel)
        z.writestr('RESULT_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    pending.replace(out/name)
    return out/name
