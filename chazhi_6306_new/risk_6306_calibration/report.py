"""Rebuildable CSV/HTML report, paired calendar-block intervals and portable results."""
from pathlib import Path
import html
import zipfile
import numpy as np
import pandas as pd
from ._base.utils import table,dump,sha,read_json
from ._base.metrics import moving_blocks
from .evaluation import summarize

def paired_intervals(day,repeats=2000):
    rows=[]; methods=list(day.method.unique());pairs=[];index_cache={}
    for method in methods:
        variants=set(day.loc[day.method.eq(method),'variant'])
        pairs.append((method,'calibrated',method,'raw','total_postprocessing_effect'))
        if 'projected' in variants:
            pairs.extend([(method,'projected',method,'raw','projection_effect'),
                          (method,'calibrated',method,'projected','calibration_after_projection')])
        if method not in ('count_fixed','uniform','static','recent10'):
            for variant in ('raw','calibrated'):
                pairs.append((method,variant,'count_fixed',variant,'vs_count_single_task'))
    specs=[('energy_daily_abs_error_J',None),('energy_voxel_deviance',None),('energy_block2_deviance',None),
           ('energy_block4_deviance',None),('count_daily_abs_error',None),('grade_day_NLL',None),
           ('high_day_Brier',None),('high_spatial_NLL_sum','high_events'),('high_events_count_rank_0.01','high_events')]
    for lm,lv,rm,rv,kind in pairs:
        left=day[day.method.eq(lm)&day.variant.eq(lv)];right=day[day.method.eq(rm)&day.variant.eq(rv)]
        # Average matched training seeds within each date, not treating seed copies as independent days.
        common=sorted(set(left.seed)&set(right.seed))
        if not common:continue
        for metric,denom in specs:
            if metric not in day:continue
            cols=[metric]+([denom] if denom else [])
            l=left[left.seed.isin(common)].groupby(['period','date'])[cols].mean()
            r=right[right.seed.isin(common)].groupby(['period','date'])[cols].mean()
            x=l.join(r,lsuffix='_l',rsuffix='_r',how='inner')
            if not len(x) or x.isna().any().any():continue
            for period in ('A','B','AB'):
                a=x if period=='AB' else x[x.index.get_level_values(0)==period]
                if not len(a):continue
                numerator=(a[metric+'_l']-a[metric+'_r']).to_numpy()
                denominator=a[denom+'_l'].to_numpy() if denom else np.ones(len(a))
                estimate=numerator.sum()/denominator.sum() if denominator.sum()>0 else np.nan
                for block in (7,14,28):
                    partitions=[np.flatnonzero(a.index.get_level_values(0)==p) for p in ('A','B')]
                    cache_key=(tuple(map(len,partitions)),block,repeats)
                    if cache_key not in index_cache:
                        rng=np.random.default_rng(6306+block)
                        index_cache[cache_key]=np.stack([np.concatenate([part[moving_blocks(len(part),rng,block)]
                            for part in partitions if len(part)]) for _ in range(repeats)])
                    ids=index_cache[cache_key];den=denominator[ids].sum(1)
                    draws=(numerator[ids].sum(1)[den>0]/den[den>0]).tolist()
                    low,high=np.quantile(draws,[.025,.975]) if draws else (np.nan,np.nan)
                    rows.append(dict(left_method=lm,left_variant=lv,right_method=rm,right_variant=rv,comparison=kind,
                        period=period,metric=metric,block_days=block,estimate=estimate,ci_low=low,ci_high=high,
                        valid_draws=len(draws),requested_draws=repeats,matched_seeds=','.join(map(str,common)),
                        interpretation='exploratory paired block bootstrap; no multiplicity correction; sparse high-event evidence'))
    return pd.DataFrame(rows)

def create_report(out,repeats=2000):
    out=Path(out);daily=[];events=[];structures=[];aps=[];invariants=[]
    for folder in sorted((out/'evaluations').iterdir()):
        if not folder.is_dir():continue
        from ._base.utils import verified,require
        require(verified(folder),'Incomplete or modified evaluation cache: '+str(folder))
        daily.append(pd.read_csv(folder/'daily.csv'))
        for name,target in [('events',events),('structure',structures),('ap',aps)]:
            try:target.append(pd.read_csv(folder/(name+'.csv')))
            except pd.errors.EmptyDataError:pass
        invariants.append(read_json(folder/'invariance.json'))
    day=pd.concat(daily,ignore_index=True);table(out,'daily_metrics',day)
    summary,alarms,calibration=summarize(day)
    table(out,'metrics',summary);table(out,'alarm_metrics',alarms);table(out,'probability_calibration',calibration)
    for name,items in [('event_audit_predictions',events),('structural_consistency',structures),('period_AP',aps)]:
        table(out,name,pd.concat(items,ignore_index=True) if items else [])
    table(out,'rank_invariance',invariants)
    seeds=summary[summary.sensitivity.eq('all_days')].groupby(['period','method','variant']).agg(
        energy_daily_MAE_J=('energy_daily_MAE_J','mean'),high_spatial_NLL=('high_spatial_NLL','mean'),
        high_coverage_count_001=('high_coverage_count_0.01','mean'),high_coverage_energy_001=('high_coverage_energy_0.01','mean'),
        count_ratio=('count_ratio','mean'),high_day_Brier=('high_day_Brier','mean'),
        grade_day_NLL=('grade_day_NLL','mean'),seed_count=('seed','nunique')).reset_index()
    table(out,'seed_summary',seeds)
    paired=paired_intervals(day,repeats);table(out,'paired_intervals',paired)
    factors=[]
    for p in sorted((out/'calibration').glob('*.json')):
        if p.name.endswith('.sha.json'):continue
        d=read_json(p);factors.append(dict(method=p.stem,gamma=d['gamma'],
            **{f'a{j+1}':d['a'][j] for j in range(3)},**{f'b{j+1}':d['b'][j] for j in range(3)},
            fit_days=d['fit_days'],selection_days=d['selection_days']))
    table(out,'calibration_factors',factors)
    decisions=[]
    for method,g in seeds[seeds.period.eq('AB')].groupby('method',sort=False):
        raw=g[g.variant.eq('raw')].iloc[0];cal=g[g.variant.eq('calibrated')].iloc[0]
        delta=float(cal.energy_daily_MAE_J-raw.energy_daily_MAE_J)
        ci=paired[(paired.left_method==method)&(paired.right_method==method)&(paired.left_variant=='calibrated')&
                  (paired.right_variant=='raw')&(paired.period=='AB')&(paired.metric=='energy_daily_abs_error_J')&
                  (paired.block_days==14)]
        lo=float(ci.ci_low.iloc[0]) if len(ci) else np.nan;hi=float(ci.ci_high.iloc[0]) if len(ci) else np.nan
        if hi<0:conclusion='探索性证据支持日总能量 MAE 下降；仍需检查 A/B 分期及其他指标代价'
        elif lo>0:conclusion='本轮日总能量 MAE 明确变差；不建议按此校准替换原输出'
        else:conclusion='日总能量 MAE 收益证据不足；保留原模型与校准对照，不宣称已改善'
        decisions.append(dict(method=method,energy_MAE_delta_J=delta,
            energy_MAE_reduction_percent=-100*delta/raw.energy_daily_MAE_J if raw.energy_daily_MAE_J else np.nan,
            paired_14day_ci_low_J=lo,paired_14day_ci_high_J=hi,
            high_spatial_NLL_delta=cal.high_spatial_NLL-raw.high_spatial_NLL,
            high_day_Brier_delta=cal.high_day_Brier-raw.high_day_Brier,conclusion=conclusion,
            attribution='includes physical projection; also compare projected control' if method=='independent' else 'global scaling with physical band projection'))
    decision_frame=table(out,'decision_summary',decisions)
    plot_report(out,seeds,day)
    notes='''本轮检验：固定空间形状后，验证集输出校准能否改善总量与概率，同时保留高能计数定位能力。
所有数值均来自当前实际完成的缓存。A/B 已用于之前的研究讨论，因此仍属于探索性评价；独立未来时段/其他工作面才可提供新的确认性证据。
DEV 为 2023 年前的验证段，前 70% 拟合、后 30% 选择收缩强度；DEV 曾用于辅助损失权重选择，不是全新独立验证集。统一使用 seed42 校准系数并冻结用于各期各随机种子，不保证跨训练窗口迁移成功。
calibrated 的计数为逐能级全局正比例缩放，逐日逐能级的空间排序和条件空间 NLL 不变；总计数跨能级的空间排序、能量空间排序不作不变保证。能量单任务只有能量校准，不生成计数或占据概率。
independent 的 projected 行只做能级边界修正。raw→projected、projected→calibrated、raw→calibrated 分开报告。count_fixed 仍是计数单任务训练，但校准后平均能量不再固定为训练均值。
时间告警阈值由 DEV 预测分位数确定，严格大于阈值才告警；并列值全部不报，所以实际 DEV 告警比例可能低于预算。A/B 不挑事后最好的若干天，实际告警比例可能高于或低于 DEV 预算。空间预算按实际体积计算，边界与并列单元用分数覆盖，属于期望覆盖，不等于可直接执行的整单元调度。
固定 DEV 分位阈值和逐能级正比例校准同时使用时，原始与校准的高能计数时间告警、空间告警原则上均不变。校准改善的是数值和概率可信度，不能凭空增加事件定位信息。
深部事件全部保留在主结果中。排除已知深部日、排除训练期未见深度层日期的表仅是敏感性诊断；坐标罕见不代表记录错误。事件时间/定位质量需原始台网质量资料核实。
高能事件少，区间可能很宽；bootstrap 在 A/B 内按日分块，同日先平均匹配种子，不把 3 个种子当 3 倍独立事件。区间无多重比较校正，不据此宣布普遍最优。
任务为次日窗口预测，不预测日内发生时刻；告警日比例×空间体积比例是工作量代理，不是经济成本或安全保证。微震能量也不等于灾害损失。
新增校准不增加独立预测头。总量由分能级求和，p3=1-exp(-lambda3)，等级概率沿用独立泊松工作假设，E/lambda 只作为诊断量。'''
    (out/'INTERPRETATION.txt').write_text(notes,encoding='utf-8')
    cols=['method','variant','energy_daily_MAE_J','high_spatial_NLL','high_coverage_count_001','high_coverage_energy_001','count_ratio','high_day_Brier','grade_day_NLL']
    content=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>6306 校准与告警评价</title>',
        '<style>body{font:16px system-ui;margin:32px;max-width:1500px;color:#172b3a}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ccd}th{background:#eaf1f5}img{max-width:100%}p{line-height:1.7}</style>',
        '<h1>6306：输出校准与固定预算评价</h1>']
    content.extend('<p>'+html.escape(p)+'</p>' for p in notes.splitlines())
    content+=['<h2>自动判读：校准相对自身原始输出</h2>',
              '<p>判读仅针对日总能量 MAE；14 日区块区间未经多重比较校正，不能代替综合结论。independent 还包含边界修正收益。</p>',
              decision_frame.to_html(index=False,float_format=lambda x:f'{x:.6g}'),
              '<h2>A+B 汇总（每种子先合并全部日期，再对种子平均）</h2>',seeds[seeds.period.eq('AB')][cols].to_html(index=False,float_format=lambda x:f'{x:.6g}'),
              '<h2>校准系数</h2>',pd.DataFrame(factors).to_html(index=False,float_format=lambda x:f'{x:.6g}'),
              '<h2>比较图</h2>','<img src="figures/tradeoff.png">','<img src="figures/count_energy_bias.png">',
              '<h2>结果文件</h2><ul>']
    content.extend(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(out.glob('*.csv')))
    content+=['</ul><p>metrics.csv 含所有日期主结果和两类敏感性结果；paired_intervals.csv 包含 7/14/28 日区块区间。</p></html>']
    (out/'REPORT.html').write_text('\n'.join(content),encoding='utf-8')
    dump(out/'SUMMARY.json',dict(status='complete',evaluation_rows=len(day),methods=sorted(day.method.unique()),
         seeds=sorted(map(int,day.seed.unique())),periods=sorted(day.period.unique()),
         synthetic=bool(read_json(out/'protocol.json').get('synthetic',False)),
         no_A_B_labels_used_for_calibration=True,primary='all_days',bootstrap_repeats=repeats))

def plot_report(out,seeds,day):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures';folder.mkdir(exist_ok=True)
    frame=seeds[seeds.period.eq('AB')]
    groups=[(m,g) for m,g in frame.groupby('method',sort=False) if g.high_spatial_NLL.notna().any()]
    nrows=int(np.ceil(len(groups)/3));fig,axes=plt.subplots(nrows,3,figsize=(15,3.1*nrows),sharex=True,sharey=True,squeeze=False)
    styles=[('raw','o','#536d8b'),('projected','s','#dc9736'),('calibrated','^','#147d72')]
    for ax,(method,g) in zip(axes.ravel(),groups):
        base=g[g.variant.eq('raw')];cal=g[g.variant.eq('calibrated')]
        if len(base) and len(cal):
            ax.plot([base.energy_daily_MAE_J.iloc[0],cal.energy_daily_MAE_J.iloc[0]],
                    [base.high_spatial_NLL.iloc[0],cal.high_spatial_NLL.iloc[0]],color='#b5c0c8',lw=1.5)
        for variant,marker,color in styles:
            a=g[g.variant.eq(variant)]
            if len(a):ax.scatter(a.energy_daily_MAE_J,a.high_spatial_NLL,marker=marker,color=color,s=65,zorder=3)
        ax.set_title(method,fontsize=11);ax.grid(alpha=.2);ax.tick_params(labelsize=8)
        if len(base) and len(cal):
            ax.text(.03,.96,f'MAE {base.energy_daily_MAE_J.iloc[0]:.0f} -> {cal.energy_daily_MAE_J.iloc[0]:.0f} J',
                    transform=ax.transAxes,va='top',fontsize=9)
    for ax in axes.ravel()[len(groups):]:ax.set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([],[],marker=m,color=c,ls='') for _,m,c in styles],[s[0] for s in styles],loc='upper right',ncol=3)
    fig.suptitle('A+B, all days: shared axes across methods; lower is better on both axes',fontsize=13,y=.995)
    fig.supxlabel('Daily total energy MAE (J)');fig.supylabel('High-band conditional spatial NLL')
    fig.tight_layout(rect=(.02,.02,1,.96));fig.savefig(folder/'tradeoff.png',dpi=150);plt.close(fig)
    g=day.groupby(['method','variant'])[['predicted_energy_J','energy_J','predicted_count','events']].sum(min_count=1)
    fig,axes=plt.subplots(1,2,figsize=(15,9));labels=['/'.join(k) for k in g.index]
    for ax,num,den,title in [(axes[0],'predicted_count','events','Count total ratio'),(axes[1],'predicted_energy_J','energy_J','Energy total ratio')]:
        vals=g[num]/g[den]; ax.barh(np.arange(len(g)),vals);ax.set_yticks(np.arange(len(g)),labels,fontsize=7);ax.axvline(1,color='red');ax.set_title(title)
    fig.tight_layout();fig.savefig(folder/'count_energy_bias.png',dpi=160);plt.close(fig)

def archive(out):
    out=Path(out);dest=out/'calibration_results.zip'
    files=[p for p in out.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.html','.txt','.png')
           and not any(part in ('missing_dev','references','inferred','evaluations') for part in p.relative_to(out).parts)
           and p.name not in ('ARCHIVE_MANIFEST.json','FAILED.json','STATUS.json','completed.json')]
    dump(out/'ARCHIVE_MANIFEST.json',dict(files={p.relative_to(out).as_posix():sha(p) for p in files},
        excludes='No checkpoint or full prediction fields; enough for result review, not independent recalculation'))
    files.append(out/'ARCHIVE_MANIFEST.json');tmp=dest.with_suffix('.zip.pending')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(out).as_posix())
    tmp.replace(dest)
    return dest
