"""Complete results, plots, and a compact archive for analysis; no winner selection."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from .common import dump,clean,table
from .metrics import pair_tables


def generate(out,collections,configs,audit,counts):
    names=['metrics','daily_scores','event_cell_ranks','time_bin_scores','view_metrics','time_head_metrics','consistency_daily']
    for name,rows in zip(names,collections): table(out,name,rows)
    table(out,'parameter_counts',configs)
    paired,group=pair_tables(collections[0]); table(out,'paired_differences',paired); table(out,'summary_by_period',group)
    c=pd.DataFrame(collections[-1])
    consistency=c.groupby(['period','seed','arm','axis','left','right']).agg(
        absolute_l1_mean=('absolute_l1','mean'),absolute_l1_max=('absolute_l1','max'),
        relative_l1_mean=('relative_l1','mean'),relative_l1_max=('relative_l1','max')).reset_index()
    table(out,'consistency_summary',consistency)
    frame=pd.DataFrame(collections[0])
    evidence=[]
    for period,g in group.groupby('period'):
        cell=g[g.metric=='cell_AP'].iloc[0]; day=g[g.metric=='day_AP'].iloc[0]
        evidence.append(dict(period=period,cell_AP_common_better_seeds=int(cell.common_better_seeds),
            cell_AP_delta_common_minus_independent=clean(cell.delta_mean),
            day_AP_common_better_seeds=int(day.common_better_seeds),
            day_AP_delta_common_minus_independent=clean(day.delta_mean),
            interpretation='Descriptive paired directions only; no significance or equivalence claim'))
    summary=dict(status='structure_comparison_complete',common_policy=audit['common_policy'],
        training_this_invocation=counts,formal_new_fit_budget=6 if audit['common_policy']=='reuse' else 12,
        primary_forecast_metrics=['cell_AP','day_AP'],
        secondary_metrics=['recall_top5','recall_top10','recall_top20','conditional_time_event_nll'],
        primary_time_source='TX marginal; TY/TZ always reported separately',periods=evidence,
        interpretation='A/B exploratory retrospective comparison; seeds are repeat fits, not independent catalogues.',
        consistency='Common-field consistency is structural. Near-zero numerical errors do not establish forecast improvement.',
        parameter_control='Identical historical encoder/fusion initialization; output heads and parameter counts differ.',
        weight_selection='Original common-field SIX weights reused for both arms; this is a fixed-recipe structural comparison, not independently tuned optima.',
        stop_rule='Report all paired results after the fixed 15 epochs; no automated architecture/weight/epoch search.',
        next_read=['summary_by_period.csv','paired_differences.csv','parameter_counts.csv','consistency_summary.csv',
                   'time_head_metrics.csv','event_cell_ranks.csv','REPORT.md'])
    dump(out/'SUMMARY.json',clean(summary))
    lines=['# 6306 共同场与独立投影头结构对照','',
        '已完成预先固定的 A/B × 3 种子结构对照。共同场记为 common，六独立投影头记为 independent。',
        '主要预测指标为网格 AP 和日级 AP；同时报告物理面积预算覆盖率、日内条件 NLL、时间分格 AP/Brier。',
        '所有差值均为 common − independent；AP/覆盖率越大越好，Brier/NLL/不一致误差越小越好。',
        '两个时期分别报告，不能把A期一个模型、B期另一个模型拼成新方法。',
        '共同场共享约束和参数化方式一并变化。本对照不等于等参数算法比较，也不能把差异全部归因于一致性单一因素。',
        '两组采用原six选定的同一损失权重，这些权重原先是在共同场上选择，可能对该结构更有利。此处不再分别搜索最优权重。',
        '独立头的day固定由XY汇总，time固定由TX汇总；TY/TZ的结果全部另外列出。未增加日期/时段独立头或额外损失。',
        '独立头没有共同四维场，不能用它输出任意TXYZ联合区域概率，也不能假定它的各图可以联合使用。',
        '跨视图检查覆盖六总量的15对、X/Y/Z/T各3对、日总量与TX时段总量1对，共28项/天。',
        '相对L1 = Σ|a−b| / max(0.5×(Σ|a|+Σ|b|), 1e−12)。近零强度时同时参照绝对误差。',
        '边际一致是共同分布存在的必要条件，单凭这些两两检查不能证明独立输出存在兼容的非负四维联合场。',
        '共同场误差应接近浮点舍入误差；这是结构保证，不是预测准确性的独立证据。',
        '三个种子的标准差仅描述重复拟合波动，不是新事件样本的置信区间。未做显著性、等效性或非劣效性判定。',
        'A/B已经多次查看，属于探索性回测。这里不给出“创新已确认”或“硕士论文保证通过”的自动结论。','',
        '## 各期预测与一致性结果','',
        '|期|指标|共同场 均值 ± SD|独立头 均值 ± SD|共同场−独立头|共同场更优种子数|',
        '|---|---|---:|---:|---:|---:|']
    def fmt(x): return 'NA' if pd.isna(x) else f'{x:.6g}'
    for r in group.itertuples(index=False):
        lines.append(f'|{r.period}|{r.metric}|{fmt(r.common_mean)} ± {fmt(r.common_sd)}|'
            f'{fmt(r.independent_mean)} ± {fmt(r.independent_sd)}|{fmt(r.delta_mean)}|{r.common_better_seeds}/{r.seeds}|')
    lines += ['', '## 写作判断边界','',
        '若共同场主要预测指标提高，可报告该固定设置下的改善；若指标有升有降，应按任务分别解释。',
        '若预测质量接近而获得统一可汇总输出，可以论证这种表示的工程价值，但不能称为统计等效。',
        '若主要指标明显退化，应呈现预测性能与结构一致性的代价，不自动追加模型挽救。',
        '达到本轮固定预算即停止；只有发现泄漏、标签错误或实现错误才重开实验。','',
        '## 文件','',
        '- summary_by_period.csv：逐期三种子均值、SD及差值；paired_differences.csv：逐种子完整差值。',
        '- parameter_counts.csv：参数量及初始共享骨干指纹。',
        '- consistency_summary.csv / consistency_daily.csv：28项一致性检查，按天保留。',
        '- time_head_metrics.csv：TX、TY、TZ三套时间输出，禁止事后挑选主输出。',
        '- event_cell_ranks.csv / daily_scores.csv / time_bin_scores.csv：事件、日、时段明细。',
        '- comparison.png / consistency.png：预测指标与一致性图。',
        '- models/：新训练权重、预测、每轮断点和训练日志；reused_common/：原six的已核验预测。',
        '- structure_results.zip：可直接回传分析的结果包，包含汇总、明细、图、配置、日志；不包含权重和原始目录。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    plot(out,frame,c)


def plot(out,frame,consistency):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns=['cell_AP','day_AP','recall_top5','conditional_time_event_nll']
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for i,period in enumerate(('A','B')):
        for j,metric in enumerate(columns):
            ax=axes[i,j]
            for seed,g in frame[frame.period==period].groupby('seed'):
                v=g.set_index('arm').loc[['independent','common'],metric].to_numpy(dtype=float)
                ax.plot([0,1],v,'o-',alpha=.75,label='seed '+str(seed))
            ax.set_xticks([0,1],['Independent','Common']); ax.set_title(period+' '+metric); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,period in zip(axes,('A','B')):
        for arm,g in consistency[consistency.period==period].groupby('arm'):
            values=g.groupby('axis').relative_l1.mean().reindex(['total','x','y','z','t','day_vs_time'])
            ax.plot(values.index,np.maximum(values.values,1e-12),'o-',label=arm)
        ax.set_yscale('log'); ax.set_title(period+' mean relative L1 (display floor 1e-12)')
        ax.tick_params(axis='x',rotation=20); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(out/'consistency.png',dpi=160); plt.close(fig)


def archive(out):
    target=out/'structure_results.zip'; tmp=out/'structure_results.zip.pending'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p in (target,tmp) or p.name.endswith('.pending'): continue
            if p.suffix in ('.pth','.npz') or 'epochs' in p.relative_to(out).parts: continue
            if p==out/'completed.json': continue
            z.write(p,p.relative_to(out).as_posix())
    tmp.replace(target)
