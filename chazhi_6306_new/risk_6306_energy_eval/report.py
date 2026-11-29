"""Reports describe frozen-score transfer; never claim four-class predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ARMS, GROUPS, dump, sha


def markdown_table(frame, columns):
    header = '| ' + ' | '.join(columns) + ' |'
    lines = [header, '|' + '|'.join(['---'] * len(columns)) + '|']
    for _, row in frame.iterrows():
        values = []
        for c in columns:
            v = row[c]
            if pd.isna(v): values.append('NA')
            elif isinstance(v, (float, np.floating)): values.append(f'{v:.4f}')
            else: values.append(str(v))
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def generate(out, ctx, counts, grades, metrics, summary, figures=True):
    test = counts[(counts.period == 'AB') & (counts.split == 'evaluation')]
    lines = ['# 6306 现有预测的分能级评价（未重训）', '',
      '本轮只读取已保存预测、事件目录与原评价元数据；训练次数=0，重新推理次数=0。',
      '研究问题：针对 E≥10^5 J 学得的风险排序，能否定位其他能级的目录事件？',
      '这不是四级分类实验；不输出四分类准确率、宏平均 F1 或混淆矩阵。', '',
      '## 1. 固定分级与统计单位', '',
      '- 按每个未来自然日、每个 XY 空间单元中的最大事件能量定义真实等级。另统计全域日级最大能量等级。',
      '- 0级：未记录到 E≥10^3 J；1级：[10^3,10^4)；2级：[10^4,10^5)；3级：E≥10^5 J。边界均归入较高一级。',
      '- band1/2/3 按每次事件自身能量分组。一格同日若有弱、强各一次，真实网格等级为3，但两次事件各自在对应事件组统计。',
      '- ge1e3/ge1e4/ge1e5 是嵌套累计组，不能相加；band3 与 ge1e5 是同一事件集。',
      '- lt1e3_catalog_events 只统计目录中的低于阈值事件，绝不等同于0级单元数量。', '',
      '## 2. 对象与原实验复核', '',
      '读取原工程融合实验的四组模型 × 两段回测 × 三个种子，共24份预测缓存。',
      'audit/high_energy_reproduction.csv 已逐模型核对原高能事件数、AP、Brier、空间覆盖和时间覆盖；',
      '原 daily_scores/time_bin_scores 中的日期、分格、事件数及分数也已逐项核对。任何不一致都会中止。',
      '仅验证本轮实际消费文件的原始哈希；不声称重新复现网络训练或检查所有旧模型权重。', '',
      markdown_table(test, ['group', 'days', 'events', 'positive_days', 'positive_cells']), '',
      '## 3. 如何读指标', '',
      '- recall_top5/10/20：同日固定物理面积内的事件覆盖。实际预算沿用原实验：' +
      '、'.join(f'{k}档={v:.8%}' for k, v in ctx['fractions'].items()) + '。',
      '- 仍按原模型网格分数排序，不临时改成单位面积分数。边界格及并列分数按原规则分摊，命中数可以是小数，代表期望覆盖。',
      '- cell_AP/day_AP/time_bin_AP：同一高能分数在新事件标签上的排序能力；不是预测准确率，也不是各能级概率已校准的证明。',
      '- 新增低能级不计算 Brier/log-loss：现有高能概率不能直接解释为低能级发生概率。高能 Brier 仅用于原实验复核。',
      '- event_time_top1_recall 是有事件日期内四个6小时段的第一时段覆盖；不能单独证明日期预警能力。',
      '- grade_score_diagnostics 给出真实0—3级的分数分布及报警面积占比；0级不计算事件覆盖。',
      '- 0级上的报警面积占比是分级定位诊断，不直接称现有高能任务的误报率；低能事件也不等于高能任务的真阳性。',
      '- AP无正例、事件覆盖无事件时输出空值/NA，不写成0或1。', '',
      '## 4. 预先固定的比较', '',
      '- uniform_area：同一面积预算下的均匀选择期望；事件覆盖应等于面积比例。',
      '- history_ge1e5：各期训练段的高能事件计数图，帮助判断网络是否超出静态高能热点。',
      '- history_matched_band：各期训练段对应事件组的计数图。它利用该组训练标签，是任务相关的描述性比较，不能视作与高能模型同监督条件的消融。',
      '- 历史图只使用本期训练可用日期，A期间不更新；B可使用已发生的A段记录。没有用评价事件拟合基线或挑阈值。',
      '- paired_comparisons 保留全部模型和全部种子，不选择最好种子。差值均为左侧减右侧。', '',
      '## 5. A+B合并结果', '',
      '每个种子内拼接A/B的不重叠日期后重新计算AP，覆盖按命中事件数/事件总数合并。',
      'AB的日期排名AP会受到两个时期模型分数尺度的影响，因此A/B结果也必须同时报告。',
      '三个种子反复评价同一批事件；seed_sd仅描述随机初始化波动，不是统计置信区间。', '',
      markdown_table(summary[(summary.period == 'AB') & (summary.group.isin(['band1','band2','band3'])) &
                             (summary.metric == 'recall_top5')],
                     ['arm','group','independent_events','mean','seed_sd','minimum','maximum']), '',
      '## 6. 解释边界', '',
      '分能级表现较好说明高能预测分数具有跨能级定位/排序能力；它不说明模型已能输出弱、中、强类别。',
      '应结合历史热点基线判断覆盖是否只是热点集中造成；空间覆盖高也不等于能判断哪天发生事件。',
      '扩大低能事件评价不增加高能事件的独立样本数。高能结论仍由原高能事件支持。',
      '沿用原探索性目录口径：unknown监测状态日期仍被保留，并在audit/monitoring_status.csv逐段列出；',
      '0级表示目录未记录到阈值事件，不表示已确认正常监测下的绝对无事件。已知missing/原不可用目标继续排除。',
      '这是已查看过A/B结果后的探索性补充，不能称新独立验证。阈值没有由本轮效果优化。', '',
      '## 7. 建议首先阅读', '',
      '1. audit/energy_counts.csv 与 audit/grade_counts.csv：独立事件数、发生日数、四级样本分布。',
      '2. audit/high_energy_reproduction.csv：原指标复核。',
      '3. metrics_seed_summary.csv：按能级比较全部模型及历史热点。',
      '4. stratified_metrics.csv：逐种子和AB合并结果；paired_comparisons.csv：配对差值。',
      '5. event_diagnostics.csv、daily_coverage.csv：追踪具体事件与日期。',
      '6. six_view_ranking_AP.csv：六个投影在各组事件上的排序补充；Z沿用各期原训练边界和裁剪。',
      '7. grade_score_diagnostics.csv：真实0级及其他等级上的分数分布、选择权重和报警面积份额。', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    dump(out/'SUMMARY.json', dict(status='evaluation_complete', new_training_runs=0, new_inference_runs=0,
         cached_predictions=24, independent_test_counts=test.to_dict('records'),
         interpretation='frozen high-energy score cross-energy evaluation, NOT four-class prediction',
         original_metrics_reproduced=True))
    if figures: make_figures(out, ctx, counts, grades, summary)


def make_figures(out, ctx, counts, grades, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = out/'figures'; dest.mkdir()
    bands = ['band1','band2','band3']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    selected = counts[(counts.period == 'AB') & (counts.split == 'evaluation')].set_index('group')
    values = selected.loc[bands, 'events'].to_numpy()
    axes[0].bar(['1e3-1e4', '1e4-1e5', '>=1e5'], values, color=['#4a90a4','#e0ac43','#be5353'])
    axes[0].set(title='Independent events in A+B', ylabel='Events', xlabel='Energy (J)')
    for i, v in enumerate(values): axes[0].text(i, v, str(v), ha='center', va='bottom')
    selected = grades[(grades.period == 'AB') & (grades.split == 'evaluation') & (grades.unit == 'day')]
    axes[1].bar(selected.grade.astype(str), selected.units, color='#6378a0')
    axes[1].set(title='Observed daily maximum-energy grade', xlabel='True grade', ylabel='Days')
    fig.tight_layout(); fig.savefig(dest/'sample_counts.png', dpi=180); plt.close(fig)
    names = dict(common_micro='Common / micro', common_engineering='Common / engineering',
                 independent_micro='Independent / micro', independent_engineering='Independent / engineering',
                 history_matched_band='History / matched band', history_ge1e5='History / high energy')
    for metric, title in [('recall_top5','Event coverage at original ~5% area'),
                          ('day_AP','Day ranking AP (not energy probabilities)')]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, period in zip(axes, ('A','B','AB')):
            for arm, label in names.items():
                part = summary[(summary.period == period) & (summary.arm == arm) & (summary.metric == metric)].set_index('group')
                v = part.loc[bands,'mean'].to_numpy(float)
                ax.plot(range(3), v, marker='o', label=label, linewidth=1.4)
            if metric == 'recall_top5': ax.axhline(ctx['fractions']['5'], color='gray', ls='--', label='Uniform area')
            ax.set(title=period, xticks=range(3), xticklabels=['Band 1','Band 2','Band 3'], ylim=(0,1.04))
            ax.grid(alpha=.15)
        axes[0].set_ylabel(title); axes[-1].legend(fontsize=7, loc='upper left')
        fig.tight_layout(); fig.savefig(dest/(metric+'.png'), dpi=180); plt.close(fig)
