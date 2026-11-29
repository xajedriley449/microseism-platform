"""Complete attribution tables. Positive/negative evidence remains visible."""
from pathlib import Path
import html
import numpy as np
import pandas as pd
from .utils import read_json, table


def contribution_matrix(out):
    out = Path(out); rows = []
    for domain, filename, keys in [('field', 'paired_field_intervals.csv', ['scope']),
                                   ('spatial', 'paired_spatial_intervals.csv', ['group']),
                                   ('daily', 'paired_daily_intervals.csv', ['scope'])]:
        ci = pd.read_csv(out/filename); ci = ci[ci.block_days == 14]
        if domain == 'field':
            data = pd.read_csv(out/'field_score_summary.csv')
        elif domain == 'spatial':
            data = pd.read_csv(out/'metrics.csv'); data = data[data.scope == 'full_calendar']
        else: data = None
        aliases = {'energy_voxel_deviance': 'energy_tweedie_deviance_per_day', 'count_NLL': 'count_NLL_per_day',
                   'spatial_NLL': 'count_spatial_NLL_per_event'}
        for r in ci.to_dict('records'):
            difference = r['difference_left_minus_right']; direction = r['direction']
            base = np.nan
            if data is not None:
                selected = data[(data.period == r['period']) & (data.arm == 'base')]
                for key in keys: selected = selected[selected[key] == r[key]]
                column = aliases.get(r['metric'], r['metric'])
                if column in selected: base = selected[column].mean()
            sign = -1 if direction == 'lower' else 1
            improvement = sign*difference
            low, high = sorted((sign*r['lower'], sign*r['upper']))
            evidence = 'improved_interval' if low > 0 else ('degraded_interval' if high < 0 else 'uncertain')
            if pd.isna(difference): evidence = 'insufficient_events'
            rows.append(dict(domain=domain, period=r['period'], arm=r['left'], scope=r.get('scope', 'xyz_volume'),
                group=r.get('group', 'all'), metric=r['metric'], direction=direction, baseline=base,
                difference_vs_base=difference, lower=r['lower'], upper=r['upper'],
                relative_improvement_percent=100*improvement/base if base > 0 else np.nan,
                evidence=evidence, block_days=14, valid_draws=r['valid_draws'],
                qualification='exploratory unadjusted 95% interval; no universal superiority claim'))
    return table(out, 'contribution_matrix', rows)


def generate(out, selection, formal, figures=True):
    out = Path(out); protocol = read_json(out/'protocol.json')
    selection_rows = [dict(field=k, **v, policy_alias=selection['selected_policy_aliases'][k]) for k, v in selection['choices'].items()]
    choices = table(out, 'selected_weights', selection_rows)
    matrix = contribution_matrix(out) if formal else pd.DataFrame()
    title = '6306 派生场辅助监督：系统消融报告'
    warning = '合成数据，仅用于检验脚本，不能作为论文结果。' if protocol['profile'] == 'synthetic' else 'A/B 已在前序研究中查看；本轮为探索性验证，不称为从未查看的独立测试。'
    notes = [warning,
        '研究目标同时覆盖能量估计与高能定位。四项单辅助分别消融，不用单一指标抹去其他目标的退化。',
        '辅助监督尺度：'+protocol['aux_scope']+'；原基础损失仍为 1/2/4/day 多尺度。不同辅助尺度需使用新输出目录，不能与旧逐日实验混称同一方法。',
        '网络保持原 coupled 参数化：输出分能级计数 λ 与受能级约束的单事件均能参数，Qj=λj·μj。总量和概率均确定性派生，无独立分类头。',
        'λ 是期望事件数，不是连续密度；Q 是单元总能量 J，密度为 Q/有效体积。等级0表示该尺度没有 E≥1000J 事件。',
        '占据和最大等级概率依赖泊松工作假设；不同能级计数独立是联合等级公式的假设，校准差不等于代码错误。',
        'α=0 允许胜出。formal_arms 中的四个非零消融仍全部运行；selected_policy_aliases 标注真正的验证集选择，不能把非零负结果删掉。',
        '每项 α 候选固定 0/0.1/0.3/1，DEV seed42。三正式种子不参与调权；最终固定epoch模型用于评价，不从A/B选最佳epoch。',
        '联合项只按预先固定的DEV门槛最多试一项；没有通过即不进入正式联合实验。未试的组合不能宣称无效。',
        '所有概率损失保留零单元，不添加正例权重或 focal loss；否则概率校准目标会变化。',
        'CI先按同一日期配对并平均种子，再在各期内抽7/14/28日循环块。AB分别在A/B抽样。区间条件于已训练模型，不含重新训练或选权重的不确定性，未做多重比较校正。',
        '梯度余弦只描述固定训练批次的局部关系；不会启用PCGrad/GradNorm，也不是因果机制证明。',
        '案例图使用已经旋转的米制坐标和原始多边形裁剪，无二次旋转或插值填充。选择所有高能事件日及每期首/中/末日，图不替代全日历指标。',
        '平均事件能量Q/λ仅诊断；小λ不稳定，不能把E[Q]/E[N]一般地解释为E[Q/N]。',
        '小样本高能事件的任何增益都要同时看逐事件记录、三种子、A/B差异、覆盖预算与空间NLL。']
    chunks = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1400px;margin:40px auto;padding:0 24px;color:#23303c}table{border-collapse:collapse;font-size:13px}td,th{padding:6px 10px;border:1px solid #ddd}th{background:#edf2f7}img{max-width:100%}.scroll{overflow:auto}</style>',
        '<h1>'+title+'</h1>', '<p><strong>'+html.escape(warning)+'</strong></p>',
        '<h2>选权重与实验边界</h2><div class="scroll">'+choices.to_html(index=False, escape=True)+'</div>',
        '<p>联合决策：'+html.escape(str(selection['combination']))+'</p>',
        '<h2>阅读规则</h2><ol>'+''.join('<li>'+html.escape(x)+'</li>' for x in notes)+'</ol>']
    if formal:
        chosen = matrix[(matrix.period == 'AB') & (matrix.domain == 'field')]
        if chosen.empty: chosen = matrix[matrix.domain == 'field']
        chosen = chosen[chosen.scope == protocol['aux_scope']]
        chunks += ['<h2>四项辅助对各派生场的贡献</h2><p>difference为辅助−基础；lower指标越低越好。improved/degraded仅指未校正区间的方向。</p>',
                   '<div class="scroll">'+chosen.to_html(index=False, float_format=lambda v: f'{v:.5g}')+'</div>']
        if figures: chunks += ['<img src="figures/contributions.png"><img src="figures/high_occupancy_calibration.png">']
        chunks += ['<h2>完整结果文件</h2><ul>']
        descriptions = dict(contribution_matrix='全部方法×指标×尺度×收益/代价', selected_weights='选中0与非零消融区分',
            field_score_summary='A/B/AB、每种子派生场得分', field_scores_by_seed='空间占据AP与等级召回',
            metrics='分能级计数/能量、密度、定位与物理体积覆盖', seed_summary='三种子均值与标准差',
            high_energy_events='高能事件逐个命中情况；种子不是新增事件',
            daily_derived_fields='逐日总量、概率、平均事件能量与误差', daily_grade_summary='逐日等级召回、AP、Brier、NLL',
            daily_total_energy_summary='逐日总能量MAE/RMSE、偏差与预测/观测比',
            field_probability_calibration='线性及稀有概率分箱的校准统计', poisson_diagnostics='泊松工作假设的描述性诊断',
            gradient_diagnostics='初始/最终固定训练批次梯度范数与夹角', training_runs='训练时间、显存、参数量和初始化',
            previous_baseline_check='旧基础模型缓存的可选一致性检查', projection_totals_check='各物理投影总量守恒')
        for name, desc in descriptions.items():
            if (out/(name+'.csv')).exists(): chunks.append('<li><a href="'+name+'.csv">'+name+'.csv</a>：'+desc+'</li>')
        for name in ['paired_field_intervals', 'paired_spatial_intervals', 'paired_daily_intervals']:
            chunks.append('<li><a href="'+name+'.csv">'+name+'.csv</a>：7/14/28日配对区间</li>')
        chunks += ['</ul><h2>判断边界</h2><p>这轮回答“各辅助损失在哪些指标和尺度有贡献”，不能保证存在全面占优方法。若总量改善而定位或等级退化，应报告真实权衡。要推广为稳健结论，需要新的时间段/工作面验证；不要反复用A/B调权。</p>']
    chunks += ['</html>']
    (out/'report.html').write_text('\n'.join(chunks), encoding='utf-8')
    (out/'READ_RESULTS.txt').write_text('先打开 report.html，再看 contribution_matrix.csv、selected_weights.csv、高能逐事件表及三个paired区间表。\n'+ '\n'.join(notes), encoding='utf-8')
