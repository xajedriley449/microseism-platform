from pathlib import Path
import numpy as np
import pandas as pd
from .utils import dump, read_json


def render_table(frame):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return 'NA' if not np.isfinite(x) else f'{x:.6g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])


def generate(out,stages,settings,profile,seeds,selection,figures=True):
    out=Path(out);validation=pd.read_csv(out/'selection/validation_scores.csv')
    lines=['# 6306 派生日级最高能量等级监督实验','',
        f'配置：{profile}；正式种子：{seeds}；每次固定 {settings["epochs"]} 轮。',
        '新增监督只有一项：日级最高能量等级的未加类别权重交叉熵。模型结构与分能级计数、能量基础损失保持不变。',
        '先将各能级XYZ期望计数求和为日计数，再按条件独立Poisson工作假设计算四类概率；没有新增分类输出头。',
        '总损失 = 原计数损失 + 原能量损失 + alpha × 日级等级NLL。原损失仍含细网格、2倍、4倍、全日四个尺度。',
        '', '## 训练期内部选择',
        f'内部训练 {selection["train_start"]} 至 {selection["train_end"]}；验证 {selection["validation_start"]} 至 {selection["validation_end"]}，共 {selection["validation_days"]} 日。',
        '内部验证来自A期训练范围末20%的目标日，训练与验证间留10日；所有缩放和能量均值仅从内部训练部分拟合。',
        f'选定 alpha={selection["alpha"]}；选择依据为正权重候选中最低日级等级NLL；是否优于alpha=0对照：{selection["positive_beats_zero_on_validation"]}。',
        '即使正权重候选未胜出零权重对照，也完整报告正式比较，不隐藏不利结果。A/B评价数据不参与权重选择。',
        '',render_table(validation[['alpha','grade_NLL','grade_Brier','macro_F1','grade3_recall','high_energy_daily_MAE_J']]),'']
    summary=dict(profile=profile,synthetic=profile=='synthetic',seeds=seeds,selected_alpha=selection['alpha'],
        validation_improvement=selection['positive_beats_zero_on_validation'],
        primary='daily maximum-grade NLL',status='completed_not_claim_of_superiority',formal_stages=[s.name for s in stages])
    if stages:
        daily=pd.read_csv(out/'daily_grade_summary.csv')
        cols=['grade_NLL','grade_Brier','macro_F1','grade3_recall','high_day_AP','high_energy_daily_MAE_J']
        mean=daily.groupby(['period','arm'])[cols].mean().reset_index()
        metrics=pd.read_csv(out/'metrics.csv');full=metrics[metrics.scope=='full_calendar']
        high=full[full.group=='band3'].groupby(['period','arm'])[['count_NLL_per_day','count_spatial_NLL_per_event',
             'energy_tweedie_deviance_per_day','energy_daily_MAE_J','event_coverage_0.01','event_coverage_0.05']].mean().reset_index()
        lines += ['## 日级等级结果（种子均值）','',render_table(mean),'',
            '## 高能场结果及定位代价','',render_table(high),'',
            '空间预算是XYZ物理体积，不是XY面积；1%优先用于区分精细定位，5%饱和时不能只用它判优。',
            'energy_daily_MAE_J与能量场Tweedie偏差回答不同问题，不能互相替代。',
            'grade3_recall使用固定最大概率分类规则；未在A/B上调阈值。零召回也必须如实报告。','']
        summary['daily_grade_table']=mean.to_dict('records')
        summary['high_energy_table']=high.to_dict('records')
    lines += ['## 解释边界','',
        '基础场是期望计数和期望累计事件能量（J）；体积密度要除以实际体积。只覆盖E≥10³ J，等级0不等于绝对安全。',
        '等级概率依赖Poisson工作假设，追加交叉熵不保证概率校准。日级聚合进一步依赖日总计数的Poisson近似。',
        '派生标签来自相同事件记录，并不增加高能事件数，也不是独立的新信息源。',
        'primary：正式日级等级NLL；同时检查Brier、全部等级召回、计数/能量及中高能空间定位。指标存在取舍时不得写成全面提升。',
        f'paired_day_grade_intervals.csv与paired_block_intervals.csv使用7/14/28日配对分块、每种{100 if profile=="synthetic" else 2000}次。先对种子取均值；条件于已拟合模型和已选权重，未做多重比较校正。',
        'A/B时期此前已查看，本轮继续标记为探索性评价。不能把训练期内选择解释为新的独立外部验证。',
        '全日历保留目录零观测日；监测未知不等于已确认无事件。','',
        '## 结果文件','',
        '- selection/selection.json、validation_scores.csv：完整选择依据。',
        '- daily_derived_fields.csv：每个正式预测日的lambda1..3、Q1..3、总量、体积平均密度、四类概率及平均事件能量诊断；无事件观测平均值为NA。',
        '- daily_grade_summary.csv：逐期/逐种子结果；AB的AP由逐日预测合并后直接计算。',
        '- metrics.csv、seed_summary.csv：原有分能级/阈值能量与计数评价；该表的AP只报告分期值。',
        '- grade_metrics.csv、confusion_matrices.csv、probability_reliability.csv：日/XY/XYZ三级粒度的等级评价。',
        '- high_energy_events.csv：每次高能事件的命中与预测；图像覆盖全部高能评价日，固定种子42。',
        '- training_curves.csv、training_runs.csv、paired_initialization.csv：完整训练曲线与配对初始化审计。',
        '- runtime.csv：正式模型参数量、耗时及CUDA已分配显存。',
        '结果ZIP不含大型模型与预测，它们保留在输出目录中。report可重算结果但不训练。']
    if profile=='synthetic':lines.insert(2,'**合成测试：不可作为6306研究结果。**')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');dump(out/'SUMMARY.json',summary)
    if figures:
        plot_grade(out,selection,stages)
        if stages:
            from .plots import plot
            plot(out,stages,metrics,pd.read_csv(out/'grade_metrics.csv'),seeds)


def plot_grade(out,selection,stages):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);folder=out/'figures';folder.mkdir(exist_ok=True)
    val=pd.read_csv(out/'selection/validation_scores.csv');fig,ax=plt.subplots(figsize=(6,3.5))
    ax.plot(np.arange(len(val)),val.grade_NLL,marker='o');ax.set_xticks(np.arange(len(val)),val.alpha)
    ax.set(xlabel='Grade-loss weight alpha',ylabel='DEV daily grade NLL',title=f'Frozen alpha = {selection["alpha"]}; pre-2023 validation')
    fig.tight_layout();fig.savefig(folder/'selection_validation.png',dpi=160);plt.close(fig)
    if not stages:return
    summary=pd.read_csv(out/'daily_grade_summary.csv');raw=pd.read_csv(out/'daily_derived_fields.csv')
    for stage in stages:
        sub=summary[summary.period==stage.name];fig,axs=plt.subplots(1,3,figsize=(10,3.3))
        for ax,metric in zip(axs,('grade_NLL','grade_Brier','grade3_recall')):
            for i,arm in enumerate(('coupled_base','coupled_grade')):
                values=sub[sub.arm==arm][metric]
                ax.bar(i,values.mean(),yerr=values.std(ddof=1) if len(values)>1 else 0,capsize=3,
                       color=('#5b7590','#c67735')[i])
                ax.scatter(np.full(len(values),i),values,s=14,color='black',zorder=3)
            ax.set_xticks([0,1],['Base','+ Grade']);ax.set_title(metric)
        fig.suptitle(stage.name+' | Each dot is one seed');fig.tight_layout()
        fig.savefig(folder/f'{stage.name}_grade_comparison.png',dpi=160);plt.close(fig)
        part=raw[raw.period==stage.name];fig,ax=plt.subplots(figsize=(10,3.2))
        for arm in ('coupled_base','coupled_grade'):
            f=part[part.arm==arm].groupby('date').mean(numeric_only=True)
            ax.plot(pd.to_datetime(f.index),f.P_grade3,label=arm+' (seed mean)')
        actual=part.drop_duplicates('date');actual=actual[actual.observed_high_day==1]
        ax.scatter(pd.to_datetime(actual.date),np.ones(len(actual)),marker='|',s=100,color='black',label='Observed high day')
        ax.set(ylabel='Derived P(high event)',ylim=(0,1.05),title=stage.name+' | Daily probabilities; markers are observed events')
        ax.legend(fontsize=8);fig.autofmt_xdate();fig.tight_layout()
        fig.savefig(folder/f'{stage.name}_high_day_probabilities.png',dpi=160);plt.close(fig)
