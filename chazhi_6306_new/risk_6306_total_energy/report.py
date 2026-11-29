from pathlib import Path
import numpy as np
import pandas as pd
from .utils import dump,read_json,table
from .energy_diagnostics import PRIMARY


def render_table(frame):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return 'NA' if not np.isfinite(x) else f'{x:.6g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])


def generate(out,stages,settings,profile,seeds,selection,figures=True):
    out=Path(out);validation=pd.read_csv(out/'selection/validation_scores.csv')
    lines=['# 6306 跨能级全日总能量辅助监督对照','',
        f'配置：{profile}；正式种子：{seeds}；每次固定 {settings["epochs"]} 轮。',
        '两组模型、输入、原计数及分能级能量损失完全相同；仅coupled_total增加全日跨能级总能量辅助损失。',
        '先按焦耳单位将三个能级和XYZ全部相加，得到全日累计能量，再用本阶段训练日平均能量S归一化。',
        '总损失 = 原计数损失 + 原能量损失 + alpha × mean D_1.5(Qhat_day/S, Q_day/S)。',
        'D_1.5(mu,y)=4*(sqrt(mu)-sqrt(y))^2/sqrt(mu)。S仅用训练目标日拟合，最小为1 J。预测归一化均值最小为1e-12以防除零。',
        '该项是以条件均值为目标的评分，不是完整能量概率分布的似然；没有新增输出头，也没有加入上一轮等级损失。',
        '原损失仍分别监督各能级在细网格、2倍、4倍、全日四个尺度的计数与能量。','',
        '## 训练期内部选择',
        f'训练 {selection["train_start"]} 至 {selection["train_end"]}；验证 {selection["validation_start"]} 至 {selection["validation_end"]}，共 {selection["validation_days"]} 日。',
        'DEV取A期训练日期末20%，并剔除训练端10日；输入缩放、Z范围、能量尺度和统计只用DEV训练部分。',
        f'冻结alpha={selection["alpha"]}；选择正权重中验证日总能量Tweedie均值偏差最低者。是否胜过零权重对照：{selection["positive_beats_zero_on_validation"]}。',
        '正权重若不如零权重也完整报告，不能把选出权重写成方法有效。A/B不参与选权重、轮次或阈值。','',
        render_table(validation[['alpha',PRIMARY,'total_energy_daily_MAE_J','total_energy_predicted_observed_ratio','high_energy_daily_MAE_J','grade_NLL']]),'']
    summary=dict(profile=profile,synthetic=profile=='synthetic',seeds=seeds,selected_alpha=selection['alpha'],
        validation_improvement=selection['positive_beats_zero_on_validation'],primary=PRIMARY,
        status='completed_not_claim_of_superiority',formal_stages=[s.name for s in stages])
    if stages:
        totals=pd.read_csv(out/'daily_total_energy_summary.csv')
        cols=[PRIMARY,'total_energy_daily_MAE_J','total_energy_daily_RMSE_J',
              'total_energy_daily_bias_J','total_energy_predicted_observed_ratio']
        energy=totals.groupby(['period','arm'])[cols].mean().reset_index()
        metrics=pd.read_csv(out/'metrics.csv');full=metrics[metrics.scope=='full_calendar']
        band=full.groupby(['period','arm','group'])[['observed_energy_J','predicted_energy_J','predicted_count','events']].mean().reset_index()
        band['energy_predicted_observed_ratio']=np.where(band.observed_energy_J>0,band.predicted_energy_J/band.observed_energy_J,np.nan)
        band['count_predicted_observed_ratio']=np.where(band.events>0,band.predicted_count/band.events,np.nan)
        table(out,'band_total_ratios',band)
        high=full[full.group=='band3'].groupby(['period','arm'])[['count_NLL_per_day','count_spatial_NLL_per_event',
             'energy_tweedie_deviance_per_day','energy_daily_MAE_J','event_coverage_0.01','event_coverage_0.05']].mean().reset_index()
        grades=pd.read_csv(out/'daily_grade_summary.csv')
        grades=grades.groupby(['period','arm'])[['grade_NLL','grade_Brier','macro_F1','grade2_recall','grade3_recall','high_day_AP']].mean().reset_index()
        contrasts=[]
        for period,f in energy.groupby('period'):
            f=f.set_index('arm');base=f.loc['coupled_base',PRIMARY];aux=f.loc['coupled_total',PRIMARY]
            contrasts.append(dict(period=period,metric=PRIMARY,base_seed_mean=base,total_seed_mean=aux,
                                  difference_total_minus_base=aux-base,relative_change=(aux/base-1) if base else np.nan))
        contrasts=table(out,'primary_comparison',contrasts)
        intervals=pd.read_csv(out/'paired_day_total_energy_intervals.csv')
        intervals=intervals[(intervals.metric==PRIMARY)&(intervals.block_days==14)]
        lines += ['## 全日跨能级总能量（种子均值）','',render_table(energy),'',
            'Tweedie均值偏差和MAE越低越好；有符号bias接近0更好，预测/观测累计能量比接近1更好。',
            '此处的日总能量偏差是先求和再评分；metrics.csv中的能量场偏差是各空间单元评分后相加，两者不可混用。','',
            '## 主对照差值与不确定性','',render_table(contrasts),'',
            render_table(intervals[['period','difference_left_minus_right','lower','upper']]),'',
            '以上为14日配对分块95%区间；7/28日敏感性也在CSV中。差值为coupled_total减coupled_base，主指标负值有利。',
            'AB区间在A/B内部各自抽取时间块后合并，不将两期训练模型当作一个连续实验。区间条件于已拟合模型和已选权重。','',
            '## 高能场与定位代价','',render_table(high),'',
            '空间预算是XYZ物理体积；事件覆盖按计数密度排序，能量覆盖按能量密度排序。5%饱和时仍须看1%及空间NLL。','',
            '## 等级与高能日诊断','',render_table(grades),'',
            '所有等级概率仅供评价；未用于本轮损失或权重选择。3级召回固定使用argmax；不根据A/B调阈值。','',
            '## 总量分解与判读','',
            'band_total_ratios.csv给出各能级、全部事件和E>=1e4 J的能量及计数累计比值。总能量变好可能掩盖能级间误差抵消，必须同时检查分能级表现。',
            '只有主评分下降不能直接写成高能预警改善；还须检查MAE、累计偏差、中高能计数与精细定位，分别报告收益与代价。','']
        summary.update(total_energy_table=energy.to_dict('records'),primary_comparison=contrasts.to_dict('records'),
                       high_energy_table=high.to_dict('records'),grade_table=grades.to_dict('records'))
    lines += ['## 解释与文件','',
        '只覆盖目录中E>=1e3 J事件。能量Q单位J，体积密度须除以实际体积；这不是围岩应变能密度。',
        '日计数派生概率仍依赖条件独立Poisson工作假设，不能据此声称概率已经校准。',
        'A/B已反复查看，本轮仍为探索性评价。全日历保留目录零观测日；监测未知不等于确认无事件。',
        f'配对区间用7/14/28日块，每种{100 if profile=="synthetic" else 2000}次；先对种子取均值。不是将三个种子视为三倍独立事件，不含重新训练/选参不确定性，未作多重比较校正。','',
        '- selection/：全部候选、训练尺度和冻结选择。',
        '- daily_derived_fields.csv：模型及三个传统基线的逐日计数/能量、等级概率与总能量误差。',
        '- daily_total_energy_summary.csv、primary_comparison.csv：日总能量主评价，A/B及合并。',
        '- paired_day_total_energy_intervals.csv：日总能量评分、MAE、偏差和累计比值的配对区间。',
        '- band_total_ratios.csv、metrics.csv、seed_summary.csv：分能级总量及原场评价。',
        '- daily_grade_summary.csv、grade_metrics.csv、confusion_matrices.csv：等级诊断。',
        '- high_energy_events.csv：全部高能事件逐次评价。',
        '- paired_block_intervals.csv、paired_day_grade_intervals.csv：原场评价与等级诊断配对区间。',
        '- training_curves.csv、training_runs.csv、paired_initialization.csv、runtime.csv：优化曲线、配对审计与开销。',
        '- figures/：总能量及累计曲线、选择曲线、等级对比、覆盖曲线及全部高能日投影。',
        '结果ZIP不含模型和预测大文件，原文件保留在输出目录。report可重建缺失预测并重算评价，但不训练。']
    if profile=='synthetic':lines.insert(2,'**合成测试：不可作为6306研究结果。**')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');dump(out/'SUMMARY.json',summary)
    if figures:
        plot_total(out,selection,stages)
        if stages:
            from .plots import plot
            plot(out,stages,metrics,pd.read_csv(out/'grade_metrics.csv'),seeds)


def plot_total(out,selection,stages):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);folder=out/'figures';folder.mkdir(exist_ok=True)
    val=pd.read_csv(out/'selection/validation_scores.csv');fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for ax,metric,label in zip(axs,[PRIMARY,'total_energy_daily_MAE_J'],['Daily total-energy deviance (sqrt J)','Daily total-energy MAE (J)']):
        ax.plot(np.arange(len(val)),val[metric],marker='o');ax.set_xticks(np.arange(len(val)),val.alpha)
        ax.set(xlabel='Total-energy loss weight alpha',ylabel=label)
    fig.suptitle(f'Pre-2023 DEV | Frozen alpha = {selection["alpha"]}; selected by deviance')
    fig.tight_layout();fig.savefig(folder/'selection_validation.png',dpi=160);plt.close(fig)
    if not stages:return
    totals=pd.read_csv(out/'daily_total_energy_summary.csv');raw=pd.read_csv(out/'daily_derived_fields.csv')
    grades=pd.read_csv(out/'daily_grade_summary.csv');arms=('coupled_base','coupled_total');colors=('#5b7590','#c67735')
    for stage in stages:
        fig,axs=plt.subplots(1,3,figsize=(12,3.6));sub=totals[totals.period==stage.name]
        for ax,metric,title in zip(axs,[PRIMARY,'total_energy_daily_MAE_J','total_energy_predicted_observed_ratio'],['Total-energy deviance (sqrt J)','Daily total-energy MAE (J)','Predicted / observed energy']):
            for i,arm in enumerate(arms):
                values=sub[sub.arm==arm][metric]
                ax.bar(i,values.mean(),yerr=values.std(ddof=1) if len(values)>1 else 0,capsize=3,color=colors[i])
                ax.scatter(np.full(len(values),i),values,color='black',s=15,zorder=3)
            ax.set_xticks([0,1],['Base','+ Total energy']);ax.set_title(title,fontsize=10)
            if metric.endswith('ratio'):ax.axhline(1,color='gray',ls='--',lw=1)
        fig.suptitle(stage.name+' | Each dot is one seed');fig.tight_layout()
        fig.savefig(folder/f'{stage.name}_total_energy_comparison.png',dpi=160);plt.close(fig)
        part=raw[raw.period==stage.name];actual=part.drop_duplicates('date').sort_values('date')
        fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
        dates=pd.to_datetime(actual.date);obs=actual.observed_energy_total_J.to_numpy()
        axs[0].plot(dates,obs,color='black',lw=1,label='Observed (all three bands)')
        axs[1].plot(dates,np.cumsum(obs)/1e6,color='black',label='Observed')
        for color,arm in zip(colors,arms):
            f=part[part.arm==arm].groupby('date').mean(numeric_only=True).reindex(actual.date)
            pred=f.predicted_energy_total_J.to_numpy()
            axs[0].plot(dates,pred,color=color,alpha=.85,label=arm+' (seed mean)')
            axs[1].plot(dates,np.cumsum(pred)/1e6,color=color,label=arm+' (seed mean)')
        axs[0].set_yscale('symlog',linthresh=1000);axs[0].set(ylabel='Daily energy (J; symlog)',title=stage.name+' | E >= 1e3 J; zeros retained')
        axs[1].set(ylabel='Cumulative energy (MJ)');axs[0].legend(fontsize=8);axs[1].legend(fontsize=8)
        fig.autofmt_xdate();fig.tight_layout();fig.savefig(folder/f'{stage.name}_daily_cumulative_energy.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(10,3.3));sub=grades[grades.period==stage.name]
        for ax,metric in zip(axs,['grade_NLL','grade2_recall','grade3_recall']):
            for i,arm in enumerate(arms):
                values=sub[sub.arm==arm][metric]
                ax.bar(i,values.mean(),yerr=values.std(ddof=1) if len(values)>1 else 0,capsize=3,color=colors[i])
                ax.scatter(np.full(len(values),i),values,color='black',s=14,zorder=3)
            ax.set_xticks([0,1],['Base','+ Total energy']);ax.set_title(metric)
        fig.suptitle(stage.name+' | Grade diagnostics, not training objectives');fig.tight_layout()
        fig.savefig(folder/f'{stage.name}_grade_comparison.png',dpi=160);plt.close(fig)
