from pathlib import Path
import numpy as np
import pandas as pd
from .utils import dump, read_json

LABELS={'count_fixed':'Count x fixed mean','energy_only':'Energy only','independent':'Independent heads',
        'coupled':'Bounded coupling','static':'Training static','recent10':'Recent 10 days','uniform':'Uniform'}


def generate(out,stages,settings,profile,seeds,figures=True):
    out=Path(out); metrics=pd.read_csv(out/'metrics.csv'); grades=pd.read_csv(out/'grade_metrics.csv')
    consistency=pd.read_csv(out/'structural_consistency.csv')
    main=metrics[(metrics.scope=='full_calendar') & (metrics.group=='band3')]
    cols=['period','arm','count_NLL_per_day','count_spatial_NLL_per_event','day_AP',
          'event_coverage_0.01','event_coverage_0.05','energy_daily_MAE_J']
    selected=main.groupby(['period','arm'])[cols[2:]].mean().reset_index()
    lines=['# 6306 三维计数与能量联合预测实验报告','',
       '本报告由实际运行结果自动生成。成功完成运行不代表耦合模型优于其他方法。',
       f'运行配置：{profile}；种子：{seeds}；每组固定 {settings["epochs"]} 轮。',
       '预测时点为目标日零时，输入为此前10个自然日；输出为未来全天XYZ场，不预测日内时段。',
       '分能级边界为 [10³,10⁴)、[10⁴,10⁵)、[10⁵,+∞) J。总场仅覆盖 E≥10³ J。',
       '主评价保留完整日历，目录无记录日按零观测处理，监测状态未知不解释为确认安全。',
       'legacy_usable 只复算相同模型在旧日期子集的指标，不是按旧筛选规则重新训练。',
       'A/B时期已反复查看，所有结果属于探索性评价；三种子不增加高能事件数。',
       '', '## 四组对照',
       '- count_fixed：只监督分能级计数；累计能量=计数×本期训练集事件加权平均能量。',
       '- energy_only：只监督分能级累计能量；不伪造计数、占据或等级概率。',
       '- independent：共享编码器，计数与能量分别输出；两项损失相加。',
       '- coupled：计数乘以能级范围内的平均事件能量参数；两项损失相加。',
       '所有组采用相同历史编码器、采动输入和固定的1/2/4倍空间聚合及全日总量监督。',
       '计数使用Poisson均值偏差，能量使用按能级下界缩放后的Tweedie p=1.5均值偏差。',
       '二者均由训练数据计算基准损失归一化；不将损失之和称为完整联合概率似然。',
       '派生等级采用条件独立Poisson工作假设，不保证校准；等级0指无E≥10³ J记录。',
       '', '## 高能目标结果（三种子均值或本次单种子结果）','',
       '```text',selected.to_string(index=False,float_format=lambda x:f'{x:.6g}'),'```','',
       'AB行合并可加总的逐日量；AP只报告分期值，不能把分期AP算术平均冒充合并AP。',
       '所有覆盖率均为精确XYZ物理体积预算，按预测量/有效体积排序；并列和边界使用分数选择。',
       '能量覆盖可能受少数大事件主导，请同时查看分能级、逐日与逐事件结果。',
       '', '## 文件阅读顺序',
       '1. audit/counts_and_energy.csv、sample_manifest.csv：日期、事件数、能量总量及因果窗口。',
       '2. seed_summary.csv、metrics.csv：各场分期表现与训练随机波动。',
       '3. paired_block_intervals.csv：coupled分别对独立头、固定能量、能量单任务和近期热点的配对差。',
       '4. high_energy_events.csv：每次高能事件的空间评分、1%/5%体积命中。',
       '5. grade_metrics.csv、probability_reliability.csv：最高能级分类及概率校准。',
       '6. structural_consistency.csv：能级界限违反程度；一致性本身不是预测精度。',
       '7. runtime.csv：参数量、训练耗时、显存、带输入组装的推理耗时。',
       '', '## 如何判断是否值得转为论文主线',
       '先检查coupled相对independent是否降低预先指定的能量均值偏差/计数NLL，且中高能定位没有系统性退步。',
       '再检查能量是否超过count_fixed：若没有，不能声称学会了随历史变化的事件能量强度。',
       '比较空间、日期和总量，不只看覆盖饱和或低能样本贡献。未获增益应如实保留结果，停止追加模块。',
       '置信区间按自然日分块，先对配对种子取均值；区间条件于已拟合模型，不包括重训或跨矿变化。',
       '本流程不根据A/B结果自动换阈值、选最好种子、改训练轮次或宣称验证成功。',
       '', '## 重跑与恢复',
       '相同命令自动跳过哈希核验通过的完成模型；未完成模型从最后完整epoch恢复。',
       'report只读完整模型/预测并重算报告，不训练；缺少预测时会从已完成模型重建预测。',
       '配置、输入或代码变化必须使用新输出目录。若进程已结束但锁残留，使用--clear-lock。',
       '结果包不包含原始目录、模型权重和大型预测数组；这些保留在本机输出目录，可重算。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'SUMMARY.json',dict(profile=profile,seeds=seeds,synthetic=profile=='synthetic',
          stage_names=[s.name for s in stages],status='experiment_completed_not_claim_of_superiority',
          primary_energy_metric='energy_tweedie_deviance_per_day',primary_count_metric='count_NLL_per_day',
          high_energy_table=selected.to_dict('records'),unit='daily XYZ; energy J; physical volume m3'))
    if figures:
        plot(out,stages,metrics,grades,seeds)


def plot(out,stages,metrics,grades,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for period in [s.name for s in stages]:
        tab=metrics[(metrics.period==period)&(metrics.scope=='full_calendar')]
        fig,axs=plt.subplots(1,3,figsize=(13,3.7))
        for j,band in enumerate(('band1','band2','band3')):
            for arm in LABELS:
                sub=tab[(tab.group==band)&(tab.arm==arm)]
                if sub.empty or arm=='energy_only':continue
                budgets=[.01,.025,.05,.1,.2]
                axs[j].plot(np.array(budgets)*100,[sub[f'event_coverage_{b:g}'].mean()*100 for b in budgets],marker='o',ms=3,label=LABELS[arm])
            axs[j].set(title=band,xlabel='XYZ physical volume budget (%)',ylabel='Event coverage (%)',ylim=(0,105))
            axs[j].grid(alpha=.2)
        axs[-1].legend(fontsize=7);fig.suptitle(period+' | Daily three-dimensional event coverage')
        fig.tight_layout();fig.savefig(folder/f'{period}_coverage.png',dpi=170);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4))
        sub=tab[tab.group=='ge1e3'].groupby('arm').energy_daily_MAE_J.agg(['mean','std']).reindex(LABELS)
        ax.bar(np.arange(len(sub)),sub['mean'],yerr=sub['std'].fillna(0),color='#3b6f91',capsize=3)
        ax.set_xticks(np.arange(len(sub)),[LABELS[x] for x in sub.index],rotation=25,ha='right')
        ax.set(title=period+' | E >= 1e3 J',ylabel='Daily total energy MAE (J)')
        fig.tight_layout();fig.savefig(folder/f'{period}_energy_error.png',dpi=170);plt.close(fig)
    # Predeclared case selection: every high-energy evaluation day, first fixed seed; no best-day selection.
    for stage in stages:
        high=stage.events[stage.events.day_index.isin(stage.evaluation)&(stage.events.band==2)]
        for target in sorted(high.day_index.unique()):
            pos=int(np.flatnonzero(stage.evaluation==target)[0]);actual_c,actual_e=stage.targets([target])
            maps=[]
            for arm in ('count_fixed','independent','coupled'):
                with np.load(out/'predictions'/f'{stage.name}_{arm}_seed{seeds[0]}.npz') as f:
                    maps.append((LABELS[arm],f['energy'][pos,2].astype(float)))
            maps.append(('Observed high-band energy',actual_e[0,2]))
            projections=[lambda a:a.sum(0),lambda a:a.sum(1),lambda a:a.sum(2)]
            fig,axs=plt.subplots(3,4,figsize=(13,8))
            for row,(project,label) in enumerate(zip(projections,('XY','XZ','YZ'))):
                values=[project(m) for _,m in maps];vmax=max(max(float(a.max()),1) for a in values)
                positive=np.concatenate([a[a>0] for a in values]);vmin=max(float(np.quantile(positive,.1)) if len(positive) else 1,vmax*1e-6)
                for col,((name,_),a) in enumerate(zip(maps,values)):
                    ax=axs[row,col];im=ax.imshow(np.ma.masked_less_equal(a,0),origin='lower',aspect='auto',cmap='magma',norm=LogNorm(vmin=vmin,vmax=vmax))
                    ax.set_title(name if row==0 else '',fontsize=9);ax.set_ylabel(label+' grid index' if col==0 else '')
                    fig.colorbar(im,ax=ax,fraction=.046,pad=.03)
            fig.suptitle(f'{stage.name} {stage.dates[target]} | High-band energy projections (J), seed {seeds[0]}')
            fig.tight_layout();fig.savefig(folder/f'case_{stage.name}_{stage.dates[target]}.png',dpi=150);plt.close(fig)
