"""Compact experiment report and figures, with explicit comparator interpretation."""
import numpy as np
import pandas as pd
from ._eval.core import dump


def generate(out,ctx,classes,spatial,configs,figures=True):
    lines=['# 6306 固定多能级共同场实验','',
      '本轮固定两组：高能单任务 high_only 与三能级共同预测 multilevel；均采用共同四维场和原工程输入。',
      '真实能量等级：0=无记录E≥10^3 J；1=[10^3,10^4)；2=[10^4,10^5)；3=E≥10^5 J。',
      '日、XY网格日、6小时时间格分别按该单元内的最高事件能量确定等级；多事件计数仍保留。','',
      '## 固定方法','',
      '- 历史10日的XY/XZ/YZ输入与7个工程通道、原归一化、A/B切分和空间范围保持一致。',
      '- high_only保留一个高能事件场；multilevel增加弱、中两个事件场，共享全部历史编码器、融合层和工程分支。',
      '- 每个能级场独立求和得到六投影。三个能级场按阈值相加形成累计事件场，确保超限概率单调。',
      '- 每个能级均使用原发生BCE与空间/时间投影Poisson偏差，按各能级训练统计量归一化。',
      '- L_high=L3；L_multi=(L1+L2+L3)/3。空间/时间损失权重沿用各期原高能实验，不新增搜索。',
      '- 高能分支和全部共享参数在配对种子下逐字节同初始化；批次排列、优化器、固定轮次相同。',
      '- 多能级模型必要地增加两个输出头；参数量列于parameter_counts.csv，不能宣称严格等参数对照。','',
      '## 四级概率与分类规则','',
      '设三个互斥能级在目标单元的预计事件数为λ1、λ2、λ3。在条件独立Poisson工作假设下：',
      'P0=exp(-λ1-λ2-λ3)，P1=exp(-λ2-λ3)(1-exp(-λ1))，P2=exp(-λ3)(1-exp(-λ2))，P3=1-exp(-λ3)。',
      '先按日/网格/时间格累加强度，再计算概率。所有概率和为1；累计超限概率天然单调。',
      '概率是工作模型估计，并非预先保证校准；Brier、NLL和可靠性分箱用于评价。',
      '固定argmax决策，并列取较低级；不利用A/B标签调分类阈值或校准参数。','',
      '## 对照名称必须准确','',
      '- multilevel：三个能级均有监督，是本轮的四级预测模型。',
      '- high_plus_train_prior：高能单任务只学习P3，剩余概率按本期训练集中0/1/2级比例分配；这是明确构造的四级决策基线，不能说高能模型已经学会弱/中级。',
      '- train_grade_prior：本期训练期四级频率常数。',
      '- history_band_counts：本期训练期分能级日均计数，经相同Poisson公式转换成四级概率。',
      '- 空间表中的high_only：对弱、中级仍是旧高能分数的跨能级定位；相应Brier为空。',
      '- 空间表中还提供uniform_area与history_matched_band，面积预算与旧实验完全相同。','',
      '## 指标与阅读顺序','',
      '1. classification_seed_summary.csv：日级macro_F1_4为主要分级指标，同时看网格日和时间格表现。',
      '2. per_class_metrics.csv与confusion_matrices.csv：每级支持数、召回、精确率、F1，注意最高能级的稀少样本。',
      '3. spatial_seed_summary.csv：强事件AP/覆盖是否受多任务影响，弱中级是否提高，并与历史热点比较。',
      '4. paired_comparisons.csv：同一时期同一种子的多能级减对照差值；F1/AP/覆盖越高越好，MAE/NLL/Brier越低越好。',
      '5. field_consistency.csv：每个能级六投影的总量相容检查；不是预测精度指标。',
      '6. audit/old_high_reference_comparison.csv：新高能对照与旧缓存的数值差异；跨设备/版本可不同。本轮结论以新配对训练为准。',
      '7. evaluation_arrays：保留每个评价单位的真值和四级概率，可独立复核混淆矩阵/F1/Brier等。','',
      '## 固定边界','',
      'A/B已被查看，因此本轮为探索性任务扩展，不称全新独立测试。不因结果不理想追加种子、阈值、轮次或调权。',
      'A/B合并时先拼接同一种子的不同日期，再重算指标；种子只衡量训练随机波动，不增加独立样本。',
      'macro_F1_4固定对四级等权平均，无支持且无预测类别F1记0，支持数始终单列；平衡准确率仅平均有真值支持的类别。',
      '总体准确率可能被大量0级网格支配，不单独作为成功依据。AB的AP还受到分期分数尺度差异影响。',
      '沿用原unknown监测状态的探索性目录口径；0级表示没有记录到阈值事件，不等于已确认正常监测下的绝对无事件。',
      '能量分级并非经标定的冲击地压灾害等级；扩充低能标签不增加高能事件的独立评价样本。','']
    d=classes[(classes.period=='AB')&(classes.unit=='day')].groupby('method')[['macro_F1_4','accuracy','ordinal_MAE']].mean()
    lines+=['## A+B日级描述性结果','','```text',d.to_string(float_format=lambda x:f'{x:.5f}'),'```','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    dump(out/'SUMMARY.json',dict(status='fixed_multilevel_experiment_complete',
         formal_fits_planned=len(configs),periods=['A','B'],model_arms=['high_only','multilevel'],
         epochs=next(iter(configs))['settings']['epochs'],
         primary_metric='day macro_F1_4; inspect class recalls and high-event tradeoff',
         AB_day=classes[(classes.period=='AB')&(classes.unit=='day')].to_dict('records')))
    if figures:plot(out,classes,spatial)


def plot(out,classes,spatial):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=out/'figures';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    methods=['multilevel','high_plus_train_prior','train_grade_prior','history_band_counts']
    for ax,period in zip(axes,['A','B','AB']):
        part=classes[(classes.period==period)&(classes.unit=='day')].groupby('method').macro_F1_4.mean()
        ax.bar(range(4),[part[m] for m in methods],color=['#397aa5','#e49b45','#9a9a9a','#73916a'])
        ax.set(xticks=range(4),xticklabels=['Multi','High+prior','Prior','History'],title=period,ylim=(0,1))
        ax.tick_params(axis='x',rotation=25)
    axes[0].set_ylabel('Day macro F1 (four fixed classes)')
    fig.tight_layout();fig.savefig(folder/'day_macro_F1.png',dpi=180);plt.close(fig)
    cm=pd.read_csv(out/'confusion_matrices.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,method in zip(axes,['multilevel','high_plus_train_prior']):
        part=cm[(cm.period=='AB')&(cm.unit=='day')&(cm.method==method)]
        # Mean over seed confusion counts; these are not additional independent days.
        matrix=part.groupby(['true_grade','predicted_grade'])['count'].mean().unstack().to_numpy()
        frac=np.divide(matrix,matrix.sum(1,keepdims=True),out=np.zeros_like(matrix),where=matrix.sum(1,keepdims=True)>0)
        ax.imshow(frac,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{frac[i,j]:.2f}',ha='center',va='center',color='white' if frac[i,j]>.6 else 'black')
        ax.set(title=method,xlabel='Predicted grade',ylabel='True grade',xticks=range(4),yticks=range(4))
    fig.tight_layout();fig.savefig(folder/'day_confusion_recall.png',dpi=180);plt.close(fig)
