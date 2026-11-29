"""All four cells, paired contrasts and interaction; no outcome-driven selection."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from ._legacy.common import table,dump,clean,require,sha
from ._legacy.metrics import DIRECTIONS

ARMS=('common_micro','independent_micro','common_engineering','independent_engineering')
METRICS=list(DIRECTIONS)


def contrasts(rows):
    df=pd.DataFrame(rows);out=[]
    for metric in METRICS:df[metric]=pd.to_numeric(df[metric],errors='coerce')
    comparisons=[('engineering_gain_common','common_engineering','common_micro'),
                 ('engineering_gain_independent','independent_engineering','independent_micro'),
                 ('structure_effect_micro','common_micro','independent_micro'),
                 ('structure_effect_engineering','common_engineering','independent_engineering')]
    for (period,seed),g in df.groupby(['period','seed']):
        require(len(g)==4 and set(g.arm)==set(ARMS),'Incomplete/duplicate four-cell result')
        z=g.set_index('arm')
        for metric in METRICS:
            for name,left,right in comparisons:
                a,b=z.loc[left,metric],z.loc[right,metric]
                delta=float(a-b) if pd.notna(a) and pd.notna(b) else np.nan
                out.append(dict(period=period,seed=seed,contrast=name,metric=metric,left=left,right=right,
                    left_value=a,right_value=b,delta=delta,better_direction=DIRECTIONS[metric],signed_advantage=delta*DIRECTIONS[metric]))
            c=z.loc['common_engineering',metric]-z.loc['common_micro',metric]
            i=z.loc['independent_engineering',metric]-z.loc['independent_micro',metric]
            delta=float(c-i) if pd.notna(c) and pd.notna(i) else np.nan
            out.append(dict(period=period,seed=seed,contrast='interaction',metric=metric,
                left='common engineering gain',right='independent engineering gain',left_value=c,right_value=i,
                delta=delta,better_direction=DIRECTIONS[metric],signed_advantage=delta*DIRECTIONS[metric]))
    paired=pd.DataFrame(out)
    summary=paired.groupby(['period','contrast','metric']).agg(seeds=('delta','count'),
        delta_mean=('delta','mean'),delta_sd=('delta','std'),signed_advantage_mean=('signed_advantage','mean'),
        positive_seeds=('signed_advantage',lambda s:int((s>1e-12).sum())),
        negative_seeds=('signed_advantage',lambda s:int((s< -1e-12).sum()))).reset_index()
    return paired,summary


def generate(out,collections,configs,audit,counts):
    out=Path(out)
    names=['metrics','daily_scores','event_cell_ranks','time_bin_scores','view_metrics','time_head_metrics','consistency_daily']
    for name,rows in zip(names,collections):table(out,name,rows)
    table(out,'parameter_counts',configs)
    paired,summary=contrasts(collections[0]);table(out,'paired_differences',paired);table(out,'contrast_summary',summary)
    df=pd.DataFrame(collections[0])
    for metric in METRICS:df[metric]=pd.to_numeric(df[metric],errors='coerce')
    means=df.groupby(['period','arm'])[METRICS].agg(['mean','std'])
    means.columns=['_'.join(x) for x in means.columns];table(out,'metrics_mean_sd',means.reset_index())
    con=pd.DataFrame(collections[6])
    table(out,'consistency_summary',con.groupby(['period','arm','axis']).agg(
        absolute_mean=('absolute_l1','mean'),absolute_max=('absolute_l1','max'),relative_mean=('relative_l1','mean')).reset_index())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#305B92','#7DA7D9','#B8572A','#E5A277']
    chosen=['cell_AP','day_AP','recall_top10','conditional_time_event_nll']
    fig,axes=plt.subplots(2,4,figsize=(14,7),squeeze=False)
    for row,period in enumerate(('A','B')):
        for col,metric in enumerate(chosen):
            ax=axes[row,col];g=df[df.period.eq(period)]
            for j,arm in enumerate(ARMS):
                values=g[g.arm.eq(arm)][metric].to_numpy(float)
                if np.isfinite(values).any():ax.bar(j,np.nanmean(values),color=colors[j],width=.7)
                ax.scatter(np.linspace(j-.16,j+.16,len(values)),values,color='black',s=13,zorder=3)
            ax.set_xticks(range(4),['C-M','I-M','C-E','I-E']);ax.set_title(period+' / '+metric,fontsize=10)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('C: common field; I: independent heads; M: microseismic only; E: engineering added\nDots are seeds, not independent event samples',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,period in zip(axes,('A','B')):
        for j,metric in enumerate(chosen):
            v=paired[(paired.period==period)&(paired.contrast=='interaction')&(paired.metric==metric)]
            ax.scatter(np.linspace(j-.15,j+.15,len(v)),v.signed_advantage,s=30)
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(4),chosen,rotation=15,ha='right',fontsize=8)
        ax.set_title(period+' / interaction (direction adjusted)')
    fig.tight_layout();fig.savefig(out/'interaction.png',dpi=180);plt.close(fig)
    lines=['# 6306 采动信息与多投影一致性框架：固定四组对照','',
        '四组：共同场/独立六头 × 仅微震/微震加既有采动信息。结果是已查看A/B后的探索性补充。',
        '新增工程分支接入共享XY融合特征；距离不是事件计数，不求和成六幅距离投影。',
        '工程信息为既有7通道：推进量、停产意见、两类有效掩码、近似工作面线段距离、有符号超前距离及位置有效掩码。',
        'XY为既有旋转局部坐标。距离在该网格中心计算，不再次旋转；未加入地质、断层、岩层变量。',
        '输入为历史10天；预测D日最多使用D-2日报，不插值、不向前填充、不删除缺报日期。日报真实发布时间未逐条验证。',
        '保留原15轮、A/B、种子42/43/44和原six损失权重，无新调权、早停或测试集选模。',
        '工程分支零输出初始化使每一结构的初始预测与其旧模型相同；两种结构使用相同初始化的工程分支。',
        '主指标：网格AP、日级AP；辅以有效物理面积覆盖、Brier、六投影AP、日内条件NLL及28项一致性检验。',
        '独立六头日级输出固定来自XY，时段输出固定来自TX；TY和TZ同时报告，不事后挑选。',
        '概率采用1-exp(-期望计数)的Poisson工作假设；不把概率相加，不把排序AP写成准确率。',
        'paired_differences：正差值为左组减右组；signed_advantage已按指标优劣方向调整。',
        'interaction=(共同场加工程-共同场仅微震)-(独立头加工程-独立头仅微震)。它是描述性交互差值，不是显著性证明。',
        '工程输入比较同时增加分支参数，故估计的是该工程信息接入方案的整体效果，不能严格拆分为纯信息效应与容量效应。',
        '共同场与独立头的参数化不同；差值不能全部归因于一致性。原权重曾在共同场内部选择，不声称两种结构分别充分调参后的优劣。',
        '一致性接近零由共同场结构保证，不证明预测正确；六二维边际也不能唯一确定真实四维联合分布。',
        '三个种子只反映训练随机性，不增加独立高能事件数。A/B不是新独立测试集；不生成显著性或创新性认证。',
        '', '## 固定预算与本次状态',json.dumps(clean(counts),ensure_ascii=False,indent=2),
        '', '## 预先固定的结论边界',
        '- 若共同场加工程在主指标稳定改善：限于对应时期与指标讨论工程接入效果。',
        '- 若两种结构均改善：说明该接入方案具有通用价值，不强称共同场特有优势。',
        '- 若交互差值为正：只报告共同场中观测到的额外收益及种子分布，不作统计显著性结论。',
        '- 若表现混合或下降：保留全部结果，讨论代价；不自动扩展变量、调权或追加种子。',
        '- 完成这一个四组对照后收尾。',
        '', '## 结果文件',
        'metrics.csv完整逐种子指标；contrast_summary.csv四项对照与交互；parameter_counts.csv参数量；',
        'event_cell_ranks.csv逐事件格排名；time_head_metrics.csv各时间头；audit/包含日报可用性及逐样本来源；',
        'case_*.png按预先固定规则展示各时期首/中/末事件日、种子42，不按预测好坏选例。',
        '模型与断点仅保留本地，回传engineering_joint_results.zip即可。']
    (out/'REPORT.md').write_text('\n\n'.join(lines),encoding='utf-8')
    dump(out/'SUMMARY.json',clean(dict(status='all_four_cells_evaluated',formal_new_fit_budget=audit['new_formal_fits'],
        counts=counts,rows=len(df),study_status='exploratory_existing_A_B',stopping_rule='fixed_2x2_complete_no_expansion')))


def cases(out,tasks,predictions,dates):
    import matplotlib.pyplot as plt
    for period in ('A','B'):
        task=next(t for t in tasks if t['period']==period);ids=task['ev'];stage=task['stage']
        positives=np.flatnonzero(stage['labels']['xy'][ids].sum((1,2))>0)
        if not len(positives):continue
        chosen=np.unique(positives[np.linspace(0,len(positives)-1,min(3,len(positives))).astype(int)])
        for j in chosen:
            views=('xy','xz','yz','tx','ty','tz')
            fig,axes=plt.subplots(5,6,figsize=(15,10),squeeze=False)
            data=[{k:stage['labels'][k][ids[j]] for k in views}]+[
                {k:predictions[(period,42,arm)][k][j] for k in views} for arm in ARMS]
            for col,k in enumerate(views):
                vmax=max(float(d[k].max()) for d in data[1:]);vmax=max(vmax,1e-9)
                for row,d in enumerate(data):
                    a=np.ma.array(d[k],mask=~stage['masks'][k]);ax=axes[row,col]
                    im=ax.imshow(a,origin='lower',aspect='auto',vmin=0,vmax=None if row==0 else vmax,cmap='viridis')
                    ax.set_xticks([]);ax.set_yticks([])
                    if row==0:ax.set_title(k.upper())
                    if col==0:ax.set_ylabel((['Observed counts']+list(ARMS))[row],fontsize=8)
                    fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
            fig.suptitle(f'{period} / {dates[ids[j]]} / seed 42; grid-index axes; predicted rates share column scales')
            fig.tight_layout(rect=(0,0,1,.97));fig.savefig(Path(out)/f'case_{period}_{dates[ids[j]]}.png',dpi=150);plt.close(fig)


def archive(out):
    out=Path(out);target=out/'engineering_joint_results.zip';tmp=out/'engineering_joint_results.zip.pending'
    excluded={'models','reused_micro','predictions'}
    files=[p for p in out.rglob('*') if p.is_file() and not (set(p.relative_to(out).parts)&excluded)
           and not p.name.endswith(('.zip','.pending','.pth','.npz')) and p!=out/'completed.json']
    hashes={p.relative_to(out).as_posix():sha(p) for p in files}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(out).as_posix())
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps(hashes,indent=2))
    tmp.replace(target)
