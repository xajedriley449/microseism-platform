import html,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils import *


def report(ctx):
    dest=ctx.out/'evaluation';fig=ctx.out/'figures';fig.mkdir(exist_ok=True)
    if read_json(dest/'completed.json')['identity']!=ctx.identity:raise ValueError('评价身份不一致')
    metric=pd.read_csv(dest/'model_metrics_per_seed.csv');views=pd.read_csv(dest/'view_metrics.csv')
    alarm=pd.read_csv(dest/'alarm_metrics.csv');pred=pd.read_csv(dest/'daily_predictions.csv')
    pairs=pd.read_csv(dest/'paired_differences.csv')
    fields=['daily_AP','Brier','count_MAE','spatial_projection_AP','spatial_projection_coverage_5pct','conditional_time_NLL']
    summary=metric.groupby(['split','band','variant'],sort=False)[fields].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(x).rstrip('_') if isinstance(x,tuple) else x for x in summary.columns]
    summary.to_csv(dest/'model_metrics_summary.csv',index=False,encoding='utf-8-sig')
    seed=read_json(ctx.out/'selection_frozen_before_test.json')['visualization_seed']
    p=pred[(pred.split=='test')&(pred.band==3)&(pred.seed==seed)]
    f,axes=plt.subplots(3,1,figsize=(12,9),constrained_layout=True)
    for variant in ctx.variants:
        rows=p[p.variant==variant];axes[0].plot(np.arange(len(rows)),rows.p_event,label=variant,alpha=.8)
        history=read_json(ctx.out/'models'/f'{variant}_seed{seed}'/'history.json')
        axes[1].plot([r['epoch'] for r in history],[r['validation_objective'] for r in history],label=variant)
    base=p[p.variant==ctx.variants[0]]
    for x in np.flatnonzero(base.true_count.to_numpy()>0):axes[0].axvline(x,color='black',alpha=.18)
    axes[0].set(xlabel='Test target-day index',ylabel='P(high-energy event)',title=f'Unknown next-day forecasts | fixed seed {seed}')
    axes[1].set(xlabel='Epoch',ylabel='Validation objective (lower is better)',title='Same checkpoint criterion for P3 and P6')
    ids=ctx.indices['test'];feature=ctx.activity[ids,-1];scale=ctx.aux_audit['production']['scaler']
    adv=np.expm1(feature[:,0]*np.log1p(scale['daily_q95_m']));adv[feature[:,5]==0]=np.nan
    week=np.expm1(feature[:,2]*np.log1p(scale['sum7_scale_m']));week[feature[:,7]==0]=np.nan
    axes[2].plot(adv,label='Latest available advance (m)',alpha=.85)
    axes[2].plot(week,label='Past 7 report-days advance (m)',alpha=.8)
    axes[2].set(xlabel='Test target-day index',ylabel='Advance (m)',title='Production available under declared lag policy; gaps stay missing')
    for ax in axes:ax.legend(fontsize=8,ncol=4);ax.grid(alpha=.2)
    f.savefig(fig/'forecast_and_training.png',dpi=145);plt.close(f)
    truth=ctx.truth('test');valtruth=ctx.truth('validation')
    count=ctx.counts[ctx.indices['test'],3]
    cases=list(np.flatnonzero(count>0))+list(np.flatnonzero(count==0)[:ctx.cfg['regular_case_days']])
    # 按数据可用性预定展示组，不按测试成绩挑图。
    aux=next(a for a in ('ACT','N') if 'P6_'+a in ctx.variants and 'P3_'+a in ctx.variants)
    result={}
    for variant in ['P3_'+aux,'P6_'+aux]:
        with np.load(ctx.out/'predictions'/f'{variant}_seed{seed}'/'test'/'views.npz',allow_pickle=False) as a:
            result[variant]={k:a[k] for k in VIEWS}
    vmax=max(1.,max(float(np.log1p(a[:,3]).max()) for a in valtruth.values()));case_links=[]
    for index in cases:
        date=str(ctx.splits['test'][index].date())
        f,axes=plt.subplots(3,6,figsize=(17,8),constrained_layout=True)
        for row,(name,arrays) in enumerate([('Observed next day',truth),*result.items()]):
            for col,key in enumerate(VIEWS):
                a=arrays[key][index,3];ax=axes[row,col]
                im=ax.imshow(np.log1p(a),origin='lower',aspect='auto',vmin=0,vmax=vmax,cmap='magma')
                ax.set_title(f'{key} | count={a.sum():.3g}',fontsize=9)
                if col==0:ax.set_ylabel(name)
                if key.startswith('T'):ax.set_yticks(range(4),['00-06','06-12','12-18','18-24'],fontsize=7)
        f.suptitle(f'{date} | high-energy band | fixed seed {seed} | log(1+count), shared validation color scale')
        f.colorbar(im,ax=axes.ravel().tolist(),shrink=.6)
        filename=f'sixviews_{date}.png';f.savefig(fig/filename,dpi=120);plt.close(f)
        case_links.append(f'<details><summary>{date}：真实高能事件 {int(count[index])} 次</summary><img src="figures/{filename}"></details>')
    def table(frame):return frame.to_html(index=False,border=0,float_format=lambda x:f'{x:.5f}',na_rep='—',escape=True)
    high=summary[(summary.split=='test')&(summary.band==3)]
    high_pairs=pairs[(pairs.split=='test')&(pairs.band==3)].groupby('comparison',sort=False)[[x for x in pairs if x.startswith('delta_')]].mean().reset_index()
    time=views[(views.split=='test')&(views.band==3)&views.view.str.startswith('T')].groupby('variant',sort=False)[['conditional_time_NLL_per_event','time_top1_expected_hit']].mean().reset_index()
    alarmhigh=alarm[(alarm.split=='test')&(alarm.band==3)][['variant','seed','rule','threshold','alarm_days','TP','FP','FN','precision','recall']]
    status='流程验收：真实数据小子集、缩小主干、2 轮，不能用于研究结论。' if ctx.smoke else '四组与全部预设种子均已列出；生产活动记录按声明的时间策略接入。'
    execution=read_json(ctx.out/'execution.json');audit=read_json(ctx.out/'data_audit.json')
    production=ctx.aux_audit['production']
    availability=pd.DataFrame([{'split':k,**v} for k,v in production['coverage'].items()])
    interactions=pd.read_csv(dest/'interaction_effect.csv')
    interactions=interactions[(interactions.split=='test')&(interactions.band==3)]
    uses=pd.read_csv(dest/'activity_use_diagnostic.csv');uses=uses[(uses.split=='test')&(uses.band==3)]
    daily=pd.read_csv(dest/'daily_metrics.csv')
    simple=daily[(daily.split=='test')&(daily.band==3)&(daily.seed==-1)][['variant','daily_AP','Brier','count_MAE','predicted_events']]
    convergence=[]
    for variant in ctx.variants:
        for sn in ctx.cfg['seeds']:
            done=read_json(ctx.out/'models'/f'{variant}_seed{sn}'/'completed.json')
            convergence.append({'variant':variant,'seed':sn,**{k:done[k] for k in ('epochs','best_epoch','stopped_by','needs_convergence_review','parameters_total','parameters_activity_modules')}})
    pd.DataFrame(convergence).to_csv(dest/'convergence.csv',index=False,encoding='utf-8-sig')
    subset=pd.read_csv(dest/'daily_metrics_by_availability.csv')
    subset=subset[(subset.split=='test')&(subset.band==3)&(subset.seed==seed)][['variant','subset','days','positive_days','daily_AP','Brier']]
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Stage13 生产活动与次日预测</title>
    <style>body{{max-width:1380px;margin:36px auto;padding:0 24px;font:16px/1.7 system-ui;color:#172637;background:#f7f9fc}}h1,h2{{color:#143c58}}table{{border-collapse:collapse;background:white;font-size:13px;display:block;overflow:auto}}td,th{{padding:7px 10px;border-bottom:1px solid #ddd;white-space:nowrap}}img{{width:100%;background:white}}.note{{background:#e7eff8;padding:16px;border-left:4px solid #277992}}details{{margin:14px 0}}</style>
    <h1>生产活动能否改善次日高能微震预测？</h1><p class="note">{html.escape(status)}</p>
    <p>固定A主干、微震7日历史、四能级。N为无生产活动对照；ACT加入日进尺、窗口内3/7日报进尺、连续零进尺及恢复推进标记和有效掩码。四组从零训练，共用训练预算与选模规则。</p>
    <p>活动通过时序编码调制和日总量有界修正进入模型，修正分支初始为零。日报生产意见、危险等级、事件数和能量不作为采动输入；无煤壁位置及地质输入。零进尺及恢复推进是记录派生特征，并非已独立核实的停复产作业。</p>
    <h2>资料清洗与时间口径</h2>
    <p>原始日报{production['raw_rows']}条，明确格式修复{production['date_format_corrections']}条；重复日期与数值冲突保留无效标记。时间策略：{html.escape(production['status'])}。默认预测D日使用D−8…D−2共7条日报；滚动统计始终留在这7条之内。</p>
    <p>本次相对历史帧额外滞后{ctx.cfg['production_lag_days_from_frame']}日。缺少真实报送时刻的记录只在lag_assumption下使用，不虚填available_at；最终版档案不等同当时收到的档案版本。实际时间未知时，结论是该时间假设下的探索性结果。</p>{table(availability)}
    <p>last_frame_fraction为最近所需进尺通过数据与时间策略的比例；verified_last_frame_fraction才是真实报送时间核验比例。缺失不填成实际零；归一化仅拟合训练期可用历史。</p>
    <h2>高能通道：日间、空间和日内分别评价</h2>{table(high)}
    <p>AP和覆盖率越高越好；Brier、MAE、条件时间NLL越低越好。空间覆盖是三个二维投影各自5%单元预算后的平均，不是三维体积覆盖。种子标准差不等于独立事件数增加。</p>
    <h2>同种子配对差值</h2>{table(high_pairs)}
    <p>ACT−N衡量生产信息增量；P6−P3衡量同信息下的六视图增量。AP/覆盖正值为改善，Brier/时间NLL负值为改善。完整四能级与每个种子见paired_differences.csv。</p>
    <h2>六视图是否获得更大的采动增益</h2>{table(interactions)}
    <p>上表是(P6_ACT−P6_N)−(P3_ACT−P3_N)。只有配对结果支持更大改善时，才能讨论六视图更有效利用采动；不能由“加入采动之后分数提高”直接推出六视图优势。</p>
    <h2>简单日级基线</h2>{table(simple)}
    <p>Historical_mean仅用训练均值；Recent7/28仅用目标日前历史计数。判断模型时同时参照这些基线。</p>
    <h2>实际使用生产数值的诊断</h2>{table(uses)}
    <p>保持已训练权重，将ACT输入前5个活动数值置零、保留有效掩码。mean_abs_mu_change检查模型输出是否依赖活动数值；不是重新训练的公平对照，也不是物理停产情景，不单独证明因果增益。</p>
    <h2>共同可用日期子集</h2>{table(subset)}
    <p>所有模型使用同一资料可用性规则；主结果仍是全部目标日。子集仅用于定位缺失影响，不挑选表现好的日期。</p>
    <h2>预测、收敛与采动记录</h2><img src="figures/forecast_and_training.png">{table(pd.DataFrame(convergence))}
    <p>needs_convergence_review标明训练达到预算且未满足早停；不以该字段直接判定不收敛，也不自动追加某个模型训练。N组分配了同尺寸活动模块但不执行，因此分配参数相同不代表有效容量完全相同。</p>
    <p>{html.escape(f"设备={execution['device']}，精度={execution['precision']}，microbatch={execution['microbatch']}，effective_batch={execution['effective_batch']}，CUDA Graph={execution['cuda_graph']}，cache={execution['residency']}")}</p>
    <p>两个日总量MLP、概率归一化及损失均用FP32；卷积和时序模块可AMP。测速仅用训练样本。吞吐在history.json，实际GPU负载在gpu_utilization.csv；不以填满显存作为成功标准。</p>
    <h2>验证期阈值冻结后的误报漏报</h2>{table(alarmhigh[alarmhigh.rule=='val_alarm_0.1'])}
    <p>此处显示验证期报警比例不超过10%的规则；测试期自然产生报警比例，不回调阈值。其他阈值及四能级见alarm_metrics.csv。</p>
    <h2>日内时间与先验对照</h2>{table(time)}
    <p>P3使用训练期固定时间先验；P6学习有界条件修正。uniform_time、fixed_time、recent28_time只替换时间分配，保留日总量和空间边缘。近期先验仅取此前28日并收缩到训练先验。</p>
    <h2>未知次日六视图</h2><p>固定展示ACT组、种子{seed}；全部测试高能日与最早两无高能日。共享验证期色阶，坐标为网格索引。</p>{''.join(case_links)}
    <h2>实验范围</h2><p>六个输出是二维边缘分布，共享日总量，并非唯一四维联合场或应力场。只评分未知次日，不把已知历史拼入预测分数。本轮测试期已参与方法开发，不是新盲测。正式结论应结合日级AP/Brier、误报漏报、空间覆盖、日内指标和各个种子的方向，不能保证ACT或P6必然领先。</p></html>'''
    (ctx.out/'report.html').write_text(page,encoding='utf-8')


def pack(ctx):
    path=ctx.out.parent/(ctx.out.name+'_feedback.zip');temp=path.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ctx.out.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ctx.out)
            if any(x in ('cache','checkpoints') for x in rel.parts) or p.suffix in ('.pt','.tmp') or p.name=='run.lock':continue
            z.write(p,str(Path('stage13_production_'+ctx.identity[:16])/rel))
        for p in sorted(PACKAGE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md','.ps1','.txt','.csv'):
                z.write(p,str(Path('source/stage13_production')/p.relative_to(PACKAGE)))
    replace_retry(temp,path);print('反馈包：'+str(path),flush=True);return path
