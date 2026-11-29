import html,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from .utils import *

def report(ctx):
    dest=ctx.out/'evaluation';fig=ctx.out/'figures';fig.mkdir(exist_ok=True)
    if read_json(dest/'completed.json')['identity']!=ctx.identity:raise ValueError('评价身份不一致')
    daily=pd.read_csv(dest/'daily_metrics.csv');alarm=pd.read_csv(dest/'alarm_metrics.csv');view=pd.read_csv(dest/'view_metrics.csv');pred=pd.read_csv(dest/'daily_predictions.csv')
    high=daily[(daily.split=='test')&(daily.band==3)]
    summary=high.groupby('variant',sort=False).agg(daily_AP_mean=('daily_AP','mean'),daily_AP_std=('daily_AP','std'),Brier_mean=('Brier','mean'),count_MAE_mean=('count_MAE','mean'),runs=('seed','count')).reset_index()
    summary.to_csv(dest/'high_day_summary.csv',index=False,encoding='utf-8-sig')
    paired=[]
    for reference in ['R0_clean','R1_mask']:
        left=high[high.variant=='R2_reconstruct'].set_index('seed');right=high[high.variant==reference].set_index('seed')
        for seed in ctx.cfg['seeds']:
            paired.append({'comparison':'R2_reconstruct - '+reference,'seed':seed,
              'delta_daily_AP':float(left.loc[seed,'daily_AP']-right.loc[seed,'daily_AP']),
              'delta_Brier':float(left.loc[seed,'Brier']-right.loc[seed,'Brier'])})
    pairs=pd.DataFrame(paired);pairs.to_csv(dest/'paired_differences.csv',index=False,encoding='utf-8-sig')
    seed=read_json(ctx.out/'selection_frozen_before_test.json')['visualization_seed'];p=pred[(pred.split=='test')&(pred.band==3)]
    f,axes=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
    for variant in ctx.cfg['variants']:
        d=p[(p.variant==variant)&(p.seed==seed)];x=np.arange(len(d))
        axes[0].plot(x,d.p_event,label=variant,alpha=.85)
        precision,recall,_=precision_recall_curve(d.true_count>0,d.p_event);axes[1].plot(recall,precision,label=variant)
    d=p[(p.variant=='R0_clean')&(p.seed==seed)];event=np.flatnonzero(d.true_count.to_numpy()>0)
    for x in event:axes[0].axvline(x,color='black',alpha=.18)
    axes[0].set(xlabel='Test target-day index',ylabel='P(high-energy event)',title=f'Unknown next-day forecast only | fixed seed {seed}',ylim=(0,min(1,max(.1,p[p.variant.isin(ctx.cfg['variants'])].p_event.max()*1.1))))
    axes[1].axhline((d.true_count>0).mean(),color='black',ls=':',label='prevalence')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='High-energy daily precision-recall')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    f.savefig(fig/'daily_risk.png',dpi=150);plt.close(f)
    f,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    for variant in ctx.cfg['variants']:
        for s in ctx.cfg['seeds']:
            hist=read_json(ctx.out/'models'/f'{variant}_seed{s}'/'history.json')
            ax.plot([a['epoch'] for a in hist],[a['validation_high_day_AP'] for a in hist],label=f'{variant}/{s}',alpha=.75)
    ax.set(xlabel='Epoch',ylabel='Validation high-energy daily AP',title='Checkpoint selection uses validation only');ax.legend(fontsize=7,ncol=3);ax.grid(alpha=.2)
    f.savefig(fig/'training.png',dpi=150);plt.close(f)
    truth=ctx.truth('test');valtruth=ctx.truth('validation');count=ctx.counts[ctx.indices['test'],3]
    cases=list(np.flatnonzero(count>0))+list(np.flatnonzero(count==0)[:ctx.cfg['regular_case_days']]);case_links=[]
    result={}
    for variant in ['R0_clean','R2_reconstruct']:
        with np.load(ctx.out/'predictions'/f'{variant}_seed{seed}'/'test'/'views.npz') as a:result[variant]={k:a[k] for k in VIEWS}
    vmax=max(1.,max(float(np.log1p(a[:,3]).max()) for a in valtruth.values()))
    for index in cases:
        date=str(ctx.splits['test'][index].date());f,axes=plt.subplots(3,6,figsize=(17,8),constrained_layout=True)
        for row,(name,arrays) in enumerate([('Observed next day',truth),*result.items()]):
            for col,key in enumerate(VIEWS):
                a=arrays[key][index,3];ax=axes[row,col]
                im=ax.imshow(np.log1p(a),origin='lower',aspect='auto',vmin=0,vmax=vmax,cmap='magma')
                ax.set_title(f'{key} | count={a.sum():.3g}',fontsize=9)
                if col==0:ax.set_ylabel(name)
                if key.startswith('T'):ax.set_yticks(range(4),['00-06','06-12','12-18','18-24'],fontsize=7)
        f.suptitle(f'{date} | high-energy band | fixed seed {seed} | log(1+count), shared validation scale')
        f.colorbar(im,ax=axes.ravel().tolist(),shrink=.6);filename=f'sixviews_{date}.png';f.savefig(fig/filename,dpi=125);plt.close(f)
        case_links.append(f'<details><summary>{date}，真实高能事件 {int(count[index])} 次</summary><img src="figures/{filename}"></details>')
    audit=read_json(ctx.out/'data_audit.json');execution=read_json(ctx.out/'execution.json')
    def table(frame):return frame.to_html(index=False,border=0,float_format=lambda a:f'{a:.5f}',na_rep='—',escape=True)
    alarmhigh=alarm[(alarm.split=='test')&(alarm.band==3)][['variant','seed','rule','threshold','alarm_days','TP','FP','FN','precision','recall']]
    timehigh=view[(view.split=='test')&(view.band==3)&view.view.str.startswith('T')].groupby(['variant','view'],sort=False)[['conditional_time_NLL_per_event','time_top1_expected_hit']].mean().reset_index()
    status='流程验收：真实数据小子集、2轮，不能作为研究结论。' if ctx.smoke else '正式实验：全部预设组与随机种子均列出。'
    findings=[]
    for name,group in pairs.groupby('comparison',sort=False):
        findings.append(f'{name}：日AP差值均值 {group.delta_daily_AP.mean():+.5f}，{int((group.delta_daily_AP>0).sum())}/{len(group)} 个种子为正；Brier差值均值 {group.delta_Brier.mean():+.5f}（越低越好）。')
    template='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Stage11 历史重建与次日预测</title>
    <style>body{max-width:1250px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#172637;background:#f7f9fc}h1,h2{color:#143c58}table{border-collapse:collapse;background:white;font-size:13px;display:block;overflow:auto}td,th{padding:7px 10px;border-bottom:1px solid #ddd;white-space:nowrap}img{width:100%;background:white}section{margin:30px 0}.note{background:#e7eff8;padding:16px}code{background:#e6eaf0}details{margin:14px 0}</style>
    <h1>历史遮挡重建能否改善未知次日预测？</h1><p class="note">STATUS</p>
    <p>R0：完整历史预测次日。R1：完整历史和遮挡一个历史日两种输入共同预测次日。R2：在R1上增加权重0.1的历史重建损失。共享A主干、六视图和日总量解码器；三组相同初始化。重建查询仅告诉模型隐藏的是历史第几日。</p>
    <p>本页所有预测指标只评价未知次日。7日历史未复制进入预测评分。验证期冻结权重和阈值；测试期沿用既有研究数据，并非全新盲测。旧P3/P6的选模标准不同，重建作用以R2对R1、R0的比较判断。输入仍为逐日三维计数/能量网格；本轮不同时引入历史日内输入。</p>
    <h2>数据与执行</h2><p>AUDIT</p><p>EXECUTION</p><p>高能阳性日少，三种子差异不是独立矿区重复试验；不能仅凭均值小幅提升宣称稳定泛化。</p>
    <h2>高能日级预测</h2>SUMMARY<p>FINDINGS</p>PAIRS
    <p>日AP衡量对高能发生日的排序；Brier衡量发生概率误差。不能仅凭六视图空间覆盖率判断日间预警有效。各能级完整结果见 evaluation/daily_metrics.csv。</p>
    <img src="figures/daily_risk.png"><h2>验证期阈值下的测试报警</h2><p>val_F1：验证期F1最大。val_alarm：验证期报警比例上限。测试报警率允许自然变化，不按测试标签回调。事后整段Top-k排名另存 retrospective_ranking.csv，只作为诊断。</p>ALARMS
    <h2>日内分配与六视图</h2><p>条件时间NLL越低越好；同分首选时段采用随机打破平局的期望命中。R2同时报告均匀时间及固定训练期时间先验的反事实对照。六图来自独立投影头，共享总量，不宣称唯一四维共同场。</p>TIME
    <h2>训练与辅助任务</h2><img src="figures/training.png"><p>历史重建诊断单列于 reconstruction_diagnostic.csv，只评分被隐藏的历史日。它可能借助该历史日之后、但仍早于预测日的已知记录；属于重建任务，不能当作当时可用的历史预报。</p>
    <h2>次日高能六视图案例</h2><p>固定使用中间编号种子；展示全部测试高能日和前两无高能日。所有图使用同一验证期确定的颜色上限，数值为期望事件数；真实标签和预测图不拼接计分。</p>CASES
    <h2>判断下一步</h2><p>若R2的日AP、Brier或固定阈值报警表现优于R1，并在多个种子方向一致，才支持重建监督有帮助。若仅重建误差降低而次日预测无改善，应保留这个结果并停止扩展该分支。脚本不自动寻找让结果“略优于基线”的权重。</p></html>'''
    replacements={'STATUS':status,'AUDIT':html.escape(json.dumps({'days':audit['days'],'counts':audit['counts'],'positive_days':audit['positive_days']},ensure_ascii=False)),
      'EXECUTION':html.escape(f"device={execution['device']}, precision={execution['precision']}, microbatch={execution['microbatch']}, effective_batch={execution['effective_batch']}, CUDA Graph={execution['cuda_graph']}, cache={execution['residency']}; GPU遥测见gpu_utilization.csv；训练吞吐见各history.json。"),
      'SUMMARY':table(summary),'FINDINGS':'<br>'.join(html.escape(x) for x in findings),'PAIRS':table(pairs),'ALARMS':table(alarmhigh),'TIME':table(timehigh),'CASES':'\n'.join(case_links)}
    for key,value in replacements.items():template=template.replace(key,value)
    (ctx.out/'report.html').write_text(template,encoding='utf-8')

def pack(ctx):
    path=ctx.out.parent/(ctx.out.name+'_feedback.zip');temp=path.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ctx.out.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ctx.out)
            if any(part in ('cache','checkpoints') for part in rel.parts) or p.suffix in ('.pt','.tmp') or p.name=='run.lock':continue
            z.write(p,str(Path(ctx.out.name)/rel))
        for p in sorted(PACKAGE.iterdir()):
            if p.is_file() and p.suffix in ('.py','.json','.md','.ps1','.txt'):z.write(p,str(Path(ctx.out.name)/'source'/p.name))
    replace_retry(temp,path);print('反馈包：'+str(path),flush=True);return path
