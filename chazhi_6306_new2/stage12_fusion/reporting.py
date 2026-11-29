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
    f,axes=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
    for variant in ctx.variants:
        rows=p[p.variant==variant];axes[0].plot(np.arange(len(rows)),rows.p_event,label=variant,alpha=.8)
        history=read_json(ctx.out/'models'/f'{variant}_seed{seed}'/'history.json')
        axes[1].plot([r['epoch'] for r in history],[r['validation_objective'] for r in history],label=variant)
    base=p[p.variant==ctx.variants[0]]
    for x in np.flatnonzero(base.true_count.to_numpy()>0):axes[0].axvline(x,color='black',alpha=.18)
    axes[0].set(xlabel='Test target-day index',ylabel='P(high-energy event)',title=f'Unknown next-day forecasts | fixed seed {seed}')
    axes[1].set(xlabel='Epoch',ylabel='Validation objective (lower is better)',title='Same checkpoint criterion for P3 and P6')
    for ax in axes:ax.legend(fontsize=8,ncol=4);ax.grid(alpha=.2)
    f.savefig(fig/'forecast_and_training.png',dpi=145);plt.close(f)
    truth=ctx.truth('test');valtruth=ctx.truth('validation')
    count=ctx.counts[ctx.indices['test'],3]
    cases=list(np.flatnonzero(count>0))+list(np.flatnonzero(count==0)[:ctx.cfg['regular_case_days']])
    # 按数据可用性预定展示组，不按测试成绩挑图。
    aux=next(a for a in ('MG','G','M','N') if 'P6_'+a in ctx.variants and 'P3_'+a in ctx.variants)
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
    status='流程验收：真实数据小子集、缩小主干、2 轮，不能用于研究结论。' if ctx.smoke else '本轮所有可用组、全部预设种子均已列出；缺资料组单独标记为待运行。'
    execution=read_json(ctx.out/'execution.json');audit=read_json(ctx.out/'data_audit.json')
    geo=ctx.aux_audit['geology'];mi=ctx.aux_audit['mining']
    note=f"地质状态：{geo.get('status',geo['reason'])}；未知体素比例：{geo.get('mean_unknown_fraction','不可用')}。采动最近历史帧可用比例：{mi['last_frame_available_fraction']}。"
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Stage12 采动地质融合对照</title>
    <style>body{{max-width:1380px;margin:36px auto;padding:0 24px;font:16px/1.7 system-ui;color:#172637;background:#f7f9fc}}h1,h2{{color:#143c58}}table{{border-collapse:collapse;background:white;font-size:13px;display:block;overflow:auto}}td,th{{padding:7px 10px;border-bottom:1px solid #ddd;white-space:nowrap}}img{{width:100%;background:white}}.note{{background:#e7eff8;padding:16px}}details{{margin:14px 0}}</style>
    <h1>采动与地质信息能否改善次日预测？</h1><p class="note">{html.escape(status)}</p>
    <p>A 主干、7 日历史、四能级；局部条件调制；P3/P6 使用相同输入、初始化规则、训练预算及验证选模。N：无辅助；M：采动；G：地质；MG：两者联合。G 仅在真实文件存在并通过坐标检查时启用。</p>
    <h2>数据可用性与待完成项</h2><p>{html.escape(note)}</p>{table(pd.DataFrame(ctx.aux_audit['groups']))}
    <p>条件地质的高程与历史可用性未核实时，G/MG 结果只支持条件敏感性分析，不能作为已验证地质融合的前瞻性证据。缺采动数据的组不训练，且不计入完成数量。补齐后会创建新身份目录，旧结果保留。</p>
    <p>{html.escape(json.dumps({'days':audit['days'],'events':audit['counts'],'positive_days':audit['positive_days']},ensure_ascii=False))}</p>
    <h2>高能预测：日间、空间与日内分别报告</h2>{table(high)}
    <p>AP 和覆盖率越高越好；Brier、MAE、条件时间 NLL 越低越好。空间覆盖为三个二维投影分别采用 5% 单元预算后的平均，不能称为三维 5% 体积覆盖。标准差来自随机种子，不是独立矿区重复实验。</p>
    <h2>同种子配对差值</h2>{table(high_pairs)}
    <p>表内为前项减后项；AP/覆盖正值为改善，Brier/时间 NLL 负值为改善。完整种子和四能级见 paired_differences.csv。缺组时对应比较不产生。</p>
    <h2>预测与训练曲线</h2><img src="figures/forecast_and_training.png">
    <p>{html.escape(f"设备={execution['device']}，精度={execution['precision']}，microbatch={execution['microbatch']}，effective_batch={execution['effective_batch']}，CUDA Graph={execution['cuda_graph']}，cache={execution['residency']}")}</p>
    <p>日总量 MLP、softmax 和损失为 FP32；卷积可 AMP。训练吞吐在各 history.json，实际 GPU 负载在 gpu_utilization.csv。显存占满不是速度目标。验证和测试均只评分未知次日。</p>
    <h2>验证期阈值冻结后的误报漏报</h2>{table(alarmhigh)}
    <p>val_F1 在验证期选取；val_alarm 为验证期报警比例上限。测试报警比例自然变化，不回调阈值。</p>
    <h2>日内时间与先验对照</h2>{table(time)}
    <p>P3 使用训练期固定时间先验；P6 学习有界条件修正。uniform_time、fixed_time、recent28_time 只替换时间分配，保留各自日总量和空间边缘。近期先验仅用目标日前 28 天，并向训练期先验收缩；未利用未来日期。</p>
    <h2>六视图案例</h2><p>按可用信息预定展示 {aux} 组，固定种子 {seed}；展示全部测试高能日及最早两无高能日，未按预测效果选案例。坐标为对应网格索引。</p>{''.join(case_links)}
    <h2>结果能支持什么</h2><p>同信息下 P6 优于 P3 才支持六视图增量；同结构加入 M/G 后改善才支持信息增量。六图共享总量，时间图使用空间边缘，仍非唯一四维联合场，也不直接表示应力场或冲击地压概率。旧 Stage09 选模及损失不同，不作为本轮机制归因的主对照。当前测试期已参与开发，不能称为新盲测。</p></html>'''
    (ctx.out/'report.html').write_text(page,encoding='utf-8')


def pack(ctx):
    path=ctx.out.parent/(ctx.out.name+'_feedback.zip');temp=path.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ctx.out.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ctx.out)
            if any(x in ('cache','checkpoints') for x in rel.parts) or p.suffix in ('.pt','.tmp') or p.name=='run.lock':continue
            z.write(p,str(Path('stage12_fusion_'+ctx.identity[:16])/rel))
        for p in sorted(PACKAGE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md','.ps1','.txt','.csv'):
                z.write(p,str(Path('source/stage12_fusion')/p.relative_to(PACKAGE)))
    replace_retry(temp,path);print('反馈包：'+str(path),flush=True);return path
