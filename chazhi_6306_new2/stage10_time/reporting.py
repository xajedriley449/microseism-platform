import html,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils import *

def pictures(ctx,frozen):
    dest=ctx.out/'figures';dest.mkdir(exist_ok=True)
    highdays=sorted(set(ctx.events.loc[(ctx.events.band==3)&ctx.events.inside&ctx.events.day.isin(ctx.days['test']),'day']))
    regular=[d for d in ctx.days['test'] if d not in highdays][:ctx.cfg['regular_case_days']]
    selected={};vmax=np.zeros(6)
    for variant in ctx.cfg['variants']:
        seed=frozen['visual_seed'][variant];folder=ctx.out/'sixviews'/f'{variant}_seed{seed}'
        with np.load(folder/'test.npz') as f:selected[variant]={k:f[k] for k in VIEWS}
        with np.load(folder/'validation.npz') as f:
            for j,k in enumerate(VIEWS):vmax[j]=max(vmax[j],float(np.quantile(f[k][:,3],.999)))
    truth=ctx.truth('test');records=[]
    for day in sorted(highdays+regular):
        i=ctx.days['test'].index(day);fig,axes=plt.subplots(3,6,figsize=(18,8),constrained_layout=True)
        for row,(label,p) in enumerate([('Observed',truth),*selected.items()]):
            for j,k in enumerate(VIEWS):
                a=p[k][i,3];ax=axes[row,j]
                im=ax.imshow(a,origin='lower',aspect='auto',cmap='magma',vmin=0,vmax=max(1,float(a.max())) if row==0 else max(vmax[j],1e-8))
                ax.set_title(k if row==0 else f'{k} / {label}',fontsize=9)
                ax.set_xlabel(AXES[k][1]+' cell');ax.set_ylabel(('Observed count' if row==0 else 'Expected count')+' / '+AXES[k][0])
                if k.startswith('T'):ax.set_yticks(range(4),['00-06','06-12','12-18','18-24'])
                fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
        fig.suptitle(f'{day} | E >= 100 kJ | '+('SMOKE: pipeline check only' if ctx.smoke else 'seeds and prediction color limits selected using validation'))
        name='sixviews_'+day+'.png';fig.savefig(dest/name,dpi=130);plt.close(fig)
        records.append({'day':day,'file':'figures/'+name,'high_energy_day':day in highdays})
    # 每个事件一行，三随机种子、三轴先平均；不将30个轴记录当30个独立事件。
    df=pd.read_csv(ctx.out/'evaluation/high_event_details.csv');df=df[df.split=='test']
    pivot=df.groupby(['event_id','model']).conditional_time_NLL.mean().unstack()
    names=['P3_fixed_time','P6_raw','P6_uniform','T1_daily_selected','T2_hourly_selected']
    fig,ax=plt.subplots(figsize=(12,max(3,len(pivot)*.45)))
    im=ax.imshow(pivot[names].to_numpy(),aspect='auto',cmap='viridis_r');ax.set_xticks(range(len(names)),names,rotation=15,ha='right')
    ax.set_yticks(range(len(pivot)),pivot.index);ax.set_title('Per-event conditional time NLL (lower is better; axes/seeds averaged)');fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(dest/'event_time_nll.png',dpi=140);plt.close(fig)
    write_json(ctx.out/'case_selection.json',{'all_high_energy_days':highdays,'regular_days':regular,'visual_seed':frozen['visual_seed'],
      'prediction_color_vmax_from_validation':vmax.tolist(),'cases':records,'no_test_best_case_selection':True})
    return records

def report(ctx,make_figures=True):
    frozen=read_json(ctx.out/'selection_frozen_before_test.json');f=ctx.out/'evaluation'
    metrics=pd.read_csv(f/'model_metrics_per_seed.csv');test=metrics[(metrics.split=='test')&(metrics.band==3)]
    means=test.groupby('model').mean(numeric_only=True);notes=[]
    for variant in ctx.cfg['variants']:
        name=variant+'_selected';alpha=frozen['mixture'][variant]['selected'][3]
        if alpha==0:notes.append(f'{variant} 高能通道 alpha=0：最终验证选择了固定先验回退，不能据此声称学到了动态时间信息。')
        for base in ['P3_fixed_time','P6_train_prior','P6_uniform']:
            a=test[test.model==name].set_index('seed');b=test[test.model==base].set_index('seed')
            wins=int((a.conditional_time_NLL<b.conditional_time_NLL-1e-6).sum())
            delta=float(means.loc[base,'conditional_time_NLL']-means.loc[name,'conditional_time_NLL'])
            notes.append(f'{name} 对 {base}：条件时间NLL改善量 {delta:+.5f}，{wins}/{len(a)} 个种子改善；正数为更好。')
    a=means.loc['T1_daily_selected','conditional_time_NLL'];b=means.loc['T2_hourly_selected','conditional_time_NLL']
    notes.append(f'保留日内历史的增益（T1减T2）={a-b:+.5f}。需同时看原始头、回退比例、逐事件和每日时间成绩。')
    if ctx.smoke:notes.insert(0,'本次为真实数据子集冒烟验收，2轮、1种子，不是正式实验成绩，不能写入论文结论。')
    rows=[]
    labels={'conditional_time_NLL':'条件时间NLL↓','daily_time_NLL':'每日时间NLL↓','daily_time_top1_expected_hit':'每日首选时段命中↑',
      'six_projection_composite_NLL':'六投影复合NLL↓','spatial_AP':'空间AP↑','temporal_5pct_coverage':'时间投影5%覆盖↑'}
    for name,part in test.groupby('model',sort=False):
        row={'模型':name}
        for col,label in labels.items():
            m=part[col].mean();s=part[col].std();row[label]=f'{m:.5f} ± {s:.5f}' if len(part)>1 else f'{m:.5f}'
        rows.append(row)
    cases=pictures(ctx,frozen) if make_figures else read_json(ctx.out/'case_selection.json')['cases']
    audit=read_json(ctx.out/'data_audit.json');selection=read_json(ctx.out/'training_selection.json');execution=read_json(ctx.out/'execution.json')
    gpu='未采集到训练阶段GPU样本'
    if (ctx.out/'gpu_utilization.csv').exists():
        g=pd.read_csv(ctx.out/'gpu_utilization.csv');g=g[g.phase.astype(str).str.startswith('train ')]
        if len(g):
            group=g.groupby('gpu_index').gpu_compute_util_percent.agg(['median','max','count']);gpu=group.to_html()
    curves=[]
    for variant,choice in selection['variants'].items():
        curves.append({'方案':variant,'选中轮数':choice['selected_epoch'],'是否选到预算末轮':choice['selected_at_budget_end'],
          '高能回退混合α':frozen['mixture'][variant]['selected'][3],'作图种子':frozen['visual_seed'][variant]})
    cases_html=''.join(f'<details><summary>{r["day"]} — {"高能事件日" if r["high_energy_day"] else "普通日"}</summary><img src="{r["file"]}"></details>' for r in cases)
    source='''<p>保持 A/P6 的每日总量和 XY/XZ/YZ 数组逐元素不变，TX/TY/TZ 仅重新分配时间。各投影来自独立 P6 空间边缘，不保证存在同一个四维联合场，不能将六投影复合评分称为四维联合似然。</p>
<p>条件时间NLL使用事件所在轴坐标诊断时间分配；每日时间NLL和首选时段命中不使用真实未来位置。并列首选按随机打破平局的期望命中评价，均匀四时段为25%。三个轴、多个种子共享同一批事件，不扩大独立事件样本数。</p>
<p>0能级通道为E&lt;1000J的实际事件，1/2/3分别为[10³,10⁴)、[10⁴,10⁵)、≥10⁵J；没有事件不是第0通道标签。观测状态unknown仍为unknown。5%覆盖逐日采用ceil单元数，实际预算见CSV。</p>
<p>训练期内三次滚动验证选轮数；完整训练期从头拟合；最终验证期仅选择混合α与温度。时间模型不读取P6隐特征。内层验证条件于Stage09固定计算域，不是整条A模型的从头回测。既有测试期已参与历史开发，本轮不宣称新盲测。</p>'''
    document=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Stage10 时间投影实验</title><style>body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1400px;margin:30px auto;padding:0 24px;color:#183047;line-height:1.65}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:8px;border:1px solid #d7e0e8;text-align:left}}th{{background:#edf3f8}}img{{max-width:100%}}.notice{{background:#fff4d8;padding:18px}}details{{margin:12px 0}}a{{color:#006c9c}}code{{background:#edf3f8}}</style>
<h1>Stage10：先验约束的时间分配</h1><p class="notice">{"冒烟验收：不能作为正式科研成绩" if ctx.smoke else "正式训练结果；请按对照和逐事件证据解读，不预设超过P3"}</p>
<h2>高能事件主要结果</h2>{pd.DataFrame(rows).to_html(index=False,escape=True)}<p>均值±标准差反映种子敏感性，不是独立样本的置信区间。</p>
<ul>{''.join('<li>'+html.escape(n)+'</li>' for n in notes)}</ul><h2>选模与数据</h2>{pd.DataFrame(curves).to_html(index=False)}
<p>训练/验证/测试四能级事件数：{html.escape(str(audit['counts']))}。温度各能级选择：{frozen['temperature']['selected']}。</p>
<h2>逐高能事件时间成绩</h2><img src="figures/event_time_nll.png"><h2>六视图案例</h2>{cases_html}
<h2>执行情况</h2><p>精度 {execution['precision']}；microbatch {execution['microbatch']}；有效批量 {execution['effective_batch']}；CUDA Graph {execution['cuda_graph']}；缓存 {execution['residency']}。</p>{gpu}
<p>训练吞吐及各轮耗时见models内history.json；利用率由nvidia-smi每2秒采样，小模型短任务可能采样不足。以完整流程耗时和有效样本吞吐判断效率，显存占满不是目标。</p>
<h2>评分含义和适用范围</h2>{source}
<h2>完整表格</h2><ul><li><a href="evaluation/model_metrics_summary.csv">四能级模型汇总</a></li><li><a href="evaluation/view_metrics_per_seed.csv">逐投影、逐种子成绩</a></li><li><a href="evaluation/high_event_details.csv">逐高能事件成绩</a></li><li><a href="evaluation/daily_time_metrics.csv">每日时间与总量</a></li><li><a href="evaluation/consistency.json">投影边缘一致性</a></li></ul></html>'''
    (ctx.out/'report.html').write_text(document,encoding='utf-8')
    write_json(ctx.out/'interpretation.json',{'identity':ctx.identity,'notes':notes,'smoke':ctx.smoke})

def pack(ctx):
    path=ctx.out.parent/(ctx.out.name+'_feedback.zip');temp=path.with_suffix('.tmp.zip')
    excluded={'cache','checkpoints'};count=0
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(ctx.out.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ctx.out)
            if any(x in excluded for x in rel.parts) or p.suffix in ['.pt','.tmp'] or p.name=='run.lock':continue
            # 六视图反馈保留测试输出；验证输出可由条件预测和冻结P6重建。
            if rel.parts[0]=='sixviews' and p.name=='validation.npz':continue
            z.write(p,ctx.out.name+'/'+rel.as_posix());count+=1
        for p in sorted(PACKAGE.iterdir()):
            if p.is_file() and p.suffix in ['.py','.json','.md','.txt','.ps1']:
                z.write(p,'source/stage10_time/'+p.name)
    replace_retry(temp,path)
    print(f'反馈包：{path} ({path.stat().st_size/2**20:.1f} MiB，{count}个结果文件)',flush=True)
    return path
