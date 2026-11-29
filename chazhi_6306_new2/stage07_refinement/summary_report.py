"""汇总公平对照与图像索引；回传包保留案例，不携带大体积权重。"""
from pathlib import Path
import html,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_json,atomic_json

def gather(out):
    rows=[]
    for directory,old in [(out/'reference',True),(out/'evaluations',False)]:
        for p in directory.glob('*/test/metrics.csv'):
            t=pd.read_csv(p);t=t[t.subset=='all_catalog_days'].copy()
            if old:t['model']=t['model'].astype(str)+'_original'
            ranks=p.parent/'event_ranks.csv';daily=p.parent/'daily_metrics.csv'
            if ranks.exists() and daily.exists():
                e=pd.read_csv(ranks);d=pd.read_csv(daily)
                if len(e):
                    e=e.merge(d[['day','band','predicted_count']],on=['day','band'],validate='many_to_one')
                    e['spatial_NLL']=-np.log(np.maximum(e['lambda']/e.predicted_count,1e-30))
                    t['spatial_NLL']=t.band.map(e.groupby('band').spatial_NLL.mean())
            rows.append(t)
    if not rows:return pd.DataFrame()
    # preview 的同一 B 原模型在 reference/evaluations 中重复出现时，以重新计算项为准。
    t=pd.concat(rows,ignore_index=True).drop_duplicates(['model','seed','band'],keep='last')
    t.to_csv(out/'comparison_per_seed.csv',index=False,encoding='utf-8-sig')
    cols=[c for c in ['events','expected_count_total','count_MAE','day_AP','day_Brier','grid_AP','coverage_0.01','coverage_0.025','coverage_0.05','spatial_NLL','poisson_deviance_half_per_day'] if c in t]
    avg=t.groupby(['model','band'])[cols].mean().reset_index();avg.to_csv(out/'comparison_mean.csv',index=False,encoding='utf-8-sig')
    return avg

def summary_plots(out):
    charts=[];smoke=load_json(out/'protocol.json')['smoke'];prefix='SMOKE - NOT PERFORMANCE EVIDENCE | ' if smoke else ''
    seed=load_json(out/'visual_seed.json')['seed'] if (out/'visual_seed.json').exists() else None
    curves=list((out/'continued').glob('*/training_history.csv'))
    if curves:
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for p in curves:
            t=pd.read_csv(p);ax.plot(t.epoch,t.validation_loss,label=p.parent.name)
        lineage=load_json(curves[0].parent/'lineage.json');ax.axvline(lineage['source_epochs'],color='gray',ls='--',label='Continuation starts')
        ax.set(xlabel='Total epoch',ylabel='Validation loss',title=prefix+'B continuation');ax.legend();ax.grid(alpha=.2)
        fig.savefig(out/'training_curves.png',dpi=130);plt.close(fig);charts.append('training_curves.png')
    frames=[]
    for name,directory in [('B_original',out/'reference'/f'B_seed{seed}'/'test'),('B_long',out/'evaluations'/f'B_long_seed{seed}'/'test'),('B_rate',out/'evaluations'/f'B_rate_seed{seed}'/'test')]:
        p=directory/'daily_metrics.csv'
        if p.exists():frames.append((name,pd.read_csv(p)))
    if frames:
        fig,axes=plt.subplots(4,1,figsize=(14,11),layout='constrained',sharex=True)
        for c,ax in enumerate(axes):
            first=frames[0][1];first=first[first.band==c];ax.plot(pd.to_datetime(first.day),first.actual_count,color='black',alpha=.5,lw=.9,label='Recorded count')
            for name,t in frames:
                t=t[t.band==c];ax.plot(pd.to_datetime(t.day),t.predicted_count,lw=1,label=name)
            ax.set(ylabel=f'Band {c}: count/day');ax.grid(alpha=.2)
        axes[0].legend(ncol=4);axes[0].set_title(prefix+f'Daily count comparison | validation-selected seed {seed}')
        fig.savefig(out/'daily_count_comparison.png',dpi=130);plt.close(fig);charts.append('daily_count_comparison.png')
    return charts

def make_report(out):
    out=Path(out);summary=gather(out);charts=summary_plots(out);protocol=load_json(out/'protocol.json')
    title='6306 Stage07：流程测试（不能解读模型性能）' if protocol['smoke'] else '6306 Stage07：续训、每日计数对照与预测图'
    table=summary.to_html(index=False,float_format=lambda x:f'{x:.5g}',na_rep='—',border=0) if len(summary) else '<p>暂无完成的评价。</p>'
    pack=load_json(out/'rate_selection.json') if (out/'rate_selection.json').exists() else None
    selections=pd.DataFrame([{'能级':r['band'],'选择':r['selected'],'验证半偏差':r['validation_half_deviance']} for r in pack['bands']]).to_html(index=False,border=0) if pack else '<p>本次为旧模型出图预览，未续训或调整每日总量。</p>'
    total=[]
    for p in (out/'continued').glob('*/completed.json'):
        done=load_json(p);line=load_json(p.parent/'lineage.json')
        total.append({'种子':done['seed'],'来源轮数':line['source_epochs'],'本轮结束总轮数':done['epochs_completed'],'最佳轮数':done['best_epoch'],
          '验证损失':done['best_validation_loss'],'新增训练分钟':max(0,done['training_seconds_excluding_validation']-line['inherited_training_seconds'])/60})
    train=pd.DataFrame(total).to_html(index=False,border=0,float_format=lambda x:f'{x:.5g}') if total else ''
    manifest=load_json(out/'gallery_manifest.json') if (out/'gallery_manifest.json').exists() else {'entries':[]}
    n=len(manifest['entries']);nkey=sum(x['key'] for x in manifest['entries'])
    content=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{font:16px system-ui,sans-serif;max-width:1450px;margin:32px auto;padding:0 20px;color:#183047}}h1{{font-size:28px}}p,li{{line-height:1.7}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:9px;border-bottom:1px solid #dde3ea;text-align:right}}th{{background:#eef3f7}}.scroll{{overflow:auto}}.note{{background:#fff4d3;padding:15px}}img{{max-width:100%}}a{{color:#1266ab}}</style>
<h1>{title}</h1><p><a href="gallery.html">每日图集（在本地完整输出中打开）</a> · <a href="review_gallery.html">完整案例图集（回传包也能打开）</a></p>
<p>已生成 {n} 天高能对照图，其中 {nkey} 天包含四能级图、三维体素图及原始预测数组。出图种子按验证损失选择；表格分别评价全部预定种子并取均值，图中不是集成预测。</p>
<p class="note">本轮沿用已查看过的测试集，是开发迭代。后续判断依据为实际运行结果；脚本不预设续训或总量调整一定改善。未确认监测完整性的零记录日仍是目录代理标签。预测的是分能级事件分布，不是冲击地压发生概率。</p>
<h2>续训是否仍在收敛</h2>{train}<p>B 从来源 last.pt 保留优化器和随机状态续训，保留历史最佳权重；只延长总轮数和耐心值。A/B/C原轮次结果保留为冻结参照。</p>
<h2>每日总量选择</h2>{selections}<p>每个能级分别在神经总量、训练均值、近7日平滑次数、泊松回归中选择；回归只用训练集拟合，选择只用验证集。B_rate 与 B_long 共用完全相同的逐日空间分布 q。计数改进不能解释成空间定位改进。高能验证事件少，选择结果的稳定性仍需谨慎评估。</p>
<h2>测试比较：种子均值</h2><div class="scroll">{table}</div>
<p>band 0：E&lt;10³ J；1：10³≤E&lt;10⁴ J；2：10⁴≤E&lt;10⁵ J；3：E≥10⁵ J。expected_count_total 为预测总次数；events为记录总数。coverage为每一天相同三维体积预算的事件覆盖率；同分按期望覆盖计算。spatial_NLL 是已发生事件的条件空间负对数似然，越低越好。旧结果若未保存所需明细则留空。原始和续训模型使用相同研究域、日期与标签。</p>
<p>recent_kde 的高能空间分布来自近7日低于10⁵ J的事件，平滑尺度仅用验证集选择，检查一般活动区能解释多少定位能力。daily_activity_reference.json另存近7日总次数的高能日排序AP；排序分数不当作概率使用。</p>
<h2>图像如何读取</h2><p>二维预测图为严格投影求和，没有把计数场插值成平滑图。高能图显示投影柱内的发生概率 1−exp(−Σλ)，不是逐体素概率之和。二维色标取验证预测的固定上限；超出值只在颜色上饱和，原始预测未截断。星号/散点是目标日实测，仅作回顾对照。三维图显示排名靠前的体素，不能把全部亮色体素当作工程报警区。</p>
<p>水平轴u/v与工作面轴向对齐，Z仍保留源资料基准。图中2024年CAD轮廓仅为静态工程参考，不是历史每日采面位置，不用于模型输入或裁切研究域。当前基础模型未加入岩性或采动位置；无地质依据处不设置硬排除区。</p>
{''.join('<img src="'+c+'" alt="汇总图">' for c in charts)}
<p>复核文件：comparison_per_seed.csv、comparison_mean.csv、protocol.json、rate_selection.json、kde_selection.json、plot_color_limits.json。大体积权重与每日全量图保存在本地输出；回传包包含完整案例图集和评价明细。</p></html>'''
    (out/'report.html').write_text(content,encoding='utf-8');return out/'report.html'

def feedback_zip(out):
    out=Path(out);dst=out.parent/(out.name+'_feedback.zip');tmp=dst.with_suffix('.zip.tmp')
    selected=set()
    if (out/'gallery_manifest.json').exists():
        for e in load_json(out/'gallery_manifest.json')['entries']:
            if e['key']:selected.update(e[k] for k in ['daily','bands','voxels'])
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(out);s=rel.as_posix()
            if p.suffix in ['.json','.csv','.txt','.log','.md'] or p.name in ['report.html','review_gallery.html'] or s in selected or (p.parent==out and p.suffix=='.png'):
                z.write(p,Path(out.name)/rel)
        z.writestr(out.name+'/回传包说明.txt','此包省略权重、完整每日图集和预测数组。打开 report.html 或 review_gallery.html 查看汇总与关键案例。完整 gallery.html 位于运行电脑的原输出目录。\n')
    tmp.replace(dst);return dst
