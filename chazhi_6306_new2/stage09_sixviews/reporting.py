from pathlib import Path
import html, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils import *

def render(ctx,df,daily,visual,truth,frozen):
    folder=ctx.out/'figures';folder.mkdir(exist_ok=True)
    dates=ctx.splits['test'];high=[i for i,d in enumerate(dates) if (ctx.cat.group(d).band==3).any()]
    regular=np.linspace(0,len(dates)-1,min(ctx.cfg['regular_case_days'],len(dates)),dtype=int).tolist()
    selected=sorted(set(high+regular));lo=ctx.cat.domain['min_xyz_m'];hi=ctx.cat.domain['max_xyz_m']
    ext={'X':(lo[0],hi[0]),'Y':(lo[1],hi[1]),'Z':(lo[2],hi[2]),'T':(0,24)}
    entries=[]
    for name,pred in visual.items():
        for i in selected:
            fig,axes=plt.subplots(2,6,figsize=(18,6.8),constrained_layout=True)
            for j,k in enumerate(VIEWS):
                row,col=AXES[k];extent=(*ext[col],*ext[row])
                for r,(array,label) in enumerate([(pred[k][i,3],'Predicted expected count'),(truth[k][i,3],'Observed catalog count')]):
                    vmax=frozen['color_vmax_band3'][j] if r==0 else max(1,float(array.max()))
                    im=axes[r,j].imshow(array,origin='lower',extent=extent,aspect='auto',vmin=0,vmax=vmax,cmap='magma' if r==0 else 'Blues',interpolation='nearest')
                    axes[r,j].set(title=k+(' | Forecast' if r==0 else ' | Observed'),xlabel=col+(' (hour)' if col=='T' else ' (m)'),ylabel=row+(' (hour)' if row=='T' else ' (m)'))
                    if row=='T':axes[r,j].set_yticks([0,6,12,18,24])
                    fig.colorbar(im,ax=axes[r,j],shrink=.65,format='%.2g')
            day=str(dates[i].date());prefix='SMOKE: pipeline check only | ' if ctx.smoke else ''
            fig.suptitle(prefix+f'{name} | {day} | E >= 100,000 J | mu={pred["mu"][i,3]:.4f}',fontsize=13)
            path=folder/f'{name}_{day}.png';fig.savefig(path,dpi=125);plt.close(fig)
            entries.append({'model':name,'day':day,'high_energy_day':i in high,'path':str(path.relative_to(ctx.out)).replace('\\','/')})
    # 各视图分开画，误差条来自三个种子；不把二维面积当成三/四维体积。
    main=df[(df.band==3)&df.model.isin(['P3_fixed_time','P6','P6C','Historical6'])]
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,k in zip(axes.flat,VIEWS):
        tab=main[main.view==k].groupby('model')['coverage_0.01'].agg(['mean','std']).reindex(['P3_fixed_time','P6','P6C','Historical6']).dropna(subset=['mean'])
        ax.bar(tab.index,tab['mean'],yerr=tab['std'].fillna(0),capsize=3,color=['#6489ad','#de9653','#429384','#b2b2b2'][:len(tab)])
        ax.set(title=k,ylabel='Event coverage @ 1% cells',ylim=(0,1.05));ax.tick_params(axis='x',rotation=15)
    fig.savefig(folder/'six_view_coverage.png',dpi=150);plt.close(fig)
    write_json(ctx.out/'gallery_manifest.json',{'entries':entries,'color_fit':'validation only','band':3})
    cols=['model','view','grid_AP','coverage_0.01','coverage_0.025','coverage_0.05','conditional_projection_NLL_per_event']
    table=main[cols].groupby(['model','view']).mean().reset_index().to_html(index=False,float_format=lambda x:f'{x:.5f}',border=0)
    daytable=daily[daily.band==3].groupby('model').mean(numeric_only=True).drop(columns=['seed','band'],errors='ignore').reset_index().to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0)
    links=''.join(f'<details><summary>{html.escape(e["model"])} · {e["day"]} · '+('高能事件日' if e['high_energy_day'] else '常规抽样日')+f'</summary><img loading="lazy" src="{e["path"]}"></details>' for e in entries)
    execution=read_json(ctx.out/'execution.json');audit=read_json(ctx.out/'data_audit.json')
    note='流程验证：少量真实日期、两轮训练，不作模型效果结论。' if ctx.smoke else '完整实验；沿用已经参与开发的测试时段。'
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage09 六投影实验</title><style>body{{font:16px/1.7 system-ui,sans-serif;background:#f1f4f7;color:#24354a;margin:0}}main{{max-width:1400px;margin:auto;padding:30px}}section{{background:white;border-radius:12px;padding:24px;margin:18px 0}}h1,h2{{color:#173e64}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:8px;border-bottom:1px solid #dce3e9;text-align:right}}img{{max-width:100%}}.scroll{{overflow:auto}}summary{{cursor:pointer;padding:10px}}code{{background:#edf1f5}}</style><main>
<h1>A 编码器 · 直接六投影预测</h1><p>{note}</p>
<section><h2>本轮回答的问题</h2><p>同一A日编码器、3D ConvGRU和日总量头，比较P3直接三图、P6直接六图、P6C六图加公共边缘软约束。编码器结构沿用Stage08，权重重新训练。T固定北京时间四个6小时时段，未向历史输入加入日内小时。</p>
<p>六头的日总量因共享μ而一致。P6C的公共边缘采用软约束，应检查实际误差；这既不是岩体物理定律，也不保证六图对应唯一或存在某个共同四维分布。</p></section>
<section><h2>数据与执行</h2><p>目标日数：{html.escape(str(audit['days']))}；域内各能级事件数：{html.escape(str(audit['counts']))}。</p><p>执行：{execution['precision']}，物理批量{execution['microbatch']}，有效批量{execution['effective_batch']}，CUDA Graphs={execution['cuda_graph']}，缓存={execution['residency']}。每组使用相同设置；不能把本轮与Stage08旧batch=4的差异全归因于六图。</p><p>本机候选吞吐见 execution.json，逐轮实际耗时见 models/*/history.json。显存峰值并非GPU计算利用率。</p></section>
<section><h2>高能六图指标（三种子均值）</h2><img src="figures/six_view_coverage.png"><div class="scroll">{table}</div><p>覆盖预算按各二维图单元数量计算，向上取整并单独报告实际预算；边界同分使用期望覆盖。六张图分别评价，不能合称三维或四维定位覆盖率。AP按“日期×投影单元”是否有事件计算。</p></section>
<section><h2>日级报警与计数</h2><div class="scroll">{daytable}</div><p>每组阈值只按验证期F1选定，再冻结到测试。空间/投影定位与日级报警分别评价。四个通道表示E&lt;10³、10³–10⁴、10⁴–10⁵、≥10⁵ J的事件计数，最低能级不表示“无事件”。</p></section>
<section><h2>时间收益和一致性怎么查看</h2><p><code>evaluation/view_metrics_per_seed.csv</code>保留每图每能级成绩；P6_fixed_time与P6C_fixed_time保持各自时间图的空间边缘，只替换为训练期固定时间比例，均不需再训练。条件时间NLL及逐事件增益在<code>evaluation/high_event_details.csv</code>。<code>evaluation/consistency.json</code>记录总量误差和各轴边缘TV差异。</p><p>不能把六图平均泊松NLL称为四维联合似然；本轮没有重建四维计数场。</p></section>
<section><h2>六图案例</h2><p>上排预测期望计数，下排真实目录计数；预测色标在验证期固定，测试图中超过色标的值会饱和，原始数值均保留。展示种子由验证分数选择。高能日为完整测试期所有高能日，常规日按日历等距抽样。</p>{links}</section>
<section><h2>资料状态</h2><p>工程因果边界、微震与地质的高程基准、监测状态尚待独立资料核实；本轮不加入采动或地层。无记录日作为目录计数代理，不等于已确认无事件。</p></section></main></html>'''
    (ctx.out/'report.html').write_text(text,encoding='utf-8')

def pack(ctx):
    dest=ctx.out.parent/(ctx.out.name+'_feedback.zip');tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ctx.out.rglob('*')):
            if not p.is_file() or 'cache' in p.relative_to(ctx.out).parts or p.suffix in ('.pt','.tmp','.lock'):continue
            z.write(p,ctx.out.name+'/'+p.relative_to(ctx.out).as_posix())
        for p in sorted(PACKAGE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,'source/stage09_sixviews/'+p.relative_to(PACKAGE).as_posix())
    replace_retry(tmp,dest);return dest
