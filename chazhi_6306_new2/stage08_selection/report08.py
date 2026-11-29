from pathlib import Path
import html,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_json

MAIN=['model','seed','selector','Precision','Recall','F1','TP','FP','FN','Warning_day_fraction','coverage_0.01','coverage_0.025','coverage_0.05','count_MAE','count_RMSE']

def make_report(out):
    out=Path(out);frames=[pd.read_csv(p) for p in sorted((out/'evaluations').glob('*/test/metrics.csv'))]
    if not frames:raise ValueError('尚无测试评价，不能生成结果报告')
    allrows=pd.concat(frames,ignore_index=True);allrows.to_csv(out/'comparison_per_seed.csv',index=False,encoding='utf-8-sig')
    main=allrows[(allrows.band==3)&(allrows.subset=='all_catalog_days')].copy()
    means=allrows.groupby(['model','selector','subset','band'],as_index=False).mean(numeric_only=True)
    means.to_csv(out/'comparison_mean.csv',index=False,encoding='utf-8-sig')
    std=allrows.groupby(['model','selector','subset','band'],as_index=False).std(numeric_only=True,ddof=0)
    std.to_csv(out/'comparison_seed_std.csv',index=False,encoding='utf-8-sig')
    protocol=load_json(out/'protocol.json');freeze=load_json(out/'selection_frozen_before_test.json');selected=freeze['architecture']['choices']['high']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for p in sorted((out/'models').glob('*/training_history.csv')):
        t=pd.read_csv(p)
        for ax,key,title in zip(axes,['overall_loss','joint_nll_band3','spatial_nll_per_event_band3'],['Overall validation loss','High-energy joint NLL / day','High-energy spatial NLL / event']):
            ax.plot(t.epoch,t[key],label=p.parent.name);ax.set(xlabel='Epoch',ylabel=title);ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    fig.suptitle('SMOKE - PIPELINE CHECK ONLY' if protocol['smoke'] else 'Validation histories: all models and seeds')
    fig.savefig(out/'validation_curves.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for kind in ['A','B','C','recent_kde']:
        t=main[(main.model==kind)&main.selector.isin(['high','baseline'])]
        if t.empty:continue
        x=np.array([1,2.5,5]);axes[0].plot(x,[t[f'coverage_{b:g}'].mean() for b in [.01,.025,.05]],marker='o',label=kind)
        axes[1].scatter(t.Warning_day_fraction.mean(),t.Recall.mean(),label=kind,s=70)
        axes[2].scatter(t.Precision.mean(),t.Recall.mean(),label=kind,s=70)
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set(xlabel='Daily spatial volume budget (%)',ylabel='High-energy event coverage',ylim=(0,1.05))
    axes[1].set(xlabel='Warning-day fraction (frozen threshold)',ylabel='High-energy day recall',xlim=(0,1.02),ylim=(0,1.05))
    axes[2].set(xlabel='Day precision (frozen threshold)',ylabel='High-energy day recall',xlim=(0,1.02),ylim=(0,1.05))
    fig.suptitle('SMOKE - PIPELINE CHECK ONLY' if protocol['smoke'] else 'Test operating metrics; thresholds frozen on validation; seed means')
    fig.savefig(out/'operating_metrics.png',dpi=140);plt.close(fig)
    caption='流程测试 · 不能解释为正式模型性能' if protocol['smoke'] else '6306 次日预测 · 同一训练协议下比较A/B/C'
    training=[]
    for p in sorted((out/'models').glob('*/completed.json')):
        d=load_json(p);training.append({'model':d['model'],'seed':d['seed'],'parameters':d['parameters'],'completed_epochs':d['epochs_completed'],'best_high_epoch':d['best_epoch']['high'],'best_overall_epoch':d['best_epoch']['overall'],'training_seconds':d['training_seconds'],'validation_seconds':d['validation_seconds']})
    links=''.join(f'<li><a href="visuals/{k}/review_gallery.html">{k}：完整案例图</a> · <a href="visuals/{k}/gallery.html">本地全部图</a></li>' for k in ['A','B','C'])
    table=lambda t:t.to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0,escape=True,na_rep='—')
    aux=['model','seed','selector','day_AP','day_PR_AUC_trapezoid','day_ROC_AUC','day_Brier','FPR','False_alarm_fraction','Accuracy','spatial_NLL']
    txt=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>6306 Stage08</title><style>body{{font:16px system-ui;max-width:1400px;margin:30px auto;padding:20px;color:#24334a;background:#f7f9fc}}p,li{{line-height:1.8}}table{{border-collapse:collapse;background:white;font-size:13px}}td,th{{border:1px solid #dde3ec;padding:8px;text-align:right}}th{{background:#edf2f8}}.scroll{{overflow:auto}}img{{max-width:100%}}aside{{background:#fff3cc;padding:16px}}h1{{font-size:28px}}</style>
    <h1>{caption}</h1><p>主表使用精确率、召回率、F1、命中/误报/漏报天数、报警天数比例与固定体积覆盖率；分能级日计数另报MAE/RMSE。AP为辅助排序指标，没有AP≥0.5的通过门槛。</p>
    <p>验证选择的主编码器：<b>{selected['model']}</b>。A=固定网格；B=每日事件集合；C=两者融合。相同输入历史、输出、训练损失、最大轮数和早停规则，参数量仍不同。high与overall是同一次训练中的两种验证权重选择，不是两套训练。</p>
    <aside>报警阈值只在验证集选择最大F1后固定。高能联合NLL用于主权重早停；总体损失选择为对照。阈值和架构均在测试评价前保存，但测试期已在上一阶段查看，因此本轮属于开发迭代。少数高能日下，三随机种子并不增加真实事件样本量。未知监测日沿用目录代理标签。</aside>
    <h2>高能主表：所有目录日</h2><div class="scroll">{table(main[MAIN])}</div>
    <p>TP=正确报警日；FP=误报日；FN=漏报日。Precision=TP/(TP+FP)，Recall=TP/(TP+FN)。空间覆盖率是在每天固定体积内计算的事件命中率，与日级Recall不同。具体每个能级、每个种子、记录日子集见comparison_per_seed.csv。</p>
    <img src="operating_metrics.png" alt="空间覆盖与报警效果"><h2>辅助指标</h2><div class="scroll">{table(main[aux])}</div>
    <p>FPR=FP/(FP+TN)；误报占报警比例=FP/(TP+FP)。AP采用非插值平均精确率，PR-AUC_trapezoid采用梯形积分，两者不可混称；大量同分时梯形PR面积可显著偏高。Accuracy与ROC-AUC仅作补充。日排序直接使用原始日总量μ，避免体素浮点求和破坏并列分数。</p>
    <h2>验证曲线与预测图</h2><div class="scroll">{table(pd.DataFrame(training))}</div><img src="validation_curves.png" alt="验证损失分解"><ul>{links}</ul>
    <p>验证选定的主编码器输出每个测试日图像，其余两种输出所有高能日及按日历均匀抽取的案例。三个编码器共用验证期确定的色标；星号为事后对照观测，未输入当天预测。回传包仅含完整案例图，本地保留全部日期图。</p>
    <h2>参考文献与指标选择</h2><p>同工作面研究：<a href="https://doi.org/10.1007/s40948-026-01113-x">Zhan等，2026</a>报告Precision/Recall/F1；次日高能预警：<a href="https://doi.org/10.1002/ese3.70513">Chen等，2026</a>报告F1和PR-AUC；日频次回归：<a href="https://doi.org/10.13225/j.cnki.jccs.2023.1151">秦长坤等，2024</a>报告MAE/RMSE等。它们的标签、阳性比例、时间窗不同，不能仅凭分值横向认定优劣。</p>
    <p>本轮仍只使用历史微震。岩性、采动相对位置后续在选定基础编码器上接入；本轮不对软岩或历史破裂位置做硬禁止。</p></html>'''
    (out/'report.html').write_text(txt,encoding='utf-8');return out/'report.html'

def pack(out):
    out=Path(out);dest=out.with_name(out.name+'_feedback.zip');tmp=dest.with_suffix('.tmp')
    allowed_figs=set()
    for p in (out/'visuals').glob('*/gallery_manifest.json'):
        for e in load_json(p)['entries']:
            if e['key']:
                for k in ['daily','bands','voxels']:allowed_figs.add(p.parent/e[k])
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.name in ['run.lock','predictions.npy','_targets.npy'] or p.suffix in ['.pt','.tmp']:continue
            if 'figures' in p.parts and p not in allowed_figs:continue
            z.write(p,Path(out.name)/p.relative_to(out))
    tmp.replace(dest);return dest
