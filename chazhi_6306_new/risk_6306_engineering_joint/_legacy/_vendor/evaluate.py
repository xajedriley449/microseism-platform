"""Spatial/day/time metrics kept separate; no evaluation-driven selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .geometry import alarm_weights
from .data import dump


def ap(y,p):
    return float(average_precision_score(np.asarray(y).ravel(),np.asarray(p).ravel())) if np.any(y) else None


def probability(rate):
    return -np.expm1(-np.asarray(rate,dtype=np.float64))


def evaluate(pred,stage,ids,ctx,period,seed,arm):
    labels=stage['labels'];active=stage['masks']['xy'];area=stage['area']
    n=labels['xy'][ids];y=n>0;yd=y.any((1,2));score=probability(pred['xy']);day=probability(pred['day'])
    time_count=labels['tx'][ids].sum(2);time_score=probability(pred['time'])
    row=dict(period=period,seed=seed,arm=arm,days=len(ids),events=int(n.sum()),
             cell_AP=ap(y[:,active],score[:,active]),day_AP=ap(yd,day),
             daily_max_AP=ap(yd,score[:,active].max(1)),day_brier=float(np.mean((day-yd)**2)),
             cell_brier=float(np.mean((score[:,active]-y[:,active])**2)),
             time_bin_AP=ap(time_count>0,time_score),
             time_bin_brier=float(np.mean((time_score-(time_count>0))**2)))
    for f in (5,10,20):
        weights=np.stack([alarm_weights(s,area,ctx['fractions'][str(f)]) for s in score])
        row['recall_top'+str(f)]=float((weights*n).sum()/n.sum()) if n.sum() else None
        row['area_top'+str(f)]=float((weights*area).sum()/len(ids)/area.sum())
    # Tie-aware within-event-day time rank; repeated events weight the hit rate.
    top_hits=0.
    for i in range(len(ids)):
        best=time_score[i]==time_score[i].max()
        top_hits += float((time_count[i]*best/best.sum()).sum())
    row['event_time_top1_recall']=top_hits/float(time_count.sum()) if time_count.sum() else None
    daily=[];event_rows=[];time_rows=[];view_rows=[]
    for k in labels:
        mask=stage['masks'][k]
        view_rows.append(dict(period=period,seed=seed,arm=arm,view=k,
                              occupancy_AP=ap(labels[k][ids][:,mask]>0,probability(pred[k][:,mask]))))
    dates=ctx['arr']['dates'][ids]
    for i,date in enumerate(dates):
        daily.append(dict(period=period,seed=seed,arm=arm,date=str(date),events=int(n[i].sum()),
                          day_score=day[i],expected_daily_count=float(pred['day'][i])))
        for t in range(stage['bins']):
            time_rows.append(dict(period=period,seed=seed,arm=arm,date=str(date),time_bin=t,
                                  start_hour=t*24/stage['bins'],end_hour=(t+1)*24/stage['bins'],
                                  events=int(time_count[i,t]),score=time_score[i,t]))
        for iy,ix in np.argwhere(n[i]>0):
            event_rows.append(dict(period=period,seed=seed,arm=arm,date=str(date),row=int(iy),col=int(ix),
                                   events=int(n[i,iy,ix]),spatial_rank_best=int((score[i,active]>score[i,iy,ix]).sum())+1,
                                   spatial_rank_worst=int((score[i,active]>=score[i,iy,ix]).sum()),
                                   day_rank_best=int((day>day[i]).sum())+1,day_rank_worst=int((day>=day[i]).sum())))
    return row,daily,event_rows,time_rows,view_rows


def summarize(out,all_rows,daily,events,times,views,configs,selections):
    table=pd.DataFrame(all_rows)
    for name,frame in [('metrics',table),('daily_scores',pd.DataFrame(daily)),('event_cell_ranks',pd.DataFrame(events)),
                       ('time_bin_scores',pd.DataFrame(times)),('view_metrics',pd.DataFrame(views))]:
        frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    columns=['cell_AP','day_AP','daily_max_AP','day_brier','recall_top5','time_bin_AP','event_time_top1_recall']
    summary=table.groupby(['period','arm'])[columns].agg(['mean','std'])
    summary.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    paired=[]
    for (period,seed),g in table.groupby(['period','seed']):
        g=g.set_index('arm')
        for left,right in [('space','base'),('six','space'),('six','base')]:
            paired.append(dict(period=period,seed=seed,left=left,right=right,
                               **{'delta_'+k:g.loc[left,k]-g.loc[right,k] for k in columns}))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(configs).to_csv(out/'parameter_counts.csv',index=False)
    dump(out/'selected_weights.json',selections)
    text=['# 6306 六投影未来监督实验','',
          '固定过去10天XYZ三视图输入，三组共同预测未来T×Z×Y×X非负事件强度场。',
          'base：XY与日级占用损失；space：增加XZ/YZ计数损失；six：保持相同空间权重，再增加TX/TY/TZ计数损失。',
          '默认T为次日四个六小时时段（北京时间，左闭右开）。标签仅包含E>=10^5 J事件。',
          '六投影由同一强度场求和。占用概率为1-exp(-强度)，基于Poisson工作假设，不直接相加概率。',
          'day_AP由共同强度场的全域占用概率得到，不是旧模型的独立日期头；新旧结构差异不应归因于辅助损失。',
          '只用本轮三组的配对比较估计辅助监督增益。参数量、初始化、训练批序、训练轮数和输入相同。',
          '辅助损失权重仅从各期训练段末20%内部验证选择；预处理重新拟合于内部训练历史，训练标签与验证历史间隔10天。',
          '如果内部验证只有单一类别，跳过调权，使用预先指定0.1；详见selected_weights.json。',
          '主任务使用训练基率熵归一化BCE；辅助项使用训练常数模型半Poisson偏差归一化，各投影等权平均。',
          '时间分格AP包含日期与日内分格联合排序；event_time_top1_recall是事件日内并列分数分摊后的第一时段覆盖率。',
          'base和space未直接接受日内时间监督，其时间分布不具可辨识保证。六投影也不能唯一确定完整四维联合分布。',
          '保持原旋转物理范围和有效面积预算；覆盖率不是日期预警准确率，AP不是准确率。',
          'A/B已反复查看，本轮仍是探索性回测。三个种子不增加独立事件数，标准差不是置信区间。','',
          '```',summary.to_string(),'```']
    (out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
