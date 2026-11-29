"""Paired comparisons of clock information, with fixed-model event uncertainty."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ._compat.adapter import dump,sha,event_table
from ._compat.metrics import BUDGETS,paired_block_interval

ARMS=('spatial','clock_flat','intraday')
LABELS=dict(spatial='Daily spatial inputs',clock_flat='Clock-mean control',intraday='Observed intraday inputs')


def extra_outputs(ctx,task,fields,out):
    out=Path(out);e=event_table(ctx,task);rows=[]
    for arm,field in fields.items():
        for j,day in enumerate(task['ev']):
            rate=np.asarray(field[j],float).sum((1,2,3));total=rate.sum()
            if total<=0:raise ValueError('Zero predicted total')
            truth=task['joint'].batch([day])[0].sum((1,2,3))
            for t in range(4):
                rows.append(dict(period=task['period'],seed=task['seed'],arm=arm,date=str(ctx['arr']['dates'][day]),
                                 time_bin=t,start_hour=6*t,end_hour=6*(t+1),
                                 predicted_count=rate[t],conditional_probability=rate[t]/total,observed_events=int(truth[t])))
    pd.DataFrame(rows).to_csv(out/'time_probabilities.csv',index=False,encoding='utf-8-sig')
    if task['seed']!=42:return
    dest=out/'event_cases';dest.mkdir(exist_ok=True)
    ze=np.asarray(task['stage']['audit']['z_edges']);xe=ctx['arr']['x_edges'];ye=ctx['arr']['y_edges'];te=np.arange(5)*6
    views=[('XY',(0,1),xe,ye,'x','y'),('XZ',(0,2),xe,ze,'x','z'),('YZ',(0,3),ye,ze,'y','z'),
           ('TX',(1,2),xe,te,'x','hour'),('TY',(1,3),ye,te,'y','hour'),('TZ',(2,3),ze,te,'z','hour')]
    dt=pd.to_datetime(e.datetime,utc=True).dt.tz_convert('Asia/Shanghai')
    e['hour']=dt.dt.hour+dt.dt.minute/60+dt.dt.second/3600
    for day,ev in e.groupby('day_index'):
        j=int(np.flatnonzero(task['ev']==day)[0])
        fig,axes=plt.subplots(3,6,figsize=(24,10),constrained_layout=True)
        for col,(name,dims,xx,yy,xc,yc) in enumerate(views):
            images=[np.asarray(fields[arm][j],float).sum(dims) for arm in ARMS]
            vmax=max(a.max() for a in images)
            for row,(arm,img) in enumerate(zip(ARMS,images)):
                ax=axes[row,col]
                im=ax.imshow(img,origin='lower',aspect='auto',extent=[xx[0],xx[-1],yy[0],yy[-1]],vmin=0,vmax=vmax,cmap='viridis')
                ax.scatter(ev[xc],ev[yc],marker='*',c='red',edgecolors='white',s=65,linewidths=.5)
                ax.set(title=arm+' / '+name,xlabel=xc,ylabel=yc);fig.colorbar(im,ax=ax,shrink=.7)
        fig.suptitle(f"{task['period']} / {ev.date.iloc[0]} / seed 42 / all observed high-event dates; shared scale per view")
        fig.savefig(dest/(str(ev.date.iloc[0])+'_six_views.png'),dpi=130);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4))
        for arm in ARMS:
            rate=np.asarray(fields[arm][j],float).sum((1,2,3));ax.plot(np.arange(4)*6+3,rate/rate.sum(),marker='o',label=LABELS[arm])
        for t in ev.t_bin.unique():ax.axvspan(t*6,(t+1)*6,color='red',alpha=.10)
        ax.set(xlim=(0,24),ylim=(0,1),xticks=[0,6,12,18,24],xlabel='Local clock hour',ylabel='Conditional time probability',title=str(ev.date.iloc[0])+' / red: observed event time bins')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(dest/(str(ev.date.iloc[0])+'_time.png'),dpi=160);plt.close(fig)


def input_preview(task,extra,out):
    # Fixed first evaluation target, final preceding day. No target-day input.
    day=int(task['ev'][0])-1
    fig,axes=plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    for col,key in enumerate(('tx','ty','tz')):
        imgs=[extra[arm][key][day,0] for arm in ('intraday','clock_flat')]
        hi=max(x.max() for x in imgs)
        for row,(arm,img) in enumerate(zip(('intraday','clock_flat'),imgs)):
            ax=axes[row,col];im=ax.imshow(img,origin='lower',aspect='auto',vmin=0,vmax=hi,extent=[0,img.shape[1],0,24])
            ax.set(title=arm+' / '+key.upper(),xlabel='Spatial bin',ylabel='Local hour');fig.colorbar(im,ax=ax)
    fig.suptitle(task['period']+' / last history day before first evaluation target / normalized frequency')
    fig.savefig(out,dpi=150);plt.close(fig)


def aggregate(out,budgets=BUDGETS,repeats=2000):
    out=Path(out)
    for name in ('metrics','daily','event_voxels','event_details','catalogue_events','time_probabilities'):
        files=sorted((out/'tasks').glob('*/'+name+'.csv'))
        frames=[pd.read_csv(p) for p in files if p.stat().st_size>5]
        if frames:pd.concat(frames,ignore_index=True).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    m=pd.read_csv(out/'metrics.csv');d=pd.read_csv(out/'daily.csv')
    numeric=[c for c in m.select_dtypes('number') if c not in ('seed','days','events')]
    g=m.groupby(['period','arm','method'])[numeric].agg(['mean','std']);g.columns=['_'.join(x) for x in g.columns]
    g.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    pooled=[]
    for (seed,arm,method),x in d.groupby(['seed','arm','method']):
        ne=int(x.events.sum());row=dict(period='AB',seed=seed,arm=arm,method=method,events=ne,days=len(x))
        for c in x:
            if c.endswith('_nll_sum') or '_hits_' in c or c=='time_top1_hits':row[c+'_per_event']=x[c].sum()/ne if ne else np.nan
        pooled.append(row)
    pd.DataFrame(pooled).to_csv(out/'pooled_event_metrics.csv',index=False,encoding='utf-8-sig')
    contrasts=[];learn=d[d.method=='learned'];keys=['period','seed','date']
    def compare(left,right,label,primary=False):
        p=left.merge(right,on=keys,suffixes=('_left','_right'),validate='one_to_one')
        if len(p)!=len(left) or len(p)!=len(right):raise ValueError('Incomplete paired dates')
        for (period,seed),x in p.groupby(['period','seed']):
            np.testing.assert_array_equal(x.events_left,x.events_right)
            cols=['joint_nll_sum','xyz_nll_sum','time_nll_sum','time_given_xyz_nll_sum','time_top1_hits']
            cols += [f'{dim}_hits_{b:g}' for dim in ('xyz','txyz') for b in budgets]
            for metric in cols:
                for block in (7,14,28):
                    ci=paired_block_interval(x.date,x[metric+'_left']-x[metric+'_right'],x.events_left,block_days=block,repeats=repeats)
                    contrasts.append(dict(period=period,seed=int(seed),contrast=label,metric=metric,
                        primary_contrast=primary,favorable='negative' if 'nll' in metric else 'positive',**ci))
    for a,b in [('intraday','clock_flat'),('intraday','spatial'),('clock_flat','spatial')]:
        compare(learn[learn.arm==a],learn[learn.arm==b],a+' minus '+b,primary=a=='intraday' and b=='clock_flat')
    for arm in ARMS:
        for ref in ('fixed_time','uniform_time','independent_time','fixed_z','train_static','recent10'):
            compare(learn[learn.arm==arm],d[(d.arm==arm)&(d.method==ref)],arm+': learned minus '+ref)
    pd.DataFrame(contrasts).to_csv(out/'paired_block_intervals.csv',index=False,encoding='utf-8-sig')
    # One row per matched period/seed: no pooling of seed replicates as events.
    paired=[]
    for metric in ('time_conditional_nll','time_top1_recall','joint_conditional_nll','xyz_conditional_nll','time_given_xyz_conditional_nll'):
        q=m[m.method=='learned'].pivot(index=['period','seed'],columns='arm',values=metric)
        for (period,seed),r in q.iterrows():
            paired.append(dict(period=period,seed=seed,metric=metric,spatial=r.spatial,clock_flat=r.clock_flat,intraday=r.intraday,
                               intraday_minus_flat=r.intraday-r.clock_flat,intraday_minus_spatial=r.intraday-r.spatial))
    pd.DataFrame(paired).to_csv(out/'primary_paired_differences.csv',index=False,encoding='utf-8-sig')
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,metric in zip(axes.flat,('time_conditional_nll','joint_conditional_nll','xyz_conditional_nll','time_top1_recall')):
        q=m[m.method=='learned'].pivot(index=['period','seed'],columns='arm',values=metric)
        for (period,seed),row in q.iterrows():ax.plot(range(3),[row[a] for a in ARMS],marker='o',label=f'{period}/{seed}')
        ax.set(xticks=range(3),xticklabels=['Spatial','Clock mean','Intraday'],title=metric);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'paired_localization.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,period in enumerate(('A','B')):
        for j,dim in enumerate(('xyz','txyz')):
            ax=axes[i,j]
            for arm,method in [(a,'learned') for a in ARMS]+[('intraday','fixed_time'),('intraday','independent_time')]:
                x=m[(m.period==period)&(m.arm==arm)&(m.method==method)]
                ax.plot(np.array(budgets)*100,[x[f'{dim}_coverage_{b:g}'].mean()*100 for b in budgets],marker='o',label=arm+'/'+method)
            ax.set(xlabel='Volume budget (%)',ylabel='Event coverage (%)',title=period+' / '+dim.upper(),ylim=(0,105));ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'volume_coverage.png',dpi=170);plt.close(fig)
    summary=m[m.method=='learned'].groupby(['period','arm'])[['time_conditional_nll','time_top1_recall','xyz_conditional_nll','joint_conditional_nll']].mean()
    text='''# 历史日内时间输入对照结果

核心问题：过去10天内部的真实日内时刻，是否提供超出日级空间历史和同容量分支的预测信息？
主比较：intraday − clock_flat；主指标：time_conditional_nll（负差值有利）。
spatial为冻结的原三空间视图＋采动信息模型；新两组从同一原始随机初始化训练，均用原六投影监督。
本试验固定15轮、3个种子和既有A/B划分，不按评价结果选择模型、损失权重、种子或时间箱。
两期已多次查看，全部结果属于探索性补充；多个种子反复评价相同高能事件。

## 学习分布的种子均值
```
'''+summary.to_string(float_format=lambda v:f'{v:.6f}')+'''
```

## 阅读顺序
1. audit.json、input_audit_A/B.json：原坐标/标签身份、历史范围、日内输入、训练期归一化。
2. primary_paired_differences.csv：逐期逐种子真实日内与日内均值的直接配对。
3. metrics.csv、metrics_mean_sd.csv：全部模型及固定T、均匀T、去关联、固定Z等对照。
4. paired_block_intervals.csv：7/14/28日配对块重采样区间；零事件抽样数量单列。
5. event_details.csv、time_probabilities.csv：逐事件核查及每天四个时段的完整概率。
6. figures和tasks/*/event_cases：全部事件日的六投影、时间分布；固定seed42，未挑最佳案例。

## 解释规则
- 真实日内优于同结构日内均值，才支持历史日内分配在当前方案中的额外价值。
- 真实日内仅优于spatial、未优于clock_flat，无法把增益单独归因于日内时刻。
- 同时检查联合NLL、T|XYZ条件NLL及空间NLL，识别空间与时间的取舍。
- 固定T和去关联对照分别检查历史时间先验及时间—空间关联的贡献。
- 没有改善时，结论限于本数据、时段分辨率和固定训练方案，不能推广为所有日内信息无效。
- 日级AP评价日期排序；time_ap混合日期强度与时段分配；日内NLL和时段命中才直接检验时间定位。
- NLL按事件加权；时段并列按随机打破并列的期望命中；三个种子不增加独立事件数量。
- 体积覆盖按计数/物理体积排序，预算边界采用分数选择，表示期望覆盖；不是旧二维面积指标。
- 时间箱为6小时，Z边界与宽度见审计；A/B边界是否相同以实际数组为准。
- 条件定位只在发生事件处评分，日级Brier/Poisson评分包含所有无事件日；尚未选择业务报警阈值。
- 块区间是固定模型上的有限事件重采样，未含重训练不确定性、未校正多重比较，不作自动显著性筛选。
- B训练期按原方案包含A时段，保持原顺序扩展评价；本次没有新增独立留出数据。

## 完整性
'''+f'指标共{len(m)}行；预期6任务×3模型×7评价对照=126行。没有自动修改论文。\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')


def archive(out):
    out=Path(out);allowed=('.csv','.json','.md','.png')
    # Keep small model configurations and logs; never package checkpoints/fields.
    files=[p for p in out.rglob('*') if p.is_file() and p.suffix in allowed
           and 'field_cache' not in p.relative_to(out).parts and 'epochs' not in p.relative_to(out).parts
           and p.name not in ('completed.json','RESULT_MANIFEST.json','FAILED.json','INTERRUPTED.json')]
    dump(out/'RESULT_MANIFEST.json',{p.relative_to(out).as_posix():sha(p) for p in files})
    target=out/'intraday_results.zip';pending=target.with_suffix('.zip.pending')
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [*files,out/'RESULT_MANIFEST.json']:z.write(p,p.relative_to(out))
    pending.replace(target)
