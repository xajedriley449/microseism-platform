"""Descriptive tables, paired calendar-block intervals, and scientific plots."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .metrics import paired_block_interval,BUDGETS
from .adapter import dump,sha


def aggregate(out,budgets=BUDGETS):
    out=Path(out)
    for name in ('metrics','daily','event_voxels','event_details','catalogue_events'):
        files=sorted((out/'tasks').glob('*/'+name+'.csv'))
        frames=[pd.read_csv(p) for p in files if p.stat().st_size>5]
        if frames:pd.concat(frames,ignore_index=True).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    f=pd.read_csv(out/'metrics.csv');d=pd.read_csv(out/'daily.csv')
    numeric=[x for x in f.select_dtypes('number').columns if x not in ('seed','days','events')]
    g=f.groupby(['period','arm','method'])[numeric].agg(['mean','std']);g.columns=['_'.join(c) for c in g.columns]
    g.to_csv(out/'metrics_mean_sd.csv',encoding='utf-8-sig')
    # Pooled event-count weighted summaries. Do not pool AP across differently scaled A/B models.
    pooled=[]
    for (seed,arm,method),x in d.groupby(['seed','arm','method']):
        n=x.events.sum();r=dict(period='AB',seed=int(seed),arm=arm,method=method,events=int(n),days=len(x))
        for c in x:
            if c.endswith('_nll_sum') or '_hits_' in c or c=='time_top1_hits':r[c+'_per_event']=float(x[c].sum()/n) if n else None
        r['poisson_nll_per_day']=float(x.poisson_nll.mean());pooled.append(r)
    pd.DataFrame(pooled).to_csv(out/'pooled_event_metrics.csv',index=False,encoding='utf-8-sig')
    contrasts=[]
    keys=['period','seed','date'];learn=d[d.method=='learned']
    def contrast(left,right,label):
        pair=left.merge(right,on=keys,suffixes=('_left','_right'),validate='one_to_one')
        if len(pair)!=len(left) or len(pair)!=len(right):raise ValueError('Incomplete paired dates')
        for (period,seed),x in pair.groupby(['period','seed']):
            np.testing.assert_array_equal(x.events_left,x.events_right)
            metrics=['joint_nll_sum','xyz_nll_sum','time_nll_sum','time_given_xyz_nll_sum','time_top1_hits']
            metrics += [f'{dim}_hits_{b:g}' for dim in ('xyz','txyz') for b in budgets]
            for metric in metrics:
                difference=x[metric+'_left']-x[metric+'_right']
                for block in (7,14,28):
                    ci=paired_block_interval(x.date,difference,x.events_left,block_days=block)
                    contrasts.append(dict(period=period,seed=int(seed),contrast=label,metric=metric,
                                          favorable='negative' if 'nll' in metric else 'positive',**ci))
    contrast(learn[learn.arm=='direct4d'],learn[learn.arm=='projection'],'direct4d minus projection')
    for arm in ('projection','direct4d'):
        for ref in ('fixed_time','independent_time','fixed_z','train_static','recent10'):
            contrast(learn[learn.arm==arm],d[(d.arm==arm)&(d.method==ref)],arm+': learned minus '+ref)
    pd.DataFrame(contrasts).to_csv(out/'paired_block_intervals.csv',index=False,encoding='utf-8-sig')
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,metric in zip(axes.flat,['xyz_conditional_nll','time_conditional_nll','joint_conditional_nll','time_top1_recall']):
        q=f[f.method=='learned'].pivot(index=['period','seed'],columns='arm',values=metric)
        ax.scatter(q.projection,q.direct4d)
        for (period,seed),r in q.iterrows():ax.annotate(f'{period}/{seed}',(r.projection,r.direct4d),fontsize=8)
        lo=float(q.min().min());hi=float(q.max().max());span=max(hi-lo,.01);lo-=.1*span;hi+=.1*span
        ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set(xlabel='Projection supervision',ylabel='Direct 4D supervision',title=metric)
    fig.tight_layout();fig.savefig(figdir/'paired_localization.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,period in enumerate(('A','B')):
        for j,dim in enumerate(('xyz','txyz')):
            ax=axes[i,j]
            for arm,method in [('projection','learned'),('direct4d','learned'),('direct4d','fixed_time'),('direct4d','independent_time'),('direct4d','recent10'),('direct4d','train_static')]:
                x=f[(f.period==period)&(f.arm==arm)&(f.method==method)]
                ax.plot(np.array(budgets)*100,[x[f'{dim}_coverage_{b:g}'].mean()*100 for b in budgets],marker='o',label=arm+'/'+method)
            ax.plot(np.array(budgets)*100,np.array(budgets)*100,'k:',label='Uniform volume expectation')
            ax.set(xlabel='Physical volume budget (%)' if dim=='xyz' else 'Space-time volume budget (%)',ylabel='Event coverage (%)',title=period+' / '+dim.upper(),ylim=(0,105));ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(figdir/'volume_coverage.png',dpi=180);plt.close(fig)
    # No automatic claim of statistical significance with nine observed events.
    lines=['# TXYZ联合定位补齐评价','',
           '本结果为原A/B评价期上的探索性复核。未训练模型、未更改阈值、未选择最佳种子。',
           '全部输出来自冻结的工程共同场投影监督与直接四维监督模型。独立六头没有唯一四维场，未人为拼接为联合预测。','',
           '## 阅读顺序',
           '1. audit.json：坐标、事件数量、Z越界和源文件身份。',
           '2. metrics.csv：逐期逐种子完整指标；metrics_mean_sd.csv为种子均值/样本标准差。',
           '3. paired_block_intervals.csv：配对差及7/14/28日块区间，未校正多重比较，不作显著性筛选。',
           '4. event_details.csv：原始事件ID、坐标、日内时段、预测排名和固定预算选择权重。',
           '5. figures：全部高能事件日的六投影图，以及三维/四维预算覆盖曲线。','',
           '## 指标边界',
           '- xyz_ap是全部日期×有效XYZ体素的二值占据AP；xy_ap与原平面任务同口径。',
           '- day_ap只评价事件日期排序；time_ap混合日期强度和时段分配。',
           '- time_conditional_nll与time_top1_recall直接检验日内分配；并列最高按随机打破并列的期望命中计算。',
           '- xyz/time/joint conditional NLL按真实事件数加权；无事件期记为空值。',
           '- 体积覆盖以期望计数/物理体积排序；它与旧报告按网格分数排序的二维面积覆盖不是同一指标。',
           '- 预算边界单元和并列组采用分数选择，代表期望预算与期望覆盖，不是假设已知格内位置。',
           '- 日总量、Poisson NLL与日级Brier包含所有评价日，防止仅看有事件日。',
           '- Z越界事件沿用旧标签裁切规则，逐事件单列；不能把箱索引当成精确层位。',
           '- A/B可用Z边界不同；不合并比较单元索引，AB条件评分仅为各期原生网格评分的描述性加权汇总。','',
           '## 对照含义',
           '- fixed_time：保留模型XYZ与日总量，用训练高能时段先验替换T。',
           '- independent_time：保留模型T、XYZ边缘和日总量，移除T与XYZ的关联。',
           '- fixed_z：保留模型TXY，用训练Z先验替换Z分配。',
           '- train_static：训练期高能联合计数＋1个体积均匀伪事件，预测总量取训练均值。',
           '- recent10：目标日前10日高能硬计数＋1个训练先验日，不读取目标日事件。',
           '- uniform_time：等宽四时间箱均匀分配。所有基线规则固定，未按A/B效果调参。','',
           '## 不能合并的样本',
           '三个种子、两监督和派生对照反复评价相同事件；种子标准差不是事件抽样置信区间。',
           '静态与近期基线在两个监督和三个种子间重复列示，仅用于逐一配对，不构成新增独立基线样本。','',
           '## 完整性',f"逐期模型/对照指标行数：{len(f)}。本包没有自动将任何结果写入论文。"]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def case_figures(ctx,task,fields,out):
    """All event dates, fixed seed 42; shared color scale per view across both arms."""
    from .adapter import event_table
    if task['seed']!=42:return
    e=event_table(ctx,task);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ze=np.asarray(task['stage']['audit']['z_edges']);xe=ctx['arr']['x_edges'];ye=ctx['arr']['y_edges'];te=np.asarray(task['stage']['audit']['time_bin_edges_hours'])
    views=[('XY',(0,1),xe,ye,'x','y'),('XZ',(0,2),xe,ze,'x','z'),('YZ',(0,3),ye,ze,'y','z'),
           ('TX',(1,2),xe,te,'x','hour'),('TY',(1,3),ye,te,'y','hour'),('TZ',(2,3),ze,te,'z','hour')]
    e['hour']=pd.to_datetime(e.datetime,utc=True).dt.tz_convert('Asia/Shanghai').dt.hour+pd.to_datetime(e.datetime,utc=True).dt.minute/60
    for day,ev in e.groupby('day_index'):
        j=int(np.flatnonzero(task['ev']==day)[0]);fig,axes=plt.subplots(2,6,figsize=(24,7),constrained_layout=True)
        for col,(name,axes_sum,xedge,yedge,xcol,ycol) in enumerate(views):
            images=[np.asarray(fields[a][j],float).sum(axes_sum) for a in ('projection','direct4d')]
            vmax=max(x.max() for x in images)
            for row,(arm,img) in enumerate(zip(('projection','direct4d'),images)):
                ax=axes[row,col];im=ax.imshow(img,origin='lower',aspect='auto',extent=[xedge[0],xedge[-1],yedge[0],yedge[-1]],vmin=0,vmax=vmax,cmap='viridis')
                ax.scatter(ev[xcol],ev[ycol],marker='*',s=65,c='red',edgecolors='white',linewidths=.5)
                ax.set(title=arm+' / '+name,xlabel=xcol,ylabel=ycol);fig.colorbar(im,ax=ax,shrink=.65)
        fig.suptitle(f"{task['period']} / {ev.date.iloc[0]} / seed 42 / expected counts (shared scale within each view)")
        fig.savefig(out/(str(ev.date.iloc[0])+'.png'),dpi=150);plt.close(fig)
        # Physical XYZ voxel centers plus original event coordinates; not a geological surface.
        from .metrics import physical_weights,budget_weights
        volume=physical_weights(task['stage']['area'],ze,te)[1]
        zc=(ze[:-1]+ze[1:])/2;yc=(ye[:-1]+ye[1:])/2;xc=(xe[:-1]+xe[1:])/2
        fig=plt.figure(figsize=(13,5),constrained_layout=True)
        for col,arm in enumerate(('projection','direct4d')):
            r=np.asarray(fields[arm][j],float).sum(0)
            sel=budget_weights(r,volume,[.05])[.05];zz,yy,xx=np.where(sel>0)
            ax=fig.add_subplot(1,2,col+1,projection='3d')
            ax.scatter(xc[xx],yc[yy],zc[zz],s=5+20*sel[zz,yy,xx],c=r[zz,yy,xx]/volume[zz,yy,xx],cmap='viridis',alpha=.35)
            ax.scatter(ev.x,ev.y,ev.z,c='red',marker='*',s=90,label='Observed high-energy event')
            ax.set(xlabel='Local X (m)',ylabel='Local Y (m)',zlabel='Catalogue Z (m)',title=arm+' / 5% expected XYZ volume')
            ax.legend(fontsize=7)
        fig.suptitle(str(ev.date.iloc[0])+' / voxel centers, fractional boundary selection; not geological layers')
        fig.savefig(out/(str(ev.date.iloc[0])+'_xyz.png'),dpi=160);plt.close(fig)


def archive(out):
    out=Path(out);files=[p for p in out.rglob('*') if p.is_file() and 'field_cache' not in p.parts and not p.name.endswith(('.zip','.pending')) and p.name!='completed.json']
    dump(out/'RESULT_MANIFEST.json',{p.relative_to(out).as_posix():sha(p) for p in files if p.name!='RESULT_MANIFEST.json'})
    with zipfile.ZipFile(out/'joint_eval_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file() and 'field_cache' not in p.parts and not p.name.endswith(('.zip','.pending')) and p.name!='completed.json':z.write(p,p.relative_to(out))
