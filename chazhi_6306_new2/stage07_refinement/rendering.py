"""模型计数场直接求和出图；不插值、不逐日重新缩放颜色。"""
from pathlib import Path
import html,json,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from common import atomic_json,load_json

BANDS=['E < 1e3 J','1e3 <= E < 1e4 J','1e4 <= E < 1e5 J','E >= 1e5 J']
VIEWS=['XY','XZ','YZ']

def projected(field):
    # 输入 [C,Z,Y,X]；返回 [C,Y,X], [C,Z,X], [C,Z,Y]。
    return [field.sum(1),field.sum(2),field.sum(3)]

def color_limits(pfile,cat):
    p=np.load(pfile,mmap_mode='r');maxima=[];qmax=[]
    for row in p:
        views=projected(row.reshape(4,*cat.shape))
        maxima.append([[float(a[c].max()) for a in views] for c in range(4)])
        qmax.append(float(row[3].max()/max(row[3].sum(dtype=np.float64),1e-20)))
    a=np.asarray(maxima);limits=np.maximum(np.quantile(a,.99,axis=0),1e-9)
    return {'fit':'validation predictions only; 99th percentile of daily projection maxima',
      'count_vmax':limits.tolist(),'probability_vmax':(-np.expm1(-limits[3])).tolist(),
      'spatial_q_vmax':max(float(np.quantile(qmax,.99)),1e-12),
      'saturation':'超出色标的值以最深色显示；原始预测和评价不截断。','validation_days':len(p)}

def save_figure(fig,path,dpi):
    path=Path(path);tmp=path.with_name(path.stem+'.tmp.png')
    fig.savefig(tmp,dpi=dpi,format='png',bbox_inches='tight',pad_inches=.1);tmp.replace(path);plt.close(fig)

def static_outline(root):
    p=Path(root)/'stage05_domain/outputs/engineering_reference_vertices.csv'
    if not p.exists():return None
    t=pd.read_csv(p);t=t[t.region_id=='6306_reference'].sort_values('vertex_order')
    if len(t)<3:return None
    xy=t[['local_u_m','local_v_m']].to_numpy(float)
    if not np.isfinite(xy).all():raise ValueError('静态工程轮廓存在非有限值')
    return np.vstack([xy,xy[0]])

def axes_info(cat):
    lo=np.array(cat.domain['min_xyz_m']);hi=np.array(cat.domain['max_xyz_m'])
    return [(0,1,'u (m; face axis)','v (m)',[lo[0],hi[0],lo[1],hi[1]]),
      (0,2,'u (m; face axis)','raw Z (m)',[lo[0],hi[0],lo[2],hi[2]]),
      (1,2,'v (m)','raw Z (m)',[lo[1],hi[1],lo[2],hi[2]])]

def decorate(ax,info,outline=None):
    i,j,xl,yl,ext=info;ax.set(xlabel=xl,ylabel=yl,xlim=ext[:2],ylim=ext[2:]);ax.set_aspect('equal')
    ax.tick_params(labelsize=8)
    if outline is not None and (i,j)==(0,1):ax.plot(outline[:,0],outline[:,1],color='#00a0a0',lw=1.,ls='--',label='Static CAD reference (2024)')

def scatter_events(ax,g,info,background=True):
    i,j,*_=info;cols=['local_x_m','local_y_m','z_m'];high=g[g.band==3];low=g[g.band!=3]
    if background and len(low):ax.scatter(low[cols[i]],low[cols[j]],s=10,color='#68717b',alpha=.5,label='Observed E < 1e5 J',zorder=3)
    if len(high):ax.scatter(high[cols[i]],high[cols[j]],s=110,marker='*',facecolor='#ffbe27',edgecolor='#b00020',linewidth=1.2,label='Observed E >= 1e5 J',zorder=5)

def daily_plot(cat,day,field,path,limits,outline,title,dpi):
    g=cat.group(day);views=projected(field);mu=float(field[3].sum(dtype=np.float64));pany=-np.expm1(-mu)
    fig,axes=plt.subplots(2,3,figsize=(15.8,9.0),layout='constrained')
    for j,info in enumerate(axes_info(cat)):
        prob=-np.expm1(-views[j][3]);ax=axes[0,j]
        im=ax.imshow(prob,origin='lower',extent=info[-1],cmap='magma',vmin=0,vmax=limits['probability_vmax'][j],interpolation='nearest')
        decorate(ax,info,outline);scatter_events(ax,g,info,background=False)
        ax.set_title(f'{VIEWS[j]}: projected-column probability',fontsize=11)
        fig.colorbar(im,ax=ax,shrink=.7,extend='max',label='P(at least one high-energy event in column)')
        ax=axes[1,j];decorate(ax,info,outline);scatter_events(ax,g,info)
        ax.set_title(f'{VIEWS[j]}: recorded events on target day',fontsize=11);ax.grid(alpha=.15)
        if j==0:
            handles,labels=ax.get_legend_handles_labels()
            if handles:ax.legend(handles,labels,loc='upper left',fontsize=7)
        if not len(g):ax.text(.5,.5,'No catalog record\nMonitoring completeness unverified',ha='center',va='center',transform=ax.transAxes,fontsize=10)
    fig.suptitle(f'{title} | {day.date()}\nExpected high-energy count = {mu:.4f}; region P(any) = {pany:.3%}; recorded high-energy events = {int((g.band==3).sum())}',fontsize=13)
    fig.supxlabel('Retrospective comparison: target-day stars are observations, never model inputs. Fixed validation color scale.\nHorizontal u/v align with face; Z retains source datum. CAD outline is static, not the daily mining front. Monitoring: '+cat.monitoring(day),fontsize=9)
    save_figure(fig,path,dpi)

def band_plot(cat,day,field,path,limits,outline,title,dpi):
    fig,axes=plt.subplots(4,3,figsize=(15,15),layout='constrained');views=projected(field);g=cat.group(day)
    for c in range(4):
        sub=g[g.band==c]
        for j,info in enumerate(axes_info(cat)):
            ax=axes[c,j];im=ax.imshow(views[j][c],origin='lower',extent=info[-1],cmap='viridis',vmin=0,vmax=limits['count_vmax'][c][j],interpolation='nearest')
            decorate(ax,info,outline)
            if len(sub):
                cols=['local_x_m','local_y_m','z_m'];ax.scatter(sub[cols[info[0]]],sub[cols[info[1]]],s=15,facecolors='none',edgecolors='#ff7748',linewidth=.8)
            ax.set_title(f'{BANDS[c]} | {VIEWS[j]} | observed n={len(sub)}',fontsize=10)
            fig.colorbar(im,ax=ax,shrink=.65,extend='max',label='Expected count / projected column')
    fig.suptitle(f'{title} | {day.date()} | four energy bands',fontsize=14)
    fig.supxlabel('Projection = sum along omitted axis. Orange circles = recorded target-day events of this band. Fixed validation scale.',fontsize=10)
    save_figure(fig,path,dpi)

def voxel_plot(cat,day,field,path,budget,title,dpi,q_vmax):
    a=field[3];k=max(1,int(cat.V*budget));ids=np.argsort(-a.ravel(),kind='stable')[:k]
    filled=np.zeros(cat.shape,bool);filled.ravel()[ids]=True
    lo=np.array(cat.domain['min_xyz_m']);cell=np.array(cat.domain['cell_xyz_m']);hi=np.array(cat.domain['max_xyz_m'])
    x,y,z=np.meshgrid(lo[0]+np.arange(cat.shape[2]+1)*cell[0],lo[1]+np.arange(cat.shape[1]+1)*cell[1],lo[2]+np.arange(cat.shape[0]+1)*cell[2],indexing='ij')
    # 颜色显示归一化空间质量 q；日总量已单独标明，避免三维图被误当绝对警报。
    q=a/max(float(a.sum(dtype=np.float64)),1e-20);norm=Normalize(0,q_vmax)
    colors=plt.get_cmap('YlOrRd')(norm(q.transpose(2,1,0)));colors[...,3]=.55
    fig=plt.figure(figsize=(12,9),layout='constrained');ax=fig.add_subplot(111,projection='3d')
    ax.voxels(x,y,z,filled.transpose(2,1,0),facecolors=colors,edgecolor=(.3,.1,.1,.2),linewidth=.35)
    g=cat.group(day);low=g[g.band!=3];high=g[g.band==3]
    if len(low):ax.scatter(low.local_x_m,low.local_y_m,low.z_m,s=8,c='#67717c',alpha=.35,label='Observed below threshold')
    if len(high):ax.scatter(high.local_x_m,high.local_y_m,high.z_m,s=140,marker='*',c='#15bfea',edgecolors='black',label='Observed high-energy event',depthshade=False)
    ax.set(xlabel='u (m; face axis)',ylabel='v (m)',zlabel='raw Z (m)',xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]))
    ax.set_box_aspect(hi-lo);ax.view_init(elev=25,azim=-58)
    if len(g):ax.legend(loc='upper left',fontsize=9)
    fig.colorbar(ScalarMappable(norm=norm,cmap='YlOrRd'),ax=ax,shrink=.5,pad=.08,extend='max',label='Spatial mass q (fixed validation scale)')
    fig.suptitle(f'{title} | {day.date()} | top {100*k/cat.V:.3f}% voxels\nExpected high-energy count: {a.sum():.4f}; displayed {k} of {cat.V} cells',fontsize=14)
    fig.supxlabel('Ranking display, not an alarm threshold. Tied cells use index order for display only; evaluation uses tie-aware coverage.\nNo rock-layer mask or hard exclusion of previously ruptured locations is applied.',fontsize=10)
    save_figure(fig,path,dpi)

def key_indices(cat,days,n):
    high={i for i,d in enumerate(days) if (cat.group(d).band==3).any()}
    regular=set(np.linspace(0,len(days)-1,min(n,len(days))).round().astype(int))
    return sorted(high|regular),high

def gallery_html(entries,title,review=False):
    # 日期和文件名由程序生成；JSON转义<，避免内联脚本提前终止。
    rows=[r for r in entries if r['key']] if review else entries
    payload=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    template='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>6306 预测图</title>
<style>body{margin:0;background:#eef1f5;color:#172334;font:16px system-ui,sans-serif}header,main{max-width:1500px;margin:auto;padding:20px}header{background:#fff}h1{font-size:24px}p{line-height:1.7}button,select{padding:10px;margin:4px;border:1px solid #ccd4df;border-radius:5px;background:white}img{display:block;max-width:100%;margin:16px auto;background:#fff}a{color:#1257ab}.note{background:#fff6d9;padding:12px;border-radius:6px}#info{font-weight:bold}</style>
<header><h1>__TITLE__</h1><p>次日分能级三维期望计数预测。二维高能图显示沿投影轴整列体素内“至少发生一次高能事件”的模型概率，按泊松假设从计数求得。它不是单个体素概率，也不是冲击地压概率。</p><p class="note">这是回顾性测试图：星号和散点是真实记录，仅作结果对照；输入截止前一日。零记录不保证全天无事件。工作面线为2024年静态CAD参考，不能代表历史每日推进线。三维图只展示排名前1%附近体素，不能直接作报警范围。</p>
<button onclick="step(-1)">上一日</button><select id="day" onchange="draw()"></select><button onclick="step(1)">下一日</button><label><input id="only" type="checkbox" onchange="populate()"> 只看高能事件日</label><p id="info"></p><a href="report.html">返回结果汇总</a></header>
<main><img id="daily" alt="高能预测与实测对照"><div id="extras"></div></main>
<script>const rows=__ROWS__;let selected=[];const day=document.getElementById('day');function populate(){selected=rows.filter(x=>!document.getElementById('only').checked||x.high);day.innerHTML=selected.map((x,i)=>`<option value="${i}">${x.day}${x.high?' · 高能事件日':''}</option>`).join('');draw();}function step(n){day.selectedIndex=Math.max(0,Math.min(selected.length-1,day.selectedIndex+n));draw();}function draw(){const x=selected[day.value];if(!x){document.getElementById('info').textContent='没有该类日期';document.getElementById('daily').removeAttribute('src');document.getElementById('extras').innerHTML='';return;}document.getElementById('info').textContent=x.day+' · '+(x.high?'记录有高能事件':'未记录高能事件')+' · '+(x.key?'完整案例':'每日对照');document.getElementById('daily').src=x.daily;document.getElementById('extras').innerHTML=x.key?`<h2>四个能级</h2><img src="${x.bands}" alt="分能级预测"><h2>三维体素</h2><img src="${x.voxels}" alt="三维体素">`:'';}populate();</script></html>'''
    return template.replace('__TITLE__',html.escape(title)).replace('__ROWS__',payload)

def render_gallery(ctx,days,pfile,limits,variant,seed):
    out=ctx.out;figdir=out/'figures';figdir.mkdir(exist_ok=True)
    atomic_json(out/'plot_color_limits.json',limits)
    keys,high=key_indices(ctx.cat,days,ctx.opts['regular_case_days']);outline=static_outline(ctx.root)
    p=np.load(pfile,mmap_mode='r');entries=[];title=('SMOKE - PIPELINE CHECK ONLY | ' if ctx.smoke else '')+f'{variant} seed {seed}'
    for i,d in enumerate(days):
        if not ctx.opts['render_every_test_day'] and i not in keys:continue
        date=str(d.date());entry={'day':date,'high':i in high,'key':i in keys,'daily':f'figures/{date}_high.png'}
        f=np.asarray(p[i]).reshape(4,*ctx.cat.shape)
        path=out/entry['daily']
        if not path.exists():daily_plot(ctx.cat,d,f,path,limits,outline,title,ctx.opts['figure_dpi'])
        if i in keys:
            entry.update(bands=f'figures/{date}_bands.png',voxels=f'figures/{date}_3d.png')
            if not (out/entry['bands']).exists():band_plot(ctx.cat,d,f,out/entry['bands'],limits,outline,title,ctx.opts['figure_dpi'])
            if not (out/entry['voxels']).exists():voxel_plot(ctx.cat,d,f,out/entry['voxels'],ctx.opts['voxel_display_budget'],title,ctx.opts['figure_dpi'],limits['spatial_q_vmax'])
            case=out/'cases'/f'{date}.npz';case.parent.mkdir(exist_ok=True)
            if not case.exists():np.savez_compressed(case,expected_count=f,voxel_probability=-np.expm1(-f),target=ctx.cat.target(d),min_xyz_m=ctx.cat.domain['min_xyz_m'],cell_xyz_m=ctx.cat.domain['cell_xyz_m'])
        entries.append(entry)
        if (i+1)%25==0 or i==len(days)-1:print(f'出图 {i+1}/{len(days)}：{date}',flush=True)
    del p
    atomic_json(out/'gallery_manifest.json',{'identity':ctx.identity,'model':variant,'seed':seed,'smoke':ctx.smoke,'entries':entries,
      'selection':'全部测试日；完整案例=所有高能事件日+按日历均匀抽取，未按预测效果挑选。','static_outline_present':outline is not None})
    (out/'gallery.html').write_text(gallery_html(entries,title),encoding='utf-8')
    (out/'review_gallery.html').write_text(gallery_html(entries,title+' · 完整案例回传版',True),encoding='utf-8')
