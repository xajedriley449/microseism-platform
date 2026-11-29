"""真实点投影、水平等效地层和CAD/日报标定的采动参照。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from core import VIEWS

FONT=next((n for n in ['Noto Sans CJK SC','Noto Sans CJK JP','Microsoft YaHei','SimHei','WenQuanYi Zen Hei'] if n in {f.name for f in font_manager.fontManager.ttflist}),'DejaVu Sans')
plt.rcParams.update({'font.family':FONT,'axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
from engineering import CLASS_COLORS as COLORS, CLASS_NAMES
from matplotlib.colors import to_rgb
FAULT={'断层':'#ba5660','物探断层':'#b687b8','精细解释断层':'#dc8a46'}
DIM={'T':0,'X':1,'Y':2,'Z':3}
AX={'T':'日内时间 T / h','X':'工作面局部 X / m','Y':'工作面局部 Y / m','Z':'微震原始 Z / m'}

def face(data):return next(f for f in data['polygons'] if f['properties']['id']=='6306_reference')['geometry']['coordinates'][0]

def add_context(ax,data,view,day):
    h,v=VIEWS[view];fp=np.array(face(data))
    if view=='XY':
        for f in data['polygons']:
            p=np.array(f['geometry']['coordinates'][0]);own=f['properties']['id']=='6306_reference'
            ax.fill(p[:,0],p[:,1],color='#ebf2ef' if own else '#f0f0f0',alpha=.65,zorder=0)
            ax.plot(p[:,0],p[:,1],color='#55796b' if own else '#aeb7b2',lw=1.2 if own else .7,zorder=1)
        for layer,c in FAULT.items():
            lines=[r['xy'] for r in data['cad'] if r['layer']==layer]
            ax.add_collection(LineCollection(lines,colors=c,linewidths=.65,alpha=.72,zorder=2))
        for b in data['collars']:
            ax.scatter(b['local_u_m'],b['local_v_m'],marker='^',s=24,c='#59776a',zorder=4)
            ax.annotate(b['borehole_id'],(b['local_u_m'],b['local_v_m']),xytext=(3,4),textcoords='offset points',fontsize=7,color='#426455')
        pos=data['positions'].get(day)
        if pos:
            ax.plot([pos['face_u_m']]*2,[pos['v_min_m'],pos['v_max_m']],color='#c96920',lw=2.3,zorder=10)
            ax.annotate('工作面',(pos['face_u_m'],pos['v_max_m']),xytext=(5,9),textcoords='offset points',fontsize=7.5,color='#ab591c',zorder=11,bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
    elif view in ('XZ','YZ','TZ'):
        draw_layers(ax,data,view)
        pos=data['positions'].get(day)
        if pos and view=='XZ':
            ax.axvline(pos['face_u_m'],color='#c96920',ls='--',lw=1.8,zorder=6)
            z=coal_top(data,pos['face_u_m'],(pos['v_min_m']+pos['v_max_m'])/2)
            ax.scatter([pos['face_u_m']],[z-data['geology']['meta']['coal_thickness_m']/2],s=32,c='#c96920',marker='s',zorder=9)
        if view=='YZ' and pos:
            z=coal_top(data,pos['face_u_m'],(pos['v_min_m']+pos['v_max_m'])/2)
            ax.plot([pos['v_min_m'],pos['v_max_m']],[coal_top(data,pos['face_u_m'],y) for y in [pos['v_min_m'],pos['v_max_m']]],color='#c96920',lw=1.8,zorder=6)
    elif view in ('TX','TY'):
        k=0 if v=='X' else 1;lo,hi=fp[:,k].min(),fp[:,k].max()
        ax.axhspan(lo,hi,color='#d8e6df',alpha=.33,zorder=0)
        pos=data['positions'].get(day)
        if pos and v=='X':ax.axhline(pos['face_u_m'],color='#c96920',lw=1.8,ls='--')
        if pos and v=='Y':ax.axhspan(pos['v_min_m'],pos['v_max_m'],color='#d69657',alpha=.18,zorder=1)

def coal_top(data,x=0,y=0):
    m=data['geology']['meta']
    if m['mode']=='horizontal':return m['reference_coal_top_z_m']
    a,b,c=m['plane_coefficients_ax_by_c'];return a*x+b*y+c

def draw_layers(ax,data,view):
    geo=data['geology'];palette=np.array([to_rgb(c) for c in COLORS]);m=geo['meta']
    ax.axhspan(*data['bounds']['Z'],facecolor=COLORS[0],alpha=.5,lw=0,zorder=0)
    if m['mode']=='horizontal':
        ref=m['reference_coal_top_z_m']
        for layer in geo['layers']:
            lo,hi=ref+layer['bottom_rel_m'],ref+layer['top_rel_m']
            c=int(np.argmax(layer['fractions']));color=COLORS[c]
            ax.axhspan(lo,hi,facecolor=color,alpha=.78 if c==1 else .60,lw=0,zorder=1)
        # 细煤层按真实厚度显示；顶板参照线避免打印后亚像素煤层消失。
        ax.axhline(ref,c='#414852',lw=.65,zorder=2)
    else:
        h,v=VIEWS[view];f=np.array(geo['projections'][view]);rgb=palette[np.argmax(f,axis=-1)]
        ax.imshow(rgb,origin='lower',extent=[data['edges'][h][0],data['edges'][h][-1],data['edges'][v][0],data['edges'][v][-1]],aspect='auto',alpha=.72,interpolation='nearest',zorder=0)


def production_note(data,day):
    r=data['production'].get(day);p=data['positions'].get(day)
    a=f"{r['advance_m']:.2f} m" if r and r['advance_m'] is not None else '缺失/待核对'
    c=f"{r['cumulative_m']:.2f} m" if r and r['cumulative_m'] is not None else '缺失/待核对'
    pos=f"标定工作面 X={p['face_u_m']:.2f} m" if p else '工作面位置缺失'
    if p and p.get('chainage_status')=='interpolated_retrospective':pos+='（短缺口插值）'
    return f"当日回顾：进尺 {a}  |  累计 {c}  |  {pos}"

def render_six(data,day,out,overlay=False,dpi=220,pdf=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    points=np.array(data['events'].get(day,[]),float).reshape(-1,6)
    fig,axes=plt.subplots(2,3,figsize=(15.8,9.8))
    fig.subplots_adjust(left=.065,right=.94,top=.84,bottom=.255,wspace=.31,hspace=.47)
    fig.patch.set_facecolor('white')
    titles={'XY':'平面位置','XZ':'纵向高程投影','YZ':'横向高程投影','TX':'时间—纵向位置','TY':'时间—横向位置','TZ':'时间—高程'}
    for i,(view,(h,v)) in enumerate(VIEWS.items()):
        ax=axes.flat[i];ax.set_facecolor('#fcfdfd')
        if overlay:add_context(ax,data,view,day)
        if len(points):
            ok=points[:,5].astype(bool)
            ax.scatter(points[ok,DIM[h]],points[ok,DIM[v]],s=17,c='#176f9b',edgecolors='white',linewidths=.3,zorder=8,alpha=.88)
            if (~ok).any():ax.scatter(points[~ok,DIM[h]],points[~ok,DIM[v]],s=36,marker='x',c='#c55048',lw=1.3,zorder=9)
        else:ax.text(.5,.5,'当日目录无事件记录',transform=ax.transAxes,ha='center',color='#80919a')
        ax.set_xlim(data['bounds'][h]);ax.set_ylim(data['bounds'][v])
        if h=='T':ax.set_xticks([0,6,12,18,24])
        ax.set_xlabel(AX[h]);ax.set_ylabel(AX[v]);ax.tick_params(labelsize=8)
        ax.grid(color='#dfe6ea',lw=.5,alpha=.65);ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_color('#ccd7de')
        ax.set_title(f'({chr(97+i)})  {view}   {titles[view]}',loc='left',fontsize=10.5,pad=18 if overlay and view in ('XZ','YZ') else 10,color='#163b4a')
    kind='微震与工程资料叠加' if overlay else '纯微震原始点投影'
    fig.text(.065,.951,'6306  |  每日六视图',fontsize=21,fontweight='bold',color='#173e50')
    fig.text(.065,.909,f'{day}    {kind}    目录事件 {len(points)} 次',fontsize=12,color='#536b76')
    fig.text(.94,.95,'真实标签示意',ha='right',fontsize=12,color='#176f9b',bbox=dict(boxstyle='round,pad=.45',facecolor='#e9f3f8',edgecolor='none'))
    handles=[Line2D([],[],marker='o',ls='',ms=5,c='#176f9b',label='真实事件：不按能量加权')]
    if overlay:
        handles += [Line2D([],[],c='#55796b',lw=1.5,label='工作面参照边界'),Line2D([],[],c='#ba5660',lw=1,label='断层图元'),Line2D([],[],marker='^',ls='',c='#59776a',label='钻孔投影')]
        handles += [Line2D([],[],c='#c96920',lw=1.8,ls='--',label='标定采动位置')]
        handles += [Patch(color=COLORS[i],label=s) for i,s in enumerate(CLASS_NAMES)]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.065,.14),ncol=5 if overlay else 1,frameon=False,fontsize=8)
    if overlay:
        notes=[production_note(data,day),
               'XZ/YZ/TZ：7孔煤层对齐后的等效层序，层色取比例最多的类别；软硬为岩性代理，数值保留各类比例，Z基准待核实。',
               '橙色：CAD月线与累计进尺标定的采动参照；XZ竖线仅标出X位置，方点在煤层处。TX为日级位置，TZ地层为静态参照。']
    else:notes=['同一天、同一批事件直接投影；T 为北京时间 0—24 h，点大小固定。',
                '点重合不等于同一三维位置；坐标外框跨日固定，空白日仅表示目录无记录，监测完整性待核实。',
                '这是标签和理想输出的效果示意，不含模型训练或预测成绩。']
    for j,n in enumerate(notes):fig.text(.065,.108-j*.025,n,fontsize=8,color='#617580')
    name=f'{day}_'+('context' if overlay else 'pure')
    fig.savefig(out/f'{name}.png',dpi=dpi,facecolor='white')
    if pdf:fig.savefig(out/f'{name}.pdf',facecolor='white')
    plt.close(fig)

def render_materials(data,out,dpi=220):
    out=Path(out);fig,(ax,bx)=plt.subplots(2,1,figsize=(13.8,9.8),gridspec_kw={'height_ratios':[1.65,1]})
    fig.subplots_adjust(top=.86,bottom=.12,left=.08,right=.94,hspace=.33)
    add_context(ax,data,'XY','')
    lines=[r['xy'] for r in data['cad'] if r['layer'] in ('工作面回采记录','回采记录') and 0<=np.mean(np.array(r['xy'])[:,0])<=1500 and 0<=np.mean(np.array(r['xy'])[:,1])<=265]
    ax.add_collection(LineCollection(lines,colors='#bb9657',linewidths=.65,alpha=.75))
    for r in data['mining_labels']:
        if r['layer']=='工作面回采年度':ax.text(r['local_u_m'],r['local_v_m'],r['text'],fontsize=9,color='#9d721f',ha='center',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
    ax.set(xlim=(-150,1650),ylim=(-150,600),xlabel='工作面局部 X / m',ylabel='工作面局部 Y / m')
    ax.set_title('(a) 工程图：断层、孔位、年度回采注记和记录线',loc='left',fontsize=11)
    rows=list(data['production'].values());import pandas as pd
    df=pd.DataFrame(rows);d=pd.to_datetime(df.source_day)
    bx.plot(d,df.cumulative_m,color='#1c7498',lw=1.6,label='累计进尺（m）');bx.set_ylabel('累计进尺 / m',color='#1c7498')
    pp=pd.DataFrame(data['positions'].values());bx.plot(pd.to_datetime(pp.source_day),pp.face_u_m,color='#c96920',lw=1,ls='--',label='标定工作面X（m）');bx.legend(loc='upper left',frameon=False,fontsize=8)
    right=bx.twinx();right.bar(d,df.advance_m,width=1,color='#bf9d5b',alpha=.5,label='每日进尺（m）');right.set_ylabel('每日进尺 / m',color='#9c7b3b')
    bx.set_title('(b) 生产日报与CAD标定：工作面位置随累计进尺推进',loc='left',fontsize=11);bx.grid(alpha=.2)
    for a in (ax,bx):
        for sp in a.spines.values():sp.set_color('#ccd7de')
    fig.text(.08,.949,'6306  |  采动与地质资料整理',fontsize=20,fontweight='bold',color='#173e50')
    fig.text(.08,.909,'平面CAD、8孔层柱、生产日报分开保留来源，再在统一坐标中展示。',fontsize=11,color='#617580')
    fig.text(.08,.055,'月度CAD线按推进月份配对；累计进尺经平移标定为X。配对残差为内部一致性检查，不是测量精度（详见标定表）。',fontsize=8.3,color='#617580')
    fig.savefig(out/'materials_overview.png',dpi=dpi);fig.savefig(out/'materials_overview.pdf');plt.close(fig)

def render_layers(data,out,dpi=220):
    out=Path(out);g=data['geology'];m=g['meta'];ref=m['reference_coal_top_z_m']
    fig,axs=plt.subplots(1,3,figsize=(14,8.2),gridspec_kw={'width_ratios':[1.4,1.4,1]})
    fig.subplots_adjust(left=.07,right=.95,top=.82,bottom=.23,wspace=.28)
    for ax,view in zip(axs[:2],['XZ','YZ']):
        draw_layers(ax,data,view);h,_=VIEWS[view];ax.set_xlim(data['bounds'][h]);ax.set_ylim(-850,-500)
        ax.set_xlabel(AX[h]);ax.set_title(view+'  等效层序放大',loc='left',fontsize=12)
        ax.grid(alpha=.2);ax.set_ylabel('条件高程 Z / m')
    f=np.array(g['projections']['TZ'])[:,0,:];z=np.array(data['edges']['Z']);left=np.zeros(len(f))
    for i in range(4):axs[2].barh((z[:-1]+z[1:])/2,f[:,i],left=left,height=np.diff(z),color=COLORS[i],edgecolor='white',linewidth=.35);left+=f[:,i]
    axs[2].set(xlim=(0,1),ylim=(-850,-500),xlabel='格内厚度比例',title='50 m 标签网格对应的地质分数')
    fig.text(.07,.94,'6306  |  粗化等效地层',fontsize=22,fontweight='bold',color='#173e50')
    layer_geometry = '水平层界' if m['mode'] == 'horizontal' else '单平面近似'
    layer_caption = (
        f'7孔煤层对齐 · 3上煤顶板参照 {ref:.2f} m · '
        f'中位煤厚 {m["coal_thickness_m"]:.2f} m · {layer_geometry}'
    )
    fig.text(.07,.887,layer_caption,fontsize=11,color='#617580')
    fig.legend(handles=[Patch(color=COLORS[i],label=n) for i,n in enumerate(CLASS_NAMES)],loc='lower left',bbox_to_anchor=(.07,.13),ncol=4,frameon=False)
    fig.text(.07,.095,'左侧以占比最多的类别着色（含未知）；右侧保留全部厚度比例。薄煤层不因50 m网格而被舍弃。',fontsize=9,color='#617580')
    fig.text(.07,.06,'这是由钻孔构造的等效先验；不代表完整三维实测层面。软硬为岩性代理，未知包括缺芯、混合层和孔底外范围。',fontsize=9,color='#617580')
    fig.savefig(out/'coarse_layers.png',dpi=dpi);fig.savefig(out/'coarse_layers.pdf');plt.close(fig)
