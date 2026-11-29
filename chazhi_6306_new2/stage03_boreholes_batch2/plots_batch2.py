from pathlib import Path
import json
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from PIL import Image


def font_setup():
    for p in [Path('/root/.local/share/fonts/CodexCJK.ttf'),Path('C:/Windows/Fonts/msyh.ttc')]:
        if p.exists():
            font_manager.fontManager.addfont(str(p));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(p)).get_name();break
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})


def draw(inp,out,collars,rows,seams,coverage,diagnostic,events):
    font_setup();cmap={c['borehole_id']:c for c in collars};old={'补37','补30','170','东30'}
    coals={s['borehole_id'] for s in seams if s['preferred_for_coal3_review']}
    fig,ax=plt.subplots(figsize=(13.5,7.8),dpi=180);fig.subplots_adjust(left=.075,right=.97,top=.82,bottom=.23)
    fig.text(.075,.94,'八孔资料已定位：7孔记录3上煤，6D3补充上部覆岩',fontsize=19,weight='bold',color='#1a3648')
    fig.text(.075,.89,'采用新柱状图表头坐标；圆点为有3上煤记录的孔，方点为未记录3上煤的浅孔',fontsize=11,color='#5c6b76')
    ext=json.loads((inp/'background_extent.json').read_text(encoding='utf-8'))
    ax.imshow(Image.open(inp/'background.png'),extent=ext['extent_uv_m'],origin=ext['origin'],alpha=.48)
    ax.scatter(events.local_x_m,events.local_y_m,s=2,c='#7d9bb0',alpha=.11,zorder=2)
    hi=events[events.energy_j>=100000];ax.scatter(hi.local_x_m,hi.local_y_m,s=26,facecolors='none',edgecolors='#b3474d',linewidths=.8,zorder=3)
    for names,color,linestyle,label in [(old,'#bc8a46','--','原4孔布点凸包'),(coals,'#28808c','-','7个煤层候选控制孔凸包')]:
        xy=np.array([[c['local_u_m'],c['local_v_m']] for c in collars if c['borehole_id'] in names]);h=ConvexHull(xy);poly=xy[np.r_[h.vertices,h.vertices[0]]]
        ax.plot(poly[:,0],poly[:,1],color=color,ls=linestyle,lw=1.3,label=label,zorder=3)
    offsets={'补37':(-41,12),'补30':(-35,-28),'170':(10,10),'东30':(8,11),'O2-D7':(-12,20),'6D3':(13,-28),'6D1':(12,12),'补35':(12,10)}
    for hole,c in cmap.items():
        color='#8c6339' if hole in old else '#16777d';mark='s' if hole=='6D3' else 'o'
        u,v=c['local_u_m'],c['local_v_m'];ax.scatter([u],[v],s=70,c=color,marker=mark,edgecolors='white',linewidths=1,zorder=5)
        label=hole+'\n终孔502.08 m' if hole=='6D3' else hole
        ax.annotate(label,(u,v),xytext=offsets[hole],textcoords='offset points',fontsize=10,color=color,
                    bbox={'facecolor':'white','alpha':.94,'edgecolor':'none','pad':2},arrowprops={'arrowstyle':'-','color':color,'lw':.6},zorder=6)
    ax.set(xlim=(-220,1600),ylim=(-320,650),xlabel='工作面局部 u / m',ylabel='工作面局部 v / m');ax.set_aspect('equal');ax.grid(alpha=.13)
    handles,labels=ax.get_legend_handles_labels();handles += [Line2D([],[],marker='o',ls='',color='#b3474d',markerfacecolor='none',label='E≥100000 J事件')]
    ax.legend(handles=handles,loc='upper left',fontsize=9,framealpha=.95)
    a=next(r for r in diagnostic if r['control_group']=='previous_four' and r['catalog_subset']=='all_catalog_descriptive')
    b=next(r for r in diagnostic if r['control_group']=='seven_with_coal3' and r['catalog_subset']=='all_catalog_descriptive')
    fig.text(.075,.13,f'平面布点诊断：原4孔凸包内包含目录事件 {100*a["xy_event_inside_fraction"]:.1f}% → 7孔凸包 {100*b["xy_event_inside_fraction"]:.1f}% 。',fontsize=11,color='#27495c')
    fig.text(.075,.085,'凸包只显示孔位包围范围，不代表三维岩性覆盖、地质可信范围或预测精度；6D3未作为煤层控制孔加入。',fontsize=9.5,color='#5c6b76')
    fig.text(.075,.045,'全目录微震叠加仅用于资料核查。O2-D7表头孔口与采掘图圆心差1.45 m，原值分别保留；未核现场测量精度。',fontsize=9.5,color='#5c6b76')
    fig.savefig(out/'6306_eight_boreholes.png');plt.close(fig)

    order=['补37','补30','O2-D7','6D3','170','6D1','补35','东30']
    fig,ax=plt.subplots(figsize=(13.5,7.8),dpi=180);fig.subplots_adjust(left=.09,right=.96,top=.82,bottom=.25)
    fig.text(.075,.94,'平面孔位增加后，纵向岩性资料仍有空缺',fontsize=20,weight='bold',color='#1a3648')
    fig.text(.075,.89,'条件标高 = 孔口标高 - 孔深；本图只核查已有文字记录，尚未核孔斜和高程基准',fontsize=11,color='#5c6b76')
    for ix,hole in enumerate(order):
        c=cmap[hole];z=c['collar_elevation_m'];bottom=z-c['terminal_depth_m']
        ax.add_patch(Rectangle((ix-.25,max(-750,bottom)),.5,50-max(-750,bottom),facecolor='#e7e9eb',edgecolor='#a9b1b7',lw=.7,zorder=2))
        core=[r for r in rows if r['borehole_id']==hole and r['bank']=='drilling']
        for r in core:
            if r['lithology_state']!='direct_text' or not r['lithology_text'] or r['quality_status']!='consistent':continue
            top=z-r['top_from_bottom_minus_thickness_m'];base=z-r['bottom_depth_m']
            if top<-750 or base>-350:continue
            lo=max(-750,base);up=min(-350,top)
            ax.add_patch(Rectangle((ix-.25,lo),.5,up-lo,facecolor='#498a91',edgecolor='white',lw=.3,zorder=3))
        coal=next((s for s in seams if s['borehole_id']==hole and s['preferred_for_coal3_review']),None)
        if coal:
            ax.plot([ix-.30,ix+.30],[coal['top_z_vertical_assumption_m']]*2,color='#b65946',lw=2.5,zorder=5)
        if hole=='6D3':
            ax.annotate(f'终孔\n{bottom:.2f} m',xy=(ix,bottom),xytext=(ix+.36,bottom-21),fontsize=9,color='#8e6041',
                        arrowprops={'arrowstyle':'-','color':'#8e6041'})
            ax.text(ix,-640,'未钻达',rotation=90,ha='center',va='center',fontsize=10,color='#a0a6ab')
        if hole=='东30':ax.text(ix,-520,'测井分层已读\n岩性文字未填',ha='center',fontsize=8,color='#657580')
    ax.set(xlim=(-.6,7.7),ylim=(-750,-350),xticks=range(len(order)),xticklabels=order,ylabel='条件标高 / m（竖直孔近似）');ax.grid(axis='y',alpha=.2)
    legend=[Patch(facecolor='#498a91',label='钻探栏有岩性文字且层厚/深度自洽'),Patch(facecolor='#e7e9eb',edgecolor='#a9b1b7',label='无芯、未识别或待复核'),Line2D([],[],color='#b65946',lw=2.5,label='3上煤顶界（优先复核栏）')]
    fig.legend(handles=legend,ncol=3,loc='lower center',bbox_to_anchor=(.5,.13),frameon=False,fontsize=9)
    fig.text(.075,.085,'灰色不等于没有岩层或没有其他资料。O2-D7测井柱状图有分层和图案，尚未将图案自动解释为岩性。',fontsize=9.5,color='#5c6b76')
    fig.text(.075,.045,'绿色仅表示该孔该段有可读岩性文字，不能自动外推到孔间；东30报告中的4条岩性关联仍单独保存。',fontsize=9.5,color='#5c6b76')
    fig.savefig(out/'6306_borehole_vertical_coverage.png');plt.close(fig)
