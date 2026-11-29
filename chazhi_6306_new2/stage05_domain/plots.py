import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon,Rectangle
from matplotlib import font_manager

def setup():
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','SimHei'] if f in available),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})

def draw_background(ax,inp):
    rows=[json.loads(l) for l in (inp/'registered_geometry.jsonl').open()]
    for layers,color,lw,alpha in [(['煤巷','岩巷'],'#718096',.5,.65),(['煤层露头线'],'#9ba779',.4,.5),(['断层','物探断层','精细解释断层'],'#bc9292',.3,.35)]:
        lines=[]
        for r in rows:
            if r['layer'] not in layers:continue
            a=np.asarray(r['face_local_uv_m'])
            if len(a)>1 and a[:,0].max()>-350 and a[:,0].min()<1900 and a[:,1].max()>-550 and a[:,1].min()<860:lines.append(a)
        ax.add_collection(LineCollection(lines,colors=color,linewidths=lw,alpha=alpha,zorder=1))

def draw_all(inp,out,refs,e,domain,vertical):
    setup();high=e[e.high_energy];ordinary=e[~e.high_energy]
    colors={'6306_reference':'#007f86','6305_mined_reference':'#cf8c23','6304_mined_envelope':'#71849e'}
    names={'6306_reference':'6306 巷道围限参照区','6305_mined_reference':'6305 已采范围参照区','6304_mined_envelope':'6304 已采外包络'}
    fig,ax=plt.subplots(figsize=(13.5,9.6));fig.subplots_adjust(left=.07,right=.98,top=.87,bottom=.23)
    draw_background(ax,inp)
    for name,p in refs.items():
        ax.add_patch(Polygon(p,facecolor=colors[name],edgecolor=colors[name],alpha=.10,lw=0,zorder=2))
        ax.plot(p[:,0],p[:,1],color=colors[name],lw=1.6,label=names[name],zorder=4)
    ax.scatter(ordinary.local_x_m,ordinary.local_y_m,s=4,c='#288b90',alpha=.09,edgecolors='none',rasterized=True,zorder=3)
    ax.scatter(high.local_x_m,high.local_y_m,s=36,c='#d94730',edgecolors='white',lw=.65,label=r'高能事件 $E\geq10^5\,J$（全目录诊断）',zorder=6)
    lo=np.array(domain['min_xyz_m']);hi=np.array(domain['max_xyz_m'])
    ax.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],fill=False,ec='#303f8f',lw=2.1,ls='--',label='固定观测域：只用2022年前事件定边界',zorder=5))
    # 东端人为闭合，单独虚线突出其证据等级。
    ax.plot([1465.34,1464.69],[2.257,263.2],ls='--',lw=2.5,c='#8b577d',zorder=7)
    for x,y,t in [(480,115,'6306'),(570,395,'6305：图载2018年停采'),(620,665,'6304：图载2016年停采'),(560,-240,'南侧外围 · 含6307巷道附近')]:
        ax.text(x,y,t,ha='center',va='center',fontsize=11,bbox={'fc':'white','ec':'none','alpha':.85,'pad':3},zorder=7)
    ax.annotate('东端为参照闭合线\n实际停采线待核',(1465,133),(1640,60),fontsize=9,ha='center',arrowprops={'arrowstyle':'-','color':'#8b577d'},bbox={'fc':'white','ec':'none','alpha':.9},zorder=8)
    ax.set(xlim=(-370,1900),ylim=(-560,870),xlabel='工作面轴向 u / m',ylabel='横向 v / m')
    ax.set_aspect('equal');ax.grid(alpha=.13)
    fig.suptitle('6306及邻近区域：研究域与工程位置核查',x=.07,ha='left',y=.97,fontsize=20,fontweight='bold')
    fig.text(.07,.92,'观测外框保持不变；工作面参照区用于解释位置，不据此裁掉外围震源。',fontsize=12,color='#405060')
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.07,.075),ncol=2,frameon=False,fontsize=9)
    fig.text(.07,.025,'原图：东滩煤矿2024年4月采掘工程平面图。工程轮廓为回顾性CAD参照，非现场测量认证边界。\n微震全目录仅作诊断；平面投影所在区域不等于震源所属工作面。南侧尚未构造6307闭合轮廓。',fontsize=9,color='#586575')
    fig.savefig(out/'6306_domain_scope.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6.4),sharey=True);fig.subplots_adjust(left=.08,right=.97,bottom=.20,top=.78,wspace=.12)
    for ax,col,ix,label in zip(axes,['local_x_m','local_y_m'],[0,1],['工作面轴向 u / m','横向 v / m']):
        ax.scatter(ordinary[col],ordinary.z_m,s=3,c='#288b90',alpha=.055,edgecolors='none',rasterized=True)
        ax.scatter(high[col],high.z_m,s=29,c='#d94730',edgecolors='white',lw=.45,zorder=3)
        ax.add_patch(Rectangle((lo[ix],lo[2]),hi[ix]-lo[ix],hi[2]-lo[2],fill=False,ec='#303f8f',ls='--',lw=1.5))
        ax.set(xlabel=label,ylim=(-1090,-10));ax.grid(alpha=.15)
    axes[0].set_ylabel('原始微震目录 Z / m（高程基准尚未独立核实）')
    fig.suptitle('垂向核查：保留原始Z与完整事件范围',x=.08,ha='left',y=.95,fontsize=19,fontweight='bold')
    fig.text(.08,.85,'蓝框 Z：−1050～−50 m；红点：56次高能事件；青色：其余事件。',fontsize=11)
    fig.text(.08,.065,'不按钻孔覆盖范围截断微震，也不把开采水平当成煤层整体标高。\n剖面位置、高程基准与有效监测覆盖仍待核实；本图不判定某事件所处岩性。',fontsize=10,color='#586575')
    fig.savefig(out/'6306_domain_vertical.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6.4),sharex=True,sharey=True);fig.subplots_adjust(left=.07,right=.98,bottom=.17,top=.81,wspace=.08)
    for ax,(key,title) in zip(axes,[('history_before_2022','用于提出范围：2022年以前'),('later_from_2022','仅回查：2022年及以后')]):
        g=e[e.period==key];h=g[g.high_energy]
        for name,p in refs.items():ax.plot(p[:,0],p[:,1],color=colors[name],lw=1.1)
        ax.scatter(g.local_x_m,g.local_y_m,s=3,c='#288b90',alpha=.13,edgecolors='none',rasterized=True)
        ax.scatter(h.local_x_m,h.local_y_m,s=23,c='#d94730',edgecolors='white',lw=.45,zorder=3)
        ax.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],fill=False,ec='#303f8f',ls='--',lw=1.3))
        ax.set(title=f'{title}\n{len(g):,}条事件，{len(h)}次高能',xlim=(-350,1870),ylim=(-550,850),xlabel='u / m')
        ax.set_aspect('equal');ax.grid(alpha=.13)
    axes[0].set_ylabel('v / m')
    fig.suptitle('历史范围与后期诊断分开记录',x=.07,ha='left',y=.96,fontsize=19,fontweight='bold')
    fig.text(.07,.07,'两图使用同一个外框。2024版CAD轮廓仅用于回顾性工程位置解释；没有据后期事件重新选边界。',fontsize=10,color='#586575')
    fig.savefig(out/'6306_domain_history_check.png',dpi=170);plt.close(fig)
