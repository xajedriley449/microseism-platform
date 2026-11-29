from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Patch
from core import bin_profile


def setup():
    for p in [Path('/root/.local/share/fonts/CodexCJK.ttf'),Path('C:/Windows/Fonts/msyh.ttc')]:
        if p.exists():
            font_manager.fontManager.addfont(str(p));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(p)).get_name();break
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})


def draw(out,profiles,collars,anchors,metrics,feature,spec,cfg,events):
    setup();names=['补37','补30','O2-D7','6D3','170','6D1','补35','东30']
    colors=['#e0e3e6','#353846','#dba658','#508998','#9479a6'];labels=['未知','煤','砂岩','泥岩/粉砂岩','其他/互层']
    fig,ax=plt.subplots(figsize=(12.8,7.5),dpi=170);fig.subplots_adjust(left=.09,right=.96,top=.79,bottom=.22)
    fig.text(.075,.94,'粗化岩性：四类背景 + 未知，按50米厚度段汇总',fontsize=19,weight='bold',color='#203b4d')
    fig.text(.075,.88,'每个小矩形对应50米高程段；横向各色宽度表示该孔该段的厚度比例',fontsize=11,color='#5c6b76')
    ze=np.arange(-750,-349,50)
    for i,h in enumerate(names):
        f=bin_profile([r for r in profiles if r['borehole_id']==h],ze)
        for j,(bottom,top) in enumerate(zip(ze[:-1],ze[1:])):
            left=i-.36
            for code in [1,2,3,4,0]:
                width=.72*f[j,code]
                if width>0:ax.add_patch(Rectangle((left,bottom),width,50,facecolor=colors[code],edgecolor='white',lw=.6))
                left+=width
        a=next((a for a in anchors if a['borehole_id']==h),None)
        if a:ax.plot([i-.4,i+.4],[a['conditional_coal_top_z_m']]*2,color='#bd5449',lw=1.8)
    ax.set(xlim=(-.7,7.7),ylim=(-750,-350),xticks=range(8),xticklabels=names,ylabel='条件标高 / m（竖直孔近似）');ax.grid(axis='y',alpha=.14)
    fig.legend(handles=[Patch(color=colors[i],label=labels[i]) for i in [1,2,3,4,0]],ncol=5,loc='lower center',bbox_to_anchor=(.5,.115),frameon=False)
    fig.text(.075,.075,'薄煤层保留为比例，不要求网格中心恰好落在煤层内；红线为本次主栏的3上煤顶界。',fontsize=9.5,color='#5c6b76')
    fig.text(.075,.035,'6D3未钻达的层段保持未知；东30合入4条可追溯报告关联。比例不表示岩石强度或发生矿震的概率。',fontsize=9.5,color='#5c6b76')
    fig.savefig(out/'6306_coarse_columns.png');plt.close(fig)

    m=[m for m in metrics if m['subset']=='history_before_cutoff'];labs=['50×50×25 m','50×50×50 m','100×100×50 m'];xs=np.arange(3)
    fig,axs=plt.subplots(1,2,figsize=(12.8,6.6),dpi=170);fig.subplots_adjust(left=.08,right=.96,top=.76,bottom=.25,wspace=.33)
    fig.text(.075,.94,'先用50米立方网格，保留一个更粗的对照',fontsize=20,weight='bold',color='#203b4d')
    fig.text(.075,.875,'同一历史期草案范围；默认方案在查看后期目录诊断前指定，尚未比较预测精度',fontsize=11,color='#5c6b76')
    cs=['#aab8c6','#27898a','#c8a578']
    for ax in axs:ax.set_xticks(xs,labs);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axs[0].bar(xs,[v['voxel_count'] for v in m],color=cs,width=.58)
    for x,v in zip(xs,m):axs[0].text(x,v['voxel_count']+1400,f'{v["voxel_count"]:,}',ha='center',fontsize=12)
    axs[0].set_ylim(0,52000);axs[0].set_ylabel('体素数量');axs[0].set_title('张量空间大小',loc='left',fontsize=12)
    collision=[100*v['event_in_multi_event_fraction'] for v in m]
    axs[1].bar(xs,collision,color=cs,width=.58)
    for x,v in zip(xs,collision):axs[1].text(x,v+1.1,f'{v:.1f}%',ha='center',fontsize=12)
    axs[1].set_ylim(0,max(collision)*1.25+2);axs[1].set_ylabel('历史期事件比例 / %');axs[1].set_title('与其他事件同日同格的事件比例',loc='left',fontsize=12)
    fig.text(.075,.14,'50米立方：空间张量元素较25米纵向分层减少50%；实际训练显存和速度还取决于网络与时间窗。',fontsize=10,color='#385469')
    fig.text(.075,.085,'同格事件按能级分别保存计数、能量和与最大能量；比例越高表示空间聚合越多，不代表记录被删除。',fontsize=9.5,color='#5c6b76')
    fig.text(.075,.04,'范围仅由2022年前目录加缓冲生成，仍是工作草案；50米是计算尺度选择，不是已核实的震源定位精度。',fontsize=9.5,color='#5c6b76')
    fig.savefig(out/'6306_grid_comparison.png');plt.close(fig)

    # 相同高程段的近孔平均作为粗背景，展示未知和砂岩比例两者。
    x,y,z=feature['x_edges_m'],feature['y_edges_m'],feature['z_edges_m'];yc=(y[1:]+y[:-1])/2
    iy=int(np.argmin(abs(yc-150)));xz=feature['static_features'][:,:,iy,:]
    fig,axs=plt.subplots(2,1,figsize=(13,8),dpi=170,sharex=True);fig.subplots_adjust(left=.09,right=.9,top=.82,bottom=.16,hspace=.28)
    fig.text(.075,.94,'条件版粗地质背景：保留有资料部分，也保留空缺',fontsize=20,weight='bold',color='#203b4d')
    fig.text(.075,.89,f'局部 v={yc[iy]:.0f} m 剖面；50米网格，最近3孔同高程段加权，孔群凸包外为未知',fontsize=11,color='#5c6b76')
    for ax,data,title in [(axs[0],1-xz[4],'可赋类部分的比例'),(axs[1],xz[1],'砂岩比例代理')]:
        image=ax.pcolormesh(x,z,data,cmap='YlGnBu',vmin=0,vmax=1,shading='flat');fig.colorbar(image,ax=ax,pad=.02,label='比例')
        ax.plot((x[1:]+x[:-1])/2,feature['coal_top_conditional_z_m'][iy],color='#d15d4c',lw=1.7)
        ax.set_ylim(-800,-300);ax.set_ylabel('条件标高 / m');ax.set_title(title,loc='left',fontsize=11)
    axs[1].set_xlabel('局部 u / m')
    fig.text(.075,.08,'红线为7孔3上煤顶界的线性插值；与岩性分栏分别保存。无芯、未钻达和缺少岩性文字均保留未知比例。',fontsize=9.5,color='#5c6b76')
    fig.text(.075,.035,'显式假设：竖直孔、地质与微震Z数值同基准且偏移0m。尚未核实此假设，不能把本图视作真实三维地层。',fontsize=9.5,color='#5c6b76')
    fig.savefig(out/'6306_coarse_geology.png');plt.close(fig)
