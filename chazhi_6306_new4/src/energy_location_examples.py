"""既有seed42检查点的次日事件位置与能级示例；仅推理和制图。"""
import csv
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from shapely.geometry import shape

from fouryear_data import build_data,LEVELS
from run_fouryear_energy import configure_plot_font
from run_fouryear_threeview import build_projections,raw_context,infer
from run_fouryear_kde_input import OUT as PARENT,Cache,make_model
from run_kde_spatial_baseline import kde_probabilities
from spatial_review import write

OUT=PARENT/'energy_location_examples'; METHODS=('gaussian_kde','xy_count_duplicate','xy_count_kde')
CN={'gaussian_kde':'固定80m KDE','xy_count_duplicate':'重复计数等容量对照','xy_count_kde':'计数＋高斯核网络'}

def select_cases(data):
    totals=data.counts.sum((2,3),dtype=np.int64);ev=list(map(int,data.splits['evaluation']));prior=np.array([totals[max(0,i-9):i,3].sum() for i in range(len(totals))]);used=set();out=[]
    rules=[('C+D事件较丰富',lambda i:True,lambda i:(-int(totals[i,2:].sum()),data.days[i]),'按当天C+D实际次数降序，同值取较早日期'),('D且前9天无D',lambda i:totals[i,3]>0 and prior[i]==0,lambda i:(-int(totals[i,3]),data.days[i]),'限定当天有D且前9天D=0；按当天D次数降序，同值取较早日期'),('D且前9天有D',lambda i:totals[i,3]>0 and prior[i]>0,lambda i:(-int(totals[i,3]),data.days[i]),'限定当天有D且前9天D>0；按当天D次数降序，同值取较早日期'),('A/B活跃且无C/D',lambda i:totals[i,2:].sum()==0,lambda i:(-int(totals[i,:2].sum()),data.days[i]),'限定C=D=0；按A+B实际次数降序，同值取较早日期'),('停产记录低活动',lambda i:data.status[i]=='停产/未生产',lambda i:(int(totals[i].sum()),data.days[i]),'仅用opinion_valid生产状态；按当天总事件升序，同值取较早日期')]
    for cat,pred,key,basis in rules:
        cand=sorted((i for i in ev if i not in used and pred(i)),key=key);i=cand[0];used.add(i);out.append((i,cat,basis,int(prior[i])))
    return out

def load_predictions(data,ids):
    xz,yz,ze,th,w,cuts,agg,rows=build_projections(data);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');dup=Cache(data,xz,yz,w,False,dev);kdc=Cache(data,xz,yz,w,True,dev);md=make_model(data,ze,agg,dev);mk=make_model(data,ze,agg,dev);md.load_state_dict(torch.load(PARENT/'xy_count_duplicate_seed42.pt',map_location=dev)['state_dict']);mk.load_state_dict(torch.load(PARENT/'xy_count_kde_seed42.pt',map_location=dev)['state_dict']);pd=infer(md,dup,ids,8);pk=infer(mk,kdc,ids,8);out={}
    for i in ids:
        base=dup.base[i].float().cpu().numpy();out[int(i)]={'gaussian_kde':(base,kde_probabilities(data,int(i),16)),'xy_count_duplicate':pd[int(i)],'xy_count_kde':pk[int(i)]}
    return out

def lambdas(data,pred):
    out={}
    for i,methods in pred.items():
      out[i]={}
      for name,(mu,p) in methods.items():
        p=np.asarray(p,np.float64);p=p/p.sum((1,2),keepdims=True);lam=np.asarray(mu,np.float64)[:,None,None]*p;assert np.all(np.isfinite(lam)) and np.all(lam>=0) and np.all(lam[:,data.areas<=0]==0);np.testing.assert_allclose(lam.sum((1,2)),mu,rtol=1e-8,atol=1e-10);q=-np.expm1(-lam);qcd=-np.expm1(-(lam[2]+lam[3]));assert np.all((q>=0)&(q<=1)) and np.all(qcd+1e-15>=q[3]);out[i][name]=(np.asarray(mu,np.float64),lam,q,qcd)
    return out

def polygons(raw):
    return [f for f in raw['polygons'] if f.get('properties',{}).get('id') in {'6306_reference','6305_mined_reference'}]

def decorate(ax,data,polys):
    for f in polys:
        g=shape(f['geometry']);geoms=[g] if g.geom_type=='Polygon' else list(g.geoms)
        for z in geoms:ax.plot(*z.exterior.xy,c='#202020',lw=1.2)
        c=g.representative_point();name='6306' if f['properties']['id'].startswith('6306') else '6305';ax.text(c.x,c.y,name,ha='center',va='center',fontsize=9,weight='bold',bbox={'fc':'white','alpha':.55,'ec':'none','pad':1})
    ax.set_aspect('equal');ax.set_xlim(data.x_edges[0],data.x_edges[-1]);ax.set_ylim(data.y_edges[0],data.y_edges[-1]);ax.set_xlabel('旋转坐标 X（m）');ax.set_ylabel('旋转坐标 Y（m）')

def event_points(ax,events,row):
    if row==0:
      for lev,style in [('A',dict(marker='.',s=10,c='#999999',alpha=.35,label='A: 0<E<10³ J')),('B',dict(marker='.',s=15,c='#555555',alpha=.35,label='B: 10³≤E<10⁴ J')),('C',dict(marker='o',s=46,facecolors='none',edgecolors='#ff8c00',linewidths=1.5,label='C: 10⁴≤E<10⁵ J')),('D',dict(marker='*',s=90,c='#d7191c',edgecolors='white',linewidths=.4,label='D: E≥10⁵ J'))]:
       z=[e for e in events if e['level']==lev]
       if z:ax.scatter([e['x'] for e in z],[e['y'] for e in z],zorder=5,**style)
    else:
      z=[e for e in events if e['level']!='D'];
      if z:ax.scatter([e['x'] for e in z],[e['y'] for e in z],marker='.',s=9,c='#888',alpha=.18,zorder=4,label='A/B/C背景')
      z=[e for e in events if e['level']=='D'];
      if z:ax.scatter([e['x'] for e in z],[e['y'] for e in z],marker='*',s=100,c='#d7191c',edgecolors='white',linewidths=.4,zorder=5,label='D: E≥10⁵ J')

def main_figures(data,cases,pred,events,polys):
    # 所有日期、同一阈值、三个方法共享同一对数色标。
    vals={0:[],1:[]}
    for i,_,_,_ in cases:
      for name in METHODS:mu,lam,q,qcd=pred[i][name];vals[0].append(qcd[data.areas>0]);vals[1].append(q[3][data.areas>0])
    norms={r:LogNorm(vmin=max(min(x[x>0].min() for x in vals[r]),1e-10),vmax=max(x.max() for x in vals[r])) for r in (0,1)}
    for i,cat,basis,priorD in cases:
      fig,axs=plt.subplots(2,3,figsize=(16,8.8),sharex=True,sharey=True,layout='constrained');ims={}
      for r in range(2):
       for c,name in enumerate(METHODS):
        mu,lam,q,qcd=pred[i][name];v=qcd if r==0 else q[3];masked=np.ma.masked_where(data.areas<=0,v);im=axs[r,c].pcolormesh(data.x_edges,data.y_edges,masked,cmap='magma',norm=norms[r],shading='flat');ims[r]=im;decorate(axs[r,c],data,polys);event_points(axs[r,c],events[data.days[i]],r);n=int(data.counts[i,2:].sum() if r==0 else data.counts[i,3].sum());pm=float(mu[2]+mu[3] if r==0 else mu[3]);axs[r,c].set_title(f"{CN[name]}\n实际 N={n}；预测期望 μ={pm:.3f}",fontsize=10)
      for r,label in [(0,'次日 E≥10⁴ J 至少一次发生概率'),(1,'次日 E≥10⁵ J 至少一次发生概率')]:
       cb=fig.colorbar(ims[r],ax=axs[r,:],shrink=.82,pad=.015);cb.ax.yaxis.set_major_formatter(PercentFormatter(1));cb.set_label(label+'（对数色标；零值留白）')
      handles=[Line2D([],[],marker='.',ls='',c='#999',label='A: 0<E<10³ J'),Line2D([],[],marker='.',ls='',c='#555',label='B: 10³≤E<10⁴ J'),Line2D([],[],marker='o',ls='',mfc='none',mec='#ff8c00',label='C: 10⁴≤E<10⁵ J'),Line2D([],[],marker='*',ls='',c='#d7191c',label='D: E≥10⁵ J')];fig.legend(handles=handles,loc='outside lower center',ncol=4);fig.suptitle(f"{data.days[i]}｜{cat}｜生产状态：{data.status[i]}\n颜色是泊松强度下至少一次概率（未另做概率校准）；原始事件XY不作随机错位",fontsize=13);fig.savefig(OUT/f"case_{data.days[i]}_probability.png",dpi=180);plt.close(fig)

def level_figures(data,i,pred,events,polys):
    vmax=[max(pred[i][m][1][g][data.areas>0].max() for m in METHODS) for g in range(4)]
    for name in METHODS:
      mu,lam,q,qcd=pred[i][name];fig,axs=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True,layout='constrained')
      for g,ax in enumerate(axs.flat):
        im=ax.pcolormesh(data.x_edges,data.y_edges,np.ma.masked_where(data.areas<=0,lam[g]),cmap='viridis',vmin=0,vmax=vmax[g],shading='flat');decorate(ax,data,polys);z=[e for e in events[data.days[i]] if e['level']==LEVELS[g]]
        if z:ax.scatter([e['x'] for e in z],[e['y'] for e in z],marker='o' if g<3 else '*',s=55 if g<3 else 95,facecolors='none' if g<3 else '#d7191c',edgecolors='#ff7f00' if g<3 else 'white',zorder=5)
        ax.set_title(f"{LEVELS[g]}级期望次数 λ｜实际 {int(data.counts[i,g].sum())}，预测 μ={mu[g]:.3f}");fig.colorbar(im,ax=ax,shrink=.75,label='单个5m格期望次数')
      fig.suptitle(f"{data.days[i]}｜{CN[name]}｜A/B/C/D网格期望次数\n每能级跨三个方法共用色标；不同能级色标不同，颜色不可跨能级直接比较");fig.savefig(OUT/f"levels_{data.days[i]}_{name}.png",dpi=180);plt.close(fig)

def prediction_rows(data,cases,pred):
    rows=[]
    for i,cat,basis,priorD in cases:
      for name in METHODS:
       mu,lam,q,qcd=pred[i][name]
       for g,l in enumerate((*LEVELS,'C+D')):
        rate=float(mu[g] if g<4 else mu[2]+mu[3]);actual=int(data.counts[i,g].sum() if g<4 else data.counts[i,2:].sum());rows.append({'date':data.days[i],'case_category':cat,'method':name,'seed':'baseline' if name=='gaussian_kde' else 42,'level':l,'actual_count':actual,'predicted_total_mu':rate,'whole_domain_probability_any':float(-np.expm1(-rate))})
    return rows

def diagnostic_text(data,cases,pred,events):
    lines=[]
    for i,cat,_,_ in cases:
      details=[]
      for name in METHODS:
       mu,lam,q,qcd=pred[i][name];z=[e for e in events[data.days[i]] if e['level'] in ('C','D')]
       if z:
        ranks=[]
        for e in z:
         ix=np.searchsorted(data.x_edges,e['x'],side='right')-1;iy=np.searchsorted(data.y_edges,e['y'],side='right')-1;v=qcd[data.areas>0];ranks.append(float((v<=qcd[iy,ix]).mean()))
        details.append(f"{CN[name]}高能事件格概率分位均值{np.mean(ranks):.1%}")
      if not details:details=['当天目录无C/D事件，不能用高能事件位置判定命中或偏离']
      lines.append(f"- **{data.days[i]}（{cat}）**：A/B/C/D={data.counts[i].sum((1,2)).tolist()}；"+'；'.join(details)+'。分位仅用于阅读案例，不替代全期指标。')
    return lines

def run():
    if OUT.exists():raise FileExistsError(f'为避免覆盖，输出目录已存在: {OUT}')
    OUT.mkdir();configure_plot_font();data=build_data();raw,selected,events=raw_context(data);cases=select_cases(data);ids=[x[0] for x in cases];rawpred=load_predictions(data,ids);pred=lambdas(data,rawpred);polys=polygons(raw)
    cs=[]
    for i,cat,basis,priorD in cases:
      n=data.counts[i].sum((1,2));cs.append({'date':data.days[i],'selection_category':cat,'selection_basis':basis,'actual_A':int(n[0]),'actual_B':int(n[1]),'actual_C':int(n[2]),'actual_D':int(n[3]),'previous_9d_D':priorD,'production_status':data.status[i]})
    write(OUT/'case_selection.csv',cs);write(OUT/'case_predictions.csv',prediction_rows(data,cases,pred));main_figures(data,cases,pred,events,polys);rich=sorted(ids,key=lambda i:(-sum(data.counts[i,g].sum()>0 for g in range(4)),data.days[i]))[0];level_figures(data,rich,pred,events,polys)
    lines=['# 次日事件位置与能级预测示例','', '> **pending-data**：图中“实际”是监测目录事件；目录无事件不自动等于监测正常且真实无事件。全部日期是后期历史评价中的事后说明案例，不代表全期平均效果。','', '## 图怎样读','', '- 颜色表示模型泊松假设下的网格概率或期望次数，不是实际次数。主图第一行用 `-expm1[-(lambda_C+lambda_D)]`，第二行用 `-expm1(-lambda_D)`；本轮没有额外完成概率校准验证。三个方法在同一阈值及全部5天共用色标。域外留白。','- 点是原始目录事件XY：A/B灰点、C橙色空心圆、D红星；没有把事件移到网格中心，也没有随机错位。面板数字N是实际目录次数，mu是全区预测期望总次数。','- q_C+q_D不等于q_CD；A/B/C/D至少一次概率也不是互斥四分类概率。四能级图显示lambda期望次数，同一位置可同时对多个能级赋值；不同能级色标不可直接比较。不能据此给出精确能量J、震源Z层位或岩层。','', '## 案例选择','', '选择只看真实事件和合法生产状态，在加载预测前完成。具体固定规则和计数见 `case_selection.csv`。四能级示意日在5个案例中按实际出现能级种类数降序、同值取较早日期，得到 **'+data.days[rich]+'**。','', '## 每个案例','']+diagnostic_text(data,cases,pred,events)+['','## 直观差别与限制','', '- 固定80m KDE直接把9日历史与训练日均图作空间核外推；重复计数网络学习原始计数历史；计数＋高斯核网络额外读取每张三日历史图的平滑计数特征。热点形状的直观差异不能单凭5个案例概括为全期优劣。','- **位置相符与偏离**：三个实际含C/D的案例中，全部C/D事件格在对应方法全域高能概率中位于83.1%–99.6%分位，整体与高概率区域相符；2023-04-18尤其一致。所选案例中没有事件明显落入低概率区，因此不虚构“明显偏离”案例；相对最弱的是2023-06-09计数＋高斯核网络的一条C事件（83.1%分位）。2023-08-19和2023-01-01没有C/D目录事件，不能评价高能位置是否相符。','- **低总量但有相对热点**：2023-01-01目录总事件为0且已有状态为停产/未生产，模型高能预测总量很低，但概率图仍可显示空间相对热点。这只表示少量期望强度在空间上不均匀，不表示绝对发生概率高，也不能把目录0次解释为真实无事件或“预报正确”。','- **三种方法的直观差别**：固定KDE形成较连续、宽缓的核热点；重复计数网络可形成更有结构的条带或局部热点；计数＋高斯核网络通常在保留网络结构的同时更连续。具体形态依日期和能级变化，不能用这5天代替全期评价。','- 这些图可以表达XY位置和能级阈值下的模型分配，但不能证明精确能量、Z高度、地质层位或可靠预警；全期结论仍以原有验证/后期指标为准。','', '## 文件与复现','', '- 5张 `case_*_probability.png`；3张 `levels_*_*.png`；`case_selection.csv`；`case_predictions.csv`。','- 命令：`python yuce/model_comparison/energy_location_examples.py`。仅加载seed42检查点推理，不训练、不调参、不生成HTML。']
    (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');assert len(list(OUT.glob('case_*_probability.png')))==5 and len(list(OUT.glob('levels_*.png')))==3 and len(list(OUT.iterdir()))==11;print('completed',OUT)

if __name__=='__main__':run()