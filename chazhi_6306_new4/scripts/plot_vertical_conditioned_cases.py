"""冻结P_XZ/P_YZ四日期与170号孔层序代理的静态叠加审阅。"""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import run_vertical_mining_ablation as r
from vertical_projection_baseline import history_frames,history_reference,hard_area_prefix,point_to_selected_rectangles
from vertical_mining_ablation import load_borehole170_layers,z_w1_center
OUT=ROOT/'results/vertical_mining_ablation_v1/conditioned_case_review';DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def write(p,rows):
 rows=list(rows);f=p.open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,list(dict.fromkeys(k for x in rows for k in x)));w.writeheader();w.writerows(rows);f.close()
def metric(d,i,p,name,seed):
 t=d.counts[i,2:4].sum(0,dtype=np.int64);ev=[e for e in d.events[i] if e['level_index']>=2];n=int(t.sum());tiny=np.finfo(float).tiny;m5,_=hard_area_prefix(p,d.cell_areas,.05);m10,_=hard_area_prefix(p,d.cell_areas,.10)
 return {'view':d.view,'date':d.days[i],'method':name,'seed':seed,'events':n,'hits5':sum(m5[e['z_index'],e['horizontal_index']] for e in ev),'hits10':sum(m10[e['z_index'],e['horizontal_index']] for e in ev),'nll':float(-(t*np.log(np.maximum(p,tiny))).sum()/n) if n else 'NA','distance5_m':float(np.mean([point_to_selected_rectangles(e['horizontal_m'],e['z_m'],m5,d.horizontal_edges,d.z_edges) for e in ev])) if n else 'NA','z_w1_center_m':z_w1_center(p.sum(1),t.sum(1),d.z_edges) if n else 'NA'},m5,m10
def local_limits(d,i,fields):
 ev=[e for e in d.events[i] if e['level_index']>=2];xs=[e['horizontal_m'] for e in ev];zs=[e['z_m'] for e in ev]
 q=sum(fields)/len(fields);cut=np.quantile(q,.995);iz,ix=np.where(q>=cut);xs+=list((d.horizontal_edges[ix]+d.horizontal_edges[ix+1])/2);zs+=list((d.z_edges[iz]+d.z_edges[iz+1])/2)
 return (max(d.horizontal_edges[0],min(xs)-100),min(d.horizontal_edges[-1],max(xs)+100)),(max(d.z_edges[0],min(zs)-40),min(d.z_edges[-1],max(zs)+40))
def overlay(ax,d,i,p,m5,m10,layers,xlim,zlim,title,vmax):
 ax.pcolormesh(d.horizontal_edges,d.z_edges,p/d.cell_areas,shading='flat',cmap='magma',vmin=0,vmax=vmax)
 ax.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,(d.z_edges[:-1]+d.z_edges[1:])/2,m10.astype(int),levels=[.5],colors='#55e6ff',linewidths=.55);ax.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,(d.z_edges[:-1]+d.z_edges[1:])/2,m5.astype(int),levels=[.5],colors='white',linewidths=.8)
 for L in layers:ax.axhspan(L['bottom_z_m'],L['top_z_m'],color='#78a96b',alpha=.025);ax.axhline(L['bottom_z_m'],color='#8fd180',lw=.28,alpha=.65)
 for e in d.events[i]:
  if e['level_index']==2:ax.scatter(e['horizontal_m'],e['z_m'],s=18,facecolors='none',edgecolors='#3dff63',linewidths=.8)
  elif e['level_index']==3:ax.scatter(e['horizontal_m'],e['z_m'],s=24,marker='*',c='#4affff',edgecolors='k',linewidths=.25)
 ax.set(xlim=xlim,ylim=zlim,title=title,xlabel=f"{d.view[0]} (m)");ax.grid(alpha=.08)
def main():
 OUT.mkdir(parents=True,exist_ok=True);r.configure_base();layers=load_borehole170_layers();metrics=[];index=[]
 for v in ('XZ','YZ'):
  d,frames,zero,*_=r.setup(v);inds=[list(d.days).index(x) for x in DATES];hab=history_reference(d,(0,1));hcd=history_reference(d,(2,3));pred={}
  for s in r.SEEDS:
   ids,p,_=r.predict(d,frames,zero,v,s,'P',inds);pred[s]={j:q for j,q in zip(ids,p)};np.savez_compressed(OUT/f'predictions_{v}_P_seed{s}.npz',day_indices=np.asarray(ids),days=np.asarray([d.days[j] for j in ids]),probabilities=p)
  for i in inds:
   names=['H_AB','H_CD','P42','P43','P44'];fields=[hab[i],hcd[i],pred[42][i],pred[43][i],pred[44][i]];items=[]
   for name,p in zip(names,fields):
    seed=name[1:] if name.startswith('P') else 'NA';m,a,b=metric(d,i,p,name,seed);metrics.append(m);items.append((p,a,b,m))
   xloc,zloc=local_limits(d,i,fields);vmax=max(np.quantile(p/d.cell_areas,.997) for p in fields);fig,axs=plt.subplots(2,5,figsize=(20,9),sharey='row')
   for col,(name,(p,m5,m10,m)) in enumerate(zip(names,items)):
    nll='NA' if m['nll']=='NA' else f"{m['nll']:.3f}";w1='NA' if m['z_w1_center_m']=='NA' else f"{m['z_w1_center_m']:.1f}m";ttl=f"{name} n={m['events']} hit5={m['hits5']}\nNLL={nll} W1={w1}"
    overlay(axs[0,col],d,i,p,m5,m10,layers,(d.horizontal_edges[0],d.horizontal_edges[-1]),(d.z_edges[0],d.z_edges[-1]),ttl,vmax);overlay(axs[1,col],d,i,p,m5,m10,layers,xloc,zloc,'same global ranking: local zoom',vmax)
   axs[0,0].set_ylabel('catalog Z (m)');axs[1,0].set_ylabel('catalog Z (m)');fig.suptitle(f"{v} {d.days[i]} | green circle=C, cyan star=D, white=5%, cyan=10%\n170 borehole horizontal sequence reference; geology not model input; Z datum pending (L18 coal3 -652.21..-646.82m; L19 0.61m)")
   fig.tight_layout();stem=f'{d.days[i]}_{v}_conditioned_geology';png=OUT/f'{stem}.png';pdf=OUT/f'{stem}.pdf';fig.savefig(png,dpi=190);fig.savefig(pdf);plt.close(fig);index.append({'date':d.days[i],'view':v,'png':png.name,'pdf':pdf.name,'panels':'H_AB,H_CD,P42,P43,P44; full+local','selection':'global 5%/10%; local not reranked'})
 write(OUT/'case_metrics.csv',metrics);write(OUT/'figure_index.csv',index)
 (OUT/'case_analysis_中文.md').write_text('# 已冻结采动XZ/YZ四日期岩层叠加审阅\n\n四个预指定日期、XZ/YZ、P三seed全部呈现；H_AB/H_CD为固定历史参照。白/青线分别为全域5%/10%物理剖面面积选区，局部图不重新排名。绿色圆圈为C、青星为D。底图是概率/剖面格面积，同日同视图共享线性色标。\n\n岩层线来自170号单孔L06–L20水平条件情景代理，仅用于视觉参照，未输入模型；微震与地质Z基准待核验。L18为3上煤，L19仅0.61m，图中不夸大厚度；L06很厚，因此粗层归属不能解释为精细Z定位。\n\n逐日可观察的命中、NLL、5%距离与修正Z中心W1见case_metrics.csv。图只能显示热点覆盖、横向/高度偏移和弱尾部，不能证明岩层或采动的因果增益；采动作用由后续已授权P/N匹配对照判断。\n',encoding='utf8')
 (OUT/'completion.json').write_text(json.dumps({'status':'completed','old_weight_updates':0,'dates':DATES,'views':['XZ','YZ'],'seed_panels':[42,43,44],'figure_groups':len(index),'png':len(list(OUT.glob('*.png'))),'pdf':len(list(OUT.glob('*.pdf')))},ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({'status':'completed','figure_groups':len(index)}))
if __name__=='__main__':main()