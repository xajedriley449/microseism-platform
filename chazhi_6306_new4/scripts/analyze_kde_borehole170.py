"""170孔水平层序假设下，冻结三维KDE的跨层扩散有限诊断。"""
import sys,csv,json,hashlib,platform
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from domain_data import build_data,LEVELS
from fouryear_data import prior_recent_rate
from run_fouryear_xyz_projection import build_sparse_xyz,kde_train_mean,kde_probability
from kde_borehole170 import load_layers,precompute,event_table,dense_variant
from thesis_plot_style import configure_thesis_style

OUT=ROOT/"results/kde_borehole170_diagnostic";FIG=OUT/"paper_figures";CASES=("2023-04-18","2023-06-09","2023-06-12");VAR=("formal_z10m","no_z_smoothing")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def protect():
 return {str(p.relative_to(ROOT)):sha(p) for d in (ROOT/"results/rect5m_xyz_main",ROOT/"results/rect5m_mining_fusion") for p in d.rglob('*') if p.is_file()}
def write(path,rows):
 rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:path.write_text('',encoding='utf8');return
 with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def lab(layers,i):return f"L{layers[i]['layer']:02d} {layers[i]['lithology']}"
def layer_counts(events,split_ids):
 ids=set(map(int,split_ids));d=defaultdict(lambda:[0,set()])
 for e in events:
  if e['day_index'] in ids:d[(e['level_index'],e['layer_index'])][0]+=1;d[(e['level_index'],e['layer_index'])][1].add(e['date'])
 return d
def component_arrays(events,train_ids):
 train_ids=set(map(int,train_ids));ntrain=len(train_ids)
 train=np.zeros((4,15,2,15));byday=defaultdict(list)
 for e in events:
  byday[e['day_index']].append(e)
  if e['day_index'] in train_ids:train[e['level_index'],e['layer_index']]+=e['unit']/ntrain
 return train,byday
def one_level(g,i,variant,train,byday,mu,layers):
 vi=0 if variant==VAR[0] else 1;recent=np.zeros((15,15))
 for j in range(max(0,i-9),i):
  for e in byday[j]:
   if e['level_index']==g:recent[e['layer_index']]+=e['unit'][vi]
 tr=train[g,:,vi];den=recent.sum()+tr.sum();bg=np.array([x['thickness_m'] for x in layers]);bg/=bg.sum()
 fallback=den<=0
 if fallback:return np.zeros_like(recent),np.zeros_like(tr),mu*bg,True
 return mu*.99*recent/den,mu*.99*tr/den,mu*.01*bg,False
def main():
 old=protect();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);d=build_data();layers=load_layers();pre=precompute(d,layers);ev=event_table(d,layers,pre);rec=build_sparse_xyz(d,d.z_edges);shape=(4,len(d.z_edges)-1,len(d.y_edges)-1,len(d.x_edges)-1);mean=kde_train_mean(d,rec,shape);base,_=prior_recent_rate(d.counts,d.splits['train']);train,byday=component_arrays(ev,d.splits['train']);vol=np.diff(d.z_edges)[:,None,None]*d.areas[None]
 # 来源层表与事件归层
 area=float(d.areas.sum());write(OUT/'layers_170.csv',[{**x,'label':lab(layers,j),'horizontal_area_m2':area,'volume_m3':area*x['thickness_m']} for j,x in enumerate(layers)])
 write(OUT/'event_layer_assignments.csv',[{k:e[k] for k in ('source_row','event_id','date','energy_j','x_m','y_m','z_m','distance_to_nearest_boundary_m')}|{'level':LEVELS[e['level_index']],'layer':layers[e['layer_index']]['layer'],'lithology':layers[e['layer_index']]['lithology']} for e in ev])
 daily=[];transfer_acc=defaultdict(float);background_acc=defaultdict(float);D=[];fallbacks=0
 for sp in ('validation','evaluation'):
  for i in map(int,d.splits[sp]):
   actual=np.zeros((4,15),int)
   for e in byday[i]:actual[e['level_index'],e['layer_index']]+=1
   for lv,gs in [(x,(j,)) for j,x in enumerate(LEVELS)]+[('C+D',(2,3))]:
    for variant in VAR:
     rr=[];tt=[];bb=np.zeros(15);fb=False
     for g in gs:
      r,t,b,f=one_level(g,i,variant,train,byday,base[i,g],layers);rr.append(r);tt.append(t);bb+=b;fb|=f
     r=np.sum(rr,0);t=np.sum(tt,0);pred=r.sum(0)+t.sum(0)+bb;obs=actual[list(gs)].sum(0);fallbacks+=int(fb)
     for l in range(15):
      rs=sum(x[l,l] for x in rr);ro=r[:,l].sum()-rs;ts=sum(x[l,l] for x in tt);to=t[:,l].sum()-ts
      daily.append({'date':d.days[i],'split':sp,'level':lv,'variant':variant,'layer':layers[l]['layer'],'lithology':layers[l]['lithology'],'observed':int(obs[l]),'predicted':pred[l],'recent_same':rs,'recent_other':ro,'train_same':ts,'train_other':to,'background_or_fallback':bb[l],'mu':sum(base[i,g] for g in gs),'no_recent_same_source':rs<=1e-15,'no_recent_or_train_same_source':rs<=1e-15 and ts<=1e-15,'uniform_fallback':fb})
     for comp,mats in [('recent',rr),('train',tt)]:
      m=np.sum(mats,0)
      for s in range(15):
       for q in range(15):transfer_acc[(sp,lv,variant,comp,s,q)]+=float(m[s,q])
     for q in range(15):background_acc[(sp,lv,variant,q)]+=float(bb[q])
   if sp=='evaluation':
    for e in byday[i]:
     if e['level_index']==3:
      r,t,b,f=one_level(3,i,VAR[0],train,byday,base[i,3],layers);l=e['layer_index'];p=dense_variant(d,rec,i,mean,vol,True)[3,e['z_index'],e['y_index'],e['x_index']]
      D.append({k:e[k] for k in ('source_row','event_id','date','energy_j','x_m','y_m','z_m','distance_to_nearest_boundary_m')}|{'layer':layers[l]['layer'],'lithology':layers[l]['lithology'],'kde_voxel_probability':p,'predicted_layer_total':(r.sum(0)+t.sum(0)+b)[l],'recent_same_layer':r[l,l],'recent_other_layer':r[:,l].sum()-r[l,l],'train_same_layer':t[l,l],'train_other_layer':t[:,l].sum()-t[l,l],'background_or_fallback':b[l]})
 transfer=[{'split':sp,'level':lv,'variant':variant,'source_component':comp,'source_layer':layers[s]['layer'],'source_lithology':layers[s]['lithology'],'target_layer':layers[q]['layer'],'target_lithology':layers[q]['lithology'],'expected_contribution':v,'same_layer':s==q,'same_lithology':layers[s]['lithology']==layers[q]['lithology']} for (sp,lv,variant,comp,s,q),v in sorted(transfer_acc.items())]
 transfer += [{'split':sp,'level':lv,'variant':variant,'source_component':'background_or_fallback','source_layer':'NA','source_lithology':'NA','target_layer':layers[q]['layer'],'target_lithology':layers[q]['lithology'],'expected_contribution':v,'same_layer':'NA','same_lithology':'NA'} for (sp,lv,variant,q),v in sorted(background_acc.items())]
 rowtot=defaultdict(float)
 for x in transfer:rowtot[(x['split'],x['level'],x['variant'],x['source_component'],x['source_layer'])]+=x['expected_contribution']
 for x in transfer:
  den=rowtot[(x['split'],x['level'],x['variant'],x['source_component'],x['source_layer'])];x['source_row_fraction']=x['expected_contribution']/den if den else 'NA'
 write(OUT/'layer_daily_metrics.csv',daily);write(OUT/'layer_transfer.csv',transfer);write(OUT/'D_events.csv',D)
 # 汇总
 summary=[]
 for key in sorted({(x['split'],x['level'],x['variant'],x['layer']) for x in daily}):
  q=[x for x in daily if (x['split'],x['level'],x['variant'],x['layer'])==key];sp,lv,v,L=key;l=L-6;nd=len(q);obs=sum(x['observed'] for x in q);pred=sum(x['predicted'] for x in q);totobs=sum(x['observed'] for x in daily if x['split']==sp and x['level']==lv and x['variant']==v);totpred=sum(x['predicted'] for x in daily if x['split']==sp and x['level']==lv and x['variant']==v)
  summary.append({'split':sp,'level':lv,'variant':v,'layer':L,'lithology':layers[l]['lithology'],'days':nd,'volume_m3':area*layers[l]['thickness_m'],'observed':obs,'predicted':pred,'observed_share':obs/totobs if totobs else 'NA','predicted_share':pred/totpred if totpred else 'NA','observed_per_day_per_million_m3':obs/nd/(area*layers[l]['thickness_m']/1e6),'predicted_per_day_per_million_m3':pred/nd/(area*layers[l]['thickness_m']/1e6),'predicted_over_observed':pred/obs if obs else 'NA','recent_same':sum(x['recent_same'] for x in q),'recent_other':sum(x['recent_other'] for x in q),'train_same':sum(x['train_same'] for x in q),'train_other':sum(x['train_other'] for x in q),'background_or_fallback':sum(x['background_or_fallback'] for x in q)})
 # 训练期仅作原始目录分布，不生成评价期预测。
 for lv,gs in [(x,(j,)) for j,x in enumerate(LEVELS)]+[('C+D',(2,3))]:
  for l,L in enumerate(layers):
   ee=[e for e in ev if e['day_index'] in set(map(int,d.splits['train'])) and e['level_index'] in gs and e['layer_index']==l]
   summary.append({'split':'train','level':lv,'variant':'catalog_only','layer':L['layer'],'lithology':L['lithology'],'days':len(d.splits['train']),'event_days':len({e['date'] for e in ee}),'volume_m3':area*L['thickness_m'],'observed':len(ee),'predicted':'NA','observed_share':'NA','predicted_share':'NA','observed_per_day_per_million_m3':len(ee)/len(d.splits['train'])/(area*L['thickness_m']/1e6),'predicted_per_day_per_million_m3':'NA','predicted_over_observed':'NA','recent_same':'NA','recent_other':'NA','train_same':'NA','train_other':'NA','background_or_fallback':'NA'})
 for x in summary:
  if 'event_days' not in x:
   x['event_days']=len({r['date'] for r in daily if r['split']==x['split'] and r['level']==x['level'] and r['variant']==x['variant'] and r['layer']==x['layer'] and r['observed']>0})
 write(OUT/'layer_summary.csv',summary)
 lith=[]
 for key in sorted({(x['split'],x['level'],x['variant'],x['lithology']) for x in summary}):
  q=[x for x in summary if (x['split'],x['level'],x['variant'],x['lithology'])==key];pred='NA' if key[2]=='catalog_only' else sum(x['predicted'] for x in q);lith.append({'split':key[0],'level':key[1],'variant':key[2],'lithology':key[3],'layers':';'.join(f"L{x['layer']:02d}" for x in q),'volume_m3':sum(x['volume_m3'] for x in q),'observed':sum(x['observed'] for x in q),'predicted':pred})
 write(OUT/'lithology_summary.csv',lith)
 plots(d,layers,daily,transfer,rec,mean,vol,base)
 # 正式实现核对与守恒
 errs=[]
 for day in CASES:
  i=int(np.where(d.days==day)[0][0]);a=kde_probability(d,rec,i,mean,vol,10);b=dense_variant(d,rec,i,mean,vol,True);errs.append(float(np.max(np.abs(a-b))))
 max_cons=max(abs(sum(x[k] for k in ('recent_same','recent_other','train_same','train_other','background_or_fallback'))-x['predicted']) for x in daily)
 now=protect();assert old==now
 audit={'layers':15,'raw_lithologies':8,'events':len(ev),'unique_source_rows':len({x['source_row'] for x in ev}),'split_events':d.metadata['split_totals'],'thin_layers_preserved':all(pre['fractions'].sum(1)>0),'fraction_max_abs_error':float(np.max(np.abs(pre['fractions'].sum(0)-1))),'formal_dense_max_abs_error':max(errs),'source_conservation_max_abs_error':max_cons,'D_events':len(D),'uniform_fallback_level_days':fallbacks,'protected_files':len(old),'protected_unchanged':old==now,'pending_data':'Z绝对基准、事件定位精度、监测完整性和日报完整性未核实；170孔水平层序是授权情景，不是实测全域三维地质。'};(OUT/'numeric_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
 report(summary,transfer,layers,audit);cfg={'hypothesis':'170孔层序水平延伸至完整研究域','xy_bandwidth_m':80,'z_bandwidth_m':10,'diagnostic_variant':'相同源数据与XY平滑，关闭Z平滑','background_fraction':.01,'recent_window':'D-9..D-1','train_prior':'正式train样本日均','mu':'prior_recent_rate正式实现','source_sha256':d.metadata['source_sha256'],'canonical_profile_sha256':sha(ROOT/'data/reference/canonical_profiles.csv'),'python':platform.python_version(),'static_only':True,'training':False};(OUT/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8');manifest()

def plots(d,layers,daily,transfer,rec,mean,vol,base):
 configure_thesis_style();colors=plt.cm.tab20(np.linspace(0,1,15));labels=[lab(layers,i) for i in range(15)]
 fig,(a,b)=plt.subplots(1,2,figsize=(13,9),sharey=False)
 for ax,zoom in ((a,False),(b,True)):
  for j,L in enumerate(layers):ax.barh((L['top_z_m']+L['bottom_z_m'])/2,L['thickness_m'],height=L['thickness_m'],color=colors[j],edgecolor='k',lw=.3);ax.text(.02,(L['top_z_m']+L['bottom_z_m'])/2,f"L{L['layer']:02d} {L['lithology']} {L['thickness_m']:.2f}m",fontsize=6,va='center')
  ax.set_ylim((-659.61,-288.68) if not zoom else (-659.61,-630));ax.set_xlabel('真实层厚（m）');ax.set_ylabel('Z（m）');ax.set_title('完整研究域' if not zoom else '煤层附近薄层放大')
 fig.subplots_adjust(left=.08,right=.98,bottom=.08,top=.94,wspace=.28);save(fig,'01_170孔细分柱状图')
 q=[x for x in daily if x['variant']==VAR[0] and x['level'] in ('C','C+D')];fig,axs=plt.subplots(2,3,figsize=(16,8),layout='constrained')
 for row,lv in enumerate(('C','C+D')):
  for col,sp in enumerate(('validation','evaluation')):
   ax=axs[row,col]
   z=[x for x in q if x['split']==sp and x['level']==lv];obs=np.array([sum(v['observed'] for v in z if v['layer']==L['layer']) for L in layers]);parts=np.array([[sum(v[k] for v in z if v['layer']==L['layer']) for L in layers] for k in ('recent_same','recent_other','train_same','train_other','background_or_fallback')]);x=np.arange(15);bot=np.zeros(15)
   for p,n in zip(parts,['近期同层','近期异层','训练同层','训练异层','背景/回退']):ax.bar(x,p,bottom=bot,label=n);bot+=p
   ax.plot(x,obs,'ko',ms=3,label='实际');ax.set_title(f"{'验证' if sp=='validation' else '后期历史'} {lv}");ax.set_xticks(x,[f"L{L['layer']:02d}" for L in layers],rotation=60);ax.set_ylabel('预计/实际次数');ax.grid(axis='y',alpha=.2)
  ax=axs[row,2];z=[x for x in q if x['split']=='evaluation' and x['level']==lv];obs=np.array([sum(v['observed'] for v in z if v['layer']==L['layer']) for L in layers]);pred=np.array([sum(v['predicted'] for v in z if v['layer']==L['layer']) for L in layers]);scale=np.array([L['thickness_m']*float(d.areas.sum())/1e6*len(d.splits['evaluation']) for L in layers]);x=np.arange(15);ax.plot(x,obs/scale,'ko-',ms=3,label='实际');ax.plot(x,pred/scale,'o-',ms=3,label='预计');ax.set_title(f'后期历史 {lv}｜体积与天数归一');ax.set_xticks(x,[f"L{L['layer']:02d}" for L in layers],rotation=60);ax.set_ylabel('次/(日·百万m³)');ax.grid(alpha=.2);ax.legend(fontsize=6)
 axs[0,0].legend(fontsize=6);save(fig,'02_分层真实与预计次数')
 fig,axs=plt.subplots(2,2,figsize=(13,11),layout='constrained')
 for ax,(v,c) in zip(axs.flat,[(VAR[0],'recent'),(VAR[0],'train'),(VAR[1],'recent'),(VAR[1],'train')]):
  z=[x for x in transfer if x['split']=='evaluation' and x['level']=='C+D' and x['variant']==v and x['source_component']==c];m=np.zeros((15,15))
  for x in z:m[x['source_layer']-6,x['target_layer']-6]+=x['expected_contribution']
  im=ax.imshow(m,aspect='auto',cmap='Blues');ax.set_title(f"{v}｜{c}");ax.set_xlabel('接收层');ax.set_ylabel('源层');ax.set_xticks(range(15),[f"L{x['layer']:02d}" for x in layers],rotation=60);ax.set_yticks(range(15),[f"L{x['layer']:02d}" for x in layers]);fig.colorbar(im,ax=ax,label='预计次数贡献')
 save(fig,'03_源层至接收层矩阵')
 for day in CASES:
  i=int(np.where(d.days==day)[0][0]);fields=[]
  for zz in (True,False):
   p=dense_variant(d,rec,i,mean,vol,zz);lam=sum(base[i,g]*p[g] for g in (2,3));fields.append(lam)
  vmax=max(x.sum(1).max() for x in fields);fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
  for col,f in enumerate(fields):
   im=axs[0,col].pcolormesh(d.x_edges,d.z_edges,f.sum(1),cmap='Blues',vmin=0,vmax=vmax);axs[1,col].pcolormesh(d.y_edges,d.z_edges,f.sum(2),cmap='Blues',vmin=0,vmax=vmax);axs[0,col].set_title(VAR[col]);axs[0,col].set_xlabel('X（m）');axs[1,col].set_xlabel('Y（m）')
   for ax in axs[:,col]:ax.set_ylabel('Z（m）');[ax.axhline(L['bottom_z_m'],c='k',lw=.2,alpha=.5) for L in layers]
  hist=[e for j in range(i-9,i) for e in d.events[j] if e[0] in (2,3)];tar=[e for e in d.events[i] if e[0] in (2,3)]
  for ax in axs[0]:ax.scatter([e[6] for e in hist],[e[8] for e in hist],s=8,facecolors='none',edgecolors='orange',label='前9日源事件');ax.scatter([e[6] for e in tar],[e[8] for e in tar],s=14,c='red',marker='x',label='目标日事件')
  for ax in axs[1]:ax.scatter([e[7] for e in hist],[e[8] for e in hist],s=8,facecolors='none',edgecolors='orange');ax.scatter([e[7] for e in tar],[e[8] for e in tar],s=14,c='red',marker='x')
  fig.colorbar(im,ax=axs,label='C+D投影预计次数');axs[0,0].legend(fontsize=6);fig.suptitle(f"{day}｜XZ/YZ投影；170孔水平层序假设");save(fig,f'04_{day}_XZ_YZ投影')
  fig,(a,b)=plt.subplots(1,2,figsize=(12,5),layout='constrained');zc=(d.z_edges[:-1]+d.z_edges[1:])/2
  for f,n in zip(fields,VAR):a.step(f.sum((1,2))/np.diff(d.z_edges),zc,where='mid',label=n);b.step(f.sum((1,2))/np.diff(d.z_edges),zc,where='mid',label=n)
  for ax in (a,b):
   [ax.axhline(L['bottom_z_m'],c='k',lw=.25) for L in layers];ax.set_xlabel('每米预计次数（m^-1）');ax.set_ylabel('Z（m）');ax.grid(alpha=.2);ax.scatter(np.zeros(len(hist)),[e[8] for e in hist],s=8,facecolors='none',edgecolors='orange',label='前9日源事件Z');ax.scatter(np.zeros(len(tar)),[e[8] for e in tar],s=14,c='red',marker='x',label='目标日事件Z')
  a.set_ylim(-659.61,-288.68);b.set_ylim(-659.61,-630);a.legend(fontsize=6);a.set_title('完整Z向剖面');b.set_title('煤层附近放大');fig.suptitle(f"{day}｜C+D Z向积分剖面");save(fig,f'05_{day}_Z向剖面')
 # 绘图源数据
 write(FIG/'plot_source_layer_daily.csv',[x for x in daily if x['level'] in ('C','C+D')]);write(FIG/'plot_source_transfer.csv',[x for x in transfer if x['level']=='C+D'])
 case_rows=[];event_rows=[];projection_rows=[]
 for day in CASES:
  i=int(np.where(d.days==day)[0][0])
  for zz,name in ((True,VAR[0]),(False,VAR[1])):
   p=dense_variant(d,rec,i,mean,vol,zz);f=sum(base[i,g]*p[g] for g in (2,3));
   for z,(lo,hi) in enumerate(zip(d.z_edges[:-1],d.z_edges[1:])):case_rows.append({'date':day,'variant':name,'z_bottom_m':lo,'z_top_m':hi,'expected_count':f[z].sum(),'expected_per_m':f[z].sum()/(hi-lo)})
   xz=f.sum(1);yz=f.sum(2)
   for z in range(xz.shape[0]):
    for x in range(xz.shape[1]):projection_rows.append({'date':day,'variant':name,'projection':'XZ','z_index':z,'horizontal_index':x,'z_bottom_m':d.z_edges[z],'z_top_m':d.z_edges[z+1],'horizontal_min_m':d.x_edges[x],'horizontal_max_m':d.x_edges[x+1],'expected_count':xz[z,x]})
    for y in range(yz.shape[1]):projection_rows.append({'date':day,'variant':name,'projection':'YZ','z_index':z,'horizontal_index':y,'z_bottom_m':d.z_edges[z],'z_top_m':d.z_edges[z+1],'horizontal_min_m':d.y_edges[y],'horizontal_max_m':d.y_edges[y+1],'expected_count':yz[z,y]})
  for role,ids in [('history',range(i-9,i)),('target',[i])]:
   for j in ids:
    for e in d.events[j]:
     if e[0] in (2,3):event_rows.append({'case_date':day,'role':role,'event_date':d.days[j],'level':LEVELS[e[0]],'x_m':e[6],'y_m':e[7],'z_m':e[8],'source_row':e[5]})
 write(FIG/'plot_source_case_z_profiles.csv',case_rows);write(FIG/'plot_source_case_events.csv',event_rows);write(FIG/'plot_source_case_projections.csv',projection_rows)
def save(fig,name):fig.savefig(FIG/f'{name}.png',dpi=600,facecolor='white');fig.savefig(FIG/f'{name}.pdf',facecolor='white');plt.close(fig)
def report(summary,transfer,layers,audit):
 q=[x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['variant']==VAR[0]];high=sorted(q,key=lambda x:x['observed'],reverse=True)[:5];cross=sorted(q,key=lambda x:x['recent_other']+x['train_other'],reverse=True)[:5]
 def crossmass(v):return sum(x['expected_contribution'] for x in transfer if x['split']=='evaluation' and x['level']=='C+D' and x['variant']==v and x['source_component'] in ('recent','train') and x['same_layer'] is False)
 cf,cn=crossmass(VAR[0]),crossmass(VAR[1]);qn=[x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['variant']==VAR[1]];diff=sorted([(a['predicted']-next(x['predicted'] for x in qn if x['layer']==a['layer']),a) for a in q],key=lambda z:abs(z[0]),reverse=True)[:5]
 def mix(x):
  den=x['recent_same']+x['recent_other']+x['train_same']+x['train_other']+x['background_or_fallback'];return f"近期{100*(x['recent_same']+x['recent_other'])/den:.1f}%、训练{100*(x['train_same']+x['train_other'])/den:.1f}%、背景{100*x['background_or_fallback']/den:.1f}%"
 txt=['# 170孔水平层序假设下三维KDE跨层扩散诊断','', '> 本报告采用170孔层序在X/Y方向不变的授权情景；它不是实测全域三维地质。Z绝对基准、事件定位精度和监测完整性仍为pending。','', '## 结论回答','', '1. **高能级原始事件主要层段**：后期C+D按事件数前五为 '+ '、'.join(f"L{x['layer']:02d} {x['lithology']}（{x['observed']}条）" for x in high)+'。完整训练/验证/后期与A/B/C/D/C+D见分层表。','2. **异层预测量较多层段**：后期C+D前五为 '+ '、'.join(f"L{x['layer']:02d}（异层{x['recent_other']+x['train_other']:.3g}；{mix(x)}）" for x in cross)+'。背景作为独立来源列出，未塞入任何源层。',f"3. **10m Z核与关闭Z平滑**：后期C+D近期+训练异层预计次数由关闭Z平滑的{cn:.3f}变为正式10m核的{cf:.3f}，增加{cf-cn:+.3f}。层段质量变化绝对值前五为"+'、'.join(f"L{x['layer']:02d}{v:+.3f}" for v,x in diff)+'。关闭Z平滑仍有异层量，量化了5m跨界体素积分与整体归一共同产生的基线；正式与对照均各自归一，差值不全部称纯局部外流。','4. **观测对应**：`layer_daily_metrics.csv`显式标记无近期同层源、以及近期和训练均无同层源。仅称“缺乏同层源支持”；非零概率不等于生成真实高能事件，异层质量不直接称物理错误。验证/后期重复的预测大于实际可作为过度分配线索，但受冻结总量偏差影响，不能单凭层内比值定性物理错误。','5. **是否足以支持地层约束**：现有结果可支持下一步提出并检验地层约束假设，但不足以证明地层约束必然改善预测；单孔水平延伸、Z基准和定位误差限制了物理解读，不据此自动启动新模型。','', '## 方法边界','', '- 冻结XY=80m、Z=10m、truncate=4、99%平滑质量+1%体积背景以及正式近期率mu；不训练、不选参。','- 事件按原始Z归层；预测按体素与层段真实相交厚度积分。薄层保留，但这不表示模型分辨了亚米结构。','- 近期为D-9至D-1；训练先验只来自正式train样本日均。C+D为lambda_C+lambda_D。','- 工作面轮廓不作掩膜或计数通道。后期只称历史评价。','',f"数值审计：{json.dumps(audit,ensure_ascii=False)}"]
 (OUT/'README_中文.md').write_text('\n'.join(txt),encoding='utf8');(FIG/'captions_中文.md').write_text('所有图均基于170孔水平层序假设；层界为工程诊断参照，不是实测全域三维地质。颜色分别按图注表示预计次数或每米预计次数；未做展示平滑。',encoding='utf8')
def manifest():
 rows=[]
 for p in sorted(FIG.iterdir()):
  if p.is_file() and p.name!='figure_manifest.csv':rows.append({'file':p.name,'sha256':sha(p),'assumption':'170孔水平层序假设','static':True})
 write(FIG/'figure_manifest.csv',rows);files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}" for p in files)+'\n',encoding='utf8')
if __name__=='__main__':main()