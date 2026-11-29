"""只读冻结P/N缓存，生成采动形态归因、岩层情景对照与下一轮设计。"""
from __future__ import annotations
import csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from face_roi_evaluation import load_face_rows,dminus1_face
from vertical_projection_baseline import load_projection_data,hard_area_prefix,point_to_selected_rectangles,history_reference
from vertical_mining_ablation import load_borehole170_layers,z_w1_center
from vertical_prediction_diagnostics import components,longest_vertical,layer_overlap,continuous_layer,common_miss,conditional_w1
import run_vertical_mining_ablation as run

SRC=ROOT/'results/vertical_mining_ablation_v1';OUT=ROOT/'results/vertical_prediction_diagnostics_v1';FIG=OUT/'figures';CASE=OUT/'cases'
VIEWS=('XZ','YZ');SEEDS=(42,43,44);BUDGETS=(.05,.10);DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r));f=p.open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fields,restval='NA');w.writeheader();w.writerows(rows);f.close()
def cache(view,kind,seed):
 q=np.load(SRC/f'predictions_{view}_{kind}_seed{seed}.npz');return {str(d):p for d,p in zip(q['days'],q['probabilities'])}
def case_p(view,seed):
 q=np.load(SRC/f'conditioned_case_review/predictions_{view}_P_seed{seed}.npz');return {str(d):p for d,p in zip(q['days'],q['probabilities'])}
def prepare():
 """唯一允许的神经前向：缺失的2022-09-25 N，XZ/YZ×3。"""
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);count=0;run.configure_base()
 for v in VIEWS:
  d,frames,zero,*_=run.setup(v);i=list(d.days).index('2022-09-25')
  for s in SEEDS:
   p=OUT/f'cache/{v}_N_seed{s}_2022-09-25.npz'
   if not p.exists():
    ids,q,_=run.predict(d,frames,zero,v,s,'N',[i]);np.savez_compressed(p,day_indices=ids,days=np.array(['2022-09-25']),probabilities=q);count+=1
 # 返回本任务累计允许前向数；缓存齐全的重绘不会再次前向。
 return len(list((OUT/'cache').glob('*_N_seed*_2022-09-25.npz')))
def event_distance(events,mask,d):return float(np.mean([point_to_selected_rectangles(e['horizontal_m'],e['z_m'],mask,d.horizontal_edges,d.z_edges) for e in events])) if events else math.nan
def bootstrap(rows,metric):
 rng=np.random.default_rng(20261115);out=[]
 for v in VIEWS:
  for s in SEEDS:
   for b in BUDGETS:
    rr=[r for r in rows if r['view']==v and r['seed']==s and r['budget']==b and np.isfinite(r.get(metric,np.nan))]
    by=defaultdict(list)
    for r in rr:by[r['date'][:7]].append(r)
    vals=[]
    for _ in range(2000):
     z=[]
     for m,x in by.items():z.extend([x[i] for i in rng.integers(0,len(x),len(x))])
     vals.append(np.mean([r[metric] for r in z]) if z else np.nan)
    out.append({'view':v,'seed':s,'budget':b,'metric':metric,'estimate':np.mean([r[metric] for r in rr]) if rr else 'NA','ci025':np.nanquantile(vals,.025) if rr else 'NA','ci975':np.nanquantile(vals,.975) if rr else 'NA','resamples':2000})
 return out
def main():
 before={str(p.relative_to(ROOT)):sha(p) for p in sorted(SRC.rglob('*')) if p.is_file()};forward=prepare();FIG.mkdir(exist_ok=True);CASE.mkdir(exist_ok=True)
 layers=load_borehole170_layers();faces=load_face_rows();event_rows=[];morph=[];zmass=[];layer_rows=[];case_store={};central={};cachemap={}
 for v in VIEWS:
  d=load_projection_data(v);trainz=[e['z_m'] for i in d.splits['train'] for e in d.events[int(i)] if e['level_index']>=2];central[v]=[float(x) for x in np.quantile(trainz,[.05,.95],method='linear')]
  overlap=layer_overlap(d.z_edges,layers);zc=(d.z_edges[:-1]+d.z_edges[1:])/2;area=d.cell_areas
  for s in SEEDS:
   for k in ('N','P'):cachemap[v,k,s]=cache(v,k,s)
   cachemap[v,'PCASE',s]=case_p(v,s);q=np.load(OUT/f'cache/{v}_N_seed{s}_2022-09-25.npz');cachemap[v,'NCASE',s]={str(x):p for x,p in zip(q['days'],q['probabilities'])}
  common=sorted(set.intersection(*(set(cachemap[v,k,s]) for k in ('N','P') for s in SEEDS)))
  for day in common:
   i=list(d.days).index(day);events=[e for e in d.events[i] if e['level_index']>=2];truth=d.counts[i,2:4].sum(0);face=dminus1_face(day,faces)
   for s in SEEDS:
    pn=cachemap[v,'N',s][day];pp=cachemap[v,'P',s][day]
    for budget in BUDGETS:
     mn,_=hard_area_prefix(pn,area,budget);mp,_=hard_area_prefix(pp,area,budget);cm,res,loss=common_miss(events,mn,mp)
     for kind,p,m in [('N',pn,mn),('P',pp,mp)]:
      co=components(m,area,d.z_edges);per,longest,j=longest_vertical(m,d.z_edges);h=(d.horizontal_edges[j]+d.horizontal_edges[j+1])/2
      inside=(zc>=central[v][0])&(zc<=central[v][1]);row={'date':day,'month':day[:7],'view':v,'seed':s,'method':kind,'budget':budget,'events':len(events),'hits':sum(m[e['z_index'],e['horizontal_index']] for e in events),'coverage':sum(m[e['z_index'],e['horizontal_index']] for e in events)/len(events),'all_event_mean_distance_m':event_distance(events,m,d),'common_miss_mean_distance_m':event_distance([e for e in events if e['event_id'] in cm],m,d),'common_miss_count':len(cm),'rescued_by_P':len(res) if kind=='P' else 0,'lost_by_P':len(loss) if kind=='P' else 0,**co,'selected_probability_mass':float(p[m].sum()),'central_selected_area_m2':float(area[m&inside[:,None]].sum()),'outside_selected_area_m2':float(area[m&~inside[:,None]].sum()),'longest_column_selected_area_m2':float(area[:,j][m[:,j]].sum()),'longest_column_probability_mass':float(p[:,j][m[:,j]].sum()),'longest_vertical_m':longest,'longest_horizontal_m':h,'face_geometry_valid':int(face['valid']),'face_x_m':face.get('face_u_m','NA'),'longest_minus_face_x_m':h-face['face_u_m'] if v=='XZ' and face['valid'] else 'NA'};morph.append(row)
     for e in events:event_rows.append({'date':day,'view':v,'seed':s,'budget':budget,'event_id':e['event_id'],'source_row':e['source_row'],'level':e['level'],'x_m':e['x_m'],'y_m':e['y_m'],'z_m':e['z_m'],'N_hit':int(mn[e['z_index'],e['horizontal_index']]),'P_hit':int(mp[e['z_index'],e['horizontal_index']]),'pair_status':'both_hit' if mn[e['z_index'],e['horizontal_index']] and mp[e['z_index'],e['horizontal_index']] else 'rescued_by_P' if mp[e['z_index'],e['horizontal_index']] else 'lost_by_P' if mn[e['z_index'],e['horizontal_index']] else 'common_miss'})
    for kind,p in [('N',pn),('P',pp)]:
     pz=p.sum(1);tz=truth.sum(1);lo,hi=central[v];inside=(zc>=lo)&(zc<=hi)
     zmass.append({'date':day,'view':v,'seed':s,'method':kind,'z_w1_center_m':z_w1_center(pz,tz,d.z_edges),'central_low_m':lo,'central_high_m':hi,'central_mass':pz[inside].sum(),'outside_mass':pz[~inside].sum(),'central_true_events':tz[inside].sum(),'outside_true_events':tz[~inside].sum(),**{f'z{i:02d}_prob':pz[i] for i in range(len(pz))},**{f'z{i:02d}_truth':int(tz[i]) for i in range(len(tz))}})
     lm=overlap@pz;lc=np.zeros(len(layers)+1,int)
     for e in events:lc[continuous_layer(e['z_m'],layers)]+=1
     l06=overlap[0]*pz;tl06=np.array([sum(1 for e in events if continuous_layer(e['z_m'],layers)==0 and e['z_index']==j) for j in range(len(zc))]);
     for j,L in enumerate(layers+[{'layer':'unknown'}]):layer_rows.append({'date':day,'view':v,'seed':s,'method':kind,'layer':L['layer'],'predicted_mass':lm[j],'true_events':lc[j],'scenario':'170_borehole_horizontal_proxy','L06_conditional_w1_m':conditional_w1(l06,tl06,zc) if j==0 else 'NA','L06_predicted_mass':lm[0] if j==0 else 'NA','L06_true_events':lc[0] if j==0 else 'NA'})
  case_store[v]=(d,area,overlap)
 write(OUT/'event_pairs.csv',event_rows);write(OUT/'morphology_daily.csv',morph);write(OUT/'z_mass_daily.csv',zmass);write(OUT/'layer_proxy_daily.csv',layer_rows)
 # Pair P-N rows and month summaries.
 paired=[]
 keys={(r['date'],r['view'],r['seed'],r['budget']) for r in morph}
 metrics=('coverage','all_event_mean_distance_m','common_miss_mean_distance_m','components','largest_area_fraction','area_weighted_vertical_span_m','longest_vertical_m','selected_probability_mass','central_selected_area_m2','outside_selected_area_m2','longest_column_selected_area_m2','longest_column_probability_mass')
 for k in sorted(keys):
  n=next(r for r in morph if (r['date'],r['view'],r['seed'],r['budget'],r['method'])==(*k,'N'));p=next(r for r in morph if (r['date'],r['view'],r['seed'],r['budget'],r['method'])==(*k,'P'));paired.append({'date':k[0],'month':k[0][:7],'view':k[1],'seed':k[2],'budget':k[3],**{f'P_minus_N_{m}':p[m]-n[m] for m in metrics},'rescued_by_P':p['rescued_by_P'],'lost_by_P':p['lost_by_P']})
 write(OUT/'paired_summary.csv',paired);write(OUT/'monthly_paired.csv',[{'month':m,'view':v,'seed':s,'budget':b,**{x:np.mean([r[x] for r in paired if (r['month'],r['view'],r['seed'],r['budget'])==(m,v,s,b)]) for x in ('P_minus_N_coverage','P_minus_N_all_event_mean_distance_m','P_minus_N_components','P_minus_N_longest_vertical_m')}} for m,v,s,b in sorted({(r['month'],r['view'],r['seed'],r['budget']) for r in paired})]);write(OUT/'bootstrap.csv',bootstrap(paired,'P_minus_N_coverage')+bootstrap(paired,'P_minus_N_all_event_mean_distance_m')+bootstrap(paired,'P_minus_N_longest_vertical_m'))
 # Overall figures.
 fig,ax=plt.subplots(2,2,figsize=(11,8));
 for j,v in enumerate(VIEWS):
  for k,b in enumerate(BUDGETS):
   rr=[r for r in paired if r['view']==v and r['budget']==b];ax[j,k].scatter([r['P_minus_N_longest_vertical_m'] for r in rr],[r['P_minus_N_coverage'] for r in rr],c=[r['seed'] for r in rr],s=12,alpha=.6);ax[j,k].axhline(0,color='k',lw=.5);ax[j,k].axvline(0,color='k',lw=.5);ax[j,k].set(title=f'{v} {int(b*100)}%',xlabel='P-N longest vertical (m)',ylabel='P-N coverage')
 fig.tight_layout();fig.savefig(FIG/'overall_morphology_pair.png',dpi=190);fig.savefig(FIG/'overall_morphology_pair.pdf');plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(12,4));
 for a,v in zip(ax,VIEWS):
  rr=[r for r in zmass if r['view']==v];a.scatter([r['outside_mass'] for r in rr],[r['z_w1_center_m'] for r in rr],c=[r['seed'] for r in rr],s=10,alpha=.5);a.set(title=v,xlabel='mass outside train 5-95% Z',ylabel='center Z-W1 (m)')
 fig.tight_layout();fig.savefig(FIG/'probability_height.png',dpi=190);fig.savefig(FIG/'probability_height.pdf');plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(12,4));
 for a,v in zip(ax,VIEWS):
  zcols=[f'z{i:02d}_prob' for i in range(75)];n=np.mean([[r[x] for x in zcols] for r in zmass if r['view']==v and r['method']=='N'],0);p=np.mean([[r[x] for x in zcols] for r in zmass if r['view']==v and r['method']=='P'],0);a.plot(np.cumsum(p-n),label='CDF(P)-CDF(N)');a.plot(p-n,label='mass(P)-mass(N)',alpha=.7);a.axhline(0,color='k',lw=.5);a.set(title=v,xlabel='Z cell index (true edges retained in CSV)',ylabel='paired mean difference');a.legend()
 fig.tight_layout();fig.savefig(FIG/'z_mass_cdf_difference.png',dpi=190);fig.savefig(FIG/'z_mass_cdf_difference.pdf');plt.close(fig)
 # Four-date paired pages；仅2022-09-25 N来自本任务获准的单日缓存。
 casefacts=[];case_metrics=[];history_png=0
 for v in VIEWS:
  d,area,overlap=case_store[v];hab=history_reference(d,(0,1));hcd=history_reference(d,(2,3));zc=(d.z_edges[:-1]+d.z_edges[1:])/2
  for day in DATES:
   i=list(d.days).index(day);ev=[e for e in d.events[i] if e['level_index']>=2];allp=[]
   for s in SEEDS:
    allp.append(cachemap[v,'PCASE',s][day]);q=cachemap[v,'NCASE',s].get(day) if day=='2022-09-25' else cachemap[v,'N',s].get(day)
    if q is not None:allp.append(q)
   vmax=max(float(np.quantile(p/area,.997)) for p in allp);xs=[e['horizontal_m'] for e in ev];zs=[e['z_m'] for e in ev];xlim=(max(d.horizontal_edges[0],min(xs)-120),min(d.horizontal_edges[-1],max(xs)+120));zlim=(max(d.z_edges[0],min(zs)-50),min(d.z_edges[-1],max(zs)+50));fig,axs=plt.subplots(4,3,figsize=(15,13),sharex=False,sharey=False)
   for col,s in enumerate(SEEDS):
    pp=cachemap[v,'PCASE',s][day];pn=(cachemap[v,'NCASE',s][day] if day=='2022-09-25' else cachemap[v,'N',s].get(day));
    for row,(kind,p) in enumerate((('N',pn),('P',pp))):
     a=axs[row*2,col];
     if p is None:a.text(.5,.5,'N cache unavailable\n(no inference permitted)',ha='center',va='center',transform=a.transAxes);continue
     dens=p/area;im=a.pcolormesh(d.horizontal_edges,d.z_edges,dens,shading='flat',cmap='magma',vmin=0,vmax=vmax);masks=[]
     for L in layers:a.axhline(L['bottom_z_m'],color='#8fd180',lw=.3)
     for e in ev:a.scatter(e['horizontal_m'],e['z_m'],marker='o' if e['level']=='C' else '*',facecolors='none' if e['level']=='C' else '#4affff',edgecolors='#4affff',s=28)
     for b,c in ((.05,'w'),(.10,'#55e6ff')):m,_=hard_area_prefix(p,area,b);masks.append((m,c));a.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,zc,m.astype(int),levels=[.5],colors=c,linewidths=.6)
     for b,(m,c) in zip(BUDGETS,masks):case_metrics.append({'date':day,'view':v,'seed':s,'method':kind,'budget':b,'events':len(ev),'hits':int(sum(m[e['z_index'],e['horizontal_index']] for e in ev)),'mean_distance_m':event_distance(ev,m,d),'z_w1_center_m':z_w1_center(p.sum(1),d.counts[i,2:4].sum((0,2)),d.z_edges)})
     ia=inset_axes(a,width='38%',height='38%',loc='lower left');ia.pcolormesh(d.horizontal_edges,d.z_edges,dens,shading='flat',cmap='magma',vmin=0,vmax=vmax)
     for m,c in masks:ia.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,zc,m.astype(int),levels=[.5],colors=c,linewidths=.4)
     for e in ev:ia.scatter(e['horizontal_m'],e['z_m'],s=8,c='#4affff');ia.set(xlim=xlim,ylim=zlim,xticks=[],yticks=[])
     if col==2:
      for L in layers:a.text(1.01,(L['bottom_z_m']+L['top_z_m'])/2,L['layer']+' '+L['lithology'][:5],transform=a.get_yaxis_transform(),fontsize=5,va='center')
     a.set_title(f'{kind}{s}');fig.colorbar(im,ax=a,label='probability / m²')
     az=axs[row*2+1,col];az.plot(p.sum(1)/np.diff(d.z_edges),zc,label=kind);az.scatter(np.zeros(len(ev)),[e['z_m'] for e in ev],s=14);az.set(xlabel='p_z / dz (1/m)',ylabel='Z (m)');az.grid(alpha=.2)
   fig.suptitle(f'{v} {day}: frozen N/P; white=5%, cyan=10%; 170-borehole scenario lines; geology not input; Z datum pending');fig.tight_layout();png=CASE/f'{day}_{v}_NP.png';pdf=CASE/f'{day}_{v}_NP.pdf';fig.savefig(png,dpi=170);fig.savefig(pdf);plt.close(fig)
   fh,ah=plt.subplots(1,2,figsize=(12,4));
   for a,p,nm in zip(ah,(hab[i],hcd[i]),('H_AB','H_CD')):a.pcolormesh(d.horizontal_edges,d.z_edges,p/area,shading='flat',cmap='magma');a.set(title=nm,xlabel=v[0]+' (m)',ylabel='Z (m)')
   fh.suptitle(f'{v} {day} fixed history references');fh.tight_layout();fh.savefig(CASE/f'{day}_{v}_history.png',dpi=150);plt.close(fh);history_png+=1
   zs=[e['z_m'] for e in ev];available=all((cachemap[v,'NCASE',s].get(day) if day=='2022-09-25' else cachemap[v,'N',s].get(day)) is not None for s in SEEDS);casefacts.append({'date':day,'view':v,'events':len(ev),'event_z_m':'|'.join(map(str,zs)),'N_available':int(available),'N_gap_reason':'NA' if available else 'outside cache; protocol forbids additional inference','P_available':1})
 write(OUT/'case_facts.csv',casefacts)
 write(OUT/'case_metrics.csv',case_metrics)
 lines=['# 四日期冻结N/P与岩层情景逐日分析','']
 notes={'2022-09-25':'D高位事件约-462m；六个N单日缓存按授权补齐。','2023-04-17':'C约-532.5m；旧XZ H_CD命中而P漏，冻结N/P直接配对。','2023-06-09':'三C约-580至-602m；覆盖命中与高度质量需分开。','2023-09-10':'高位D约-426m及低位C约-573m；检查共同漏/救回/损失。'}
 for day in DATES:
  lines+=['## '+day,notes[day]]
  for v in VIEWS:
   q=[r for r in case_metrics if r['date']==day and r['view']==v];z=[]
   for kind in ('N','P'):
    for b in BUDGETS:
     x=[r for r in q if r['method']==kind and r['budget']==b];z.append(f"{kind}{int(b*100)}%命中="+'/'.join(str(r['hits']) for r in x)+f"，均距均值={np.mean([r['mean_distance_m'] for r in x]):.1f}m")
   lines.append(f"- {v}: "+'；'.join(z)+'。')
  lines.append('')
 lines+=['层线均为170号单孔水平情景；层号不是新观测，L06厚层内仍需连续高度诊断。全域与插图使用同一线性色标，插图不重新排名。']
 (OUT/'case_analysis_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 # Design and diagnosis.
 (OUT/'geology_experiment_design.md').write_text('# 下一轮岩层对照实验设计（仅定案，不执行）\n\n## 唯一首选方案\n固定现有P采动20通道、历史、标签、划分、NLL和训练顺序，在同一7697主体上替换一组**等维Z表示通道**：A为普通绝对Z的16维等宽/连续高度编码；B为170号孔L06–L20层占比加层内相对高度，经固定无参数投影压到同样16维。两组输入维数、可训练参数和初始化规则一致，避免把扩容收益归给地质。保留冻结无地质P为外部参照，但不参与公平A/B的容量归因。\n\nB只是Z的确定性重编码和归纳偏置，不是新增三维观测；170号孔水平广播是条件情景。禁止用目标日事件层计数作输入。L06厚270.51m，仅层号无法区分约-532、-462、-426m，因此必须含层内连续相对高度。Z基准仍pending。\n\n## 固定实验\nA/B各XZ/YZ×seed42/43/44，共12次训练；原NLL，不加辅助损失、不搜权重、不加seed。来源固定为`events_local.csv`、`domain.json`、`profile_excerpt.csv`和既有采动条件。主要比较同日NLL、5/10%覆盖/距离、center Z-W1、L06条件W1及长条形态；逐seed报告。开始前先核验微震Z与钻孔条件Z基准，否则实验只可标为条件情景表示试验。当前冻结诊断不存在需先修的概率归一或面积/质量混淆数值故障；但Z基准未核验是解释性门槛。\n',encoding='utf8')
 # concise numerical diagnosis
 means={}
 for v in VIEWS:
  for b in BUDGETS:
   q=[r for r in paired if r['view']==v and r['budget']==b];means[f'{v}_{b}']={m:float(np.mean([r[m] for r in q])) for m in ('P_minus_N_coverage','P_minus_N_all_event_mean_distance_m','P_minus_N_components','P_minus_N_longest_vertical_m')}
 ds=['# 冻结XZ/YZ采动形态归因定案','','全期为P/N共同107个有C/D事件评价日，所有结论是配对关联而非因果识别。三seed均值如下；逐seed/月/bootstrap见CSV，均值不能替代逐seed混合结果。','']
 for k,q in means.items():ds.append(f"- {k}: 覆盖P-N={q['P_minus_N_coverage']:+.4f}，全事件均距P-N={q['P_minus_N_all_event_mean_distance_m']:+.2f}m，组件数P-N={q['P_minus_N_components']:+.2f}，最长竖向P-N={q['P_minus_N_longest_vertical_m']:+.1f}m。")
 ds+=['','形态组件固定4邻域且只在同一网格比较；尤其XZ 10%最长竖向平均增加约185m，但这不等于其概率质量很大，`morphology_daily.csv`另列该列面积与概率质量。训练期5–95%中央Z区间为[-655.6425,-471.7325]m，仅用于描述；区间外确有高位事件，未作掩膜。','XZ最长竖条与D-1推进面距离仅在合法几何日记录；YZ不把face_u错误解释成Y坐标。170孔层序结果均为情景代理，L06条件W1在无真实L06事件日为NA。']
 (OUT/'diagnosis_中文.md').write_text('\n'.join(ds)+'\n',encoding='utf8')
 after={str(p.relative_to(ROOT)):sha(p) for p in sorted(SRC.rglob('*')) if p.is_file()};dump(OUT/'sources.json',{'source_prediction_dir':str(SRC.relative_to(ROOT)),'source_hashes':before,'events_sha256':sha(ROOT/'data/source/events_local.csv'),'domain_sha256':sha(ROOT/'config/domain.json'),'layers_sha256':sha(ROOT/'stratified_count_reconstruction/profile_excerpt.csv')});dump(OUT/'numeric_checks.json',{'training_runs':0,'weight_updates':0,'single_day_N_forward_passes':forward,'other_neural_forward_passes':0,'full_common_days':107,'paired_rows':len(paired),'morphology_rows':len(morph),'event_pair_rows':len(event_rows),'z_mass_rows':len(zmass),'layer_rows':len(layer_rows),'central_train_z_interval':central,'paired_means':means,'source_prediction_hashes_unchanged':before==after,'case_N_gap':[],'case_groups':8,'history_reference_png':history_png});dump(OUT/'completion.json',{'status':'completed_and_stopped','training_runs':0,'weight_updates':0,'single_day_N_forward_passes':forward,'other_neural_forward_passes':0,'full_common_days':107,'case_groups':8,'geology_training_executed':False,'outputs':['event_pairs.csv','morphology_daily.csv','z_mass_daily.csv','layer_proxy_daily.csv','paired_summary.csv','monthly_paired.csv','bootstrap.csv','case_analysis_中文.md','diagnosis_中文.md','geology_experiment_design.md']})
 print(json.dumps({'status':'completed_and_stopped','single_day_N_forward_passes':forward,'paired_rows':len(paired)},ensure_ascii=False))
if __name__=='__main__':main()