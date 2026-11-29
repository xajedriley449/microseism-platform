"""只读已有P/A/B缓存，诊断高度表示退化；严格0训练、0神经前向。"""
from __future__ import annotations
import csv,hashlib,json,math,sys,pickle,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from vertical_projection_baseline import load_projection_data,hard_area_prefix,point_to_selected_rectangles
from vertical_mining_ablation import load_borehole170_layers,z_w1_center
from vertical_prediction_diagnostics import layer_overlap,continuous_layer,components,longest_vertical
from vertical_height_encoding_diagnosis import weighted_and_daily,layer_mass,event_pair_status,empirical_cdf

SRC=ROOT/'results/vertical_height_encoding_v1';PSRC=ROOT/'results/vertical_mining_ablation_v1';OUT=ROOT/'results/vertical_height_encoding_diagnosis_v1';CASE=OUT/'cases';FIG=OUT/'figures'
VIEWS=('XZ','YZ');SEEDS=(42,43,44);METHODS=('P','A','B');DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');BUDGETS=(.05,.10)
NPZ_CACHE={}
def progress(stage,**extra):print(json.dumps({'time':time.strftime('%Y-%m-%d %H:%M:%S'),'stage':stage,**extra},ensure_ascii=False),flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r));f=p.open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fields,restval='NA');w.writeheader();w.writerows(rows);f.close()
def npz(path):
 path=Path(path)
 if path not in NPZ_CACHE:
  with np.load(path) as q:NPZ_CACHE[path]={str(d):p.copy() for d,p in zip(q['days'],q['probabilities'])}
  progress('cache_loaded',file=str(path.relative_to(ROOT)),entries=len(NPZ_CACHE[path]))
 return NPZ_CACHE[path]
def pred(method,view,seed,split='evaluation'):
 return npz((PSRC/f'predictions_{view}_P_seed{seed}.npz') if method=='P' else (SRC/f'predictions_{split}_{method}_{view}_seed{seed}.npz'))
def case_pred(method,view,seed,day):
 if method=='P':return npz(PSRC/f'conditioned_case_review/predictions_{view}_P_seed{seed}.npz')[day]
 split='validation' if day=='2022-09-25' else 'evaluation';return pred(method,view,seed,split)[day]
def distance(e,mask,d):return point_to_selected_rectangles(e['horizontal_m'],e['z_m'],mask,d.horizontal_edges,d.z_edges)
def training_best(path):
 r=read(path);best=min((x for x in r if x['validation_nll'] not in ('NA','')),key=lambda x:float(x['validation_nll']));return int(best['epoch']),float(best['validation_nll']),int(r[-1]['epoch'])
def source_hashes():
 paths=sorted([p for base in (SRC,PSRC) for p in base.rglob('*') if p.is_file()]);return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def main():
 OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'running.lock'
 if lock.exists():raise RuntimeError(f'active/stale lock exists: {lock}; inspect process before removing')
 lock.write_text(json.dumps({'pid':os.getpid(),'started':time.time()}),encoding='utf8')
 try:_main()
 finally:lock.unlink(missing_ok=True)
def _main():
 before=source_hashes();CASE.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);chunks=OUT/'_chunks';chunks.mkdir(exist_ok=True);layers=load_borehole170_layers();central=json.loads((ROOT/'results/vertical_prediction_diagnostics_v1/numeric_checks.json').read_text(encoding='utf8'))['central_train_z_interval'];progress('start',pid=os.getpid(),training=0,neural_forward=0)
 # 选择记录：P仅使用已有历史和评价汇总，不制造不存在的验证空间缓存。
 ab_summary=read(SRC/'summary_metrics.csv');p_summary=read(PSRC/'summary_metrics.csv');runs=read(SRC/'training_runs.csv');pruns=read(PSRC/'training_runs.csv');selection=[]
 for v in VIEWS:
  for s in SEEDS:
   for m in METHODS:
    if m=='P':ep,val,last=training_best(PSRC/f'{v}_seed{s}_training_history.csv');run=next(x for x in pruns if x['view']==v and int(x['seed'])==s)
    else:ep,val,last=training_best(SRC/f'{m}_{v}_seed{s}_training_history.csv');run=next(x for x in runs if x['method']==m and x['view']==v and int(x['seed'])==s)
    if m=='P':q=next(x for x in p_summary if x['view']==v and x['method']=='P' and int(x['seed'])==s and x['subset']=='CD');ev={'nll':q['nll'],'coverage':q['coverage_5pct'],'w1':q['z_w1_center_m']}
    else:q=next(x for x in ab_summary if x['split']=='evaluation' and x['view']==v and x['method']==m and int(x['seed'])==s and x['subset']=='CD');ev={'nll':q['nll'],'coverage':q['coverage_0p05'],'w1':q['z_w1_center_m']}
    selection.append({'view':v,'method':m,'seed':s,'parameters':7697 if m=='P' else 10001,'best_epoch':ep,'last_epoch':int(run['last_epoch']),'best_validation_nll':val,'evaluation_nll':ev['nll'],'evaluation_coverage_5pct':ev['coverage'],'evaluation_z_w1_center_m':ev['w1'],'P_validation_spatial_metrics_available':0 if m=='P' else 'NA'})
 write(OUT/'selection_review.csv',selection)
 # 缓存诊断。
 daily=[];height=[];dreview=[];store={}
 for v in VIEWS:
  d=load_projection_data(v);zc=(d.z_edges[:-1]+d.z_edges[1:])/2;over=layer_overlap(d.z_edges,layers)[:-1];th=np.array([L['top_z_m']-L['bottom_z_m'] for L in layers]);area=d.cell_areas
  for split in ('validation','evaluation'):
   chunk=chunks/f'{v}_{split}.pkl'
   if chunk.exists():
    with chunk.open('rb') as f:q=pickle.load(f)
    daily.extend(q['daily']);height.extend(q['height']);dreview.extend(q['dreview']);progress('chunk_reused',view=v,split=split,daily=len(q['daily']),height=len(q['height']));continue
   d0,h0,r0=len(daily),len(height),len(dreview)
   methods=('A','B') if split=='validation' else METHODS
   maps={(m,s):pred(m,v,s,split) for m in methods for s in SEEDS};days=sorted(set.intersection(*(set(x) for x in maps.values())))
   for day_no,day in enumerate(days,1):
    i=list(d.days).index(day);events=[e for e in d.events[i] if e['level_index']>=2];truth=d.counts[i,2:4].sum(0);tz=truth.sum(1)
    for s in SEEDS:
     masks={}
     for m in methods:
      p=maps[m,s][day];store[v,m,s,split,day]=p;pz=p.sum(1);lm,ld=layer_mass(pz,over,th)
      for j,L in enumerate(layers):
       lev=[e for e in events if continuous_layer(e['z_m'],layers)==j];height.append({'split':split,'view':v,'method':m,'seed':s,'date':day,'layer':L['layer'],'thickness_m':th[j],'predicted_mass':lm[j],'mass_per_m':ld[j],'true_events':len(lev),'true_event_fraction':len(lev)/len(events),'mass_minus_true_fraction':lm[j]-len(lev)/len(events),'layer_height_mae_m':float(np.mean(abs(np.asarray([e['z_m'] for e in lev])-sum(pz*over[j]*zc)/sum(pz*over[j])))) if lev and sum(pz*over[j]) else 'NA'})
      for b in BUDGETS:
       mask,_=hard_area_prefix(p,area,b);masks[m,b]=mask;miss=[e for e in events if not mask[e['z_index'],e['horizontal_index']]];co=components(mask,area,d.z_edges);_,long,j=longest_vertical(mask,d.z_edges);lo,hi=central[v];inside=(zc>=lo)&(zc<=hi)
       daily.append({'split':split,'view':v,'method':m,'seed':s,'date':day,'subset':'CD','events':len(events),'budget':b,'hits':sum(mask[e['z_index'],e['horizontal_index']] for e in events),'coverage':sum(mask[e['z_index'],e['horizontal_index']] for e in events)/len(events),'all_event_mean_distance_m':np.mean([distance(e,mask,d) for e in events]),'miss_mean_distance_m':np.mean([distance(e,mask,d) for e in miss]) if miss else 0,'nll':float(-np.sum(truth*np.log(np.maximum(p,np.finfo(float).tiny)))/len(events)),'z_w1_center_m':z_w1_center(pz,tz,d.z_edges),'bottom_L18_L20_mass':float(lm[12:15].sum()),'train_central_mass':float(pz[inside].sum()),'selected_probability_mass':float(p[mask].sum()),'horizontal_span_m':float(np.diff(d.horizontal_edges)[mask.any(0)].sum()),'longest_vertical_m':long,**co})
     if split=='evaluation':
      for e in [x for x in events if x['level']=='D']:
       row={'view':v,'date':day,'event_id':e['event_id'],'source_row':e['source_row'],'z_m':e['z_m'],'layer':layers[continuous_layer(e['z_m'],layers)]['layer']}
       for b in BUDGETS:
        st=event_pair_status(e,{m:masks[m,b] for m in METHODS})
        for m in METHODS:row[f'seed{s}_{m}_{int(b*100)}pct_hit']=st[f'{m}_hit'];row[f'seed{s}_{m}_{int(b*100)}pct_distance_m']=distance(e,masks[m,b],d)
        row[f'seed{s}_B_vs_A_{int(b*100)}pct']=st['B_vs_A'];row[f'seed{s}_B_vs_P_{int(b*100)}pct']=st['B_vs_P']
       dreview.append(row)
    if day_no==1 or day_no%20==0 or day_no==len(days):progress('aggregate_progress',view=v,split=split,day=day_no,total_days=len(days))
   q={'daily':daily[d0:],'height':height[h0:],'dreview':dreview[r0:]}
   tmp=chunk.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(q,protocol=pickle.HIGHEST_PROTOCOL));tmp.replace(chunk);progress('chunk_saved',view=v,split=split,daily=len(q['daily']),height=len(q['height']))
 write(OUT/'height_mass_comparison.csv',height)
 # 每个D事件/视图合并三个seed字段。
 merged={}
 for r in dreview:
  k=(r['view'],r['event_id']);merged.setdefault(k,{}).update(r)
 write(OUT/'D_event_review.csv',merged.values())
 # 聚合并列P/A/B及三种配对，保留日等权/事件加权。
 diag=[]
 for split in ('validation','evaluation'):
  for v in VIEWS:
   for m in (('A','B') if split=='validation' else METHODS):
    for s in SEEDS:
     for b in BUDGETS:
      rr=[r for r in daily if (r['split'],r['view'],r['method'],r['seed'],r['budget'])==(split,v,m,s,b)]
      row={'split':split,'view':v,'method':m,'seed':s,'budget':b,'days':len(rr),'events':sum(r['events'] for r in rr)}
      for x in ('nll','coverage','all_event_mean_distance_m','miss_mean_distance_m','z_w1_center_m','bottom_L18_L20_mass','train_central_mass','selected_probability_mass','horizontal_span_m','longest_vertical_m'):
       row[f'{x}_day_equal'],row[f'{x}_event_weighted']=weighted_and_daily(rr,x)
      diag.append(row)
 # 显式配对差值；同view/seed/budget/split后相减，不把seed当事件。
 metrics=[k for k in diag[0] if k.endswith(('_day_equal','_event_weighted'))]
 for split in ('validation','evaluation'):
  pairs=(('B','A'),) if split=='validation' else (('B','A'),('A','P'),('B','P'))
  for v in VIEWS:
   for s in SEEDS:
    for b in BUDGETS:
     for new,old in pairs:
      a=next(r for r in diag if (r['split'],r['view'],r['method'],r['seed'],r['budget'])==(split,v,new,s,b));z=next(r for r in diag if (r['split'],r['view'],r['method'],r['seed'],r['budget'])==(split,v,old,s,b));diag.append({'split':split,'view':v,'method':f'{new}-{old}','seed':s,'budget':b,'days':a['days'],'events':a['events'],**{x:a[x]-z[x] for x in metrics}})
 write(OUT/'paired_diagnostics.csv',diag)
 # 训练/验证曲线。
 fig,ax=plt.subplots(2,3,figsize=(14,8),sharex=False)
 for i,v in enumerate(VIEWS):
  for col,s in enumerate(SEEDS):
   a=ax[i,col]
   for m,c in zip(METHODS,('#777','#1f77b4','#d62728')):
    path=(PSRC/f'{v}_seed{s}_training_history.csv') if m=='P' else (SRC/f'{m}_{v}_seed{s}_training_history.csv');r=read(path);a.plot([int(x['epoch']) for x in r],[float(x['validation_nll']) for x in r],label=m,color=c)
   a.set(title=f'{v} seed{s}',xlabel='epoch',ylabel='validation event-weighted NLL');a.legend()
 fig.tight_layout();fig.savefig(FIG/'validation_selection_curves.png',dpi=190);fig.savefig(FIG/'validation_selection_curves.pdf');plt.close(fig)
 # 8组增强案例图。
 figure=[];case_lines=['# 固定日期P/A/B只读诊断','']
 for v in VIEWS:
  d=load_projection_data(v);area=d.cell_areas;zc=(d.z_edges[:-1]+d.z_edges[1:])/2
  for day in DATES:
   target=CASE/f'{day}_{v}_diagnosis.png';target_pdf=CASE/f'{day}_{v}_diagnosis.pdf'
   if target.exists() and target_pdf.exists():figure.append({'date':day,'view':v,'png':str(target.relative_to(OUT)),'pdf':str(target_pdf.relative_to(OUT))});progress('figure_reused',view=v,date=day);continue
   i=list(d.days).index(day);events=[e for e in d.events[i] if e['level_index']>=2];ps={(m,s):case_pred(m,v,s,day) for m in METHODS for s in SEEDS};vmax=max(float(np.quantile(p/area,.997)) for p in ps.values());xs=[e['horizontal_m'] for e in events];zs=[e['z_m'] for e in events];xlim=(max(d.horizontal_edges[0],min(xs)-100),min(d.horizontal_edges[-1],max(xs)+100));zlim=(max(d.z_edges[0],min(zs)-45),min(d.z_edges[-1],max(zs)+45));fig,axs=plt.subplots(6,3,figsize=(15,17));facts=[]
   for col,s in enumerate(SEEDS):
    for mi,m in enumerate(METHODS):
     p=ps[m,s];dens=p/area;a=axs[mi*2,col];im=a.pcolormesh(d.horizontal_edges,d.z_edges,dens,shading='flat',cmap='magma',vmin=0,vmax=vmax)
     for L in layers:a.axhline(L['bottom_z_m'],color='#78d27a',lw=.25)
     masks={}
     for b,c in ((.05,'white'),(.10,'cyan')):m0,_=hard_area_prefix(p,area,b);masks[b]=m0;a.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,zc,m0,levels=[.5],colors=c,linewidths=.6)
     for e in events:a.scatter(e['horizontal_m'],e['z_m'],marker='o' if e['level']=='C' else '*',facecolors='none' if e['level']=='C' else 'cyan',edgecolors='cyan',s=30)
     ia=inset_axes(a,width='38%',height='38%',loc='lower left');ia.pcolormesh(d.horizontal_edges,d.z_edges,dens,shading='flat',cmap='magma',vmin=0,vmax=vmax)
     for b,c in ((.05,'white'),(.10,'cyan')):ia.contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,zc,masks[b],levels=[.5],colors=c,linewidths=.4)
     for e in events:ia.scatter(e['horizontal_m'],e['z_m'],s=9,c='cyan');ia.set(xlim=xlim,ylim=zlim,xticks=[],yticks=[])
     if col==2:
      for L in layers:a.text(1.01,(L['top_z_m']+L['bottom_z_m'])/2,L['layer']+' '+L['lithology'][:4],transform=a.get_yaxis_transform(),fontsize=5,va='center')
     a.set_title(f'{m} seed{s}');fig.colorbar(im,ax=a,label='probability / m²')
     az=axs[mi*2+1,col];pz=p.sum(1);az.plot(pz/np.diff(d.z_edges),zc,color='tab:red',label='density');az.set(xlabel='p_z/dz (1/m)',ylabel='Z (m)');ac=az.twiny();ac.plot(np.cumsum(pz),zc,color='tab:blue',label='pred CDF');ac.plot(empirical_cdf(zc,[e['z_m'] for e in events]),zc,color='k',ls='--',label='true ECDF');ac.set_xlabel('CDF');az.scatter(np.zeros(len(events)),[e['z_m'] for e in events],s=12,c='cyan');
     for b in BUDGETS:facts.append(f"{m}{s} {int(b*100)}%={sum(masks[b][e['z_index'],e['horizontal_index']] for e in events)}/{len(events)}")
   fig.suptitle(f'{v} {day}; full domain + fixed local inset; white 5%, cyan 10%; layers are 170-borehole overlay for P/A');fig.tight_layout();png=target;pdf=target_pdf;fig.savefig(png,dpi=165);fig.savefig(pdf);plt.close(fig);figure.append({'date':day,'view':v,'png':str(png.relative_to(OUT)),'pdf':str(pdf.relative_to(OUT))});case_lines+=['## '+day+' '+v,'；'.join(facts),''];progress('figure_saved',view=v,date=day)
 write(OUT/'figure_index.csv',figure);(OUT/'case_analysis_中文.md').write_text('\n'.join(case_lines),encoding='utf8')
 # 精确总体与结论。
 overall={}
 for v in VIEWS:
  overall[v]={}
  for m in METHODS:
   rr=[r for r in diag if r['split']=='evaluation' and r['view']==v and r['method']==m and r['budget']==.05];overall[v][m]={x:float(np.mean([r[x] for r in rr])) for x in ('nll_event_weighted','coverage_event_weighted','z_w1_center_m_event_weighted','bottom_L18_L20_mass_event_weighted','train_central_mass_event_weighted')}
 rev=[r for r in selection if r['view']=='YZ' and r['method'] in ('A','B')];revtxt='；'.join(f"{r['method']} seed{r['seed']} val={float(r['best_validation_nll']):.6f}, eval={float(r['evaluation_nll']):.6f}" for r in rev)
 ds=['# 高度表示退化只读诊断','',f'YZ选择记录：{revtxt}。A/B seed44均为三个seed中验证最好、评价最差；这是固定选模后的排序反转，不能据此改选epoch或证明概念漂移。','']
 for v in VIEWS:
  for m in METHODS:q=overall[v][m];ds.append(f"- {v} {m}: NLL={q['nll_event_weighted']:.6f}，5%覆盖={q['coverage_event_weighted']:.4%}，Z-W1={q['z_w1_center_m_event_weighted']:.2f}m，L18-L20质量={q['bottom_L18_L20_mass_event_weighted']:.4f}，训练中央高度质量={q['train_central_mass_event_weighted']:.4f}。")
 ds+=['','B-A在XZ/YZ均改善主指标，但B-P显示XZ接近、YZ仍明显退化；P与A/B容量不同，B-P不能归因于层界本身。层质量、真实比例、单位厚度质量和逐日变化见CSV。固定高度带/底部质量变化与漏报只作为描述关联。','D仅10个事件，逐事件三seed的P/A/B命中和距离见D_event_review.csv；案例图与case_analysis给出四日事实，不用CD均值替代D。','未发现可由缓存识别的数值归一错误；验证-评价反转、训练样本有限、表示容量变化和时序分布差异均无法由本轮只读材料单独区分。唯一后续建议：若另行授权，先固定当前缓存口径做预注册的时间分块稳健性复核，不立即增加新模型。','170孔B是单孔层序确定性Z重编码；Z绝对基准仍pending。']
 (OUT/'diagnosis_中文.md').write_text('\n'.join(ds)+'\n',encoding='utf8');(OUT/'stage_summary_中文.md').write_text('\n'.join(ds)+'\n\n本轮训练0、权重更新0、神经前向0，完成后停止。\n',encoding='utf8')
 after=source_hashes();dump(OUT/'sources.json',{'height_encoding_sources':before,'events_sha256':sha(ROOT/'data/source/events_local.csv'),'domain_sha256':sha(ROOT/'config/domain.json'),'layers_sha256':sha(ROOT/'stratified_count_reconstruction/profile_excerpt.csv')});checks={'training_runs':0,'optimizer_updates':0,'neural_forward_passes':0,'source_hashes_unchanged':before==after,'selection_rows':len(selection),'height_mass_rows':len(height),'paired_rows':len(diag),'D_event_rows':len(merged),'case_png':len(list(CASE.glob('*.png'))),'case_pdf':len(list(CASE.glob('*.pdf'))),'case_groups':len(figure),'npz_files_decompressed_once':len(NPZ_CACHE),'overall':overall};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',{'status':'completed_and_stopped',**checks});progress('completed_and_stopped',training=0,neural_forward=0,case_groups=len(figure))
if __name__=='__main__':main()