"""只读12份冻结N/P缓存与冻结动态/静态高度边缘的同口径对照。"""
from __future__ import annotations
import csv,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
import numpy as np,pandas as pd
from dynamic_height_neural_comparison import *
from vertical_projection_baseline import load_projection_data,valid_days,sha256

OUT=ROOT/'results/dynamic_height_neural_comparison_v1';FIG=OUT/'figures';CASE=OUT/'cases';LOCK=OUT/'running.lock';VM=ROOT/'results/vertical_mining_ablation_v1';DM=ROOT/'results/dynamic_layer_memory_v1';DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);f=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),restval='NA');w.writeheader();w.writerows(rows);f.close()
def sources():
 ps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',DM/'selection.json',DM/'frozen_predictions.npz',ROOT/'results/vertical_height_encoding_v1/encoding_spec.json']+[VM/f'predictions_{v}_{k}_seed{s}.npz' for v in ('XZ','YZ') for k in ('N','P') for s in (42,43,44)]
 return {str(p.relative_to(ROOT)):sha256(p) for p in ps}
def weighted(rows,metric):
 w=np.array([r['events'] for r in rows]);return float(np.average([r[metric] for r in rows],weights=w))
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);CASE.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('running.lock exists')
 LOCK.write_text(str(time.time()));before=sources();dump(OUT/'source_manifest.json',before)
 try:
  d=load_projection_data('XZ');days=list(map(str,d.days));ze=d.z_edges;dz=np.diff(ze);ids=valid_days(d,'evaluation');assert len(ids)==107 and sum(d.counts[i,2:4].sum() for i in ids)==139
  dyn=np.load(DM/'frozen_predictions.npz');dynamic_full={k:np.asarray(dyn[k],float) for k in ('static_A','static_B','dynamic_A','dynamic_B')};dyn.close();methodz={k:v[ids] for k,v in dynamic_full.items()}
  neural_days=None;availability=[]
  for view in ('XZ','YZ'):
   for kind in ('N','P'):
    for seed in (42,43,44):
     path=VM/f'predictions_{view}_{kind}_seed{seed}.npz';z=np.load(path);ds=list(map(str,z['days']));di=z['day_indices'].astype(int);p=z_marginal(z['probabilities']);z.close();assert di.tolist()==ids and ds==[days[i] for i in ids];methodz[f'{view}_{kind}{seed}']=p;availability.append({'method':f'{view}_{kind}{seed}','days':len(ds),'events':139,'shape':str(p.shape),'available':True,'npz_loads':1})
  protocol={'task':'dynamic_height_neural_comparison_v1','training':0,'optimizer_updates':0,'neural_forward':0,'dynamic':'frozen CD_tau60','neural':'vertical_mining_ablation frozen N/P seeds42/43/44','evaluation_days':107,'events':{'C':129,'D':10,'CD':139},'metrics':'common 75-cell Z grid; neural p_z=sum horizontal probability mass','budgets':[.05,.10,.20],'bootstrap':{'unit':'month','replicates':2000,'seed':20261115},'cases':DATES,'2022_case_neural':'NA; no N full cache, no forward allowed','interpretation':'exploratory on existing evaluation; no fusion'};dump(OUT/'protocol.json',protocol);write(OUT/'availability.csv',availability)
  dump(OUT/'preflight.json',{'status':'passed','neural_files':12,'npz_loads_each':1,'dynamic_methods':4,'common_days':107,'CD':139,'C':129,'D':10,'z_cells':75,'last_dz_m':dz[-1],'source_hashes_before':before})
  daily=[];events=[]
  for name,pred in methodz.items():
   view=name.split('_')[0] if name.startswith(('XZ_','YZ_')) else 'shared';family='dynamic' if name.startswith('dynamic') else 'static' if name.startswith('static') else name.split('_')[1][0];seed=int(name[-2:]) if name.startswith(('XZ_','YZ_')) else 'NA'
   for j,i in enumerate(ids):
    for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
     r=daily_metrics(pred[j],d.events[i],ze,lev)
     if r:daily.append({'date':days[i],'month':days[i][:7],'method':name,'view':view,'family':family,'seed':seed,'subset':subset,**r})
    for e,r in zip([e for e in d.events[i] if e['level_index']>=2],event_metrics(pred[j],[e for e in d.events[i] if e['level_index']>=2],ze)):
     events.append({'date':days[i],'method':name,'view':view,'family':family,'seed':seed,**r})
  write(OUT/'daily_metrics.csv',daily);write(OUT/'event_metrics.csv',events);write(OUT/'D_event_review.csv',[r for r in events if r['level']=='D'])
  # physical layer masses
  spec=json.loads((ROOT/'results/vertical_height_encoding_v1/encoding_spec.json').read_text(encoding='utf8'));layers=spec['B'];ov=layer_overlap(ze,layers);lm=[]
  for name,pred in methodz.items():
   for j,i in enumerate(ids):
    q=ov@pred[j];ev=[e for e in d.events[i] if e['level_index']>=2];bottom=sum(e['z_m']<=layers[12]['top_z_m'] for e in ev)/len(ev)
    lm.append({'date':days[i],'method':name,'events':len(ev),'L06_mass':q[0],'L18_L20_mass':q[12:].sum(),'L18_L20_true_fraction':bottom})
  write(OUT/'layer_mass_daily.csv',lm)
  # summaries and dynamic-vs-neural pairs
  summary=[]
  for name in methodz:
   for sub in ('C','D','CD'):
    q=[r for r in daily if r['method']==name and r['subset']==sub];summary.append({'method':name,'subset':sub,**{m:weighted(q,m) for m in ('probability_nll','density_nll','center_w1_m','coverage_0p05','coverage_0p1','coverage_0p2','distance_0p05_m','distance_0p1_m')}})
  write(OUT/'summary_metrics.csv',summary);S={(r['method'],r['subset']):r for r in summary};pairs=[]
  for dynname in ('dynamic_A','dynamic_B'):
   for view in ('XZ','YZ'):
    for kind in ('N','P'):
     for seed in (42,43,44):
      neu=f'{view}_{kind}{seed}'
      for sub in ('C','D','CD'):pairs.append({'dynamic':dynname,'neural':neu,'view':view,'family':kind,'seed':seed,'subset':sub,**{f'delta_{m}':S[dynname,sub][m]-S[neu,sub][m] for m in ('density_nll','center_w1_m','coverage_0p05','coverage_0p1')}})
  write(OUT/'paired_summary.csv',pairs)
  # event complementarity; same event is one row with seed hit count
  E={(r['date'],r['source_row'],r['method']):r for r in events};comp=[]
  base=[r for r in events if r['method']=='dynamic_A']
  for r in base:
   for view in ('XZ','YZ'):
    for kind in ('N','P'):
     for f in ('0p05','0p1'):
      hs=[E[r['date'],r['source_row'],f'{view}_{kind}{s}'][f'hit_{f}'] for s in (42,43,44)];comp.append({'date':r['date'],'source_row':r['source_row'],'event_id':r['event_id'],'level':r['level'],'z_m':r['z_m'],'view':view,'family':kind,'budget':f,'dynamic_A_hit':r[f'hit_{f}'],'neural_seed_hits':sum(hs),'seed_pattern':''.join(map(str,hs)),'dynamic_hit_neural_all_miss':int(r[f'hit_{f}'] and sum(hs)==0),'dynamic_miss_neural_any_hit':int(not r[f'hit_{f}'] and sum(hs)>0)})
  write(OUT/'complementarity.csv',comp)
  # monthly paired and common-month bootstrap of seed-mean deltas
  month=[]
  for dynname in ('dynamic_A','dynamic_B'):
   for view in ('XZ','YZ'):
    for kind in ('N','P'):
     for seed in (42,43,44):
      for mo in sorted({r['month'] for r in daily}):
       a=[r for r in daily if r['method']==dynname and r['subset']=='CD' and r['month']==mo];b=[r for r in daily if r['method']==f'{view}_{kind}{seed}' and r['subset']=='CD' and r['month']==mo];row={'dynamic':dynname,'view':view,'family':kind,'seed':seed,'month':mo,'events':sum(x['events'] for x in a)}
       for m in ('density_nll','center_w1_m','coverage_0p05','coverage_0p1'):row['delta_'+m]=weighted(a,m)-weighted(b,m)
       month.append(row)
  write(OUT/'monthly_pairs.csv',month);rng=np.random.default_rng(20261115);boots=[]
  for dynname in ('dynamic_A','dynamic_B'):
   for view in ('XZ','YZ'):
    for kind in ('N','P'):
     q=[r for r in month if (r['dynamic'],r['view'],r['family'])==(dynname,view,kind)];mos=sorted({r['month'] for r in q})
     for metric in ('density_nll','center_w1_m','coverage_0p05','coverage_0p1'):
      vals=[]
      for _ in range(2000):
       take=rng.choice(mos,len(mos),replace=True);seedvals=[]
       for s in (42,43,44):
        z=[r for mo in take for r in q if r['month']==mo and r['seed']==s];seedvals.append(sum(r['events']*r['delta_'+metric] for r in z)/sum(r['events'] for r in z))
       vals.append(np.mean(seedvals))
      dirs=[next(x['delta_'+metric] for x in pairs if x['dynamic']==dynname and x['neural']==f'{view}_{kind}{s}' and x['subset']=='CD') for s in (42,43,44)];boots.append({'dynamic':dynname,'view':view,'family':kind,'metric':metric,'mean':np.mean(vals),'q025':np.quantile(vals,.025),'q975':np.quantile(vals,.975),'seed42_delta':dirs[0],'seed43_delta':dirs[1],'seed44_delta':dirs[2],'replicates':2000,'seed':20261115})
  write(OUT/'monthly_bootstrap.csv',boots)
  np.savez_compressed(OUT/'z_marginals.npz',days=np.array([days[i] for i in ids]),z_edges=ze,**methodz)
  # overview 4 pairs
  pcd=[r for r in pairs if r['subset']=='CD'];fig,axs=plt.subplots(2,2,figsize=(11,8))
  for ax,(metric,title) in zip(axs.ravel(),[('delta_density_nll','动态-神经 Z密度NLL'),('delta_center_w1_m','动态-神经 center W1(m)'),('delta_coverage_0p05','动态-神经 5%覆盖'),('delta_coverage_0p1','动态-神经 10%覆盖')]):
   for x,dn in enumerate(('dynamic_A','dynamic_B')):
    q=[r for r in pcd if r['dynamic']==dn];ax.scatter([x+(-.18 if r['view']=='XZ' else .18)+(-.04 if r['family']=='N' else .04) for r in q],[r[metric] for r in q],label=dn if x==0 else None,s=22)
   ax.axhline(0,c='k',lw=.7);ax.set_xticks([0,1],['动态A','动态B']);ax.set_title(title)
  fig.tight_layout();fig.savefig(FIG/'main_metrics.png',dpi=180);fig.savefig(FIG/'main_metrics.pdf');plt.close(fig)
  fig,ax=plt.subplots(figsize=(10,4));
  for key,c in [(('dynamic_A','XZ','P'),'#d62728'),(('dynamic_A','YZ','P'),'#1f77b4')]:
   q=[r for r in month if (r['dynamic'],r['view'],r['family'])==key];mos=sorted({r['month'] for r in q});ax.plot(mos,[np.mean([r['delta_density_nll'] for r in q if r['month']==m]) for m in mos],label='_'.join(key),color=c)
  ax.axhline(0,c='k',lw=.7);ax.tick_params(axis='x',rotation=60);ax.set_title('逐月动态A-P三seed平均Z密度NLL差');ax.legend();fig.tight_layout();fig.savefig(FIG/'monthly_delta.png',dpi=180);fig.savefig(FIG/'monthly_delta.pdf');plt.close(fig)
  ldf=pd.DataFrame(lm);fig,ax=plt.subplots(figsize=(11,4));
  for name in ('dynamic_A','dynamic_B','XZ_P42','YZ_P42'):ax.plot(ldf[ldf.method==name].date,ldf[ldf.method==name].L18_L20_mass,label=name,lw=.8)
  t=ldf[ldf.method=='dynamic_A'];ax.scatter(t.date,t.L18_L20_true_fraction,c='k',s=8,label='真实');ax.tick_params(axis='x',rotation=70,labelsize=6);ax.set_title('L18–L20质量与真实占比');ax.legend();fig.tight_layout();fig.savefig(FIG/'bottom_mass.png',dpi=180);fig.savefig(FIG/'bottom_mass.pdf');plt.close(fig)
  fig,ax=plt.subplots(figsize=(11,4));
  for name in ('dynamic_A','XZ_P42','YZ_P42'):
   p=methodz[name];ax.plot([days[i] for i in ids],np.argmax(p/dz,axis=1),label=name,lw=.8)
  ax.scatter([days[i] for i in ids for e in d.events[i] if e['level_index']>=2],[e['z_index'] for i in ids for e in d.events[i] if e['level_index']>=2],s=6,c='k',label='真实事件');ax.tick_params(axis='x',rotation=70,labelsize=6);ax.set_title('预测高度密度峰格与真实事件');ax.legend();fig.tight_layout();fig.savefig(FIG/'height_timeline.png',dpi=180);fig.savefig(FIG/'height_timeline.pdf');plt.close(fig)
  # 8 case pairs; 2022 explicitly missing neural
  case_rows=[];zc=(ze[:-1]+ze[1:])/2
  for day in DATES:
   for view in ('XZ','YZ'):
    fig,axs=plt.subplots(1,2,figsize=(11,6),sharey=True);di=days.index(day);ev=[e for e in d.events[di] if e['level_index']>=2]
    for name,c in [('dynamic_A','#d62728'),('dynamic_B','#ff7f0e'),('static_A','#777777'),('static_B','#aaaaaa')]:p=dynamic_full[name][di];axs[0].plot(p/dz,zc,label=name,c=c);axs[1].plot(np.cumsum(p),zc,label=name,c=c)
    neural_available=di in ids
    if neural_available:
     j=ids.index(di)
     for kind,ls in [('N','--'),('P','-')]:
      for seed in (42,43,44):p=methodz[f'{view}_{kind}{seed}'][j];axs[0].plot(p/dz,zc,ls=ls,lw=.7,label=f'{kind}{seed}');axs[1].plot(np.cumsum(p),zc,ls=ls,lw=.7,label=f'{kind}{seed}')
    for ax in axs:
     for e in ev:ax.axhline(e['z_m'],c='#00a6d6' if e['level']=='C' else '#2ca02c',lw=.8)
     for L in layers:ax.axhline(L['bottom_z_m'],c='#5a9f68',lw=.2)
    axs[0].set_title('Z密度');axs[1].set_title('CDF');axs[0].set_ylabel('Z(m)');axs[0].legend(fontsize=6,ncol=2);fig.suptitle(f'{day} {view}；神经缓存'+('可用' if neural_available else '缺失(不补前向)')+'；层界仅参照');fig.tight_layout();fig.savefig(CASE/f'{day}_{view}.png',dpi=180);fig.savefig(CASE/f'{day}_{view}.pdf');plt.close(fig);case_rows.append({'date':day,'view':view,'events':len(ev),'neural_available':neural_available,'note':'evaluation cache' if neural_available else 'NA: no N cache and forward forbidden'})
  write(OUT/'case_metrics.csv',case_rows);write(OUT/'figure_index.csv',[{'file':str(p.relative_to(OUT)),'bytes':p.stat().st_size} for p in sorted(list(OUT.rglob('*.png'))+list(OUT.rglob('*.pdf')))])
  # text based on exact tables
  lines=['# 动态高度记忆与冻结XZ/YZ神经预测：阶段总结','','本轮训练、优化器更新和神经前向均为0；12份神经NPZ各解压一次。动态A/B是各一个确定性预测，未复制成seed。','']
  for view in ('XZ','YZ'):
   for kind in ('N','P'):
    q=[r for r in pcd if r['dynamic']=='dynamic_A' and r['view']==view and r['family']==kind];lines.append(f"- 动态A - {view}{kind}：三seed密度NLL差 {[round(r['delta_density_nll'],4) for r in q]}，W1差 {[round(r['delta_center_w1_m'],2) for r in q]}，5%覆盖差 {[round(r['delta_coverage_0p05'],4) for r in q]}。")
  lines+=['','负NLL/W1差、正覆盖差表示动态A高度边缘更好。该比较只涉及条件Z边缘，不代表XZ/YZ二维完整空间收益；神经9日历史、动态长衰减记忆及P目标日采动输入均不同，不能将差异单独归因于架构或采动。动态A偏好是在既有评价后提出，本轮是探索性比较。','170孔层界对所有方法作参照，仅动态B实际按该边界组织；不能因动态A较好宣称岩层无价值。验证缓存不存在且未补前向。若跨seed/月方向与D表现仍有取舍，则不足以接入；本轮不实施融合。完成后停止。'];(OUT/'stage_summary_中文.md').write_text('\n'.join(lines),encoding='utf8')
  case=['# 固定案例分析','','2022-09-25无全年N缓存，按协议只画冻结动态/静态并将神经标NA；其余三日来自共同评价缓存。密度与CDF分轴，真实C/D为水平线，层界仅作170孔情景参照。','']
  for r in case_rows:case.append(f"- {r['date']} {r['view']}：CD事件{r['events']}；神经缓存{'可用' if r['neural_available'] else '不可用，未补推理'}。峰与尾部见图；案例仅作事后诊断，不替代全期结果。")
  (OUT/'case_analysis_中文.md').write_text('\n'.join(case),encoding='utf8')
  after=sources();checks={'status':'completed_and_stopped','training':0,'optimizer_updates':0,'neural_forward':0,'neural_npz_files':12,'npz_loads_each':1,'common_days':107,'events':139,'C':129,'D':10,'daily_rows':len(daily),'event_rows':len(events),'paired_rows':len(pairs),'bootstrap_rows':len(boots),'png':len(list(OUT.rglob('*.png'))),'pdf':len(list(OUT.rglob('*.pdf'))),'source_hashes_unchanged':before==after,'lock_released':True};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks)
  files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','running.lock'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
 except Exception as e:dump(OUT/'failure.json',{'status':'failed_and_stopped','error':repr(e),'traceback':traceback.format_exc()});raise
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()