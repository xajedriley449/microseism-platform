"""Read-only correction of count-field statistics and static reporting."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; PARENT=ROOT/'results/new6_count_field_integration_v1'; OUT=ROOT/'results/new6_count_field_reporting_correction_v1'; FIG=OUT/'figures'; TASK='new6_count_field_reporting_correction_v1'; SEEDS=('42','43','44')
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def wr(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loss(r):
 n=float(r['n_cd']);mu=float(r['mu']);pa=-math.expm1(-mu);a=abs(mu-n);return {'nll':mu-n*math.log(mu)+math.lgamma(n+1),'ae':a,'se':(mu-n)**2,'brier':(pa-(n>0))**2}

def statistics(rows):
 summary=[]; idx=defaultdict(list)
 for r in rows:
  if r['split'] in ('validation','evaluation'):idx[r['split'],r['method'],r['seed']].append(r)
 for (sp,m,s),q in idx.items():
  z=[loss(r) for r in q];mu=np.array([float(r['mu']) for r in q]);y=np.array([int(r['n_cd']) for r in q]);summary.append({'split':sp,'method':m,'seed':s,'days':len(q),'events':int(y.sum()),'active_days':int((y>0).sum()),'nll':np.mean([x['nll'] for x in z]),'mae':np.mean([x['ae'] for x in z]),'mse':np.mean([x['se'] for x in z]),'rmse':math.sqrt(np.mean([x['se'] for x in z])),'brier':np.mean([x['brier'] for x in z]),'mean_mu':mu.mean(),'mean_truth':y.mean(),'mean_bias':(mu-y).mean()})
 for sp in ('validation','evaluation'):
  for m in ('H','HM'):
   q=[r for r in summary if r['split']==sp and r['method']==m and r['seed'] in SEEDS];summary.append({'split':sp,'method':m,'seed':'mean',**{k:np.mean([float(r[k]) for r in q]) for k in ('days','events','active_days','nll','mae','mse','rmse','brier','mean_mu','mean_truth','mean_bias')}})
 return summary

def paired(rows):
 by={(r['split'],r['date'],r['method'],r['seed']):r for r in rows};daily=[];decomp=[];contrasts=(('HM','H'),('H','history9'),('HM','history9'))
 for sp in ('validation','evaluation'):
  dates=sorted({r['date'] for r in rows if r['split']==sp})
  for a,b in contrasts:
   for s in SEEDS:
    for d in dates:
     x=by[sp,d,a,s];y=by[sp,d,b,'NA' if b=='history9' else s];lx,ly=loss(x),loss(y);daily.append({'split':sp,'date':d,'seed':s,'contrast':a+'-'+b,'n_cd':x['n_cd'],'group':'active' if int(x['n_cd'])>0 else 'zero',**{f'delta_{k}':lx[k]-ly[k] for k in lx}})
 for sp in ('validation','evaluation'):
  total_days=len({r['date'] for r in daily if r['split']==sp})
  for contrast in [a+'-'+b for a,b in contrasts]:
   for s in SEEDS:
    q=[r for r in daily if r['split']==sp and r['contrast']==contrast and r['seed']==s]
    for g in ('zero','active'):
     z=[r for r in q if r['group']==g];decomp.append({'split':sp,'contrast':contrast,'seed':s,'group':g,'group_days':len(z),'period_days':total_days,**{f'mean_delta_{k}':np.mean([r[f'delta_{k}'] for r in z]) for k in ('nll','ae','se','brier')},**{f'period_contribution_{k}':sum(r[f'delta_{k}'] for r in z)/total_days for k in ('nll','ae','se','brier')}})
 return daily,decomp

def bootstrap(daily):
 rng=np.random.default_rng(20261116);out=[]
 for sp in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in daily if r['split']==sp})
  for contrast in ('HM-H','H-history9','HM-history9'):
   for group in ('all','zero','active'):
    for metric in ('nll','ae','se','brier'):
     vals=[]
     for _ in range(2000):
      pick=rng.integers(0,len(months),len(months));sv=[]
      for seed in SEEDS:
       q=[r for r in daily if r['split']==sp and r['contrast']==contrast and r['seed']==seed];sample=[r for i in pick for r in q if r['date'][:7]==months[i]]
       # contribution uses full sampled period denominator; group mean is not substituted.
       use=sample if group=='all' else [r for r in sample if r['group']==group];sv.append(sum(r[f'delta_{metric}'] for r in use)/len(sample))
      vals.append(np.mean(sv))
     out.append({'split':sp,'contrast':contrast,'group':group,'metric':metric,'resamples':2000,'bootstrap_seed':20261116,'q025':np.quantile(vals,.025),'median':np.median(vals),'q975':np.quantile(vals,.975)})
 return out

def calibration(rows):
 out=[];edges=np.linspace(0,1,11)
 for sp in ('validation','evaluation'):
  for m in ('H','HM','constant','history9'):
   seeds=SEEDS if m in ('H','HM') else ('NA',)
   for s in seeds:
    q=[r for r in rows if r['split']==sp and r['method']==m and r['seed']==s]
    for j in range(10):
     z=[r for r in q if (edges[j]<=float(r['p_any'])<(edges[j+1]) or (j==9 and float(r['p_any'])==1))]
     out.append({'split':sp,'method':m,'seed':s,'bin':j+1,'left':edges[j],'right':edges[j+1],'days':len(z),'mean_prediction':np.mean([float(r['p_any']) for r in z]) if z else 'NA','observed_rate':np.mean([int(r['n_cd'])>0 for r in z]) if z else 'NA'})
 return out

def joint(rows):
 parent=rd(PARENT/'joint_summary.csv');spatial={(r['split'],r['date'],r['seed']):(float(r['spatial_mass_nll_fixed_T']),float(r['joint_voxel_poisson_nll'])-float(r['count_poisson_nll'])-float(r['spatial_mass_nll_fixed_T'])) for r in parent if r['method']=='H×T'}
 out=[]
 for r in rows:
  if r['split'] not in ('validation','evaluation'):continue
  seeds=SEEDS if r['method'] in ('constant','history9') else (r['seed'],)
  for s in seeds:
   if s not in SEEDS:continue
   sm,fc=spatial[r['split'],r['date'],s];l=loss(r)['nll'];out.append({'split':r['split'],'date':r['date'],'mu_method':r['method'],'mu_seed':r['seed'],'spatial_arm':'T','spatial_seed':s,'n_cd':r['n_cd'],'mu':r['mu'],'count_poisson_nll_recomputed':l,'spatial_probability_mass_nll':sm,'voxel_factorial_constant':fc,'joint_voxel_poisson_nll_recomputed':l+sm+fc,'source':'current stored mu + parent stored T mass term and voxel factorial constant'})
 return out

def case_data():
 manifest=rd(PARENT/'cases/case_manifest.csv');events=rd(ROOT/'data/source/events_local.csv');em=rd(ROOT/'imported_results/triview_joint_field_v1/event_metrics.csv');out=[]
 for r in manifest:
  hits=[x for x in em if x['arm']=='T' and x['seed']=='42' and x['view']=='XYZ' and x['date']==r['date']]
  out.append({**r,'total_error':float(r['mu'])-int(r['true_count']),'spatial_events_checked':len(hits),'spatial_hit_0.05_count':sum(int(x['hit_0.05']) for x in hits),'spatial_hit_0.05_rate':np.mean([int(x['hit_0.05']) for x in hits]) if hits else 'not_checked'})
 return out,events

def figures(rows,summary,decomp,cal,cases,events):
 FIG.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.size':8});fm=[]
 def save(name,fig,desc):
  for ext in ('png','pdf'):p=FIG/f'{name}.{ext}';fig.savefig(p,dpi=180,bbox_inches='tight');fm.append({'figure':name,'format':ext,'path':str(p.relative_to(OUT)),'description':desc})
  plt.close(fig)
 # Daily date-axis prediction accuracy.
 for sp in ('validation','evaluation'):
  fig,ax=plt.subplots(figsize=(12,4));dates=sorted({r['date'] for r in rows if r['split']==sp});x=np.array(dates,dtype='datetime64[D]').astype(object);truth=[int(next(r['n_cd'] for r in rows if r['split']==sp and r['date']==d)) for d in dates];ax.step(x,truth,where='mid',color='k',label='Observed N',lw=.8)
  for m,c in (('H','tab:blue'),('HM','tab:orange')):
   a=np.array([[float(r['mu']) for r in rows if r['split']==sp and r['method']==m and r['seed']==s] for s in SEEDS]);ax.plot(x,a.mean(0),c=c,label=m+' seed mean');ax.fill_between(x,a.min(0),a.max(0),color=c,alpha=.18,label=m+' seed range')
  for m,ls in (('history9','--'),('constant',':')):ax.plot(x,[float(r['mu']) for r in rows if r['split']==sp and r['method']==m],ls,label=m)
  ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'));fig.autofmt_xdate();ax.set_ylabel('daily expected / observed count');ax.legend(ncol=4);ax.set_title(sp+' daily count accuracy (seed range is not a confidence interval)');save('daily_'+sp,fig,'Observed daily N, H/HM seed mean and range, fixed baselines')
 # Metrics and decomposition.
 fig,axs=plt.subplots(2,2,figsize=(10,7));q=[r for r in summary if r['split']=='evaluation' and (r['seed']=='mean' or r['seed']=='NA')]
 for ax,k in zip(axs.ravel(),('nll','mae','rmse','brier')):ax.bar([r['method'] for r in q],[float(r[k]) for r in q]);ax.set_title(k)
 save('evaluation_metrics',fig,'Evaluation metrics including both baselines')
 fig,axs=plt.subplots(1,2,figsize=(10,4));q=[r for r in decomp if r['split']=='evaluation' and r['contrast']=='HM-H'];
 for ax,k in zip(axs,('nll','se')):
  for i,g in enumerate(('zero','active')):z=[r for r in q if r['group']==g];ax.bar(np.arange(3)+(i-.5)*.3,[float(r['period_contribution_'+k]) for r in z],.3,label=g)
  ax.axhline(0,color='k',lw=.7);ax.set_xticks(range(3),SEEDS);ax.set_title('HM-H '+k+' full-period contribution');ax.legend()
 save('zero_active_contributions',fig,'Zero/active contribution; squared error is decomposed before RMSE')
 # Mean bias and reliability.
 fig,ax=plt.subplots(figsize=(6,4));ax.scatter([r['mean_truth'] for r in q if False],[])
 z=[r for r in summary if r['split']=='evaluation' and (r['seed']=='mean' or r['seed']=='NA')];ax.scatter([float(r['mean_truth']) for r in z],[float(r['mean_mu']) for r in z]);[ax.text(float(r['mean_truth']),float(r['mean_mu']),r['method']) for r in z];ax.axline((0,0),slope=1,color='k');ax.set_xlabel('observed mean count');ax.set_ylabel('mean predicted count');ax.set_title('Global mean bias (not a reliability curve)');save('global_mean_bias',fig,'Global mean bias only')
 fig,axs=plt.subplots(1,2,figsize=(10,4));
 for ax,sp in zip(axs,('validation','evaluation')):
  for m in ('H','HM','constant','history9'):
   z=[r for r in cal if r['split']==sp and r['method']==m and r['seed'] in ('42','NA') and r['days'] and r['mean_prediction']!='NA'];ax.plot([float(r['mean_prediction']) for r in z],[float(r['observed_rate']) for r in z],marker='o',label=m)
  ax.plot([0,1],[0,1],'k--');ax.set_title(sp+' fixed-width reliability (seed42 for H/HM)');ax.legend()
 save('reliability',fig,'Ten predeclared equal-width bins; empty bins omitted')
 # Cases with shared scales per view, real coordinates and points.
 dates=sorted({r['date'] for r in cases}); arrays={}; vmax={'XY':0,'XZ':0,'YZ':0}
 for d in dates:
  for m in ('H','HM'):
   a=np.load(PARENT/'cases'/f'{m}xT_seed42_{d}.npz');lam=a['expected_count'];arrays[d,m]=(a,lam);vmax['XY']=max(vmax['XY'],lam.sum(0).max());vmax['XZ']=max(vmax['XZ'],lam.sum(1).max());vmax['YZ']=max(vmax['YZ'],lam.sum(2).max())
 for d in dates:
  fig,axs=plt.subplots(2,3,figsize=(13,7));ev=[e for e in events if e['timestamp'][:10]==d and int(e['energy_band'])>=2]
  for i,m in enumerate(('H','HM')):
   a,lam=arrays[d,m];views=(('XY',lam.sum(0),a['x_edges'],a['y_edges'],'local x (m)','local y (m)'),('XZ',lam.sum(1),a['x_edges'],a['z_edges'],'local x (m)','z (m)'),('YZ',lam.sum(2),a['y_edges'],a['z_edges'],'local y (m)','z (m)'))
   mu=float(next(r['mu'] for r in cases if r['date']==d and r['method']==m+'×T'))
   for j,(v,z,xe,ye,xl,yl) in enumerate(views):
    ax=axs[i,j];pc=ax.pcolormesh(xe,ye,z,shading='flat',vmin=0,vmax=vmax[v]);
    for e in ev:
     level='D' if int(e['energy_band'])>=3 else 'C';xx=float(e['local_x_m'] if v!='YZ' else e['local_y_m']);yy=float(e['local_y_m'] if v=='XY' else e['z_m']);mark='x' if level=='D' else 'o';ax.scatter(xx,yy,marker=mark,facecolors='none' if mark=='o' else None,edgecolors='white' if mark=='o' else None,c='red' if mark=='x' else None,s=42,label=level if j==0 and i==0 else None); 
     if e['source_row']=='11789':ax.annotate('11789',(xx,yy),color='yellow',fontsize=7)
    ax.set(xlabel=xl,ylabel=yl,title=f'{m}×T {v}: μ={mu:.3f}, N={len(ev)}');fig.colorbar(pc,ax=ax,label='projected expected count per grid cell')
  if ev:axs[0,0].legend()
  else:axs[0,0].text(.02,.98,'No catalogued C/D event',transform=axs[0,0].transAxes,va='top',color='white')
  fig.suptitle(d+' seed42; scales fixed across all six dates and both methods within each view');save('case_'+d,fig,'Real grid edges, C circles/D crosses, shared per-view scale')
 return fm

def run():
 OUT.mkdir(parents=True,exist_ok=True);sources=[PARENT/x for x in ('daily_predictions.csv','count_summary.csv','joint_summary.csv','cases/case_manifest.csv','SHA256SUMS.txt')]+list((PARENT/'cases').glob('*.npz'))+[ROOT/'data/source/events_local.csv',ROOT/'imported_results/triview_joint_field_v1/event_metrics.csv'];before={str(p):sha(p) for p in sources};rows=rd(PARENT/'daily_predictions.csv');summary=statistics(rows);daily,decomp=paired(rows);boot=bootstrap(daily);cal=calibration(rows);jointv=joint(rows);cases,events=case_data();fm=figures(rows,summary,decomp,cal,cases,events)
 wr(OUT/'count_summary.csv',summary);wr(OUT/'daily_paired_errors.csv',daily);wr(OUT/'zero_active_decomposition.csv',decomp);wr(OUT/'monthly_bootstrap.csv',boot);wr(OUT/'calibration_bins.csv',cal);wr(OUT/'joint_verified.csv',jointv);wr(OUT/'case_metrics.csv',cases);wr(OUT/'figure_manifest.csv',fm)
 splits={sp:sorted({r['date'] for r in rows if r['split']==sp}) for sp in ('train','validation','evaluation')};truth={(sp,d):int(next(r['n_cd'] for r in rows if r['split']==sp and r['date']==d)) for sp in splits for d in splits[sp]};key_unique=len({(r['date'],r['method'],r['seed']) for r in rows})==len(rows);contrib=[]
 for sp in ('validation','evaluation'):
  for c in ('HM-H','H-history9','HM-history9'):
   for s in SEEDS:
    q=[r for r in daily if r['split']==sp and r['contrast']==c and r['seed']==s];z=[r for r in decomp if r['split']==sp and r['contrast']==c and r['seed']==s];contrib.extend(abs(sum(float(x['period_contribution_'+k]) for x in z)-np.mean([float(x['delta_'+k]) for x in q])) for k in ('nll','ae','se','brier'))
 by=defaultdict(dict)
 for r in jointv:by[r['split'],r['date'],r['spatial_seed']][r['mu_method']]=r
 jerr=[]
 for z in by.values():
  if 'H' in z and 'HM' in z:jerr.append(abs((float(z['HM']['joint_voxel_poisson_nll_recomputed'])-float(z['H']['joint_voxel_poisson_nll_recomputed']))-(float(z['HM']['count_poisson_nll_recomputed'])-float(z['H']['count_poisson_nll_recomputed']))))
 checks={'task_id':TASK,'source_only_no_model_load':True,'training':0,'optimizer_steps':0,'neural_forwards':0,'checkpoint_selection':0,'hyperparameter_search':0,'split_days':{k:len(v) for k,v in splits.items()},'split_events':{sp:sum(truth[sp,d] for d in splits[sp]) for sp in splits},'active_days':{sp:sum(truth[sp,d]>0 for d in splits[sp]) for sp in splits},'daily_keys_unique':key_unique,'baseline_rows_per_day':all(sum(r['method']==m and r['date']==d for r in rows)==1 for m in ('constant','history9') for d in sum(splits.values(),[])),'decomposition_max_error':max(contrib),'joint_difference_max_error':max(jerr),'case_truth_matches_manifest':all(int(r['true_count'])==sum(1 for e in events if e['timestamp'][:10]==r['date'] and int(e['energy_band'])>=2) for r in cases),'source_hashes_unchanged':all(sha(Path(p))==h for p,h in before.items()),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'html':len(list(OUT.rglob('*.html')))}
 checks['passed']=all((checks['split_days']=={'train':678,'validation':365,'evaluation':383},checks['split_events']['validation']==36,checks['split_events']['evaluation']==139,checks['active_days']['validation']==29,checks['active_days']['evaluation']==107,key_unique,checks['baseline_rows_per_day'],checks['decomposition_max_error']<1e-12,checks['joint_difference_max_error']<1e-12,checks['case_truth_matches_manifest'],checks['source_hashes_unchanged'],checks['html']==0));dump(OUT/'numeric_checks.json',checks);dump(OUT/'source_manifest.json',before)
 evals={r['method']:r for r in summary if r['split']=='evaluation' and r['seed'] in ('mean','NA')};hmh=[r for r in decomp if r['split']=='evaluation' and r['contrast']=='HM-H'];zc=np.mean([float(r['period_contribution_nll']) for r in hmh if r['group']=='zero']);ac=np.mean([float(r['period_contribution_nll']) for r in hmh if r['group']=='active']);za=np.mean([float(r['period_contribution_ae']) for r in hmh if r['group']=='zero']);aa=np.mean([float(r['period_contribution_ae']) for r in hmh if r['group']=='active'])
 hmhci=next(r for r in boot if r['split']=='evaluation' and r['contrast']=='HM-H' and r['group']=='all' and r['metric']=='nll')
 (OUT/'stage_summary_中文.md').write_text(f'''# 计数场报告纠偏总结\n\n## 执行边界\n+本任务只读已存 CSV/NPZ，不加载模型；训练、优化、全部神经前向、重选和搜索均为 0。软件验收通过不等于监测完整、Z 基准或地质证据缺项已解决。\n\n## 总量表现\n+评价集完整 Poisson NLL：H={float(evals['H']['nll']):.6f}，HM={float(evals['HM']['nll']):.6f}，history9={float(evals['history9']['nll']):.6f}，constant={float(evals['constant']['nll']):.6f}；HM-H={float(evals['HM']['nll'])-float(evals['H']['nll']):+.6f}。固定月块 bootstrap 的 HM-H NLL 95% 区间为 [{float(hmhci['q025']):+.6f}, {float(hmhci['q975']):+.6f}]。HM 的 MAE/RMSE 为 {float(evals['HM']['mae']):.6f}/{float(evals['HM']['rmse']):.6f}，H 为 {float(evals['H']['mae']):.6f}/{float(evals['H']['rmse']):.6f}。\n\n## 改善来源\n+HM-H 的零日/活动日全期 NLL 贡献分别为 {zc:+.6f}/{ac:+.6f}：净改善来自零日压低高估，而活动日 NLL 有 +0.011649 的代价。活动日绝对误差贡献 {aa:+.6f}，说明活动日 NLL 代价并非普遍的绝对误差恶化，而与 Poisson 对低估的非对称惩罚有关。history9 的均值几乎无偏（{float(evals['history9']['mean_bias']):+.6f}），且 MAE/RMSE={float(evals['history9']['mae']):.6f}/{float(evals['history9']['rmse']):.6f} 优于 H/HM，但 NLL={float(evals['history9']['nll']):.6f} 更差；这表明平方/绝对误差排序不能替代概率计数似然，尤其需要检查其低强度预测对活动事件的惩罚。\n\n## 联合与空间案例\n+`joint_verified.csv` 使用本轮已存 mu、父 T 概率质量项和体素阶乘常数重算；基线总量 seed=NA 分别与三个 T seed 配对。固定同日同 T 时联合差与总量差最大误差见 `numeric_checks.json`。四个活动案例的 T 5% 事件覆盖分别为 0/1、0/1、3/3、0/2；总量误差和空间定位误差必须分开解释。HM×T仍为探索性，不声明新冠军。\n\n## 交付索引\n+主表：`count_summary.csv`；贡献：`zero_active_decomposition.csv`；月块 CI：`monthly_bootstrap.csv`；可靠性：`calibration_bins.csv`；联合核验：`joint_verified.csv`；案例：`case_metrics.csv`；图件：`figures/` 和 `figure_manifest.csv`。\n'''.replace('\n+','\n'),encoding='utf-8')
 (OUT/'error_decomposition_中文.md').write_text(f'''# 零日与活动日误差分解\n\n逐日成对差定义为前者减后者。评价 HM-H：零日 NLL 全期贡献 {zc:+.6f}，活动日 {ac:+.6f}；零日绝对误差贡献 {za:+.6f}，活动日 {aa:+.6f}。两组贡献机器断言相加回到全期均值差；RMSE 不直接相加，先分解平方误差。月块 bootstrap 固定 2000 次、seed=20261116，同一抽样月份用于三个模型 seed；跨 0 的区间不称显著。目录零 CD 日仅为事后分组，不代表监测完整。\n''',encoding='utf-8')
 (OUT/'figure_corrections_中文.md').write_text('''# 图件纠正\n\n逐日图加入真实 N、真实日期刻度、H/HM 三 seed 均值和范围、history9/constant；seed 范围不是置信区间。案例图使用真实 x/y/z edges、每视图跨六日期与两方法共同色标、独立色条和米坐标，显示 C 圆/D 叉、N 与 mu；投影量是每格期望次数而非密度。全局均值图已改名为均值偏差；可靠性图使用预声明十个等宽箱，空箱不画且不拟合校准器。\n''',encoding='utf-8')
 (OUT/'case_analysis_中文.md').write_text('''# 六案例分析\n\n`case_metrics.csv` 分开报告总量误差与现存 T 事件级 5% 覆盖；空间命中不能用总量好坏替代。四个活动案例实际 N 为 1、1、3、2，两个零日案例 N=0。2022-09-25、2023-04-17、2023-09-10 的 H/HM 总量均明显低估，且 T 的 5% 覆盖分别为 0/1、0/1、0/2；2023-06-09 也低估总量（H/HM 约 1.43/1.28 对 N=3），但 T 覆盖 3/3。因此“总量偏低”和“空间质量覆盖事件”可同时发生。两个零日案例只说明目录中无 C/D 记录，不证明监测完整。\n\n2023-09-10 的 source_row 11789 在所有投影视图独立标注。概率质量和期望次数严格分开；图示为三维期望次数沿轴求和后的二维每格期望次数，不是密度，也不是单一三维切片。每个视图在六日期×两方法之间使用共同线性色标。\n''',encoding='utf-8')
 status='completed_and_stopped' if checks['passed'] else 'failed_acceptance';dump(OUT/'completion/completion.json',{**checks,'status':status,'next_action':'none' if checks['passed'] else 'inspect_failed_checks'});files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf-8');print(json.dumps({'status':status,'checks':checks},ensure_ascii=False,indent=2));assert checks['passed']
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--run',action='store_true');q=a.parse_args();run() if q.run else a.print_help()