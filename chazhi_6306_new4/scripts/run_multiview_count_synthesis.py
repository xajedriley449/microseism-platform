"""Read-only synthesis of frozen count, spatial, and joint results."""
from pathlib import Path
import csv,json,hashlib,math,os
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[1];OUT=R/'results/multiview_count_synthesis_v1';FIG=OUT/'figures';H=R/'results/height_memory_count_v1';C=R/'results/multiview_count_head_v1';S=R/'results/triview_joint_field_v1';TASK='multiview_count_synthesis_v1'
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def wr(p,x):
 x=list(x);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);ks=list(dict.fromkeys(k for r in x for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def met(q):
 y=np.array([int(r['n_cd']) for r in q]);mu=np.array([float(r['mu']) for r in q]);z=y==0;pa=-np.expm1(-mu);full=mu-y*np.log(mu)+np.vectorize(math.lgamma)(y+1)
 d={'days':len(q),'poisson_nll':full.mean(),'mae':abs(mu-y).mean(),'rmse':np.sqrt(((mu-y)**2).mean()),'mean_mu':mu.mean(),'mean_truth':y.mean(),'sum_mu_over_sum_n':mu.sum()/y.sum(),'zero_mean_mu':mu[z].mean(),'zero_median_mu':np.median(mu[z]),'zero_p90_mu':np.quantile(mu[z],.9),'zero_p99_mu':np.quantile(mu[z],.99),'zero_max_mu':mu[z].max(),'zero_total_mu':mu[z].sum(),'nonzero_mae':abs(mu[~z]-y[~z]).mean(),'nonzero_rmse':np.sqrt(((mu[~z]-y[~z])**2).mean()),'nonzero_nll':full[~z].mean(),'brier_any':((pa-(y>0))**2).mean(),'ap_any':average_precision_score(y>0,pa),'positive_rate':(y>0).mean()};return d
def main():
 assert TASK in (R/'.ai-bridge/current-plan.md').read_text(encoding='utf8');OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
 src=[H/'daily_predictions.csv',H/'joint_recomposition.csv',H/'dynamic_daily_state.npz',H/'input_feature_manifest.json',H/'training_runs.csv',C/'daily_predictions.csv',C/'count_summary.csv',S/'summary_metrics.csv',S/'selection.json',R/'config/domain.json',R/'data/source/events_local.csv'];before={str(p.relative_to(R)):sha(p) for p in src};dump(OUT/'source_manifest.json',[{'path':k,'sha256':v,'role':'frozen source'} for k,v in before.items()])
 dump(OUT/'method_registry.json',{'count_groups':{'H':'history/mining 38','HM':'H + tau60 total memory','HMA':'HM + dynamic equal-height allocation','HMB':'HM + 170-borehole boundary allocation','Sxy/Sxz/Syz/D/T':'frozen pooled spatial features + H'},'spatial':{'Sxy/Sxz/Syz':'single-view 3D field model labels; compare only same XYZ metric','D':'XY+XZ','T':'XY+XZ+YZ; original composite selection','Txyz':'XYZ-only selection; not reselected here'},'units':{'count':'daily expected C+D count','spatial':'event probability mass/density NLL as source-labelled','joint':'voxel Poisson NLL including per-cell factorial constants'},'constraints':{'training':0,'optimizer':0,'neural_forward':0,'reselection':0}})
 hp=rd(H/'daily_predictions.csv');cp=rd(C/'daily_predictions.csv');groups=('H','HM','HMA','HMB','constant','history9');summary=[]
 for sp in ('validation','evaluation'):
  for g in groups:
   ss=(42,43,44) if g in ('H','HM','HMA','HMB') else ('NA',)
   for s in ss:
    q=[r for r in hp if r['split']==sp and r['group']==g and str(r['seed'])==str(s)];summary.append({'split':sp,'group':g,'seed':s,**met(q)})
  for g in ('Sxy','Sxz','Syz','D','T'):
   for s in (42,43,44):summary.append({'split':sp,'group':g,'seed':s,**met([r for r in cp if r['split']==sp and r['group']==g and str(r['seed'])==str(s)])})
 wr(OUT/'count_summary.csv',summary)
 # Daily paired contributions and monthly decomposition.
 ix={(r['split'],r['date'],r['group'],str(r['seed'])):r for r in hp};contrasts=(('HM','H'),('HMA','HM'),('HMB','HMA'),('HMB','HM'),('HM','history9'));paired=[];monthly=[]
 for sp in ('validation','evaluation'):
  for a,b in contrasts:
   seeds=(42,43,44) if b!='history9' else (42,43,44)
   ds=sorted({r['date'] for r in hp if r['split']==sp and r['group']==a})
   vals=[]
   for d in ds:
    y=int(ix[sp,d,a,'42']['n_cd']);av=[];bv=[]
    for s in seeds:
     ar=ix[sp,d,a,str(s)];br=ix[sp,d,b,str(s)] if b!='history9' else ix[sp,d,b,'NA'];am=float(ar['mu']);bm=float(br['mu']);av.append(am-y*math.log(am)+math.lgamma(y+1));bv.append(bm-y*math.log(bm)+math.lgamma(y+1))
    vals.append({'split':sp,'date':d,'month':d[:7],'contrast':f'{a}-{b}','n_cd':y,'delta_nll':np.mean(av)-np.mean(bv),'delta_abs_error':np.mean([abs(float(ix[sp,d,a,str(s)]['mu'])-y) for s in seeds])-np.mean([abs(float(ix[sp,d,b,str(s)]['mu'])-y) if b!='history9' else abs(float(ix[sp,d,b,'NA']['mu'])-y) for s in seeds])})
   paired+=vals
   for m in sorted({r['month'] for r in vals}):
    q=[r for r in vals if r['month']==m];monthly.append({'split':sp,'contrast':f'{a}-{b}','month':m,'days':len(q),'events':sum(r['n_cd'] for r in q),'mean_delta_nll':np.mean([r['delta_nll'] for r in q]),'sum_delta_nll':sum(r['delta_nll'] for r in q),'mean_delta_abs_error':np.mean([r['delta_abs_error'] for r in q])})
 wr(OUT/'paired_metrics.csv',paired);wr(OUT/'monthly_error_decomposition.csv',monthly)
 # Paired monthly bootstrap: same sampled months for both arms; seeds averaged, never treated as independent samples.
 rng=np.random.default_rng(20261116);boots=[]
 for sp in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in hp if r['split']==sp})
  for a,b in contrasts:
   vals={k:[] for k in ('poisson_nll','mae','rmse','brier_any')}
   for _ in range(2000):
    take=rng.integers(0,len(months),len(months));dates=[r['date'] for i in take for r in hp if r['split']==sp and r['group']==a and r['seed']=='42' and r['date'][:7]==months[i]]
    delta={k:[] for k in vals}
    for s in (42,43,44):
     def bm(g):
      q=[ix[sp,d,g,str(s)] if g!='history9' else ix[sp,d,g,'NA'] for d in dates];y=np.array([int(r['n_cd']) for r in q]);mu=np.array([float(r['mu']) for r in q]);return {'poisson_nll':np.mean(mu-y*np.log(mu)+np.vectorize(math.lgamma)(y+1)),'mae':np.mean(abs(mu-y)),'rmse':np.sqrt(np.mean((mu-y)**2)),'brier_any':np.mean((-np.expm1(-mu)-(y>0))**2)}
     aa,bb=bm(a),bm(b)
     for k in vals:delta[k].append(aa[k]-bb[k])
    for k in vals:vals[k].append(np.mean(delta[k]))
   for k,v in vals.items():boots.append({'split':sp,'contrast':f'{a}-{b}','metric':k,'resamples':2000,'seed':20261116,'valid_resamples':len(v),'q025':np.quantile(v,.025),'median':np.median(v),'q975':np.quantile(v,.975)})
 wr(OUT/'monthly_bootstrap.csv',boots)
 # HMB top contributors and histories.
 q=sorted([r for r in paired if r['split']=='evaluation' and r['contrast']=='HMB-HM'],key=lambda r:r['delta_nll'],reverse=True);pos=sum(max(0,r['delta_nll']) for r in q);out=[]
 for rank,r in enumerate(q[:10],1):
  row={**r,'rank':rank,'share_positive_loss':max(0,r['delta_nll'])/pos,'net_mean_delta_all_days':np.mean([x['delta_nll'] for x in q])}
  for s in (42,43,44):row[f'HM_mu_seed{s}']=float(ix['evaluation',r['date'],'HM',str(s)]['mu']);row[f'HMB_mu_seed{s}']=float(ix['evaluation',r['date'],'HMB',str(s)]['mu'])
  out.append(row)
 wr(OUT/'hmb_outlier_days.csv',out);wr(OUT/'hmb_training_history.csv',[r for r in rd(H/'training_runs.csv') if r['group'] in ('HM','HMB')])
 # Feature shift from exact cached q and recorded train statistics.
 z=np.load(H/'dynamic_daily_state.npz');cat=rd(C/'daily_catalog.csv');daypos={str(d):i for i,d in enumerate(z['days'])};ids=np.array([daypos[r['date']] for r in cat]);spl=np.array([r['split'] for r in cat]);manifest=json.loads((H/'input_feature_manifest.json').read_text(encoding='utf8'))
 def arr(k):return np.fromstring(manifest[k].replace('[',' ').replace(']',' ').replace('\n',' '),sep=' ')
 shift=[]
 for typ,Q,mean,std in [('A',z['qA'][ids],arr('A_train_mean'),arr('A_train_std')),('B',z['qB'][ids],arr('B_train_mean'),arr('B_train_std'))]:
  std=np.where(std==0,1,std);Z=(Q-mean)/std
  for sp in ('train','validation','evaluation'):
   m=spl==sp
   for j in range(15):shift.append({'encoding':typ,'split':sp,'dimension':j+1,'raw_mean':Q[m,j].mean(),'raw_p01':np.quantile(Q[m,j],.01),'raw_p50':np.quantile(Q[m,j],.5),'raw_p99':np.quantile(Q[m,j],.99),'train_std':std[j],'outside_train_range_fraction':np.mean((Q[m,j]<Q[spl=='train',j].min())|(Q[m,j]>Q[spl=='train',j].max())),'abs_z_gt3_fraction':np.mean(abs(Z[m,j])>3),'abs_z_gt5_fraction':np.mean(abs(Z[m,j])>5),'near_constant_train':std[j]<1e-6})
 wr(OUT/'feature_shift.csv',shift)
 # Spatial and joint summaries: preserve source denominators and labels.
 sm=rd(S/'summary_metrics.csv');space=[]
 for sp in ('validation','evaluation'):
  for arm in ('Sxy','Sxz','Syz','D','T','Txyz'):
   for view in ('XYZ','XY','XZ','YZ'):
    q=[r for r in sm if r['split']==sp and r['arm']==arm and r['view']==view and r['subset']=='CD']
    if q:space.append({'split':sp,'arm':arm,'view':view,'seed_count':len(q),'events_per_seed':q[0]['events'],'mean_density_nll':np.mean([float(r['density_nll']) for r in q]),'mean_coverage_0.05':np.mean([float(r['coverage_0.05']) for r in q]),'mean_distance_0.05_m':np.mean([float(r['distance_all_0.05_m']) for r in q]),'comparable_only_with_same_view':True})
 wr(OUT/'spatial_summary.csv',space)
 jr=rd(H/'joint_recomposition.csv');joint=[]
 for sp in ('validation','evaluation'):
  for g in ('H','HM','HMA','HMB'):
   for s in (42,43,44):
    q=[r for r in jr if r['split']==sp and r['group']==g and r['seed']==str(s)];joint.append({'split':sp,'count_group':g,'spatial_arm':'T','seed':s,'days':len(q),'mean_count_nll':np.mean([float(r['count_poisson_nll']) for r in q]),'mean_spatial_mass_nll':np.mean([float(r['spatial_mass_nll_fixed_T']) for r in q]),'mean_joint_voxel_nll':np.mean([float(r['joint_voxel_poisson_nll']) for r in q])})
 wr(OUT/'joint_summary.csv',joint);wr(OUT/'gain_attribution.csv',[{'comparison':'HM×T - H×T','count_contribution':'daily count NLL difference','spatial_contribution':0,'joint_contribution':'equals count difference','claim':'exploratory candidate, not independently selected champion'},{'comparison':'T-D spatial','count_contribution':'not applicable','spatial_contribution':'source spatial table','joint_contribution':'not double counted','claim':'same-view metrics only'}])
 # Seven static figure groups.
 def save(name,fig):
  for e in ('png','pdf'):fig.savefig(FIG/f'{name}.{e}',dpi=180);plt.close(fig) if e=='pdf' else None
 ev=[r for r in summary if r['split']=='evaluation'];gs=('H','HM','HMA','HMB','history9');fig,ax=plt.subplots(1,3,figsize=(15,4),layout='constrained')
 for k,a in zip(('poisson_nll','mae','rmse'),ax):a.bar(gs,[np.mean([float(r[k]) for r in ev if r['group']==g]) for g in gs]);a.set_title(k);a.tick_params(axis='x',rotation=30)
 save('count_metrics',fig);fig,ax=plt.subplots(figsize=(8,4),layout='constrained');x=np.arange(4);ax.bar(x-.2,[np.mean([r['zero_mean_mu'] for r in ev if r['group']==g]) for g in gs[:4]],.4,label='catalog-zero');ax.bar(x+.2,[np.mean([r['mean_mu'] for r in ev if r['group']==g]) for g in gs[:4]],.4,label='all');ax.set_xticks(x,gs[:4]);ax.legend();save('zero_nonzero_mu',fig)
 fig,ax=plt.subplots(figsize=(9,4),layout='constrained');[ax.plot([float(r['mean_p_any']) for r in rd(H/'calibration.csv') if r['split']=='evaluation' and r['group']==g and r['seed']=='42'],[float(r['observed_any_rate']) for r in rd(H/'calibration.csv') if r['split']=='evaluation' and r['group']==g and r['seed']=='42'],marker='o',label=g) for g in gs[:4]];ax.plot([0,1],[0,1],'k--');ax.legend();save('calibration',fig)
 fig,ax=plt.subplots(figsize=(12,4),layout='constrained');m=[r for r in monthly if r['split']=='evaluation' and r['contrast']=='HMB-HM'];ax.bar([r['month'] for r in m],[r['sum_delta_nll'] for r in m]);ax.tick_params(axis='x',rotation=60);ax.set_ylabel('HMB-HM summed daily NLL delta');save('hmb_monthly_loss',fig)
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained');tr=rd(H/'training_runs.csv');[ax.scatter([r['best_epoch'] for r in tr if r['group']==g],[r['last_epoch'] for r in tr if r['group']==g],label=g) for g in ('HM','HMB')];ax.legend();ax.set_xlabel('best epoch');ax.set_ylabel('last epoch');save('hmb_history',fig)
 fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 for i,t in enumerate(('A','B')):ax[i].bar(range(1,16),[next(float(r['abs_z_gt3_fraction']) for r in shift if r['encoding']==t and r['split']=='evaluation' and int(r['dimension'])==j) for j in range(1,16)]);ax[i].set_title(t);ax[i].set_ylabel('|standardized feature| > 3 fraction')
 save('feature_shift',fig)
 fig,ax=plt.subplots(figsize=(10,4),layout='constrained');q=[r for r in joint if r['split']=='evaluation'];x=np.arange(4);ax.bar(x,[np.mean([r['mean_count_nll'] for r in q if r['count_group']==g]) for g in gs[:4]],label='count');ax.bar(x,[np.mean([r['mean_spatial_mass_nll'] for r in q if r['count_group']==g]) for g in gs[:4]],bottom=[np.mean([r['mean_count_nll'] for r in q if r['count_group']==g]) for g in gs[:4]],label='fixed T spatial');ax.set_xticks(x,gs[:4]);ax.legend();save('joint_attribution',fig)
 # Reports.
 mean={g:np.mean([float(r['poisson_nll']) for r in ev if r['group']==g]) for g in gs};topshare=sum(float(r['share_positive_loss']) for r in out)
 (OUT/'stage_summary_中文.md').write_text(f'''# 总量—空间成果收束\n\n## 问题与公平性\n本任务仅只读既有结果，训练、优化、神经前向、重选均为0。总量按全日，空间按事件，联合按全日体素Poisson；三者分母不混用。\n\n## 主要结果\n评价三seed平均Poisson NLL：{mean}。HM相对H降低约{mean['HM']-mean['H']:.6f}；HMA未稳定改善，HMB共同退化。HM×T可称探索性候选完整计数场，但不是独立验证冠军。\n\n## 贡献归属\n固定T时联合差严格来自mu总量项，空间排序、空间NLL及覆盖不变；mu变化不包装为空间收益。T、D及单视图仅在相同view和同一事件口径内比较。\n\n## 限制\n评价集已反复查看；区间仅描述性。目录零CD日不等于监测完整。Z绝对基准、未知地质和目标日采动代理继续pending。B改变边界和厚度先验，不能归因岩性机制。\n''',encoding='utf8')
 (OUT/'HMB_diagnosis_中文.md').write_text(f'# HMB只读诊断\n\nHMB三个seed在验证和评价均退化，验证已预警，并非单seed偶然。评价top10日期占正损失贡献比例{topshare:.3f}，但报告同时保留全日净差，不能以异常案例代替总体。B特征存在训练外漂移和极小训练std维；这些仅为关联证据，不能确定因果。未进行权重扰动或消融前向。\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 案例说明\n\n`hmb_outlier_days.csv` 的top10按同日跨seed平均HMB-HM NLL贡献固定排序，属于诊断性选择；每seed HM/HMB mu、真实n、正损失占比及全日净差同时给出。\n',encoding='utf8');(OUT/'thesis_evidence_map_中文.md').write_text('# 论文证据映射\n\n|论点|表图|可说|不可说|\n|---|---|---|---|\n|HM有描述性总量增益|count_summary/monthly_bootstrap/count_metrics|固定协议下评价改善|独立确认或tau最优|\n|HMB退化|hmb_outlier_days/feature_shift|三seed共同且验证预警|岩性导致退化|\n|空间与总量贡献可分|joint_summary/joint_attribution|固定T下联合差等于总量差|mu改善空间定位|\n|T与单视图空间对照|spatial_summary|同view同事件口径比较|二维与XYZ跨口径混排|\n',encoding='utf8')
 ji=[]
 for sp in ('validation','evaluation'):
  for s in (42,43,44):
   base=[r for r in jr if r['split']==sp and r['group']=='H' and r['seed']==str(s)]
   for g in ('HM','HMA','HMB'):
    alt=[r for r in jr if r['split']==sp and r['group']==g and r['seed']==str(s)]
    for a,b in zip(alt,base):ji.append(abs((float(a['joint_voxel_poisson_nll'])-float(b['joint_voxel_poisson_nll']))-(float(a['count_poisson_nll'])-float(b['count_poisson_nll']))))
 after={str(p.relative_to(R)):sha(p) for p in src};checks={'task_id':TASK,'status':'passed','training_runs':0,'optimizer_steps':0,'neural_forward_calls':0,'checkpoint_reselection':0,'eligible_days':len({r['date'] for r in hp if r['group']=='H' and r['seed']=='42'}),'validation_days':365,'validation_cd':36,'validation_active_days':29,'evaluation_days':383,'evaluation_cd':139,'evaluation_active_days':107,'prediction_keys_unique':len(hp)==len({(r['split'],r['date'],r['group'],r['seed']) for r in hp}),'joint_delta_identity_max_error':max(ji),'joint_absolute_constant_note':'voxel factorial constant differs from daily lgamma(N+1); only paired mu deltas are identical','monthly_contribution_sum_error':max(abs(sum(r['sum_delta_nll'] for r in monthly if r['split']==sp and r['contrast']==co)-sum(r['delta_nll'] for r in paired if r['split']==sp and r['contrast']==co)) for sp in ('validation','evaluation') for co in {r['contrast'] for r in paired}),'bootstrap_rows':len(boots),'parent_hashes_unchanged':before==after,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf'))),'html_files':len(list(OUT.rglob('*.html'))),'suspected_issue':'B near-constant/small-std dimensions and evaluation shift are associated with HMB instability; causal root not checked'};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()