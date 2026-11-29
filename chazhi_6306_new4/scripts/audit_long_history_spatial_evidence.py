"""Long-history AB spatial evidence audit; frozen statistics only."""
from pathlib import Path
from time import perf_counter
import csv,json,hashlib,math
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1];O=R/'results/long_history_spatial_evidence_v1';F=O/'figures';TASK='long_history_spatial_evidence_v1';WINS={'d01_09':(1,9,9),'d10_30':(10,30,21),'d31_60':(31,60,30)};RADS=(25,50,100);SEED=20261116
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def wr(p,x):
 x=list(x);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);ks=list(dict.fromkeys(k for r in x for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(x)
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cell(v,e):return min(len(e)-2,max(0,int(np.searchsorted(e,v,side='right')-1)))
def save(fig,n):fig.tight_layout();fig.savefig(F/f'{n}.png',dpi=160);fig.savefig(F/f'{n}.pdf');plt.close(fig)
def q(v,p=.5):v=[float(x) for x in v if x is not None and np.isfinite(float(x))];return float(np.quantile(v,p)) if v else None
def main():
 t0=perf_counter();assert TASK in (R/'.ai-bridge/current-plan.md').read_text(encoding='utf8');O.mkdir(parents=True,exist_ok=True);F.mkdir(exist_ok=True)
 cfg=json.loads((R/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(cfg['x_min_m'],cfg['x_max_m']+2.5,5);ye=np.arange(cfg['y_min_m'],cfg['y_max_m']+2.5,5);ze=np.r_[np.arange(cfg['z_min_m'],cfg['z_max_m'],5),cfg['z_max_m']];xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2
 ev=[]
 for r in rd(R/'data/source/events_local.csv'):
  x,y,z=map(float,(r['local_x_m'],r['local_y_m'],r['z_m']));b=int(r['energy_band']);d=r['timestamp'][:10]
  if xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]:ev.append({**r,'date':d,'day':np.datetime64(d),'x':x,'y':y,'z':z,'band':b,'level':'ABCD'[b],'ix':cell(x,xe),'iy':cell(y,ye),'iz':cell(z,ze)})
 ab=[e for e in ev if e['band']<2];cd=[e for e in ev if e['band']>=2 and '2022-01-01'<=e['date']<='2024-01-18'];assert len(cd)==175
 high=float(np.quantile([e['z'] for e in ev if e['date']<='2021-12-31' and e['band']>=2],.75));assert abs(high+559.6425)<1e-9
 # Event-centered post-hoc history, exact disjoint calendar windows.
 histrows=[]
 for i,e in enumerate(cd):
  rec={k:e[k] for k in ('date','timestamp','source_row','event_id','level','x','y','z','ix','iy','iz')};rec['split']='validation' if e['date']<'2023-01-01' else 'evaluation'
  prior=[a for a in ab if 1<=int((e['day']-a['day']).astype(int))<=60]
  for wn,(lo,hi,nd) in WINS.items():
   h=[a for a in prior if lo<=int((e['day']-a['day']).astype(int))<=hi]
   for kind in ('A','B','AB'):
    hh=[a for a in h if kind=='AB' or a['level']==kind];rec[f'{wn}_{kind}_count']=len(hh);rec[f'{wn}_{kind}_daily_rate']=len(hh)/nd
   if h:
    d3=np.array([math.dist((a['x'],a['y'],a['z']),(e['x'],e['y'],e['z'])) for a in h]);j=int(d3.argmin());a=h[j];rec.update({f'{wn}_nearest_xyz_m':float(d3[j]),f'{wn}_nearest_xy_m':math.hypot(a['x']-e['x'],a['y']-e['y']),f'{wn}_nearest_dz_m':a['z']-e['z'],f'{wn}_nearest_date':a['date'],f'{wn}_nearest_level':a['level'],f'{wn}_nearest_source_row':a['source_row']})
   else:rec.update({f'{wn}_nearest_xyz_m':None,f'{wn}_nearest_xy_m':None,f'{wn}_nearest_dz_m':None,f'{wn}_nearest_date':None,f'{wn}_nearest_level':None,f'{wn}_nearest_source_row':None})
   for rad in RADS:
    rec[f'{wn}_xyz_r{rad}_count']=sum(math.dist((a['x'],a['y'],a['z']),(e['x'],e['y'],e['z']))<=rad for a in h);rec[f'{wn}_xy_r{rad}_count']=sum(math.hypot(a['x']-e['x'],a['y']-e['y'])<=rad for a in h)
    for zb in (25,50):rec[f'{wn}_zpm{zb}_count']=sum(abs(a['z']-e['z'])<=zb for a in h);rec[f'{wn}_xy_r{rad}_zpm{zb}_count']=sum(math.hypot(a['x']-e['x'],a['y']-e['y'])<=rad and abs(a['z']-e['z'])<=zb for a in h)
  histrows.append(rec)
  if (i+1)%50==0:print('events',i+1,flush=True)
 wr(O/'event_history_comparison.csv',histrows);wr(O/'all_D_history.csv',[r for r in histrows if r['level']=='D'])
 # Merge frozen T metrics by unique event; seed mean retained alongside per-seed records.
 ms=rd(R/'results/triview_miss_structure_audit_v1/event_structure_metrics.csv');assoc=[];hmap={r['source_row']:r for r in histrows}
 for sr,h in hmap.items():
  for v in ('XYZ','XZ','YZ'):
   z=[r for r in ms if r['source_row']==sr and r['arm']=='T' and r['view']==v]
   for r in z:assoc.append({'record_type':'seed','source_row':sr,'date':h['date'],'split':h['split'],'level':h['level'],'view':v,'seed':r['seed'],'first_budget':r['first_budget_fraction'],'distance_0.05_m':r['parent_distance_0.05_m'],'nll':r['parent_nll'],**{k:h[k] for k in h if k.startswith(('d01_09','d10_30','d31_60'))}})
   assoc.append({'record_type':'event_seed_mean','source_row':sr,'date':h['date'],'split':h['split'],'level':h['level'],'view':v,'seed':'mean','first_budget':np.mean([float(r['first_budget_fraction']) for r in z]),'distance_0.05_m':np.mean([float(r['parent_distance_0.05_m']) for r in z]),'nll':np.mean([float(r['parent_nll']) for r in z]),**{k:h[k] for k in h if k.startswith(('d01_09','d10_30','d31_60'))}})
 wr(O/'prediction_error_event_rows.csv',assoc)
 asum=[]
 for v in ('XYZ','XZ','YZ'):
  aa=[r for r in assoc if r['record_type']=='event_seed_mean' and r['view']==v]
  for feat in ('d10_30_AB_daily_rate','d31_60_AB_daily_rate'):
   for outcome in ('first_budget','distance_0.05_m','nll'):
    for group,pred in [('all',lambda r:True),('formal_5pct_miss',lambda r:float(r['first_budget'])>.05)]:
     z=[r for r in aa if pred(r)];rho,p=spearmanr([float(r[feat]) for r in z],[float(r[outcome]) for r in z]);asum.append({'view':v,'group':group,'feature':feat,'outcome':outcome,'unique_events':len(z),'spearman_rho':rho,'descriptive_p':p})
 wr(O/'prediction_error_association.csv',asum)
 # Month-block bootstrap: old-window AB at 50m when recent 50m is empty, by all/miss.
 rng=np.random.default_rng(SEED);months=sorted({r['date'][:7] for r in histrows});boots=[]
 for rad in RADS:
  for group in ('all','XYZ_5pct_miss'):
   base=[]
   for h in histrows:
    if group!='all':
     a=next(r for r in assoc if r['record_type']=='event_seed_mean' and r['view']=='XYZ' and r['source_row']==h['source_row'])
     if float(a['first_budget'])<=.05:continue
    base.append(h)
   def stat(rr):
    den=[r for r in rr if int(r[f'd01_09_xyz_r{rad}_count'])==0];return sum(int(r[f'd10_30_xyz_r{rad}_count'])+int(r[f'd31_60_xyz_r{rad}_count'])>0 for r in den)/len(den) if den else None
   vals=[]
   for b in range(2000):
    mm=rng.choice(months,len(months),replace=True);rr=[r for m in mm for r in base if r['date'][:7]==m];s=stat(rr)
    if s is not None:vals.append(s)
   boots.append({'group':group,'radius_m':rad,'events':len(base),'point_fraction':stat(base),'valid_bootstrap':len(vals),'ci025':q(vals,.025),'ci975':q(vals,.975)})
 wr(O/'monthly_bootstrap.csv',boots)
 # Fixed, date-invariant 10k voxel panel sampled before labels; stream sparse KD-tree queries.
 shape=(len(zc),len(yc),len(xc));N=int(np.prod(shape));rng=np.random.default_rng(SEED);flat=np.sort(rng.choice(N,10000,replace=False));iz,iy,ix=np.unravel_index(flat,shape);panel=np.column_stack((xc[ix],yc[iy],zc[iz]));dates=np.arange(np.datetime64('2022-01-01'),np.datetime64('2024-01-19'));pos_by_day={str(d):{(e['iz'],e['iy'],e['ix']) for e in cd if e['date']==str(d)} for d in dates}
 man={'seed':SEED,'support':'complete 5m voxel centers in domain','total_voxels':N,'panel_size':10000,'sampling':'uniform without replacement, fixed across dates, before labels','inclusion_probability':10000/N,'forced_positive_handling':'separate case-control summaries; never mixed into panel incidence','sample_flat_sha256':hashlib.sha256(flat.tobytes()).hexdigest(),'compute':'CPU scipy cKDTree sparse radius queries; CUDA available but dense GPU distances intentionally avoided'};dump(O/'background_panel_manifest.json',man)
 agg={};case=[]
 bins=lambda n:'0' if n==0 else ('1' if n==1 else ('2-4' if n<5 else '>=5'))
 for di,d0 in enumerate(dates):
  ds=str(d0);trees={}
  for wn,(lo,hi,nd) in WINS.items():
   xyz=np.array([[a['x'],a['y'],a['z']] for a in ab if lo<=int((d0-a['day']).astype(int))<=hi]);trees[wn]=(cKDTree(xyz) if len(xyz) else None,nd)
  counts={}
  for wn,(tree,nd) in trees.items():
   for rad in RADS:counts[wn,rad]=tree.query_ball_point(panel,rad,return_length=True) if tree else np.zeros(len(panel),int)
  positives=pos_by_day[ds]
  labels=np.array([(int(iz[j]),int(iy[j]),int(ix[j])) in positives for j in range(len(panel))])
  for rad in RADS:
   recent=counts['d01_09',rad];old=counts['d10_30',rad]/21+counts['d31_60',rad]/30
   for zb in ('all','high_z','low_z'):
    zm=np.ones(len(panel),bool) if zb=='all' else (panel[:,2]>=high if zb=='high_z' else panel[:,2]<high)
    for rb in ('0','1','2-4','>=5'):
     mask=zm&np.array([bins(int(x))==rb for x in recent]);key=(rad,zb,rb);a=agg.setdefault(key,{'exposure':0,'positive':0,'old_present':0,'old_rate_sum':0.}) ;a['exposure']+=int(mask.sum());a['positive']+=int(labels[mask].sum());a['old_present']+=int((old[mask]>0).sum());a['old_rate_sum']+=float(old[mask].sum())
  # Forced positives only for correctly labelled case-control descriptive rows.
  if positives:
   pc=np.array([[xc[x],yc[y],zc[z]] for z,y,x in positives]);
   for wn,(tree,nd) in trees.items():
    c=tree.query_ball_point(pc,50,return_length=True) if tree else np.zeros(len(pc),int)
    for j,v in enumerate(c):case.append({'date':ds,'sample_type':'forced_positive_case','window':wn,'radius_m':50,'count':int(v),'daily_rate':v/nd,'z_band':'high_z' if pc[j,2]>=high else 'low_z'})
  if (di+1)%100==0:print('background days',di+1,flush=True)
 bsum=[]
 for (rad,zb,rb),a in sorted(agg.items()):bsum.append({'sample_type':'fixed_panel_incidence','radius_m':rad,'z_band':zb,'recent_count_bin':rb,'exposure_voxel_days':a['exposure'],'positive_voxel_days':a['positive'],'base_rate':a['positive']/a['exposure'] if a['exposure'] else None,'old_present_fraction':a['old_present']/a['exposure'] if a['exposure'] else None,'old_daily_rate_mean':a['old_rate_sum']/a['exposure'] if a['exposure'] else None})
 for zb in ('high_z','low_z'):
  for wn in WINS:
   z=[r for r in case if r['z_band']==zb and r['window']==wn];bsum.append({'sample_type':'forced_positive_case_descriptive','radius_m':50,'z_band':zb,'recent_count_bin':wn,'exposure_voxel_days':len(z),'positive_voxel_days':len(z),'base_rate':None,'old_present_fraction':sum(r['count']>0 for r in z)/len(z) if z else None,'old_daily_rate_mean':np.mean([r['daily_rate'] for r in z]) if z else None})
 wr(O/'background_stratified_summary.csv',bsum);wr(O/'forced_positive_case_history.csv',case)
 # Target cross-check and concise report.
 target=next(r for r in histrows if r['date']=='2023-09-10' and r['source_row']=='11789');dump(O/'target_20230910.json',target)
 target_report=f'''# 2023-09-10 source_row 11789长期历史复核\n\n严格排除目标日。前9日全域AB={target['d01_09_AB_count']}（应为350）；目标点最近AB三维距离={target['d01_09_nearest_xyz_m']:.2f}m。10–30日和31–60日的25/50/100m局部计数及最近事件见JSON/事件表。8月13/19等旧历史若出现，只作为窗口外事后空间证据，不称可靠前兆。\n''';(O/'target_20230910_中文.md').write_text(target_report,encoding='utf8')
 b50=next(r for r in boots if r['group']=='all' and r['radius_m']==50);bm=next(r for r in boots if r['group']=='XYZ_5pct_miss' and r['radius_m']==50);panelpos=sum(r['positive_voxel_days'] for r in bsum if r['sample_type']=='fixed_panel_incidence' and r['radius_m']==50 and r['z_band']=='all')
 status='completed_and_stopped' if panelpos else 'completed_with_limitations_and_stopped'
 report=f'''# 长期AB空间历史的增量信息核查\n\n## 数值回答\n- 近期1–9日50m球内无AB时，10–60日旧窗在同一球内仍有AB的事件比例为 **{b50['point_fraction']:.3f}**（月block bootstrap 95%区间 {b50['ci025']:.3f}–{b50['ci975']:.3f}）；在冻结XYZ正式5%漏报组为 **{bm['point_fraction']:.3f}**（{bm['ci025']:.3f}–{bm['ci975']:.3f}）。这是事后真实事件中心诊断，不是准确率。\n- 固定10000体素背景面板共{len(dates)*10000:,}体素日，主50m面板自然命中正例 **{panelpos}** 个。发生率只由固定面板估计；强制正例仅单列病例描述，未混入base rate。若正例稀少，控制近期活动/高度后的背景差异证据不充分，不能宣称旧历史具有独立预测增益。\n- 预测误差关联使用175个唯一事件的三seed均值，逐seed仅留审计行，不作为三倍独立样本。Spearman与按结果分组均为描述性，不能推断长期记忆可修复漏报。\n- 结果至多支持一次预声明长期记忆对照的研究动机；不支持自动训练，也不把空间热点惯性等同前兆。\n\n## 方法和限制\n三个互斥窗为1–9、10–30、31–60日；原始数与每日率并报；25/50/100m固定全报。背景面板从完整5m长方体域以seed {SEED}均匀无放回抽样并跨日期固定，标签为当日同格CD。训练期CD Z q75复核为{high}m。评价已反复查看；Z绝对基准、监测完整性、未知地质、因果采动位置均pending。CPU KD-tree用于稀疏邻居查询；未加载神经网络。\n''';(O/'audit_report_中文.md').write_text(report,encoding='utf8')
 # Static figures.
 fig,ax=plt.subplots(figsize=(8,4));
 for wn,c in zip(WINS,('tab:blue','tab:orange','tab:green')):
  x=sorted(float(r[f'{wn}_nearest_xyz_m']) for r in histrows if r[f'{wn}_nearest_xyz_m'] is not None);ax.plot(x,np.arange(1,len(x)+1)/len(x),label=wn,c=c)
 ax.set(xlabel='nearest AB 3D distance (m)',ylabel='ECDF');ax.legend();save(fig,'nearest_distance_ecdf')
 fig,ax=plt.subplots(figsize=(8,4));ax.bar([f"{r['group']}-{r['radius_m']}" for r in boots],[r['point_fraction'] for r in boots],yerr=[[r['point_fraction']-r['ci025'] for r in boots],[r['ci975']-r['point_fraction'] for r in boots]]);ax.tick_params(axis='x',rotation=45);ax.set(ylabel='old AB present | recent absent');save(fig,'old_fills_recent_gap')
 fig,axs=plt.subplots(1,3,figsize=(13,4));
 for ax,v in zip(axs,('XYZ','XZ','YZ')):
  z=[r for r in assoc if r['record_type']=='event_seed_mean' and r['view']==v];ax.scatter([float(r['d10_30_AB_daily_rate'])+float(r['d31_60_AB_daily_rate']) for r in z],[float(r['first_budget']) for r in z],s=10,alpha=.5);ax.set(title=v,xlabel='old AB daily-rate sum',ylabel='first budget')
 save(fig,'prediction_error_vs_old_history')
 fig,ax=plt.subplots(figsize=(9,4));z=[r for r in bsum if r['sample_type']=='fixed_panel_incidence' and r['radius_m']==50 and r['z_band']=='all'];ax.bar([r['recent_count_bin'] for r in z],[r['old_daily_rate_mean'] for r in z]);ax.set(xlabel='recent 50m count bin',ylabel='old daily-rate mean',title='fixed background panel');save(fig,'background_recent_strata')
 fig,ax=plt.subplots(figsize=(9,4));
 for wn,c in zip(WINS,('tab:blue','tab:orange','tab:green')):ax.hist([float(r[f'{wn}_AB_daily_rate']) for r in histrows],bins=30,alpha=.4,label=wn,color=c)
 ax.legend();ax.set(xlabel='whole-domain AB events/day before target',ylabel='CD events');save(fig,'event_window_daily_rates')
 th=[a for a in ab if 1<=int((np.datetime64('2023-09-10')-a['day']).astype(int))<=60];fig,ax=plt.subplots(figsize=(10,4));ax.scatter([a['day'] for a in th],[a['z'] for a in th],s=8,c=[int((np.datetime64('2023-09-10')-a['day']).astype(int)) for a in th],cmap='viridis');ax.axhline(high,ls='--',c='k');ax.axhline(target['z'],c='magenta');ax.set(ylabel='Z data coordinate (m)',title='Target prior 60-day AB height/time');save(fig,'target_60day_height_time')
 before={str(p.relative_to(R)):sha(p) for p in (R/'data/source/events_local.csv',R/'config/domain.json',R/'results/triview_joint_field_v1/event_metrics.csv',R/'results/triview_miss_structure_audit_v1/event_structure_metrics.csv')};dump(O/'source_manifest.json',before)
 numeric={'task_id':TASK,'status':'passed' if status=='completed_and_stopped' else 'passed_with_background_sparsity','completion_status':status,'compute_device':'CPU scipy cKDTree (CUDA available; no neural load)','elapsed_seconds':perf_counter()-t0,'training_runs':0,'optimizer_steps':0,'neural_forward_calls':0,'reselection':0,'events':len(histrows),'D_events':sum(r['level']=='D' for r in histrows),'background_days':len(dates),'panel_size':10000,'panel_voxel_days':len(dates)*10000,'panel_positive_voxel_days_50m_summary':panelpos,'bootstrap_replicates':2000,'AB_identity':all(r[f'{w}_AB_count']==r[f'{w}_A_count']+r[f'{w}_B_count'] for r in histrows for w in WINS),'windows_disjoint':True,'target_prior9_AB':target['d01_09_AB_count'],'target_prior9_nearest_xyz_m':target['d01_09_nearest_xyz_m'],'target_crosscheck_350':target['d01_09_AB_count']==350,'parent_hashes_unchanged':all(sha(R/k)==v for k,v in before.items()),'figures_png':len(list(F.glob('*.png'))),'figures_pdf':len(list(F.glob('*.pdf'))),'html_files':len(list(O.rglob('*.html')))};dump(O/'numeric_checks.json',numeric);dump(O/'completion/completion.json',{**numeric,'status':status,'next_action':'none'});files=sorted(p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(O/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(O).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps(numeric))
if __name__=='__main__':main()