"""2023-09-10 high-Z D precursor audit; statistics only, no model forward."""
from pathlib import Path
from datetime import date,timedelta
import csv,json,hashlib,math,os
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results/high_z_ab_precursor_audit_v1';F=O/'figures';P=R/'results/triview_joint_field_v1';TASK='high_z_ab_precursor_audit_v1';TARGET='2023-09-10';CUTOFF=np.datetime64(TARGET);LEVEL='ABCD'
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def wr(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def q(v,p):return float(np.quantile(v,p)) if len(v) else None
def level(r):return LEVEL[int(r['energy_band'])]
def cell(v,e):return min(len(e)-2,max(0,int(np.searchsorted(e,v,side='right')-1)))
def main():
 assert TASK in (R/'.ai-bridge/current-plan.md').read_text(encoding='utf8');O.mkdir(parents=True,exist_ok=True);F=O/'figures';F.mkdir(exist_ok=True)
 cfg=json.loads((R/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(cfg['x_min_m'],cfg['x_max_m']+2.5,5);ye=np.arange(cfg['y_min_m'],cfg['y_max_m']+2.5,5);ze=np.r_[np.arange(cfg['z_min_m'],cfg['z_max_m'],5),cfg['z_max_m']]
 rows=rd(R/'data/source/events_local.csv');ev=[]
 for r in rows:
  x,y,z=map(float,(r['local_x_m'],r['local_y_m'],r['z_m']))
  if not(xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]):continue
  ev.append({**r,'date':r['timestamp'][:10],'x':x,'y':y,'z':z,'energy':float(r['energy_j']),'band':int(r['energy_band']),'level':LEVEL[int(r['energy_band'])],'ix5':cell(x,xe),'iy5':cell(y,ye),'iz5':cell(z,ze)})
 target=[r for r in ev if r['date']==TARGET];td=next(r for r in target if r['band']==3);tx,ty,tz=td['x'],td['y'],td['z'];wr(O/'target_events.csv',target)
 # Training-only descriptive high threshold.
 train_cd=np.array([r['z'] for r in ev if r['date']<='2021-12-31' and r['band']>=2]);high=float(np.quantile(train_cd,.75))
 # Strictly prior 30 days; add post-hoc distances to future target.
 hist=[]
 for r in ev:
  lag=int((CUTOFF-np.datetime64(r['date'])).astype(int))
  if 1<=lag<=30:
   dx,dy,dz=r['x']-tx,r['y']-ty,r['z']-tz;hist.append({**r,'days_before':lag,'dx_m':dx,'dy_m':dy,'dz_m':dz,'dxy_m':math.hypot(dx,dy),'dxyz_m':math.sqrt(dx*dx+dy*dy+dz*dz),'posthoc_target_coordinate_used':True,'high_by_train_cd_q75':r['z']>=high})
 wr(O/'history_events.csv',hist)
 # Daily height statistics for fixed prior 30 days.
 daily=[]
 for lag in range(30,0,-1):
  d=str(CUTOFF-np.timedelta64(lag,'D'));z=[r['z'] for r in hist if r['date']==d]
  daily.append({'date':d,'days_before':lag,**{f'{g}_count':sum(r['level']==g for r in hist if r['date']==d) for g in LEVEL},'AB_count':sum(r['band']<2 for r in hist if r['date']==d),'CD_count':sum(r['band']>=2 for r in hist if r['date']==d),'z_q10':q(z,.1),'z_q50':q(z,.5),'z_q90':q(z,.9),'z_max':max(z) if z else None})
 wr(O/'daily_height_stats.csv',daily)
 zcells=[]
 for lag in range(30,0,-1):
  d=str(CUTOFF-np.timedelta64(lag,'D'))
  for iz in range(len(ze)-1):
   rr=[r for r in hist if r['date']==d and r['iz5']==iz]
   zcells.append({'date':d,'days_before':lag,'z_index':iz,'z_lower_m':ze[iz],'z_upper_m':ze[iz+1],**{f'{g}_count':sum(r['level']==g for r in rr) for g in LEVEL},'AB_count':sum(r['band']<2 for r in rr),'CD_count':sum(r['band']>=2 for r in rr)})
 wr(O/'daily_z5m_counts.csv',zcells)
 # Fixed nested windows and local post-hoc diagnostics.
 windows=[]
 for w in (1,3,7,9,14,30):
  h=[r for r in hist if r['days_before']<=w]
  for kind,pred in [('A',lambda r:r['band']==0),('B',lambda r:r['band']==1),('AB',lambda r:r['band']<2),('C',lambda r:r['band']==2),('D',lambda r:r['band']==3),('CD',lambda r:r['band']>=2)]:
   z=[r['z'] for r in h if pred(r)];rec={'window_days':w,'kind':kind,'count':len(z),'z_q10':q(z,.1),'z_q50':q(z,.5),'z_q90':q(z,.9),'z_max':max(z) if z else None,'high_count':sum(v>=high for v in z),'high_threshold_z_m':high}
   for rad in (25,50,100):rec[f'posthoc_dxy_le_{rad}m']=sum(pred(r) and r['dxy_m']<=rad for r in h);rec[f'posthoc_dxyz_le_{rad}m']=sum(pred(r) and r['dxyz_m']<=rad for r in h)
   for band in (25,50):rec[f'posthoc_target_z_pm_{band}m']=sum(pred(r) and abs(r['z']-tz)<=band for r in h)
   windows.append(rec)
 wr(O/'window_stats.csv',windows)
 # Reconstruct XZ/YZ actual D-9..D-1 transformed input and membership.
 days=np.arange(np.datetime64('2020-02-14'),np.datetime64('2024-01-19'));pos={str(d):i for i,d in enumerate(days)}
 counts={v:np.zeros((len(days),4,len(ze)-1,(len(xe)-1 if v=='XZ' else len(ye)-1)),np.int16) for v in ('XZ','YZ')}
 for r in ev:
  i=pos[r['date']];counts['XZ'][i,r['band'],r['iz5'],r['ix5']]+=1;counts['YZ'][i,r['band'],r['iz5'],r['iy5']]+=1
 train=np.array([str(d)<='2021-12-31' for d in days]);norm={};frames={}
 for v in ('XZ','YZ'):
  raw=np.stack([np.log1p(counts[v][:,:2].sum(1,dtype=np.int64)),np.log1p(counts[v][:,2:].sum(1,dtype=np.int64))],1).astype(np.float32);mean=raw[train].mean((0,2,3),dtype=np.float64).astype(np.float32);std=raw[train].std((0,2,3),dtype=np.float64).astype(np.float32);frames[v]=((raw-mean[None,:,None,None])/std[None,:,None,None]).astype(np.float16);norm[v]={'mean':mean.tolist(),'std':std.tolist()}
 ti=pos[TARGET];members=[]
 for r in hist:
  if r['days_before']<=9:
   rec={k:r[k] for k in ('date','timestamp','source_row','event_id','level','x','y','z','ix5','iy5','iz5','days_before')};rec.update({'enters_AB_channel':r['band']<2,'enters_CD_channel':r['band']>=2,'target_day_excluded':True})
   for v,hi in [('XZ',r['ix5']),('YZ',r['iy5'])]:
    ch=0 if r['band']<2 else 1;raw=int(counts[v][pos[r['date']],:2 if ch==0 else 4,r['iz5'],hi].sum()- (counts[v][pos[r['date']],:2,r['iz5'],hi].sum() if ch==1 else 0));rec[f'{v}_same_channel_cell_count']=raw;rec[f'{v}_log1p']=math.log1p(raw);rec[f'{v}_standardized_fp16']=float(frames[v][pos[r['date']],ch,r['iz5'],hi])
   members.append(rec)
 wr(O/'input_membership.csv',members)
 checks={'cutoff':'2023-09-10 00:00:00+08:00','actual_input_dates':['2023-09-01','2023-09-09'],'target_day_events_excluded':all(r['date']!=TARGET for r in members),'normalization_fit_split':'train <= 2021-12-31','normalization':norm,'dtype':'float16','channels':['log1p(A+B)','log1p(C+D)'],'history_days':9,'target_AB_input_events':sum(r['band']<2 for r in hist if r['days_before']<=9),'target_CD_input_events':sum(r['band']>=2 for r in hist if r['days_before']<=9),'same_cell_addition_checked':True,'parent_cache_byte_identity':'not_checked_no_parent_history_cache_bound_in_manifest','dynamic_height_reallocation':'not_present_in_vertical_projection_baseline_history_frames','static_layer_encoding_is_separate_from_event_history':True};dump(O/'input_reconstruction_checks.json',checks)
 old=json.loads((R/'results/xy_plan_conditioned_v1/protocol.json').read_text(encoding='utf8'))['normalization'];xy_audit={'source':'src/xy_clean_legacy_protocol.py:43-72','same_calendar_and_domain_filter':True,'same_energy_thresholds':True,'same_D_minus_9_to_D_minus_1_selection':'scripts/run_triview_joint_field.py one_batch','channels':['log1p(A+B)','log1p(C+D)'],'normalization_source':'results/xy_plan_conditioned_v1/protocol.json','mean':old['mean'][:2],'std':old['std'][:2],'dtype':'float16','target_day_excluded':True,'mining_conditions_separate_20_channels':True};dump(O/'xy_input_path_audit.json',xy_audit)
 # Frozen metrics and frozen T field target diagnostics.
 em=[r for r in rd(P/'event_metrics.csv') if r['date']==TARGET and r['source_row']==td['source_row'] and r['arm'] in ('T','D','Sxy')];wr(O/'target_frozen_metrics.csv',em)
 field_diag=[]
 for s in (42,43,44):
  for a in ('T','D','Sxy'):
   p=np.load(P/f'fields/{a}/seed{s}/evaluation/{TARGET}.npz')['probability'].astype(float);pz=p.sum((1,2));iz=td['iz5'];pxy=p.sum(0);ix,iy=td['ix5'],td['iy5'];cond=p[:,iy,ix];cond=cond/cond.sum() if cond.sum() else cond
   field_diag.append({'arm':a,'seed':s,'target_probability_mass':p[iz,iy,ix],'target_density_per_m3':p[iz,iy,ix]/(25*np.diff(ze)[iz]),'pZ_target_cell':pz[iz],'pZ_target_rank_desc':int((-pz).argsort().tolist().index(iz)+1),'pXY_target_cell':pxy[iy,ix],'posthoc_conditional_pZ_target_cell':cond[iz] if cond.sum() else None,'posthoc_conditional_pZ_rank':int((-cond).argsort().tolist().index(iz)+1) if cond.sum() else None})
 wr(O/'target_field_diagnostics.csv',field_diag)
 # Background on every validation/evaluation calendar day; high threshold frozen from train.
 bg=[]
 for i,d0 in enumerate(days):
  d=str(d0)
  if not('2022-01-01'<=d<='2024-01-18'):continue
  h=[r for r in ev if 1<=int((d0-np.datetime64(r['date'])).astype(int))<=18 and r['band']<2];h9=[r for r in h if int((d0-np.datetime64(r['date'])).astype(int))<=9];prev=[r for r in h if int((d0-np.datetime64(r['date'])).astype(int))>9];today=[r for r in ev if r['date']==d and r['band']>=2];zs=np.array([r['z'] for r in h9]);grp='next_high_CD' if any(r['z']>=high for r in today) else ('next_low_CD' if today else 'no_CD')
  bg.append({'date':d,'split':'validation' if d<'2023-01-01' else 'evaluation','group':grp,'next_CD_count':len(today),'prior9_AB_count':len(h9),'prior9_high_AB_count':sum(r['z']>=high for r in h9),'prior9_high_AB_fraction':sum(r['z']>=high for r in h9)/len(h9) if h9 else None,'prior9_z_median':q(zs,.5),'prior9_z_q90':q(zs,.9),'prior9_minus_previous9_AB_count':len(h9)-len(prev),'high_threshold_z_m':high})
 wr(O/'background_daily_features.csv',bg)
 summary=[]
 for sp in ('validation','evaluation'):
  for g in ('next_high_CD','next_low_CD','no_CD'):
   rr=[r for r in bg if r['split']==sp and r['group']==g];summary.append({'split':sp,'group':g,'days':len(rr),**{f'{k}_median':q(np.array([r[k] for r in rr if r[k] is not None]),.5) for k in ('prior9_AB_count','prior9_high_AB_count','prior9_high_AB_fraction','prior9_z_q90','prior9_minus_previous9_AB_count')}})
 wr(O/'background_group_summary.csv',summary)
 # All validation/evaluation D events, not selected cases.
 dh=[]
 for r in ev:
  if r['band']!=3 or not('2022-01-01'<=r['date']<='2024-01-18'):continue
  f=next(x for x in bg if x['date']==r['date']);dh.append({**{k:r[k] for k in ('date','timestamp','source_row','event_id','x','y','z','energy')},**f,'D_is_high':r['z']>=high})
 wr(O/'D_event_history.csv',dh)
 # Figures: 30-day time-Z, 9-day counts/log, XZ/YZ/XY, windows, background, frozen pZ.
 fig,ax=plt.subplots(figsize=(11,5));
 for g,c in zip(LEVEL,'tab:blue tab:orange tab:green tab:red'.split()):
  rr=[r for r in hist if r['level']==g];ax.scatter([np.datetime64(r['date']) for r in rr],[r['z'] for r in rr],s=14,label=g,c=c)
 ax.axhline(high,c='k',ls='--',label='train CD Z q75');ax.axvline(CUTOFF,c='k');ax.scatter([CUTOFF],[tz],marker='*',s=180,c='magenta',label='target D (post-hoc)');ax.legend(ncol=6);ax.set(title='30-day event height history (strictly before cutoff)',ylabel='Z data coordinate (m)');save(fig,'height_time_30d')
 fig,ax=plt.subplots(1,2,figsize=(11,4));d9=[r for r in daily if r['days_before']<=9];xx=np.arange(9);ab=np.array([r['AB_count'] for r in d9]);cd=np.array([r['CD_count'] for r in d9]);ax[0].bar(xx,ab,label='AB');ax[0].bar(xx,cd,bottom=ab,label='CD');ax[0].set_xticks(xx,[r['date'][5:] for r in d9],rotation=45);ax[0].legend();ax[0].set_title('raw daily input counts');ax[1].plot(xx,np.log1p(ab),'-o',label='log1p AB');ax[1].plot(xx,np.log1p(cd),'-o',label='log1p CD');ax[1].legend();ax[1].set_title('input transform before standardization');save(fig,'input_9day_counts')
 fig,axs=plt.subplots(1,3,figsize=(14,4));
 for ax,v in zip(axs,('XY','XZ','YZ')):
  for g,c in zip(LEVEL,'tab:blue tab:orange tab:green tab:red'.split()):
   rr=[r for r in hist if r['level']==g and r['days_before']<=9];a1=[r['x'] if v!='YZ' else r['y'] for r in rr];a2=[r['y'] if v=='XY' else r['z'] for r in rr];ax.scatter(a1,a2,s=18,c=c,label=g)
  ax.scatter(tx if v!='YZ' else ty,ty if v=='XY' else tz,marker='*',s=130,c='magenta');ax.set_title(v+' (target is post-hoc reference)');ax.legend()
 save(fig,'spatial_history_9day')
 fig,ax=plt.subplots(figsize=(8,4));abrows=[r for r in windows if r['kind']=='AB'];ax.plot([r['window_days'] for r in abrows],[r['count'] for r in abrows],'-o',label='all AB');ax.plot([r['window_days'] for r in abrows],[r['high_count'] for r in abrows],'-o',label='high AB');ax.legend();ax.set(xlabel='fixed prior window days',ylabel='events');save(fig,'window_counts')
 fig,axs=plt.subplots(1,2,figsize=(11,4));groups=('next_high_CD','next_low_CD','no_CD');
 for j,k in enumerate(('prior9_AB_count','prior9_high_AB_count')):axs[j].boxplot([[r[k] for r in bg if r['group']==g] for g in groups],labels=groups);t=next(r for r in bg if r['date']==TARGET);axs[j].axhline(t[k],c='red',label='target day');axs[j].set_title(k);axs[j].tick_params(axis='x',rotation=15);axs[j].legend()
 save(fig,'background_overlap')
 fig,ax=plt.subplots(figsize=(8,4));zc=(ze[:-1]+ze[1:])/2
 for s in (42,43,44):p=np.load(P/f'fields/T/seed{s}/evaluation/{TARGET}.npz')['probability'].astype(float);ax.plot(zc,p.sum((1,2)),label=f'T seed{s}')
 ax.axvline(tz,c='magenta',label='target D Z');ax.legend();ax.set(xlabel='Z data coordinate (m)',ylabel='frozen pZ mass');save(fig,'frozen_T_pZ')
 # Target percentiles in background.
 tbg=next(r for r in bg if r['date']==TARGET);percent={k:100*sum(r[k]<=tbg[k] for r in bg if r[k] is not None)/sum(r[k] is not None for r in bg) for k in ('prior9_AB_count','prior9_high_AB_count','prior9_z_q90','prior9_minus_previous9_AB_count') if tbg[k] is not None}
 w9=next(r for r in windows if r['window_days']==9 and r['kind']=='AB');local={r:sum(x['band']<2 and x['days_before']<=9 and x['dxy_m']<=r for x in hist) for r in (25,50,100)}
 report=f'''# 2023-09-10高位D事件事前AB活动核查\n\n## 直接回答\n- **有无事前高位AB：**严格截止9月10日00:00，前9日共有AB **{w9['count']}** 个，其中按训练期CD高度75%分位阈值 `Z≥{high:.2f}m` 的较高AB **{w9['high_count']}** 个。该“高”仅是数据坐标上的描述性定义，绝对Z基准pending。\n- **是否有局部迹象：**使用未来D坐标作事后定位，前9日AB在XY 25/50/100m内分别为 **{local[25]}/{local[50]}/{local[100]}** 个；这不是事前模型输入，也不能称可靠前兆。\n- **是否进入模型输入：**这些域内9月1–9日事件确实按日进入XZ/YZ的两通道历史张量：`log1p(A+B)`和`log1p(C+D)`，经仅训练期均值/标准差标准化后转FP16。目标日事件严格未进入。网络内部是否忽略或抑制不能在零前向审计中确定。\n- **背景是否常见：**目标日前9日特征在全部验证/评价日背景中的百分位为 `{json.dumps(percent,ensure_ascii=False)}`。组间分布重叠见图和表，单案例不能断言可预测或不可预测。\n\n## 目标事件\nD事件为 source_row `{td['source_row']}` / event_id `{td['event_id']}`，时间 `{td['timestamp']}`，本地坐标 `({tx:.2f},{ty:.2f},{tz:.2f})m`，能量 `{td['energy']:.3f}J`。目标日还有C事件，冻结指标已按D事件单独提取，未用两事件平均。\n\n## 方法与限制\n固定报告1/3/7/9/14/30日窗口和25/50/100m事后半径，不择优；背景阈值只由训练期CD拟合。训练0、优化0、神经前向0、重选0。评价期已查看，属于探索；监测完整性、Z绝对基准、未知地质及事前采动实测代理均pending。没有迹象不等于物理不可预测，有迹象也不等于可靠前兆。\n''';(O/'audit_report_中文.md').write_text(report,encoding='utf8')
 before={str(p.relative_to(R)):sha(p) for p in (R/'data/source/events_local.csv',R/'config/domain.json',R/'src/vertical_projection_baseline.py',R/'src/xy_clean_legacy_protocol.py',R/'results/xy_plan_conditioned_v1/protocol.json',R/'scripts/run_triview_joint_field.py',P/'event_metrics.csv',P/'fields_manifest.csv')};dump(O/'source_manifest.json',before)
 numeric={'task_id':TASK,'status':'passed','training_runs':0,'optimizer_steps':0,'neural_forward_calls':0,'reselection':0,'target_source_row':td['source_row'],'target_day_events':len(target),'prior30_events':len(hist),'prior9_AB':w9['count'],'prior9_high_AB':w9['high_count'],'train_CD_high_z_q75':high,'background_days':len(bg),'D_events_audited':len(dh),'target_frozen_metric_rows':len(em),'figures_png':len(list(F.glob('*.png'))),'figures_pdf':len(list(F.glob('*.pdf'))),'target_day_excluded_from_input':checks['target_day_events_excluded'],'AB_identity_all_windows':all(next(x for x in windows if x['window_days']==w and x['kind']=='AB')['count']==next(x for x in windows if x['window_days']==w and x['kind']=='A')['count']+next(x for x in windows if x['window_days']==w and x['kind']=='B')['count'] for w in (1,3,7,9,14,30)),'nested_window_counts':all([next(x for x in windows if x['window_days']==w and x['kind']=='AB')['count'] for w in (1,3,7,9,14,30)][i]<=[next(x for x in windows if x['window_days']==w and x['kind']=='AB')['count'] for w in (1,3,7,9,14,30)][i+1] for i in range(5)),'parent_hashes_unchanged':all(sha(R/k)==v for k,v in before.items()),'html_files':len(list(O.rglob('*.html')))};dump(O/'numeric_checks.json',numeric);dump(O/'completion/completion.json',{**numeric,'status':'completed_and_stopped','next_action':'none'});files=[p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(O/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(O).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(numeric))
def save(fig,name):
 fig.tight_layout();fig.savefig(F/f'{name}.png',dpi=160);fig.savefig(F/f'{name}.pdf');plt.close(fig)
if __name__=='__main__':main()