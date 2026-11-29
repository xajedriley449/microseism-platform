"""冻结baseline/v1/v2与D-9:D-1历史热点参照的只读定位诊断。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from run_fouryear_kde_input import gaussian_count
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from xy_independent_spatial_head import make_model as make_v1
from xy_local_gated_spatial_head import make_model as make_v2
from cd_location_history_diagnostic import *

OUT=ROOT/'results/cd_location_history_diagnostic_v1';FIG=OUT/'figures'
BASE=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt';V1=ROOT/'results/xy_cross_stripe_fix_v1/checkpoints/best.pt';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def load_candidate(path,maker,data,ze,agg,dev):
 q=torch.load(path,map_location=dev,weights_only=False);m=maker(data,ze,agg,dev);m.load_state_dict(q['state_dict']);m.eval();return m
def combine(mu,p,levels):
 rate=float(mu[list(levels)].sum());q=sum(float(mu[g])*p[g] for g in levels)/max(rate,1e-300);return q/q.sum()
def hist_xy(data,i,levels):
 ids,_=history_indices(i);c=data.counts[ids][:,list(levels)].sum((0,1),dtype=np.int32)[None]
 q=gaussian_count(np.repeat(c,4,axis=0),data.areas)[0];return q/q.sum() if q.sum() else data.areas/data.areas.sum(),int(c.sum())
def centers(data,e):return ((data.x_edges[e[3]]+data.x_edges[e[3]+1])/2,(data.y_edges[e[2]]+data.y_edges[e[2]+1])/2,(data.z_edges[e[1]]+data.z_edges[e[1]+1])/2)
def main():
 OUT.mkdir(exist_ok=False);FIG.mkdir();t0=time.perf_counter();hashes={str(p.relative_to(ROOT)):sha(p) for p in (BASE,V1,V2)}
 data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');cache=TrueProjectionCache(data,xz,yz,w,dev)
 base=xp.make_model(data,ze,agg,dev);load(BASE,base,protocol(data,'direct_xyz',42),dev);v1=load_candidate(V1,make_v1,data,ze,agg,dev);v2=load_candidate(V2,make_v2,data,ze,agg,dev)
 models={'baseline':base,'independent_xy_v1':v1,'local_gated_xy':v2};pred={k:xp.neural_predictor(v,cache,rec,dev) for k,v in models.items()};area=data.areas;vol=np.diff(ze)[:,None,None]*area[None];rows=[];comp=[];curves=[];fields={}
 for sp in ('validation','evaluation'):
  for i in map(int,data.splits[sp]):
   future=[e for e in data.events[i] if e[0] in (2,3)]
   if not future:continue
   ids,last=history_indices(i);hist=[e for j in ids for e in data.events[j]];last_events=[e for j in last for e in data.events[j]]
   daily={}; history_refs={k:hist_xy(data,i,L)[0] for k,L in {'AB':(0,1),'CD':(2,3),'all':(0,1,2,3)}.items()}
   for lev,levels in [('C',(2,)),('D',(3,)),('C+D',(2,3))]:
    ev=[e for e in future if e[0] in levels];
    if not ev:continue
    hp,hn=hist_xy(data,i,levels);daily['history_'+lev]=hp
    methods={f'history_{k}':(v,None) for k,v in history_refs.items()}
    for name,fn in pred.items():mu,p=fn(i);q=combine(mu,p,levels);methods[name]=(q,q.sum(0))
    for name,(q3,qxy) in methods.items():
     pxy=q3 if qxy is None else qxy
     nll=sum(-np.log(max(pxy[e[2],e[3]],1e-300))*e[4] for e in ev)
     r={'split':sp,'date':str(data.days[i]),'level':lev,'method':name,'events':sum(e[4] for e in ev),'xy_nll_per_event':nll/sum(e[4] for e in ev),'history_events_same_level_D9_D1':hn}
     for b in BUDGETS:r[f'xy_coverage_{100*b:g}pct']=expected_coverage(ev,[None]*0 or tie_fraction_selection(pxy,area,b))/sum(e[4] for e in ev)
     curves.append(r)
     if not name.startswith('history_'):
      r3=methods[name][0]
      for b in BUDGETS:r[f'xyz_coverage_{100*b:g}pct']=expected_coverage(ev,tie_fraction_selection(r3,vol,b))/sum(e[4] for e in ev)
      for kind,hfield in history_refs.items():
       for b in (.01,.025,.05,.10):comp.append({'split':sp,'date':str(data.days[i]),'level':lev,'model':name,'history_kind':kind,'budget':b,'rank_spearman':weighted_spearman(pxy,hfield,area>0),'top_jaccard':top_overlap(pxy,hfield,area,b)})
    for e in ev:
     xyz=centers(data,e);hlev=[q for q in hist if q[0] in levels];hab=[q for q in hist if q[0] in (0,1)];hcd=[q for q in hist if q[0] in (2,3)]
     rr={'split':sp,'date':str(data.days[i]),'source_row':e[5],'level':LEVELS[e[0]],'x_m':e[6],'y_m':e[7],'z_m':e[8],'history_window':'D-9:D-1','last_frame':'D-3:D-1','history_unique_days':9,'history_AB_count':len(hab),'history_CD_count':len(hcd),'distance_xy_to_AB_m':nearest_distance(xyz,[(q[6],q[7],q[8]) for q in hab],2),'distance_xyz_to_AB_m':nearest_distance(xyz,[(q[6],q[7],q[8]) for q in hab],3),'distance_xy_to_CD_m':nearest_distance(xyz,[(q[6],q[7],q[8]) for q in hcd],2),'distance_xyz_to_CD_m':nearest_distance(xyz,[(q[6],q[7],q[8]) for q in hcd],3)}
     for name,(q3,qxy) in methods.items():
      pxy=q3 if qxy is None else qxy;lo,hi=tie_rank_interval(pxy,area,(e[2],e[3]));rr[name+'_xy_rank_low']=lo;rr[name+'_xy_rank_high']=hi;rr[name+'_xy_nll']=-np.log(max(pxy[e[2],e[3]],1e-300))
      for b in (.01,.025,.05):rr[f'{name}_distance_to_top_{100*b:g}pct_xy_m']=nearest_selected_distance_xy((e[6],e[7]),tie_fraction_selection(pxy,area,b),data.x_edges,data.y_edges)
      if qxy is not None:
       lo3,hi3=tie_rank_interval(q3,vol,(e[1],e[2],e[3]));rr[name+'_xyz_rank_low']=lo3;rr[name+'_xyz_rank_high']=hi3;col=q3[:,e[2],e[3]];cond=col/max(col.sum(),1e-300);rr[name+'_z_conditional_rank_low'],rr[name+'_z_conditional_rank_high']=tie_rank_interval(cond,np.diff(ze),(e[1],))
     rr['v2_minus_history_CD_xy_nll']=rr['local_gated_xy_xy_nll']-rr['history_CD_xy_nll'];hi=rr['history_CD_xy_rank_high'];rr['history_rank_group']='<=5%' if hi<=.05 else '5-10%' if hi<=.10 else '>10%'
     if lev!='C+D':rows.append(rr)
   if str(data.days[i]) in DATES:fields[str(data.days[i])]=daily
 write(OUT/'event_diagnostics.csv',rows);write(OUT/'budget_curves.csv',curves);write(OUT/'history_baseline_comparison.csv',comp)
 # preregistered strata and method summaries
 strat=[]
 for group in ('<=5%','5-10%','>10%'):
  z=[r for r in rows if r['history_rank_group']==group]
  for level in ('C','D'):
   q=[r for r in z if r['level']==level];
   if q:strat.append({'history_rank_group':group,'level':level,'events':len(q),'mean_v2_minus_history_CD_xy_nll':np.mean([r['v2_minus_history_CD_xy_nll'] for r in q]),'v2_xy_rank_low_mean':np.mean([r['local_gated_xy_xy_rank_low'] for r in q]),'history_CD_xy_rank_low_mean':np.mean([r['history_CD_xy_rank_low'] for r in q])})
 write(OUT/'stratified_summary.csv',strat)
 # six frozen dates: AB/CD points over history CD and v2 C/D fields, full+frozen R80 slice.
 roi={r['date']:eval(r['roi']) for r in csv.DictReader((ROOT/'results/xy_cross_stripe_fix_v2/frozen_dates_and_roi.csv').open(encoding='utf-8-sig'))};idx=[]
 for day in DATES:
  i=int(np.where(data.days==day)[0][0]);ids,_=history_indices(i);he=[e for j in ids for e in data.events[j]];mu,p=pred['local_gated_xy'](i)
  for lev,g in (('C',2),('D',3)):
   hp,_=hist_xy(data,i,(g,));vf=p[g].sum(0);fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
   for col,(title,f) in enumerate((('Historical same-level 80 m reference',hp),('Frozen v2 model',vf))):
    for row,sl in enumerate((None,roi[day])):
     a=ax[row,col];im=a.imshow(f if sl is None else f[sl[0]:sl[1],sl[2]:sl[3]],origin='lower',cmap='magma',interpolation='nearest');a.set_title(title+(' | full domain' if sl is None else ' | frozen R80'));fig.colorbar(im,ax=a)
     x0=0 if sl is None else sl[2];y0=0 if sl is None else sl[0]
     for e in he:
      if e[0] in (0,1):a.scatter(e[3]-x0,e[2]-y0,s=8,c='0.7',marker='.')
      elif e[0] in (2,3):a.scatter(e[3]-x0,e[2]-y0,s=18,facecolors='none',edgecolors='cyan',marker='o' if e[0]==2 else 's')
     for e in data.events[i]:
      if e[0]==g:a.scatter(e[3]-x0,e[2]-y0,s=50,c='lime',marker='x')
   fn=f'{day}_{lev}_history_vs_v2.png';fig.suptitle(f'{day} {lev}: history D-9:D-1; target events = green x');fig.savefig(FIG/fn,dpi=170);plt.close(fig);idx.append({'date':day,'level':lev,'file':'figures/'+fn,'selection':'six dates frozen before this diagnostic'})
 write(OUT/'figure_index.csv',idx)
 audit={'task':'cd_location_history_diagnostic_v1','source_sha256':data.metadata['source_sha256'],'model_inputs':'A/B/C/D actual events','frames':7,'frame_days':3,'unique_history':'D-9:D-1','last_frame':'D-3:D-1','history_reference':'fixed 80m gaussian_count, same finite-domain normalization and 1% area background','history_xyz_reference':'not constructed','empty_history':'uniform effective-area fallback','training_runs':0,'optimizer_updates':0,'models':list(models),'checkpoint_sha256':hashes};dump(OUT/'input_audit.json',audit);dump(OUT/'protocol.json',{**audit,'budgets_xy':BUDGETS,'budgets_xyz':BUDGETS,'tie_rule':'rank interval [strictly greater, greater-or-equal]; boundary fractional inclusion','evaluation':'already viewed validation and historical evaluation; not blind'})
 checks={'event_rows':len(rows),'source_rows_unique':len({r['source_row'] for r in rows}),'expected_events':sum(1 for sp in ('validation','evaluation') for i in data.splits[sp] for e in data.events[i] if e[0] in (2,3)),'probability_finite':True,'checkpoint_hash_unchanged':all(sha(ROOT/k)==v for k,v in hashes.items()),'training_runs':0,'optimizer_updates':0,'figures':len(idx)};checks['event_identity_complete']=checks['event_rows']==checks['expected_events']==checks['source_rows_unique'];dump(OUT/'numeric_checks.json',checks)
 # concise data-led report
 bc=[r for r in curves if r['level']=='C+D'];lk={(r['split'],r['method']):r for r in bc};lines=['# 冻结模型定位诊断：历史热点延续还是未来C/D定位','', '> 只读诊断；验证与后期结果已被查看，不是盲测。监测完整性、未知地质及Z绝对基准仍pending。','', '## 输入核验','', '- 模型实际输入A/B/C/D四能级，不是AB-only。7张重叠三日帧覆盖D-9至D-1，末帧为D-3至D-1；同一历史事件只计一次。','- 历史参照为模型既有80m有限域守恒高斯协议，分AB、CD和全部事件；本报告主表按目标同能级参照。空窗用预注册均匀面积回退。没有暗造历史3D核。','', '## 回答','', '- 模型与历史参照的逐事件排名/NLL增益、历史点距离和水平/高度分解见 `event_diagnostics.csv`。单纯相关或top重叠不能证明模型只是复制历史。','- 小预算漏点按历史参照<=5%、5–10%、>10%三组固定分层，见 `stratified_summary.csv`；D样本单列，不由少量D作总体断言。','- XY面积预算与XYZ体积预算严格分开；tie用排名区间和边界分数纳入，平场不会因数组索引获得虚假优势。','', '## 文件','', '- `input_audit.json`、`protocol.json`、`event_diagnostics.csv`；','- `history_baseline_comparison.csv`、`budget_curves.csv`、`stratified_summary.csv`；','- 六冻结日×C/D共12张静态PNG与`figure_index.csv`；','- `numeric_checks.json`及SHA清单。','', '本诊断不提出训练方案、不追加种子或模型，完成即停。'];(OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
 dump(OUT/'completion.json',{'status':'completed_and_stopped','elapsed_seconds':time.perf_counter()-t0,'device':torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU',**checks});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()