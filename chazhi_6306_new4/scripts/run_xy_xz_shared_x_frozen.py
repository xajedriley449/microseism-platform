"""Shared-X frozen-field comparisons; CPU/NumPy only, no model loading or forward."""
from __future__ import annotations

import csv, hashlib, json, math, sys, time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from vertical_projection_baseline import hard_area_prefix, point_to_selected_rectangles
from xy_xz_shared_x_frozen import js_divergence,nll_components,recompose,w1_grid

TASK='xy_xz_shared_x_frozen_v1';OUT=ROOT/'results'/TASK;FIELDS=OUT/'frozen_fields';FIG=OUT/'figures'
PARENT=ROOT/'results/xy_xz_adapter_fusion_v1';SOURCE=PARENT/'frozen_fields';DIAG=ROOT/'results/xy_xz_adapter_fusion_diagnosis_v1'
SEEDS=(42,43,44);SPLITS=('validation','evaluation');METHODS=('P','B','G','CX','CZ','BP');NEW=('G','CX','CZ','BP');BUDGETS=(.01,.025,.05,.10,.20)
CONTRASTS=(('G','P'),('CX','P'),('CZ','P'),('G','CX'),('G','CZ'),('BP','P'),('BP','B'),('B','P'))
CASES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');BOOT_SEED=20261115;BOOT_N=2000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def geometry():
 c=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(c['x_min_m'],c['x_max_m']+2.5,5.);ye=np.arange(c['y_min_m'],c['y_max_m']+2.5,5.);ze=np.r_[np.arange(c['z_min_m'],c['z_max_m'],5.),c['z_max_m']];assert (len(xe)-1,len(ye)-1,len(ze)-1)==tuple(c['shape_xyz']);return c,xe,ye,ze
def ci(v,e):return min(len(e)-2,max(0,int(np.searchsorted(e,v,side='right')-1)))
def event_table(xe,ye,ze):
 out=defaultdict(list)
 for r in readcsv(ROOT/'data/source/events_local.csv'):
  x,y,z,en=float(r['local_x_m']),float(r['local_y_m']),float(r['z_m']),float(r['energy_j']);d=r['timestamp'][:10]
  if en<1e4 or not(xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]):continue
  out[d].append({'date':d,'source_row':r['source_row'],'event_id':r['event_id'],'level':'D' if en>=1e5 else 'C','x_m':x,'y_m':y,'z_m':z,'ix':ci(x,xe),'iy':ci(y,ye),'iz':ci(z,ze)})
 return out
def xy_mask(p,b):
 k=int(p.size*b);o=np.lexsort((np.arange(p.size),-p.ravel()));m=np.zeros(p.size,bool);m[o[:k]]=1;return m.reshape(p.shape)
def xy_distance(e,m,xe,ye):
 iy,ix=np.nonzero(m);dx=np.maximum.reduce([xe[ix]-e['x_m'],np.zeros(len(ix)),e['x_m']-xe[ix+1]]);dy=np.maximum.reduce([ye[iy]-e['y_m'],np.zeros(len(iy)),e['y_m']-ye[iy+1]]);return float(np.sqrt(dx*dx+dy*dy).min())
def select(p,view,b,areas):return xy_mask(p,b) if view=='XY' else hard_area_prefix(p,areas,b)[0]
def distance(e,m,view,xe,ye,ze):return xy_distance(e,m,xe,ye) if view=='XY' else point_to_selected_rectangles(e['x_m'],e['z_m'],m,xe,ze)
def parent_paths():return [SOURCE/f'{arm}_seed{s}_{sp}.npz' for arm in ('I','U','B') for s in SEEDS for sp in SPLITS]+[ROOT/'config/domain.json',ROOT/'data/source/events_local.csv',DIAG/'source_manifest.json',DIAG/'event_nll_decomposition.csv']

def build_fields(days,xe,ye,ze):
 all_fields={};manifest=[];checks=[];FIELDS.mkdir(parents=True,exist_ok=True)
 for seed in SEEDS:
  for sp in SPLITS:
   src=SOURCE/f'B_seed{seed}_{sp}.npz';z=np.load(src,allow_pickle=False);ids=z['ids'].astype(np.int32);dates=np.asarray(days[ids]);f,ck=recompose(z['xy_base'],z['xz_base'],z['xy'],z['xz']);checks.append({'seed':seed,'split':sp,**ck})
   path=FIELDS/f'shared_x_seed{seed}_{sp}.npz';payload={'ids':ids,'dates':dates,'x_edges':xe,'y_edges':ye,'z_edges':ze,'source_sha256':np.array(sha(src))}
   for m in NEW:
    payload[m+'_xy']=f[m]['XY'].astype(np.float32);payload[m+'_xz']=f[m]['XZ'].astype(np.float32)
   np.savez_compressed(path,**payload);manifest.append({'seed':seed,'split':sp,'path':str(path.relative_to(ROOT)).replace('\\','/'),'sha256':sha(path),'source_path':str(src.relative_to(ROOT)).replace('\\','/'),'source_sha256':sha(src),'days':len(ids),'stored_dtype':'float32','computed_dtype':'float64','methods':'G,CX,CZ,BP','x_edges_sha256':hashlib.sha256(xe.tobytes()).hexdigest(),'date_ids_strict':True})
   all_fields[seed,sp]={'ids':ids,'dates':dates,'P':{'XY':f['P']['XY'],'XZ':f['P']['XZ']},'B':{'XY':f['B']['XY'],'XZ':f['B']['XZ']},**{m:{'XY':f[m]['XY'],'XZ':f[m]['XZ']} for m in NEW}}
 return all_fields,manifest,checks

def event_metrics(fields,events,xe,ye,ze):
 rows=[];decomp=[];areas={'XY':np.diff(ye)[:,None]*np.diff(xe)[None,:],'XZ':np.diff(ze)[:,None]*np.diff(xe)[None,:]}
 for (seed,sp),bundle in fields.items():
  for j,d in enumerate(bundle['dates']):
   for view in ('XY','XZ'):
    sec_edges=ye if view=='XY' else ze
    for method in METHODS:
     p=bundle[method][view][j];masks={b:select(p,view,b,areas[view]) for b in BUDGETS}
     for e in events[str(d)]:
      si=e['iy'] if view=='XY' else e['iz'];nx,nc,nt=nll_components(p,si,e['ix'],np.diff(xe)[e['ix']],np.diff(sec_edges)[si]);r={'split':sp,'view':view,'method':method,'seed':seed,'date':str(d),'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'probability_mass':float(p[si,e['ix']]),'density_nll':nt,'x_nll':nx,'conditional_nll':nc}
      for b,m in masks.items():
       hit=int(m[si,e['ix']]);r[f'hit_{b:g}']=hit;r[f'distance_{b:g}_m']=0. if hit else distance(e,m,view,xe,ye,ze)
      rows.append(r)
  # decomposition is generated after all methods for this bundle.
 idx={(r['view'],r['method'],r['event_id']):r for r in rows if r['seed']==seed and r['split']==sp}
 for r in [x for x in rows if x['seed']==seed and x['split']==sp and x['method']=='P']:
  for m in ('G','CX','CZ','BP','B'):
   q=idx[r['view'],m,r['event_id']];decomp.append({'split':sp,'view':r['view'],'method':m,'contrast':f'{m}-P','seed':seed,'date':r['date'],'source_row':r['source_row'],'event_id':r['event_id'],'level':r['level'],'delta_total_nll':q['density_nll']-r['density_nll'],'delta_x_nll':q['x_nll']-r['x_nll'],'delta_conditional_nll':q['conditional_nll']-r['conditional_nll'],'identity_error':abs((q['density_nll']-r['density_nll'])-((q['x_nll']-r['x_nll'])+(q['conditional_nll']-r['conditional_nll'])) )})
 return rows,decomp
def aggregate(rows):
 summary=[]
 for sp in SPLITS:
  for view in ('XY','XZ'):
   for method in METHODS:
    for seed in (*SEEDS,'mean'):
     for sub in ('C','D','CD'):
      q=[r for r in rows if r['split']==sp and r['view']==view and r['method']==method and (sub=='CD' or r['level']==sub)]
      groups=[q] if seed=='mean' else [[r for r in q if r['seed']==seed]]
      if seed=='mean':groups=[[r for r in q if r['seed']==s] for s in SEEDS]
      rec={'split':sp,'view':view,'method':method,'seed':seed,'subset':sub,'unique_events':len({r['event_id'] for r in q})//(1 if seed=='mean' else 3)}
      for k in ('density_nll',*[f'hit_{b:g}' for b in BUDGETS],*[f'distance_{b:g}_m' for b in BUDGETS]):rec[k]=float(np.mean([np.mean([r[k] for r in g]) for g in groups]))
      for b in BUDGETS:
       miss=[[r[f'distance_{b:g}_m'] for r in g if not r[f'hit_{b:g}']] for g in groups];vals=[np.mean(x) for x in miss if x];rec[f'distance_miss_{b:g}_m']=float(np.mean(vals)) if vals else 'NA'
      summary.append(rec)
 ix={(r['split'],r['view'],r['method'],str(r['seed']),r['subset']):r for r in summary};pairs=[]
 for sp in SPLITS:
  for view in ('XY','XZ'):
   for a,b in CONTRASTS:
    for seed in (*SEEDS,'mean'):
     for sub in ('C','D','CD'):
      x,y=ix[sp,view,a,str(seed),sub],ix[sp,view,b,str(seed),sub];pairs.append({'split':sp,'view':view,'contrast':f'{a}-{b}','seed':seed,'subset':sub,**{f'delta_{k}':float(x[k])-float(y[k]) for k in ('density_nll',*[f'hit_{z:g}' for z in BUDGETS],*[f'distance_{z:g}_m' for z in BUDGETS])}})
 return summary,pairs
def bootstrap(rows):
 months={'validation':tuple(f'2022-{m:02d}' for m in range(1,13)),'evaluation':tuple(f'2023-{m:02d}' for m in range(1,13))+('2024-01',)};out=[];indices={}
 for sp,ms in months.items():
  draw=np.random.default_rng(BOOT_SEED).integers(0,len(ms),(BOOT_N,len(ms)));indices[sp]={'months':ms,'shape':draw.shape,'sha256':hashlib.sha256(draw.tobytes()).hexdigest()}
  counts=np.stack([(draw==j).sum(1) for j in range(len(ms))],1).astype(np.float64)
  for view in ('XY','XZ'):
   for a,b in CONTRASTS:
    for subset in ('C','D','CD'):
     for metric in ('density_nll','hit_0.05','distance_0.05_m'):
      seed_values=[]
      for seed in SEEDS:
       sums={m:np.zeros(len(ms)) for m in (a,b)};den=np.zeros(len(ms))
       q=[r for r in rows if r['split']==sp and r['view']==view and r['seed']==seed and (subset=='CD' or r['level']==subset)]
       for j,mon in enumerate(ms):
        z=[r for r in q if r['date'][:7]==mon];den[j]=sum(r['method']==a for r in z)
        for method in (a,b):sums[method][j]=sum(r[metric] for r in z if r['method']==method)
       draw_den=counts@den;valid=draw_den>0;value=np.full(BOOT_N,np.nan);value[valid]=(counts[valid]@sums[a])/draw_den[valid]-(counts[valid]@sums[b])/draw_den[valid];seed_values.append(value)
      stack=np.stack(seed_values);valid=np.isfinite(stack).any(0);z=np.nanmean(stack[:,valid],axis=0);out.append({'split':sp,'view':view,'contrast':f'{a}-{b}','subset':subset,'metric':metric,'resamples':BOOT_N,'effective_resamples':len(z),'excluded_all_empty':BOOT_N-len(z),'q025':float(np.quantile(z,.025)),'median':float(np.median(z)),'q975':float(np.quantile(z,.975)),'seed':BOOT_SEED,'months':len(ms),'draw_sha256':indices[sp]['sha256']})
 return out,indices
def diagnostics(fields,xe,ye,ze):
 out=[]
 for (seed,sp),bundle in fields.items():
  for j,d in enumerate(bundle['dates']):
   for method in METHODS:
    xy,xz=bundle[method]['XY'][j],bundle[method]['XZ'][j];ax,bx=xy.sum(0),xz.sum(0)
    for view,p,se in (('XY',xy,ye),('XZ',xz,ze)):
     base=bundle['P'][view][j];delta=p-base;sec=(se[:-1]+se[1:])/2;xc=(xe[:-1]+xe[1:])/2
     out.append({'split':sp,'seed':seed,'date':str(d),'method':method,'view':view,'total_transfer_mass':float(.5*np.abs(delta).sum()),'x_centroid_shift_m':float((p.sum(0)-base.sum(0))@xc),'secondary_centroid_shift_m':float((p.sum(1)-base.sum(1))@sec),'shared_x_js':js_divergence(ax,bx),'shared_x_w1_m':w1_grid(ax,bx,np.diff(xe))})
 return out
def rescue(rows):
 ix={(r['split'],r['view'],r['method'],r['seed'],r['event_id']):r for r in rows};out=[]
 for p in [r for r in rows if r['method']=='P']:
  for a,b in CONTRASTS:
   x,y=ix[p['split'],p['view'],a,p['seed'],p['event_id']],ix[p['split'],p['view'],b,p['seed'],p['event_id']];out.append({'split':p['split'],'view':p['view'],'contrast':f'{a}-{b}','seed':p['seed'],'date':p['date'],'source_row':p['source_row'],'event_id':p['event_id'],'level':p['level'],'rescue_0.05':int(not y['hit_0.05'] and x['hit_0.05']),'lost_0.05':int(y['hit_0.05'] and not x['hit_0.05']),'delta_nll':x['density_nll']-y['density_nll'],'delta_distance_0.05_m':x['distance_0.05_m']-y['distance_0.05_m']})
 return out

def figures(fields,events,summary,pairs,xe,ye,ze):
 FIG.mkdir(parents=True,exist_ok=True);index=[]
 def save(fig,name):
  for ext in ('png','pdf'):fig.savefig(FIG/f'{name}.{ext}',dpi=170)
  plt.close(fig);index.append({'figure':name,'png':f'figures/{name}.png','pdf':f'figures/{name}.pdf'})
 # Main metric table-like figure.
 fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
 for col,view in enumerate(('XY','XZ')):
  q=[r for r in summary if r['split']=='evaluation' and r['view']==view and r['seed']=='mean' and r['subset']=='CD'];axes[0,col].bar([r['method'] for r in q],[r['density_nll'] for r in q]);axes[0,col].set_title(f'{view} evaluation CD density NLL')
  axes[1,col].bar([r['method'] for r in q],[r['hit_0.05'] for r in q]);axes[1,col].set_title(f'{view} evaluation CD exact 5% coverage')
 save(fig,'primary_metrics')
 # Shared marginal curves, fixed candidates only, four preregistered dates.
 fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained');xc=(xe[:-1]+xe[1:])/2
 for ax,d in zip(axes.ravel(),CASES):
  sp='validation' if d<'2023' else 'evaluation';bundle=fields[42,sp];j=list(bundle['dates']).index(d)
  for m,style in (('CX','-'),('CZ','--'),('G','-.')):ax.plot(xc,bundle[m]['XY'][j].sum(0),style,label=m)
  ax.set(title=d,xlabel='X (m)',ylabel='probability mass');ax.legend()
 save(fig,'shared_x_candidate_curves')
 # Fixed case maps: P/B/G/BP, same view/day color scale.
 for d in CASES:
  sp='validation' if d<'2023' else 'evaluation';bundle=fields[42,sp];j=list(bundle['dates']).index(d)
  for view,se in (('XY',ye),('XZ',ze)):
   methods=('P','B','G','BP');area=np.diff(se)[:,None]*np.diff(xe)[None,:];dens=[bundle[m][view][j]/area for m in methods];vmax=max(x.max() for x in dens);extent=[xe[0],xe[-1],se[0],se[-1]];fig,axes=plt.subplots(1,4,figsize=(19,4),sharex=True,sharey=True,layout='constrained');im=None
   for ax,m,p,den in zip(axes,methods,[bundle[m][view][j] for m in methods],dens):
    im=ax.imshow(den,origin='lower',extent=extent,aspect='auto',vmin=0,vmax=vmax,cmap='magma');m5=select(p,view,.05,area);m10=select(p,view,.10,area);ax.contour(m10,levels=[.5],colors='cyan',linewidths=.7,origin='lower',extent=extent);ax.contour(m5,levels=[.5],colors='lime',linewidths=1,origin='lower',extent=extent)
    for e in events[d]:ax.scatter(e['x_m'],e['y_m'] if view=='XY' else e['z_m'],marker='x' if e['level']=='D' else 'o',facecolors='white' if e['level']=='D' else 'none',edgecolors='white',s=30)
    ax.set(title=m,xlabel='X (m)')
   axes[0].set_ylabel('Y (m)' if view=='XY' else 'data-coordinate Z (m)');fig.colorbar(im,ax=axes,label='probability density per m²');fig.suptitle(f'{d} {view}; lime=5%, cyan=10%; circle=C, x=D');save(fig,f'case_{d}_{view}')
 write(OUT/'figure_index.csv',index)
def reports(summary,pairs,boot,rescue_rows):
 def pair(view,contrast,key,sp='evaluation',sub='CD'):return next(float(r['delta_'+key]) for r in pairs if r['split']==sp and r['view']==view and r['contrast']==contrast and str(r['seed'])=='mean' and r['subset']==sub)
 bp_x=pair('XZ','BP-P','density_nll');gxy=pair('XY','G-P','density_nll');gxz=pair('XZ','G-P','density_nll');gcxy=pair('XY','G-CX','density_nll');gcz=pair('XZ','G-CZ','density_nll')
 text=f"""# 共同X约束融合：冻结场有限对照

## 边界与方法
本轮只对既有P/B完整概率场做CPU、FP64概率重组；训练、优化器更新、神经前向、checkpoint重选和alpha/阈值/超参搜索均为0。G使用固定等权几何池；CX/CZ分别采用P的XY/XZ来源X边缘；BP保留B各视图X边缘并恢复P条件分布。全部候选预先固定并完整报告，未按评价期挑优。

## 主要结果
- BP-P评价XZ密度NLL为 **{bp_x:+.6f}**；它复现的是B-P的X边缘项（约-0.026103），而不是B-P总差+0.158770。由此可见恢复P的Z|X消除了父B已定位的条件高度NLL代价；但这不保证精确5%覆盖不退化，覆盖结果须独立查看。
- G-P评价CD密度NLL：XY {gxy:+.6f}，XZ {gxz:+.6f}。共同X严格一致只说明结构约束成立，不等于两个视图预测都更准确；覆盖和距离也分视图报告。
- 融合增量：G-CX评价XY {gcxy:+.6f}，G-CZ评价XZ {gcz:+.6f}。CX/CZ明确检验G是否超越“直接借用更好单视图X来源”；不得仅凭G-P改善宣称融合有效。

## 解释限制
固定条件分布只能改变X边缘，无法利用新增信息改进Y|X或Z|X，因此不是普遍最优。方法上可在条件独立假设下构造q(x)c_y(y|x)c_z(z|x)，本轮不展开、不评价XYZ，也不声称恢复真实YZ相关性。本设计利用了已看过的评价结果，原评价集不再是独立确认集；bootstrap仅为多候选事后探索的不确定性描述，不用于搜索。

结果只对应29个验证活动日和107个评价活动日上的已发生C/D事件条件空间，不泛化为事件发生与否预测。完整长方体、既定5m网格、能级和分期不变；末Z格0.93m。Z绝对基准、监测完整性、未知地质和目标日采动实绩代理继续pending。
""";(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8')
 lines=['# 固定四日案例分析','', '四日与seed42均由任务预先固定，不按本轮评价结果重选。每个视图P/B/G/BP使用同日同视图共享密度色标；绿色/青色分别为各方法真实5%/10%选区。','']
 for d in CASES:
  lines.append(f'## {d}');q=[r for r in rescue_rows if r['seed']==42 and r['date']==d and r['contrast'] in ('G-P','BP-P')]
  for view in ('XY','XZ'):
   z=[r for r in q if r['view']==view];lines.append(f"- {view}: C/D事件 {len({r['event_id'] for r in z})}；G-P 5%救回/丢失={sum(r['rescue_0.05'] for r in z if r['contrast']=='G-P')}/{sum(r['lost_0.05'] for r in z if r['contrast']=='G-P')}，BP-P={sum(r['rescue_0.05'] for r in z if r['contrast']=='BP-P')}/{sum(r['lost_0.05'] for r in z if r['contrast']=='BP-P')}。")
  lines.append('')
 (OUT/'case_analysis_中文.md').write_text('\n'.join(lines),encoding='utf8')
def main():
 started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);before={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in parent_paths()};cfg,xe,ye,ze=geometry();days=np.array([(date(2020,2,14)+timedelta(days=i)).isoformat() for i in range((date(2024,1,18)-date(2020,2,14)).days+1)]);events=event_table(xe,ye,ze)
 fields,manifest,fieldchecks=build_fields(days,xe,ye,ze);rows,decomp=event_metrics(fields,events,xe,ye,ze);summary,pairs=aggregate(rows);boots,bootidx=bootstrap(rows);diag=diagnostics(fields,xe,ye,ze);resc=rescue(rows)
 write(OUT/'frozen_event_metrics.csv',rows);write(OUT/'summary_metrics.csv',summary);write(OUT/'paired_metrics.csv',pairs);write(OUT/'monthly_bootstrap.csv',boots);dump(OUT/'bootstrap_index.json',bootidx);write(OUT/'event_decomposition.csv',decomp);write(OUT/'rescue_lost.csv',resc);write(OUT/'D_review.csv',[r for r in rows if r['level']=='D']);write(OUT/'field_manifest.csv',manifest);write(OUT/'shared_x_and_transfer.csv',diag)
 # Explicit month decomposition from paired event differences.
 month=[]
 for sp in SPLITS:
  for view in ('XY','XZ'):
   for a,b in CONTRASTS:
    for mon in sorted({r['date'][:7] for r in rows if r['split']==sp}):
     for sub in ('C','D','CD'):
      vals=[]
      for s in SEEDS:
       q=[r for r in rows if r['split']==sp and r['view']==view and r['seed']==s and r['date'][:7]==mon and (sub=='CD' or r['level']==sub)];ia={(r['method'],r['event_id']):r for r in q};ids={r['event_id'] for r in q};
       if ids:vals.append(np.mean([ia[a,e]['density_nll']-ia[b,e]['density_nll'] for e in ids]))
      if vals:month.append({'split':sp,'view':view,'contrast':f'{a}-{b}','month':mon,'subset':sub,'delta_density_nll':float(np.mean(vals)),'seed_count':len(vals)})
 write(OUT/'monthly_decomposition.csv',month);figures(fields,events,summary,pairs,xe,ye,ze);reports(summary,pairs,boots,resc)
 parent_rows=readcsv(PARENT/'frozen_event_metrics.csv');pix={(r['split'],r['view'],r['method'],int(r['seed']),r['event_id']):float(r['density_nll']) for r in parent_rows if r['method'] in ('P','B')};repro=max(abs(r['density_nll']-pix[r['split'],r['view'],r['method'],r['seed'],r['event_id']]) for r in rows if r['method'] in ('P','B'))
 protect=max(abs(r['delta_conditional_nll']) for r in decomp if r['method'] in ('G','CX','CZ','BP'));bp_anchor=next(r for r in pairs if r['split']=='evaluation' and r['view']=='XZ' and r['contrast']=='BP-P' and str(r['seed'])=='mean' and r['subset']=='CD')['delta_density_nll'];after={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in parent_paths()}
 checks={'status':'passed','task_id':TASK,'training_runs':0,'optimizer_steps':0,'neural_forwards':0,'selection_runs':0,'field_files':len(manifest),'input_field_checks':fieldchecks,'parent_density_nll_max_abs_error':repro,'event_decomposition_identity_max_abs_error':max(r['identity_error'] for r in decomp),'conditional_protection_max_abs_error':protect,'bp_xz_evaluation_delta_nll':bp_anchor,'bp_expected_parent_x_component_reference':-0.026103,'bp_anchor_abs_difference_to_rounded_reference':abs(bp_anchor+0.026103),'validation_active_days':len(fields[42,'validation']['ids']),'evaluation_active_days':len(fields[42,'evaluation']['ids']),'validation_unique_events':len({r['event_id'] for r in rows if r['split']=='validation'}),'evaluation_unique_events':len({r['event_id'] for r in rows if r['split']=='evaluation'}),'validation_D':len({r['event_id'] for r in rows if r['split']=='validation' and r['level']=='D'}),'evaluation_D':len({r['event_id'] for r in rows if r['split']=='evaluation' and r['level']=='D'}),'z_last_cell_width_m':float(np.diff(ze)[-1]),'parent_hashes_unchanged':before==after,'html_files':len(list(OUT.rglob('*.html'))),'cpu_seconds':time.perf_counter()-started}
 assert checks['parent_hashes_unchanged'] and repro<1e-5 and checks['event_decomposition_identity_max_abs_error']<1e-12 and protect<1e-12 and checks['validation_unique_events']==36 and checks['evaluation_unique_events']==139 and checks['validation_D']==6 and checks['evaluation_D']==10 and checks['html_files']==0
 dump(OUT/'numeric_checks.json',checks);dump(OUT/'source_manifest.json',{'task_id':TASK,'inputs':before,'canonical_P':'B arm xy_base/xz_base; byte-identical across arms verified by parent diagnosis','domain_sha256':sha(ROOT/'config/domain.json'),'events_sha256':sha(ROOT/'data/source/events_local.csv')});dump(OUT/'completion.json',{'task_id':TASK,'status':'completed_and_stopped','checks':'passed','training_runs':0,'optimizer_steps':0,'neural_forwards':0,'selection_runs':0,'deliverables_complete':True});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps({'task_id':TASK,'status':'completed_and_stopped','cpu_seconds':checks['cpu_seconds'],'bp_xz':bp_anchor},ensure_ascii=False))
if __name__=='__main__':main()