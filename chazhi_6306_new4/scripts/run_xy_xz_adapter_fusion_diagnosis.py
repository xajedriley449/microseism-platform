"""只读CPU归因：复用冻结XY/XZ概率场，不加载模型、不神经前向。"""
from __future__ import annotations
import csv,hashlib,json,math,time
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];TASK='xy_xz_adapter_fusion_diagnosis_v1';OUT=ROOT/'results'/TASK;FIG=OUT/'figures';PARENT=ROOT/'results/xy_xz_adapter_fusion_v1';FIELDS=PARENT/'frozen_fields';SEEDS=(42,43,44);SPLITS=('validation','evaluation');ARMS=('I','U','B');CONTRASTS=(('B','P'),('B','U'),('B','I'),('U','I'));TOL=1e-7
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def edges():
 c=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(c['x_min_m'],c['x_max_m']+2.5,5.);ye=np.arange(c['y_min_m'],c['y_max_m']+2.5,5.);ze=np.r_[np.arange(c['z_min_m'],c['z_max_m'],5.),c['z_max_m']];assert (len(xe)-1,len(ye)-1,len(ze)-1)==tuple(c['shape_xyz']);return c,xe,ye,ze
def ci(v,e):return min(len(e)-2,max(0,int(np.searchsorted(e,v,side='right')-1)))
def split(day):return 'train' if day<'2022-01-01' else 'validation' if day<'2023-01-01' else 'evaluation'
def events(xe,ye,ze):
 out=defaultdict(list)
 for r in readcsv(ROOT/'data/source/events_local.csv'):
  x,y,z,en=float(r['local_x_m']),float(r['local_y_m']),float(r['z_m']),float(r['energy_j']);d=r['timestamp'][:10]
  if en<1e4 or not(xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]):continue
  out[d].append({'date':d,'split':split(d),'source_row':r['source_row'],'event_id':r['event_id'],'level':'D' if en>=1e5 else 'C','x_m':x,'y_m':y,'z_m':z,'ix':ci(x,xe),'iy':ci(y,ye),'iz':ci(z,ze)})
 return out
def js(a,b):m=(a+b)/2;return .5*np.sum(a*np.log(np.maximum(a,1e-300)/np.maximum(m,1e-300)))+.5*np.sum(b*np.log(np.maximum(b,1e-300)/np.maximum(m,1e-300)))
def w1(a,b,width):return float(np.sum(np.abs(np.cumsum(a-b))*width))
def components(p,e,view,xe,ye,ze):
 ix=e['ix'];sec=e['iy'] if view=='XY' else e['iz'];se=ye if view=='XY' else ze;px=p.sum(0);pm=max(float(p[sec,ix]),1e-300);pxm=max(float(px[ix]),1e-300);nx=-math.log(pxm/np.diff(xe)[ix]);nc=-math.log((pm/pxm)/np.diff(se)[sec]);return nx,nc,nx+nc
def synth_test():
 xe=np.array([0.,2.,5.]);se=np.array([-3.,1.,4.]);p=np.array([[.1,.2],[.3,.4]]);e={'ix':1,'iy':0,'iz':0};a,b,c=components(p,e,'XY',xe,se,se);direct=-math.log(p[0,1]/(3*4));assert abs(a+b-direct)<1e-12 and abs(c-direct)<1e-12 and abs(p.sum()-1)<1e-12;return {'status':'passed','identity_error':abs(c-direct),'unequal_widths':True}
def load_all(days):
 fs={};meta=[];base={}
 for arm in ARMS:
  for seed in SEEDS:
   for sp in SPLITS:
    p=FIELDS/f'{arm}_seed{seed}_{sp}.npz';z=np.load(p);ids=z['ids'].astype(int);dates=np.array([days[i] for i in ids]);assert len(set(dates))==len(dates)
    for k in ('xy','xz','xy_base','xz_base'):
     a=z[k];assert np.isfinite(a).all() and (a>=0).all();err=float(np.max(np.abs(a.sum((1,2),dtype=np.float64)-1)));assert err<5e-6
    fs[arm,seed,sp]={'ids':ids,'dates':dates,'XY':z['xy'],'XZ':z['xz'],'PXY':z['xy_base'],'PXZ':z['xz_base']};key=(seed,sp)
    if key in base:assert np.array_equal(base[key][0],ids) and np.array_equal(base[key][1],z['xy_base']) and np.array_equal(base[key][2],z['xz_base'])
    else:base[key]=(ids,z['xy_base'],z['xz_base'])
    meta.append({'arm':arm,'seed':seed,'split':sp,'path':str(p.relative_to(ROOT)),'sha256':sha(p),'days':len(ids),'max_probability_sum_error':max(float(np.max(np.abs(z[k].sum((1,2),dtype=np.float64)-1))) for k in ('xy','xz','xy_base','xz_base'))})
 return fs,meta
def field(fs,method,seed,sp,view):
 q=fs['B' if method=='P' else method,seed,sp];return q['P'+view if method=='P' else view]
def decompose(fs,ev,days,xe,ye,ze):
 rows=[]
 for sp in SPLITS:
  for seed in SEEDS:
   dates=fs['B',seed,sp]['dates'];di={d:i for i,d in enumerate(dates)}
   for d in dates:
    for e in ev[d]:
     for view in ('XY','XZ'):
      vals={m:components(field(fs,m,seed,sp,view)[di[d]],e,view,xe,ye,ze) for m in ('P','I','U','B')}
      for a,b in CONTRASTS:
       x,y=vals[a],vals[b];rows.append({**{k:e[k] for k in ('split','date','source_row','event_id','level','x_m','y_m','z_m')},'seed':seed,'view':view,'contrast':f'{a}-{b}','delta_total_nll':x[2]-y[2],'delta_x_nll':x[0]-y[0],'delta_conditional_nll':x[1]-y[1],'identity_error':abs((x[2]-y[2])-((x[0]-y[0])+(x[1]-y[1]))),'a_total_nll':x[2],'b_total_nll':y[2]})
 return rows
def summarize_decomp(rows):
 out=[]
 for sp in SPLITS:
  months=sorted({r['date'][:7] for r in rows if r['split']==sp})
  for view in ('XY','XZ'):
   for con in [f'{a}-{b}' for a,b in CONTRASTS]:
    for subset in ('C','D','CD'):
     for period in ['all']+months:
      q=[r for r in rows if r['split']==sp and r['view']==view and r['contrast']==con and (subset=='CD' or r['level']==subset) and (period=='all' or r['date'][:7]==period)]
      if not q:continue
      # 先每seed事件加权，再对seed等权；不把seed当独立事件。
      vals={k:np.mean([np.mean([r[k] for r in q if r['seed']==s]) for s in SEEDS]) for k in ('delta_total_nll','delta_x_nll','delta_conditional_nll')}
      out.append({'split':sp,'view':view,'contrast':con,'subset':subset,'period':period,'unique_events':len({r['event_id'] for r in q}),'seed_event_rows':len(q),**vals})
 return out
def daily(fs,xe,ye,ze):
 rows=[];xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2
 for sp in SPLITS:
  for seed in SEEDS:
   dates=fs['B',seed,sp]['dates']
   for view,sc,sw in (('XY',yc,np.diff(ye)),('XZ',zc,np.diff(ze))):
    for con in ('B-P','B-U'):
     a,b=con.split('-');aa,bb=field(fs,a,seed,sp,view),field(fs,b,seed,sp,view)
     for d,x,y in zip(dates,aa,bb):
      delta=x-y;mx,my=x.sum(0),x.sum(1);nx,ny=y.sum(0),y.sum(1)
      rows.append({'split':sp,'seed':seed,'date':d,'view':view,'contrast':con,'added_mass':float(delta[delta>0].sum()),'removed_mass':float(-delta[delta<0].sum()),'net_mass':float(delta.sum(dtype=np.float64)),'tv':float(.5*np.abs(delta).sum()),'x_centroid_shift_m':float(mx@xc-nx@xc),'secondary_centroid_shift_m':float(my@sc-ny@sc),'x_w1_m':w1(mx,nx,np.diff(xe)),'secondary_w1_m':w1(my,ny,sw)})
 return rows
def height(fs,ev,decomp,ze):
 rows=[]
 for res in ('5m','20m'):
  be=ze if res=='5m' else np.r_[np.arange(ze[0],ze[-1],20.),ze[-1]]
  for sp in SPLITS:
   for seed in SEEDS:
    dates=fs['B',seed,sp]['dates']
    for con in ('B-P','B-U'):
     a,b=con.split('-');aa,bb=field(fs,a,seed,sp,'XZ'),field(fs,b,seed,sp,'XZ')
     for j in range(len(be)-1):
      iz=np.flatnonzero(((ze[:-1]+ze[1:])/2>=be[j])&((ze[:-1]+ze[1:])/2<be[j+1]+(j==len(be)-2)*1e-9));ds=[]
      for x,y in zip(aa,bb):ds.append(x[iz]-y[iz])
      dd=np.stack(ds);q=[r for r in decomp if r['split']==sp and r['seed']==seed and r['view']=='XZ' and r['contrast']==con and be[j]<=r['z_m']<be[j+1]+(j==len(be)-2)*1e-9]
      rows.append({'resolution':res,'split':sp,'seed':seed,'contrast':con,'z_low_data_m':be[j],'z_high_data_m':be[j+1],'days':len(dates),'added_mass_daily_sum':float(dd[dd>0].sum()),'removed_mass_daily_sum':float(-dd[dd<0].sum()),'net_mass_daily_sum':float(dd.sum(dtype=np.float64)),'mean_daily_net_mass':float(dd.sum()/len(dates)),'unique_cd_events':len({r['event_id'] for r in q}),'mean_delta_total_nll':np.mean([r['delta_total_nll'] for r in q]) if q else 'NA','mean_delta_x_nll':np.mean([r['delta_x_nll'] for r in q]) if q else 'NA','mean_delta_z_given_x_nll':np.mean([r['delta_conditional_nll'] for r in q]) if q else 'NA','hit5_rescues':sum(r.get('rescue_0.05',0) for r in q),'hit5_losses':sum(r.get('loss_0.05',0) for r in q)})
 return rows
def paired(dec):
 ix={(r['split'],r['seed'],r['contrast'],r['view'],r['event_id']):r for r in dec};rows=[]
 for sp in SPLITS:
  ids=sorted({r['event_id'] for r in dec if r['split']==sp and r['contrast']=='B-P'})
  for eid in ids:
   per=[]
   for s in SEEDS:
    x=ix[sp,s,'B-P','XY',eid];z=ix[sp,s,'B-P','XZ',eid];dx,dz=x['delta_total_nll'],z['delta_total_nll'];lab='both_improve' if dx<-TOL and dz<-TOL else 'xy_only' if dx<-TOL and dz>TOL else 'xz_only' if dx>TOL and dz<-TOL else 'both_regress' if dx>TOL and dz>TOL else 'flat_or_mixed';row={'split':sp,'seed':s,'date':x['date'],'source_row':x['source_row'],'event_id':eid,'level':x['level'],'xy_delta_nll':dx,'xz_delta_nll':dz,'quadrant':lab};rows.append(row);per.append(row)
   dx=np.mean([r['xy_delta_nll'] for r in per]);dz=np.mean([r['xz_delta_nll'] for r in per]);lab='both_improve' if dx<-TOL and dz<-TOL else 'xy_only' if dx<-TOL and dz>TOL else 'xz_only' if dx>TOL and dz<-TOL else 'both_regress' if dx>TOL and dz>TOL else 'flat_or_mixed';rows.append({**{k:per[0][k] for k in ('split','date','source_row','event_id','level')},'seed':'mean','xy_delta_nll':dx,'xz_delta_nll':dz,'quadrant':lab})
 return rows
def shared(fs,xe):
 rows=[]
 for sp in SPLITS:
  for s in SEEDS:
   dates=fs['B',s,sp]['dates']
   for m in ('P','B'):
    xy,xz=field(fs,m,s,sp,'XY'),field(fs,m,s,sp,'XZ')
    for d,a,b in zip(dates,xy,xz):
     x,y=a.sum(0),b.sum(0);rows.append({'split':sp,'seed':s,'date':d,'method':m,'x_js':float(js(x,y)),'x_w1_m':w1(x,y,np.diff(xe))})
 return rows
def masks(p,b,areas=None):
 if areas is None:k=int(p.size*b);order=np.lexsort((np.arange(p.size),-p.ravel()));m=np.zeros(p.size,bool);m[order[:k]]=1;return m.reshape(p.shape)
 order=np.lexsort((np.arange(p.size),-(p/areas).ravel()));flat=np.zeros(p.size,bool);used=0
 for k in order:
  if used+areas.ravel()[k]>areas.sum()*b+1e-12:break
  flat[k]=1;used+=areas.ravel()[k]
 return flat.reshape(p.shape)
def plot_all(fs,ev,dec,dailyrows,heightrows,pairrows,sharedrows,xe,ye,ze):
 FIG.mkdir(parents=True,exist_ok=True)
 # decomposition
 sm=summarize_decomp(dec);fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  q=[r for r in sm if r['split']=='evaluation' and r['view']==v and r['contrast']=='B-P' and r['subset']=='CD' and r['period']=='all'][0];ax[j].bar(['X marginal','Y|X' if v=='XY' else 'Z|X'],[q['delta_x_nll'],q['delta_conditional_nll']]);ax[j].axhline(0,color='k');ax[j].set_title(f'{v} B-P event NLL decomposition')
 for ext in ('png','pdf'):fig.savefig(FIG/f'nll_decomposition.{ext}',dpi=180);plt.close(fig)
 # height
 fig,ax=plt.subplots(figsize=(11,4),layout='constrained');q=[r for r in heightrows if r['resolution']=='20m' and r['split']=='evaluation' and r['contrast']=='B-P'];bins=sorted({r['z_low_data_m'] for r in q});vals=[np.mean([float(r['mean_daily_net_mass']) for r in q if r['z_low_data_m']==b]) for b in bins];ax.bar(bins,vals,width=18);ax.axhline(0,color='k');ax.set(xlabel='data-coordinate Z segment lower edge (m)',ylabel='mean daily B-P net probability mass',title='XZ height transfer (20m descriptive bins)')
 for ext in ('png','pdf'):fig.savefig(FIG/f'height_transfer.{ext}',dpi=180);plt.close(fig)
 # pair scatter
 fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,sp in enumerate(SPLITS):
  q=[r for r in pairrows if r['split']==sp and r['seed']=='mean'];ax[j].scatter([r['xy_delta_nll'] for r in q],[r['xz_delta_nll'] for r in q],s=15,alpha=.7);ax[j].axhline(0,color='k');ax[j].axvline(0,color='k');ax[j].set(xlabel='XY B-P ΔNLL',ylabel='XZ B-P ΔNLL',title=sp)
 for ext in ('png','pdf'):fig.savefig(FIG/f'paired_view_changes.{ext}',dpi=180);plt.close(fig)
 # daily
 fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  q=[r for r in dailyrows if r['split']=='evaluation' and r['view']==v and r['contrast']=='B-P'];dates=sorted({r['date'] for r in q});ax[j].plot(dates,[np.mean([r['tv'] for r in q if r['date']==d]) for d in dates]);ax[j].tick_params(axis='x',rotation=60);ax[j].set(title=f'{v} daily field TV B-P',ylabel='TV')
 for ext in ('png','pdf'):fig.savefig(FIG/f'daily_field_diagnostics.{ext}',dpi=180);plt.close(fig)
 # shared X
 fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
 for j,k in enumerate(('x_js','x_w1_m')):
  for m in ('P','B'):ax[j].bar(m,np.mean([r[k] for r in sharedrows if r['split']=='evaluation' and r['method']==m]));ax[j].set_title(k)
 for ext in ('png','pdf'):fig.savefig(FIG/f'shared_x_reproduction.{ext}',dpi=180);plt.close(fig)
 # case selection
 evalx=[r for r in dec if r['split']=='evaluation' and r['view']=='XZ' and r['contrast']=='B-P'];dates=sorted({r['date'] for r in evalx});rank=sorted((np.mean([r['delta_total_nll'] for r in evalx if r['date']==d]),d) for d in dates);extra=[d for _,d in rank[:2]+rank[-2:]];fixed=['2022-09-25','2023-04-17','2023-06-09','2023-09-10'];cases=[]
 for d in dict.fromkeys(fixed+extra):
  sp='validation' if d<'2023-01-01' else 'evaluation';kind='fixed_seed42' if d in fixed else 'posthoc_three_seed_mean';ss=(42,) if kind=='fixed_seed42' else SEEDS
  for s in ss:
   di={x:i for i,x in enumerate(fs['B',s,sp]['dates'])};
   if d not in di:continue
   for e in ev[d]:
    for v in ('XY','XZ'):
     rr=next(r for r in dec if r['split']==sp and r['seed']==s and r['date']==d and r['event_id']==e['event_id'] and r['view']==v and r['contrast']=='B-P');cases.append({'selection':kind,**rr})
  # fields: fixed seed42 or seed mean
  if d not in {x for x in fs['B',42,sp]['dates']}:continue
  idx={s:{x:i for i,x in enumerate(fs['B',s,sp]['dates'])}[d] for s in ss};fig,axes=plt.subplots(2,4,figsize=(17,8),layout='constrained')
  for row,(v,se) in enumerate((('XY',ye),('XZ',ze))):
   pp=np.mean([field(fs,'P',s,sp,v)[idx[s]] for s in ss],0);bb=np.mean([field(fs,'B',s,sp,v)[idx[s]] for s in ss],0);areas=np.diff(se)[:,None]*np.diff(xe)[None,:];pd,bd=pp/areas,bb/areas;mx=max(pd.max(),bd.max());dm=max(abs((bd-pd).min()),abs((bd-pd).max()));extent=[xe[0],xe[-1],se[0],se[-1]]
   for col,(a,title) in enumerate(((pd,'P density'),(bd,'B density'),(bd-pd,'B-P density'))):axes[row,col].imshow(a,origin='lower',extent=extent,aspect='auto',cmap='coolwarm' if col==2 else 'magma',vmin=-dm if col==2 else 0,vmax=dm if col==2 else mx);axes[row,col].set_title(f'{v} {title}')
   m5p=masks(pp,.05,None if v=='XY' else areas);m10p=masks(pp,.10,None if v=='XY' else areas);axes[row,0].contour(m10p,levels=[.5],colors='cyan',origin='lower',extent=extent);axes[row,0].contour(m5p,levels=[.5],colors='lime',origin='lower',extent=extent)
   m5b=masks(bb,.05,None if v=='XY' else areas);m10b=masks(bb,.10,None if v=='XY' else areas);axes[row,1].contour(m10b,levels=[.5],colors='cyan',origin='lower',extent=extent);axes[row,1].contour(m5b,levels=[.5],colors='lime',origin='lower',extent=extent)
   for e in ev[d]:
    yy=e['y_m'] if v=='XY' else e['z_m'];[axes[row,c].scatter(e['x_m'],yy,marker='x' if e['level']=='D' else 'o',facecolors='none' if e['level']=='C' else 'white',edgecolors='white',s=30) for c in range(3)]
   axes[row,3].plot((xe[:-1]+xe[1:])/2,pp.sum(0),label='P X');axes[row,3].plot((xe[:-1]+xe[1:])/2,bb.sum(0),label='B X');axes[row,3].plot((se[:-1]+se[1:])/2,pp.sum(1),label='P secondary');axes[row,3].plot((se[:-1]+se[1:])/2,bb.sum(1),label='B secondary');axes[row,3].legend(fontsize=7);axes[row,3].set_title(f'{v} marginals')
  fig.suptitle(f'{d} {kind}; lime=5%, cyan=10%; Z=data coordinate')
  for ext in ('png','pdf'):fig.savefig(FIG/f'case_{d}.{ext}',dpi=160)
  plt.close(fig)
 return cases,extra
def reports(dec,sm,heightrows,pairs,cases,extra,sharedrows):
 def one(sp,v,con='B-P',sub='CD'):return next(r for r in sm if r['split']==sp and r['view']==v and r['contrast']==con and r['subset']==sub and r['period']=='all')
 ex=one('evaluation','XZ');vx=one('validation','XZ');ec=one('evaluation','XZ','B-P','C');ed=one('evaluation','XZ','B-P','D');pm=[r for r in pairs if r['split']=='evaluation' and r['seed']=='mean'];counts={k:sum(r['quadrant']==k for r in pm) for k in ('both_improve','xy_only','xz_only','both_regress','flat_or_mixed')};corr=float(np.corrcoef([r['xy_delta_nll'] for r in pm],[r['xz_delta_nll'] for r in pm])[0,1]);h=[r for r in heightrows if r['resolution']=='20m' and r['split']=='evaluation' and r['contrast']=='B-P'];hb=sorted({r['z_low_data_m'] for r in h if r['mean_delta_total_nll']!='NA'},key=lambda z:np.mean([float(r['mean_delta_total_nll']) for r in h if r['z_low_data_m']==z and r['mean_delta_total_nll']!='NA']),reverse=True)[:3];months=sorted({r['date'][:7] for r in dec if r['split']=='evaluation'});badmonths=sum(np.mean([r['delta_total_nll'] for r in dec if r['split']=='evaluation' and r['view']=='XZ' and r['contrast']=='B-P' and r['date'][:7]==m])>0 for m in months)
 text=f"""# XY-XZ双向适配融合跨期退化归因

## 结论先行

评价期XZ的B-P事件密度NLL变化为 **{ex['delta_total_nll']:+.6f}**。精确恒等分解显示：X边缘项 {ex['delta_x_nll']:+.6f}，给定X的Z分配项 {ex['delta_conditional_nll']:+.6f}；因此本轮XZ退化主要来自 **{'给定X的高度分配' if ex['delta_conditional_nll']>ex['delta_x_nll'] else 'X水平边缘定位'}**，但两项按代数相加解释，不给抵消情形编造百分比。验证期XZ B-P为 {vx['delta_total_nll']:+.6f}，评价期转正；评价C为 {ec['delta_total_nll']:+.6f}，D为 {ed['delta_total_nll']:+.6f}。这复核了父结论，而非从报告抄数。

## 概率去了哪里

全场质量转移按每个已保存活动日、每seed计算，使用真实格宽；20m段从域下界固定起分，末段真实截断。评价期事件NLL退化较高的描述性Z段下界为 {', '.join(f'{z:.2f}m' for z in hb)}（数据坐标Z）。这些段只用于归因描述，不用于选择阈值或调参；5m原边缘与20m汇总均在 `height_transfer.csv`，净质量、增加/减少质量与事件损失并列，不能把日等权质量统计混作事件加权NLL。

## 同事件XY/XZ关系

评价期按事件先跨三seed均值，四象限计数：双方改善{counts['both_improve']}、仅XY改善{counts['xy_only']}、仅XZ改善{counts['xz_only']}、双方退化{counts['both_regress']}、平坦/混合{counts['flat_or_mixed']}；描述性Pearson相关 {corr:+.3f}。同日事件有聚集，相关不作因果解释。XY改善并不保证同事件XZ改善。

共享X复算与父锚点比较写入 `numeric_checks.json`；共同X不一致是相关诊断，不能单独证明XZ退化机制。

## 跨期为何不同

验证期B-P在两个视图各seed总体NLL改善，而评价期转为XY改善、XZ退化。评价期{len(months)}个有事件月份中有{badmonths}个月的XZ事件均值退化。可直接支持的差异包括评价期事件组成、月份和数据坐标Z分布不同，以及B对X边缘与条件高度项的贡献方向变化；不能据此武断归因为地质、采动或监测机制。月分解见汇总表，未据评价结果调整模型。

## 方法约束

后续方法若另行授权，应同时约束/监控两个视图的X边缘与条件高度损失，避免只用联合均值掩盖XZ代价；选择规则应预先规定跨视图非劣约束，并保持真实非等宽Z面积。但本任务不训练、不搜索alpha/阈值/超参，也不自动提出下一轮实验。

## 事实、相关现象与未验证机制

- **事实**：分解恒等、父NLL复现、质量守恒、跨视图四象限、固定与事后案例均来自冻结场。
- **相关现象**：共享X JS/W1变化、XY与XZ事件变化相关、特定日期和Z段集中退化。
- **未验证机制**：岩层对应、绝对高程、监测完整性、未知地质和目标日采动实绩；Z仅称“数据坐标Z”。

事后新增案例日期为 {', '.join(extra)}，按评价期三seed均值XZ B-P日事件NLL最好/最差各2日选择，仅作诊断。全部结果只覆盖父场保存的29个验证活动日和107个评价活动日，不外推到全日历。
""";(OUT/'diagnosis_中文.md').write_text(text,encoding='utf8')
 lines=['# 案例归因','',f'固定seed42四日加评价期事后三seed均值最好/最差日期：{", ".join(extra)}。事后日期不用于模型选择。','']
 for d in sorted({r['date'] for r in cases}):
  q=[r for r in cases if r['date']==d];lines.append(f"## {d}");lines.append(f"C/D事件{len({r['event_id'] for r in q})}个；source_row/event_id："+', '.join(f"{r['source_row']}/{r['event_id']}" for r in q if r['view']=='XZ' and r['seed']==q[0]['seed'])+'.');
  for v in ('XY','XZ'):
   z=[r for r in q if r['view']==v];lines.append(f"- {v}: B-P ΔNLL均值 {np.mean([r['delta_total_nll'] for r in z]):+.6f}，X项 {np.mean([r['delta_x_nll'] for r in z]):+.6f}，条件项 {np.mean([r['delta_conditional_nll'] for r in z]):+.6f}；5%救回{sum(r.get('rescue_0.05',0) for r in z)}、丢失{sum(r.get('loss_0.05',0) for r in z)}（按seed-event行）。")
 lines.append('');(OUT/'case_analysis_中文.md').write_text('\n'.join(lines),encoding='utf8')
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);syn=synth_test();cfg,xe,ye,ze=edges();days=np.array([(date(2020,2,14)+timedelta(days=i)).isoformat() for i in range((date(2024,1,18)-date(2020,2,14)).days+1)]);ev=events(xe,ye,ze);parent_files=[PARENT/x for x in ('field_manifest.csv','frozen_event_metrics.csv','selection.json','shared_x_diagnostics.csv','completion.json','SHA256SUMS.txt')]+list(FIELDS.glob('*.npz'))+[ROOT/'config/domain.json',ROOT/'data/source/events_local.csv'];before={str(p.relative_to(ROOT)):sha(p) for p in parent_files};fs,manifest=load_all(days);dec=decompose(fs,ev,days,xe,ye,ze)
 parent=readcsv(PARENT/'frozen_event_metrics.csv');pmall={(r['split'],r['view'],r['method'],int(r['seed']),r['event_id']):r for r in parent}
 for r in dec:
  a,b=r['contrast'].split('-');pa=pmall[r['split'],r['view'],a,r['seed'],r['event_id']];pb=pmall[r['split'],r['view'],b,r['seed'],r['event_id']];r['a_hit_0.05']=int(pa['hit_0.05']);r['b_hit_0.05']=int(pb['hit_0.05']);r['rescue_0.05']=int(not r['b_hit_0.05'] and r['a_hit_0.05']);r['loss_0.05']=int(r['b_hit_0.05'] and not r['a_hit_0.05'])
 sm=summarize_decomp(dec);dr=daily(fs,xe,ye,ze);hr=height(fs,ev,dec,ze);pr=paired(dec);sr=shared(fs,xe);cases,extra=plot_all(fs,ev,dec,dr,hr,pr,sr,xe,ye,ze);write(OUT/'event_nll_decomposition.csv',dec);write(OUT/'event_nll_decomposition_summary.csv',sm);write(OUT/'height_transfer.csv',hr);write(OUT/'daily_field_diagnostics.csv',dr);write(OUT/'paired_view_changes.csv',pr);write(OUT/'shared_x_diagnostics_recomputed.csv',sr);write(OUT/'case_events.csv',cases)
 # Parent event NLL reproduction.
 pm={(r['split'],r['view'],r['method'],int(r['seed']),r['event_id']):float(r['density_nll']) for r in parent};errs=[]
 for r in dec:
  if r['contrast']=='B-P':errs += [abs(r['a_total_nll']-pm[r['split'],r['view'],'B',r['seed'],r['event_id']]),abs(r['b_total_nll']-pm[r['split'],r['view'],'P',r['seed'],r['event_id']])]
 anchors={('validation','P','x_js'):.008674831755844683,('validation','B','x_js'):.009699258765997901,('validation','P','x_w1_m'):19.233633507033172,('validation','B','x_w1_m'):19.37156417222907,('evaluation','P','x_js'):.011403724707871954,('evaluation','B','x_js'):.012068255642730731,('evaluation','P','x_w1_m'):18.44174199035048,('evaluation','B','x_w1_m'):21.298110232689208};aerr=max(abs(np.mean([r[k] for r in sr if r['split']==sp and r['method']==m])-v) for (sp,m,k),v in anchors.items());after={str(p.relative_to(ROOT)):sha(p) for p in parent_files};assert before==after
 checks={'status':'passed','task_id':TASK,'training_runs':0,'optimizer_steps':0,'neural_forwards':0,'checkpoint_reselection':0,'synthetic_test':syn,'field_files':len(manifest),'field_probability_checks':'passed','event_identity_max_error':max(r['identity_error'] for r in dec),'parent_density_nll_max_abs_error':max(errs),'shared_x_anchor_max_abs_error':aerr,'mass_conservation_max_abs':max(abs(r['net_mass']) for r in dr),'z_last_cell_width_m':float(np.diff(ze)[-1]),'validation_unique_events':len({r['event_id'] for r in dec if r['split']=='validation'}),'evaluation_unique_events':len({r['event_id'] for r in dec if r['split']=='evaluation'}),'validation_D':len({r['event_id'] for r in dec if r['split']=='validation' and r['level']=='D'}),'evaluation_D':len({r['event_id'] for r in dec if r['split']=='evaluation' and r['level']=='D'}),'parent_hashes_unchanged':True,'cpu_seconds':time.perf_counter()-t};assert checks['validation_unique_events']==36 and checks['evaluation_unique_events']==139 and checks['validation_D']==6 and checks['evaluation_D']==10 and checks['event_identity_max_error']<1e-12 and max(errs)<1e-5
 write(OUT/'field_manifest.csv',manifest);dump(OUT/'source_manifest.json',{'task_id':TASK,'inputs':before});reports(dec,sm,hr,pr,cases,extra,sr);dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',{'task_id':TASK,'status':'completed_and_stopped','checks':'passed','training_runs':0,'neural_forwards':0,'deliverables_complete':True});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps({'task_id':TASK,'status':'completed_and_stopped','cpu_seconds':checks['cpu_seconds']},ensure_ascii=False))
if __name__=='__main__':main()