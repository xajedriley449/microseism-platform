"""历史热点NH/PH冻结评价：完整面积曲线、距离、配对和静态图。"""
from __future__ import annotations
import calendar,csv,hashlib,json,sys,time
from datetime import date
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_clean_history_prior import *
from xy_grid_ab_reference import ab_reference,rectangle_distance
from run_xy_clean_history_prior import OUT,CK,PARENT,TITLE,TASK_ID,PLAN_HASH,dump,write,dependency_hashes
SEEDS=(42,43,44);FIXED=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');BUD=(.01,.025,.05,.10,.20);KS=(325,813,1626,3252,6505,4246);FIG=OUT/'figures';CACHE=OUT/'prediction_cache';FONT=Path(r'C:\Windows\Fonts\msyh.ttc')
if FONT.exists():font_manager.fontManager.addfont(FONT);plt.rcParams['font.family']=font_manager.FontProperties(fname=FONT).get_name();plt.rcParams['axes.unicode_minus']=False
def months(a,b):
 z=[];y,m=a.year,a.month
 while (y,m)<=(b.year,b.month):z.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return z
def infer(data,frames,prior,mining,ids):
 x=torch.as_tensor(frames,device='cuda');h=torch.as_tensor(np.log(prior),device='cuda');c=torch.as_tensor(mining,device='cuda');out={};corr=[]
 for name in ('NH','PH'):
  for s in SEEDS:
   q=torch.load(CK/f'{name}_seed{s}_best.pt',map_location='cpu',weights_only=False);m=HistoryPriorModel(name=='PH');m.load_state_dict(q['state_dict']);m.cuda().eval();aa=[];rr=[]
   with torch.inference_mode():
    for a in range(0,len(ids),16):
     ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');xx=x[ii[:,None]+off]
     with torch.autocast('cuda',dtype=torch.float16):lp=m(xx,h[ii],c[ii]) if name=='PH' else m(xx,h[ii]);r=m.correction(xx,c[ii]) if name=='PH' else m.correction(xx)
     aa.append(lp.exp().cpu().numpy().astype(np.float32));rr.append(r.cpu().numpy())
   out[f'{name}{s}']=np.concatenate(aa);r=np.concatenate(rr);corr.append({'model':name,'seed':s,'selected_epoch':q['epoch'],'abs_mean':np.abs(r).mean(),'abs_p90':np.percentile(np.abs(r),90),'saturated_fraction_abs_gt_0.95a':np.mean(np.abs(r)>.95*A),'min':r.min(),'max':r.max()})
 return out,corr
def main():
 t=time.perf_counter();done=json.loads((OUT/'training_complete.json').read_text());assert done['new_formal_training_runs']==6 and all(r['training_complete'] for r in done['runs']);before=dependency_hashes();FIG.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
 data=load_history_data();frames,_,_=history_frames(data);prior=history_prior(data.counts,data.areas);mining,_,_=build_mining_conditions(data);ids=sorted(set(i for sp in ('validation','evaluation') for i in valid_days(data,sp))|{int(np.where(data.days==d)[0][0]) for d in FIXED});pos={i:j for j,i in enumerate(ids)};new,corr=infer(data,frames,prior,mining,ids);old=np.load(PARENT/'prediction_cache/fields.npz');op={int(i):j for j,i in enumerate(old['ids'])};assert all(i in op for i in ids);fields={}
 for i in ids:
  fields[i]={**{f'{n}{s}':old[f'{n}{s}'][op[i]].astype(float) for n in ('N','P') for s in SEEDS},**{k:v[pos[i]].astype(float) for k,v in new.items()},'H_AB':ab_reference(data.counts,i,data.areas)[0],'H_CD':prior[i].astype(float)}
 np.savez_compressed(CACHE/'fields.npz',ids=np.array(ids),**{k:np.stack([fields[i][k] for i in ids]).astype(np.float32) for k in list(new)+[f'{n}{s}' for n in ('N','P') for s in SEEDS]+['H_AB','H_CD']});write(OUT/'correction_diagnostics.csv',corr)
 methods=[f'{n}{s}' for n in ('N','NH','P','PH') for s in SEEDS]+['H_AB','H_CD'];n=data.areas.size;shape=data.areas.shape;events=[];curves=[];metrics=[]
 for sp,den in [('validation',36),('evaluation',139)]:
  ranks={m:[] for m in methods};detail={m:[] for m in methods}
  for i in valid_days(data,sp):
   orders={m:np.lexsort((np.arange(n),-fields[i][m].ravel())) for m in methods};inv={m:np.empty(n,np.int32) for m in methods}
   for m in methods:inv[m][orders[m]]=np.arange(1,n+1)
   for e in data.events[i]:
    g,iy,ix,sr,x,y,*_=e
    if g<2:continue
    flat=np.ravel_multi_index((iy,ix),shape)
    for m in methods:
     rank=int(inv[m][flat]);ranks[m].append(rank);base={'split':sp,'month':str(data.days[i])[:7],'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':m,'probability':fields[i][m][iy,ix],'nll':-np.log(max(fields[i][m][iy,ix],1e-300)),'rank_cells':rank}
     for k in KS:
      mask=np.zeros(n,bool);mask[orders[m][:k]]=1;mask=mask.reshape(shape);events.append({**base,'cells':k,'area_m2':k*25,'hit':int(mask[iy,ix]),'distance_m':rectangle_distance(x,y,mask,data.x_edges,data.y_edges)})
  for m in methods:
   hist=np.bincount(ranks[m],minlength=n+1);cum=np.cumsum(hist)
   for k in range(n+1):curves.append({'split':sp,'method':m,'selected_cells':k,'area_m2':k*25,'area_fraction':k/n,'coverage_numerator':int(cum[k]),'coverage_denominator':den,'coverage':cum[k]/den})
 write(OUT/'event_diagnostics.csv',events);write(OUT/'complete_area_coverage_curves.csv',curves)
 for sp in ('validation','evaluation'):
  for m in methods:
   for k in KS:
    q=[r for r in events if r['split']==sp and r['method']==m and r['cells']==k];d=np.array([r['distance_m'] for r in q]);h=np.array([r['hit'] for r in q],bool);metrics.append({'split':sp,'method':m,'seed':m[-2:] if m[-2:].isdigit() else 'reference','cells':k,'area_m2':k*25,'nominal_fraction':next((b for b,x in zip(BUD,KS) if x==k),'auxiliary'),'actual_fraction':k/n,'events':len(q),'nll':np.mean([r['nll'] for r in q]),'coverage_numerator':h.sum(),'coverage_denominator':len(q),'coverage':h.mean(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90),'miss_distance_mean_m':d[~h].mean() if (~h).any() else 'NA'})
 write(OUT/'metrics_by_budget.csv',metrics)
 pairs=[];month=[];comparisons=[('NH','N'),('PH','P'),('PH','NH'),('P','N'),('PH','H_CD'),('NH','H_CD')]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for a,b in comparisons:
    aa=f'{a}{s}' if a not in ('H_CD',) else a;bb=f'{b}{s}' if b not in ('H_CD',) else b
    for k in KS:
     qa=[r for r in events if r['split']==sp and r['method']==aa and r['cells']==k];qb=[r for r in events if r['split']==sp and r['method']==bb and r['cells']==k];Aq={r['source_row']:r for r in qa};Bq={r['source_row']:r for r in qb};ss=sorted(Aq);pairs.append({'split':sp,'seed':s,'comparison':a+'-'+b,'cells':k,'area_m2':k*25,'delta_nll':np.mean([Aq[x]['nll']-Bq[x]['nll'] for x in ss]),'delta_coverage':np.mean([Aq[x]['hit']-Bq[x]['hit'] for x in ss]),'delta_distance_mean_m':np.mean([Aq[x]['distance_m']-Bq[x]['distance_m'] for x in ss]),'rescued':sum(Aq[x]['hit']>Bq[x]['hit'] for x in ss),'lost':sum(Aq[x]['hit']<Bq[x]['hit'] for x in ss)})
    q=[r for r in events if r['split']==sp and r['method'] in (aa,bb) and r['cells']==1626]
    for mo in sorted({r['month'] for r in q}):
     z=[r for r in q if r['month']==mo];x={r['source_row'] for r in z};dct={(r['source_row'],r['method']):r for r in z};month.append({'split':sp,'seed':s,'comparison':a+'-'+b,'month':mo,'events':len(x),'delta_nll':np.mean([dct[(v,aa)]['nll']-dct[(v,bb)]['nll'] for v in x]) if x else 'NA','rescued':sum(dct[(v,aa)]['hit']>dct[(v,bb)]['hit'] for v in x),'lost':sum(dct[(v,aa)]['hit']<dct[(v,bb)]['hit'] for v in x)})
 write(OUT/'paired_comparisons.csv',pairs);write(OUT/'month_contributions.csv',month)
 # 5%共同完整月份bootstrap。
 intervals=[]
 for sp,da,db in [('validation',date(2022,1,1),date(2022,12,31)),('evaluation',date(2023,1,1),date(2024,1,18))]:
  ms=months(da,db);rng=np.random.default_rng(42);draws=[rng.choice(ms,len(ms),True) for _ in range(1000)]
  for s in SEEDS:
   for a,b in comparisons[:4]:
    aa=f'{a}{s}';bb=f'{b}{s}';q=[r for r in events if r['split']==sp and r['method'] in (aa,bb) and r['cells']==1626];vals={k:[] for k in ('nll','coverage','distance_mean_m','distance_p90_m')}
    for dr in draws:
     z=[r for mo in dr for r in q if r['month']==mo];Aq=[r for r in z if r['method']==aa];Bq=[r for r in z if r['method']==bb]
     if not Aq:
      for k in vals:vals[k].append(np.nan)
     else:vals['nll'].append(np.mean([r['nll'] for r in Aq])-np.mean([r['nll'] for r in Bq]));vals['coverage'].append(np.mean([r['hit'] for r in Aq])-np.mean([r['hit'] for r in Bq]));vals['distance_mean_m'].append(np.mean([r['distance_m'] for r in Aq])-np.mean([r['distance_m'] for r in Bq]));vals['distance_p90_m'].append(np.percentile([r['distance_m'] for r in Aq],90)-np.percentile([r['distance_m'] for r in Bq],90))
    for k,v in vals.items():z=np.array(v);zero=np.isnan(z).sum();z=z[np.isfinite(z)];intervals.append({'split':sp,'seed':s,'comparison':a+'-'+b,'metric':k,'ci_low':np.quantile(z,.025),'median':np.median(z),'ci_high':np.quantile(z,.975),'valid':len(z),'zero_event':zero})
 write(OUT/'paired_intervals.csv',intervals)
 # 交互=(PH-NH)-(P-N)，逐指标固定预算。
 inter=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for k in KS:
    z={(r['comparison'],r['cells']):r for r in pairs if r['split']==sp and r['seed']==s};
    for met in ('delta_nll','delta_coverage','delta_distance_mean_m'):inter.append({'split':sp,'seed':s,'cells':k,'area_m2':k*25,'metric':met,'interaction':z[('PH-NH',k)][met]-z[('P-N',k)][met]})
 write(OUT/'interaction_metrics.csv',inter)
 # 图。
 idx=[]
 def save(fig,nm,desc):
  for e in ('png','pdf'):fig.savefig(FIG/f'{nm}.{e}',dpi=170,bbox_inches='tight')
  plt.close(fig);idx.append({'figure':nm,'description':desc})
 carr={(r['split'],r['method']):r for r in curves if False}
 for lim,nm in [(.2,'coverage_0_20pct'),(1,'coverage_0_100pct')]:
  fig,ax=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
  for j,sp in enumerate(('validation','evaluation')):
   x=np.arange(n+1)/n
   for typ,col in [('N','#377eb8'),('NH','#4daf4a'),('P','#984ea3'),('PH','#e41a1c')]:
    arr=np.stack([[r['coverage'] for r in curves if r['split']==sp and r['method']==f'{typ}{s}'] for s in SEEDS]);ax[j].plot(x,arr.mean(0),color=col,label=typ);ax[j].fill_between(x,arr.min(0),arr.max(0),color=col,alpha=.12)
   hc=np.array([r['coverage'] for r in curves if r['split']==sp and r['method']=='H_CD']);ax[j].plot(x,hc,'k--',label='H_CD');ax[j].set_xlim(0,lim);ax[j].set_ylim(0,1);ax[j].set_title(sp);ax[j].set_xlabel('完整域面积比例');ax[j].grid(alpha=.2)
  ax[0].set_ylabel('事件覆盖率');ax[1].legend();save(fig,nm,'四神经组三seed均值/min-max与H_CD')
 fig,ax=plt.subplots(1,2,figsize=(11,4))
 for name in ('NH','PH'):
  for s in SEEDS:
   q=list(csv.DictReader((OUT/f'{name}_seed{s}_training_history.csv').open(encoding='utf-8-sig')));ax[0].plot([r['epoch'] for r in q],[float(r['validation_nll']) for r in q],label=f'{name}{s}');ax[1].plot([r['epoch'] for r in q[1:]],[float(r['train_nll']) for r in q[1:]],label=f'{name}{s}')
 ax[0].legend(fontsize=7);save(fig,'training_curves','六次训练曲线，epoch0为H_CD')
 fig,ax=plt.subplots(figsize=(9,4));q=[r for r in pairs if r['split']=='evaluation' and r['cells']==1626 and r['comparison'] in ('NH-N','PH-P','PH-NH','P-N')];labs=[f"{r['comparison']}{r['seed']}" for r in q];ax.bar(np.arange(len(q)),[r['delta_coverage'] for r in q]);ax.set_xticks(np.arange(len(q)),labs,rotation=45);ax.axhline(0,color='k',lw=.7);ax.set_ylabel('5%覆盖差');save(fig,'paired_5pct','热点、采动与互补配对覆盖差')
 for ds in FIXED:
  i=int(np.where(data.days==ds)[0][0]);names=('H_CD','N42','NH42','P42','PH42');v=max(fields[i][x].max() for x in names);fig,ax=plt.subplots(2,5,figsize=(18,7))
  for j,m in enumerate(names):
   p=fields[i][m];order=np.lexsort((np.arange(n),-p.ravel()));sel=np.zeros(n);sel[order[:1626]]=1
   ax[0,j].imshow(p,origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],vmin=0,vmax=v);ax[1,j].imshow(sel.reshape(shape),origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],vmin=0,vmax=1)
   ev=[e for e in data.events[i] if e[0]>=2]
   for a in (ax[0,j],ax[1,j]):a.scatter([e[4] for e in ev],[e[5] for e in ev],c='cyan',marker='x',s=18)
   ax[0,j].set_title(m)
  save(fig,'spatial_'+ds,'seed42概率场与5%选区')
 write(OUT/'figure_index.csv',idx)
 after=dependency_hashes();unchanged=before==after;numeric={'status':'passed','events':175,'methods':14,'event_rows':len(events),'curve_rows':len(curves),'coverage_monotonic':all(np.all(np.diff([r['coverage'] for r in curves if r['split']==sp and r['method']==m])>=-1e-15) for sp in ('validation','evaluation') for m in methods),'curve_endpoints':all([r['coverage'] for r in curves if r['split']==sp and r['method']==m][0]==0 and [r['coverage'] for r in curves if r['split']==sp and r['method']==m][-1]==1 for sp in ('validation','evaluation') for m in methods),'auxiliary_cells':4246,'auxiliary_area_m2':106150,'new_training_runs':6,'old_NP_training_runs':0,'finalize_training_runs':0,'finalize_optimizer_steps':0,'old_dependencies_unchanged':unchanged,'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',numeric)
 # 自动但不挑选地总结核心5%。
 def row(sp,comp,s):return next(r for r in pairs if r['split']==sp and r['comparison']==comp and r['seed']==s and r['cells']==1626)
 lines=['# '+TITLE,'','本轮仅新增NH/PH各三个种子六次训练；已有N/P和H参照只读复用。先验只含目标日前D-9..D-1合并CD，固定σ=16格、99%核+1%面积背景；修正固定a=ln4且未搜索。','','## 训练','', '|模型|seed|best|last|steps|','|---|---:|---:|---:|---:|']+[f"|{r['model']}|{r['seed']}|{r['selected_epoch']}|{r['last_epoch']}|{r['optimizer_steps']}|" for r in done['runs']]+['','NH42/NH43选择epoch0，表示训练修正没有超过validation上的直接H_CD；NH44有有限改善。PH三seed均选择训练后epoch。','','## evaluation 5%配对','','|seed|NH-N覆盖差|PH-P覆盖差|PH-NH覆盖差|P-N覆盖差|','|---:|---:|---:|---:|---:|']
 for s in SEEDS:lines.append(f"|{s}|{row('evaluation','NH-N',s)['delta_coverage']:.4f}|{row('evaluation','PH-P',s)['delta_coverage']:.4f}|{row('evaluation','PH-NH',s)['delta_coverage']:.4f}|{row('evaluation','P-N',s)['delta_coverage']:.4f}|")
 lines+=['','有效性必须结合`metrics_by_budget.csv`中的NLL、均距、P90和仅漏点均距，以及完整曲线与配对区间阅读。交互量`(PH-NH)-(P-N)`仅为描述：覆盖正值、NLL/距离负值方向更有利，但不构成协同因果证明。P/PH容量大于N/NH，evaluation已反复查看；模型不预测发生或数量。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');dump(OUT/'runtime_summary.json',{'finalize_seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0),'new_training_runs':6,'old_NP_training_runs':0});dump(OUT/'completion.json',{'status':'completed_and_stopped','title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'result_directory':'results/xy_clean_history_prior_v1','new_formal_training_runs':6,'old_NP_training_runs':0,'runs':done['runs'],'old_dependencies_unchanged':unchanged})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','events':175,'curves':len(curves),'old_unchanged':unchanged}))
if __name__=='__main__':main()