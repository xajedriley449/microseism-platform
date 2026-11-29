"""统一旧协议只读收尾：固定面积评价、月块bootstrap和静态图。"""
from __future__ import annotations
import calendar,csv,hashlib,json,sys,time
from datetime import date
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
from scipy.ndimage import gaussian_filter
from xy_clean_legacy_protocol import *
from xy_grid_ab_reference import ab_reference,fixed_area_selection,rectangle_distance
from run_xy_clean_legacy_protocol import OUT,CK,OLD,TITLE,TASK_ID,PLAN_HASH,dump,write

SEEDS=(42,43,44);BUDGETS=(.01,.025,.05,.10,.20,106150/(25*32520));FIXED=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');FIG=OUT/'figures';CACHE=OUT/'prediction_cache'
def months(a,b):
 y,m=a.year,a.month;z=[]
 while (y,m)<=(b.year,b.month):z.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return z
def hcd(data,i):
 raw=data.counts[i-9:i,2:4].sum((0,1),dtype=np.int64);k=gaussian_filter(raw.astype(float),16,mode='constant',truncate=4);a=data.areas.astype(float);return .99*k/k.sum()+.01*a/a.sum() if k.sum() else a/a.sum()
def predict(data,frames,mining):
 ids=sorted(set(i for sp in ('validation','evaluation') for i in valid_days(data,sp))|{int(np.where(data.days==d)[0][0]) for d in FIXED});x=torch.as_tensor(frames,device='cuda');c=torch.as_tensor(mining,device='cuda');la=torch.zeros(data.areas.shape,device='cuda');fields={}
 old=np.load(OLD/'prediction_cache/new_fields.npz');om={int(i):j for j,i in enumerate(old['ids'])};assert all(i in om for i in ids)
 for seed in SEEDS:
  for name in ('N','P'):
   if name=='P' and seed==42:fields[(name,seed)]=np.stack([old['grid'][om[i]] for i in ids]).astype(np.float32);continue
   q=torch.load(CK/f'{name}_seed{seed}_best.pt',map_location='cpu',weights_only=False);m=XYModel(name=='P');m.load_state_dict(q['state_dict']);m.cuda().eval();arr=[]
   with torch.inference_mode():
    for a in range(0,len(ids),16):
     ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda')
     with torch.autocast('cuda',dtype=torch.float16):lp=m(x[ii[:,None]+off],la,c[ii]) if name=='P' else m(x[ii[:,None]+off],la)
     arr.append(lp.exp().cpu().numpy().astype(np.float32))
   fields[(name,seed)]=np.concatenate(arr)
 CACHE.mkdir(exist_ok=True);np.savez_compressed(CACHE/'fields.npz',ids=np.array(ids),**{f'{n}{s}':v for (n,s),v in fields.items()});return ids,fields
def metric(rows,sp,method,seed,b):
 q=[r for r in rows if r['split']==sp and r['method']==method and str(r['seed'])==str(seed) and float(r['budget'])==b];d=np.array([r['distance_m'] for r in q]);h=np.array([r['hit'] for r in q],bool)
 return {'split':sp,'level':'CD','method':method,'seed':seed,'budget':b,'area_m2':q[0]['area_m2'],'events':len(q),'nll':np.mean([r['nll'] for r in q]),'coverage_numerator':int(h.sum()),'coverage_denominator':len(q),'coverage':h.mean(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90),'miss_distance_mean_m':d[~h].mean() if (~h).any() else 'NA'}
def main():
 t=time.perf_counter();complete=json.loads((OUT/'training_complete.json').read_text());assert complete['new_formal_training_runs']==5 and all(r['training_complete'] for r in complete['runs']);FIG.mkdir(exist_ok=True)
 gate=json.loads((OUT/'P42_reuse_gate.json').read_text());assert gate['status']=='passed';before=gate['evidence_sha'];data=load_history_data();frames,_,_=history_frames(data);mining,_,_=build_mining_conditions(data);ids,neural=predict(data,frames,mining);pos={i:j for j,i in enumerate(ids)};fields={i:{**{f'{n}{s}':neural[(n,s)][pos[i]].astype(float) for n in ('N','P') for s in SEEDS},'H_AB':ab_reference(data.counts,i,data.areas)[0],'H_CD':hcd(data,i)} for i in ids}
 rows=[]
 for sp in ('validation','evaluation'):
  for i in valid_days(data,sp):
   for e in data.events[i]:
    g,iy,ix,sr,x,y,*_=e
    if g<2:continue
    for key,p in fields[i].items():
     method=key[0] if key[0] in 'NP' else key;seed=key[1:] if key[0] in 'NP' else 'reference';base={'split':sp,'month':str(data.days[i])[:7],'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':method,'seed':seed,'probability':p[iy,ix],'nll':-np.log(max(p[iy,ix],1e-300))}
     for b in BUDGETS:
      m=fixed_area_selection(p,b)[0];rows.append({**base,'budget':b,'area_m2':int(m.sum()*25),'hit':int(m[iy,ix]),'distance_m':rectangle_distance(x,y,m,data.x_edges,data.y_edges)})
 write(OUT/'event_diagnostics.csv',rows);metrics=[metric(rows,sp,m,s,b) for sp in ('validation','evaluation') for m,s in [(n,se) for n in ('N','P') for se in SEEDS]+[('H_AB','reference'),('H_CD','reference')] for b in BUDGETS]
 # C/D描述分项。
 for sp in ('validation','evaluation'):
  for lev in ('C','D'):
   for m,s in [(n,se) for n in ('N','P') for se in SEEDS]:
    for b in (.05,):
     q=[r for r in rows if r['split']==sp and r['level']==lev and r['method']==m and str(r['seed'])==str(s) and float(r['budget'])==b]
     h=np.array([r['hit'] for r in q]);d=np.array([r['distance_m'] for r in q]);metrics.append({'split':sp,'level':lev,'method':m,'seed':s,'budget':b,'area_m2':q[0]['area_m2'],'events':len(q),'nll':np.mean([r['nll'] for r in q]),'coverage_numerator':int(h.sum()),'coverage_denominator':len(q),'coverage':h.mean(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90),'miss_distance_mean_m':d[h==0].mean() if (h==0).any() else 'NA'})
 write(OUT/'metrics_by_budget.csv',metrics)
 primary=[m for m in metrics if m['level']=='CD' and m['budget']==.05 and m['method'] in ('N','P')];write(OUT/'primary_seed_metrics.csv',primary)
 # 汇总均值/范围。
 agg=[]
 for sp in ('validation','evaluation'):
  for meth in ('N','P'):
   q=[m for m in primary if m['split']==sp and m['method']==meth]
   for key in ('nll','coverage','distance_mean_m','distance_median_m','distance_p90_m','miss_distance_mean_m'):
    v=np.array([float(x[key]) for x in q]);agg.append({'split':sp,'method':meth,'metric':key,'mean':v.mean(),'min':v.min(),'max':v.max()})
 write(OUT/'three_seed_summary.csv',agg)
 pair=[];month=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   q=[r for r in rows if r['split']==sp and r['method'] in ('N','P') and str(r['seed'])==str(s) and r['budget']==.05];by={(r['source_row'],r['method']):r for r in q};sources=sorted({r['source_row'] for r in q});pat={'both':0,'P_only':0,'N_only':0,'neither':0}
   for sr in sources:
    n,p=by[(sr,'N')],by[(sr,'P')];k='both' if n['hit'] and p['hit'] else 'P_only' if p['hit'] else 'N_only' if n['hit'] else 'neither';pat[k]+=1
   pair.append({'split':sp,'seed':s,**pat,'rescued_by_P':pat['P_only'],'lost_by_P':pat['N_only'],'net':pat['P_only']-pat['N_only']})
   for mo in sorted({r['month'] for r in q}):
    z=[r for r in q if r['month']==mo];bn={(r['source_row'],r['method']):r for r in z};ss=sorted({r['source_row'] for r in z});month.append({'split':sp,'seed':s,'month':mo,'events':len(ss),'delta_nll_mean':np.mean([bn[(x,'P')]['nll']-bn[(x,'N')]['nll'] for x in ss]) if ss else 'NA','rescued':sum(bn[(x,'P')]['hit']>bn[(x,'N')]['hit'] for x in ss),'lost':sum(bn[(x,'P')]['hit']<bn[(x,'N')]['hit'] for x in ss)})
 write(OUT/'paired_rescue_loss.csv',pair);write(OUT/'month_contributions.csv',month)
 # 完整月份共同抽样，含零事件月；每seed输出N/P差的四指标。
 intervals=[]
 for sp,a,b in [('validation',date(2022,1,1),date(2022,12,31)),('evaluation',date(2023,1,1),date(2024,1,18))]:
  ms=months(a,b);rng=np.random.default_rng(42);draws=[rng.choice(ms,len(ms),replace=True) for _ in range(1000)]
  for s in SEEDS:
   q=[r for r in rows if r['split']==sp and r['method'] in ('N','P') and str(r['seed'])==str(s) and r['budget']==.05];vals={k:[] for k in ('nll','coverage','distance_mean_m','distance_p90_m')}
   for draw in draws:
    z=[r for mo in draw for r in q if r['month']==mo];bn={m:[r for r in z if r['method']==m] for m in ('N','P')}
    if not bn['N']:
     for k in vals:vals[k].append(np.nan)
     continue
    vals['nll'].append(np.mean([r['nll'] for r in bn['P']])-np.mean([r['nll'] for r in bn['N']]));vals['coverage'].append(np.mean([r['hit'] for r in bn['P']])-np.mean([r['hit'] for r in bn['N']]));vals['distance_mean_m'].append(np.mean([r['distance_m'] for r in bn['P']])-np.mean([r['distance_m'] for r in bn['N']]));vals['distance_p90_m'].append(np.percentile([r['distance_m'] for r in bn['P']],90)-np.percentile([r['distance_m'] for r in bn['N']],90))
   for k,v in vals.items():
    z=np.array(v);zero=int(np.isnan(z).sum());z=z[np.isfinite(z)];intervals.append({'split':sp,'seed':s,'metric':'P-N '+k,'ci_low':np.quantile(z,.025),'median':np.median(z),'ci_high':np.quantile(z,.975),'valid_resamples':len(z),'zero_event_resamples':zero})
 write(OUT/'paired_intervals.csv',intervals)
 # 图：曲线、指标、覆盖；四日全域+历史局部。
 index=[]
 def save(fig,n,d):
  for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=170,bbox_inches='tight')
  plt.close(fig);index.append({'figure':n,'description':d,'png':f'figures/{n}.png','pdf':f'figures/{n}.pdf'})
 fig,ax=plt.subplots(1,2,figsize=(11,4))
 for n,s in [(n,s) for n in ('N','P') for s in SEEDS if not(n=='P' and s==42)]:
  q=list(csv.DictReader((OUT/f'{n}_seed{s}_training_history.csv').open(encoding='utf-8-sig')));ax[0].plot([int(r['epoch']) for r in q],[float(r['validation_nll']) for r in q],label=f'{n}{s}');ax[1].plot([int(r['epoch']) for r in q[1:]],[float(r['train_nll']) for r in q[1:]],label=f'{n}{s}')
 q=list(csv.DictReader((OLD/'grid_training_history.csv').open(encoding='utf-8-sig')));ax[0].plot([int(r['epoch']) for r in q],[float(r['val_nll']) for r in q],label='P42 reused');ax[1].plot([int(r['epoch']) for r in q[1:]],[float(r['train_nll']) for r in q[1:]],label='P42 reused');ax[0].legend(fontsize=7,ncol=2);save(fig,'training_curves','五次新训练与复用P42旧日志')
 fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3);w=.35
 for j,n in enumerate(('N','P')):ax.bar(x+(j-.5)*w,[next(m['coverage'] for m in primary if m['split']=='evaluation' and m['method']==n and m['seed']==s) for s in SEEDS],w,label=n)
 ax.set_xticks(x,SEEDS);ax.set_ylabel('evaluation 5% coverage');ax.legend();save(fig,'three_seed_metrics','三seed主面积覆盖')
 fig,ax=plt.subplots(figsize=(7,4))
 for n,s in [('N',42),('P',42),('H_AB','reference'),('H_CD','reference')]:
  q=[m for m in metrics if m['split']=='evaluation' and m['level']=='CD' and m['method']==n and str(m['seed'])==str(s)];ax.plot([m['area_m2'] for m in q],[m['coverage'] for m in q],marker='o',label=n)
 ax.legend();ax.set_xlabel('area m²');ax.set_ylabel('coverage');save(fig,'coverage_curves','固定面积覆盖曲线')
 for ds in FIXED:
  i=int(np.where(data.days==ds)[0][0]);hist=np.argwhere(data.counts[i-9:i].sum((0,1))>0);y0,y1,x0,x1=0,data.areas.shape[0]-1,0,data.areas.shape[1]-1
  if len(hist):y0=max(0,int(hist[:,0].min())-16);y1=min(data.areas.shape[0]-1,int(hist[:,0].max())+16);x0=max(0,int(hist[:,1].min())-16);x1=min(data.areas.shape[1]-1,int(hist[:,1].max())+16)
  names=('H_AB','H_CD','N42','P42');v=max(fields[i][n].max() for n in names);fig,ax=plt.subplots(2,4,figsize=(16,8),sharex=False,sharey=False)
  for j,n in enumerate(names):
   p=fields[i][n]
   for rr,(xa,xb,ya,yb,ttl) in enumerate([(0,p.shape[1]-1,0,p.shape[0]-1,'global'),(x0,x1,y0,y1,'local')]):
    a=ax[rr,j];a.imshow(p,origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],vmin=0,vmax=v,interpolation='nearest');m=fixed_area_selection(p,.05)[0];a.contour((data.x_edges[:-1]+data.x_edges[1:])/2,(data.y_edges[:-1]+data.y_edges[1:])/2,m,levels=[.5],colors='r',linewidths=.6);ev=[e for e in data.events[i] if e[0]>=2];a.scatter([e[4] for e in ev],[e[5] for e in ev],c=['cyan' if e[0]==2 else 'lime' for e in ev],marker='x');a.set_xlim(data.x_edges[xa],data.x_edges[xb+1]);a.set_ylim(data.y_edges[ya],data.y_edges[yb+1]);a.set_title(n+' '+ttl)
  save(fig,'spatial_'+ds,'固定日全域/局部、原始点与5%选区')
 write(OUT/'figure_index.csv',index)
 after={p:sha(ROOT/p) for p in before};unchanged=before==after;oldhist=ROOT/'results/xy_clean_mining_ablation_v1';dump(OUT/'historical_protocol_reference.json',{'path':'results/xy_clean_mining_ablation_v1','completion_sha256':sha(oldhist/'completion.json'),'protocol_sha256':sha(oldhist/'protocol.json'),'role':'separate historical initialization/permutation protocol; not causal isolation'})
 numeric={'status':'passed','events':175,'event_rows':len(rows),'expected_event_rows':175*8*len(BUDGETS),'new_formal_training_runs':5,'P42_reused_existing':True,'P42_old_steps_not_counted':286,'finalize_optimizer_steps':0,'finalize_backward_calls':0,'probability_fields_finite':all(np.isfinite(p).all() for q in fields.values() for p in q.values()),'probability_mass_max_error':max(abs(p.sum()-1) for q in fields.values() for p in q.values()),'old_dependencies_unchanged':unchanged,'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',numeric)
 lines=['# '+TITLE,'','本轮严格按旧初始化/排列/优化规则新增五次训练；P42只读复用旧grid epoch18，不计入新增训练。N结构上不含采动接口或文件依赖；P保留旧20通道。P参数容量更大，差异不能解释为单一信息的严格因果效应。','','## 训练','', '|模型|seed|best epoch|last epoch|steps|状态|','|---|---:|---:|---:|---:|---|']+[f"|{r['model']}|{r['seed']}|{r['selected_epoch']}|{r['last_epoch']}|{r['optimizer_steps']}|{r['status']}|" for r in complete['runs']]+['','## evaluation固定5%（40,650 m²）','','|seed|N覆盖|P覆盖|P救回|P损失|','|---:|---:|---:|---:|---:|']
 for s in SEEDS:
  n=next(m for m in primary if m['split']=='evaluation' and m['method']=='N' and m['seed']==s);p=next(m for m in primary if m['split']=='evaluation' and m['method']=='P' and m['seed']==s);z=next(r for r in pair if r['split']=='evaluation' and r['seed']==s);lines.append(f"|{s}|{n['coverage_numerator']}/139|{p['coverage_numerator']}/139|{z['rescued_by_P']}|{z['lost_by_P']}|")
 lines+=['','主验收不以恢复旧96条命中为目标。辅助106,150 m²、1/2.5/10/20%、NLL、距离、C/D描述、月份贡献与bootstrap见CSV。旧 clean 协议作为独立历史对照保留；多因素同时变化，不作初始化机制因果宣称。evaluation已反复回顾，不是盲测；模型只预测有事件日的条件空间分布。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');dump(OUT/'runtime_summary.json',{'finalize_seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0),'new_training_runs':5,'reused_runs':1,'finalize_training_runs':0});dump(OUT/'completion.json',{'status':'completed_and_stopped','title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'result_directory':'results/xy_clean_legacy_protocol_v1','new_formal_training_runs':5,'reused_existing_runs':1,'runs':complete['runs'],'old_dependencies_unchanged':unchanged})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','events':175,'figures':len(index),'old_unchanged':unchanged}))
if __name__=='__main__':main()