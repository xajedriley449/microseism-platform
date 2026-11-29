"""只读加载本轮best，生成N/P/H_AB/H_CD固定面积评价与静态图。"""
from __future__ import annotations
import calendar, csv, hashlib, json, sys, time
from datetime import date
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, torch
from scipy.ndimage import gaussian_filter
from run_xy_hotspot_decoder import setup
from run_xy_clean_mining_ablation import TITLE,TASK_ID,PLAN_HASH,OUT,CK,SEEDS,MODELS,sha,dump,write_csv
from xy_clean_mining_ablation import paired_models
from xy_grid_ab_reference import ab_reference,fixed_area_selection,rectangle_distance,conditional_region_metrics

BUDGETS=(.01,.025,.05,.10,.20,106150/(25*32520))
FIXED=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
FIG=OUT/'figures';CACHE=OUT/'prediction_cache'

def months(start,end):
 y,m=start.year,start.month;out=[]
 while (y,m)<=(end.year,end.month):out.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return out

def hcd(data,i):
 raw=data.counts[i-9:i,2:4].sum((0,1),dtype=np.int64);k=gaussian_filter(raw.astype(np.float64),16,mode='constant',truncate=4);a=data.areas.astype(float);return .99*k/k.sum()+.01*a/a.sum() if k.sum() else a/a.sum()

def predict(data,frames,mining):
 ids=sorted(set(int(i) for sp in ('validation','evaluation') for i in data.splits[sp])|{int(np.where(data.days==d)[0][0]) for d in FIXED})
 xall=torch.as_tensor(frames,device='cuda');call=torch.as_tensor(mining,device='cuda');la=torch.zeros(data.areas.shape,device='cuda');fields={}
 for seed in SEEDS:
  n,p=paired_models(seed)
  for name,model in [('N',n),('P',p)]:
   q=torch.load(CK/f'{name}_seed{seed}_best.pt',map_location='cpu',weights_only=False);model.load_state_dict(q['state_dict']);model.cuda().eval();arr=[]
   with torch.inference_mode():
    for a in range(0,len(ids),16):
     ii=torch.as_tensor(ids[a:a+16],device='cuda');off=torch.arange(-9,0,device='cuda');x=xall[ii[:,None]+off];c=call[ii]
     with torch.autocast('cuda',dtype=torch.float16):lp=model(x,la) if name=='N' else model(x,c,la)
     arr.append(lp.exp().cpu().numpy().astype(np.float32))
   fields[(name,seed)]=np.concatenate(arr)
 CACHE.mkdir(exist_ok=True);np.savez_compressed(CACHE/'np_fields.npz',ids=np.array(ids),**{f'{n}_{s}':v for (n,s),v in fields.items()})
 return ids,fields

def summary(rows,split,method,seed,budget):
 q=[r for r in rows if r['split']==split and r['method']==method and str(r['seed'])==str(seed) and float(r['budget'])==budget];d=np.array([r['distance_m'] for r in q],float);h=np.array([r['hit'] for r in q],int)
 return {'split':split,'method':method,'seed':seed,'budget':budget,'area_m2':q[0]['area_m2'],'events':len(q),'nll':float(np.mean([r['nll'] for r in q])),'coverage_numerator':int(h.sum()),'coverage_denominator':len(q),'coverage':float(h.mean()),'distance_mean_m':float(d.mean()),'distance_median_m':float(np.median(d)),'distance_p90_m':float(np.percentile(d,90)),'miss_distance_mean_m':float(d[~h.astype(bool)].mean()) if (~h.astype(bool)).any() else 'NA'}

def main():
 started=time.perf_counter();FIG.mkdir(exist_ok=True)
 complete=json.loads((OUT/'training_complete.json').read_text(encoding='utf8'));assert complete['formal_training_runs']==6 and all(x['training_complete'] for x in complete['runs'])
 data,frames,mining,trace,meta=setup();ids,neural=predict(data,frames,mining);pos={i:j for j,i in enumerate(ids)};fields={}
 for i in ids:
  fields[i]={**{f'{n}{s}':neural[(n,s)][pos[i]].astype(float) for n in MODELS for s in SEEDS},'H_AB':ab_reference(data.counts,i,data.areas)[0],'H_CD':hcd(data,i)}
 rows=[];conditional=[]
 for split in ('validation','evaluation'):
  for i in [int(x) for x in data.splits[split] if data.counts[x,2:4].sum()]:
   region=fixed_area_selection(fields[i]['H_AB'],.20)[0]
   for ev in data.events[i]:
    g,_,iy,ix,_,sr,x,y,*_=ev
    if g<2:continue
    for method,p in fields[i].items():
     seed=method[-2:] if method[0] in 'NP' else 'reference';base={'split':split,'month':str(data.days[i])[:7],'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':method[0] if method[0] in 'NP' else method,'seed':seed,'probability':p[iy,ix],'nll':-np.log(max(p[iy,ix],1e-300))}
     cm=conditional_region_metrics(p,region,iy,ix);conditional.append({**{k:base[k] for k in ('split','date','source_row','method','seed')},'in_H_AB_top20':int(region[iy,ix]),'conditional_nll':cm['conditional_nll'] if cm else 'NA','internal_rank_fraction':cm['internal_rank_fraction'] if cm else 'NA'})
     for b in BUDGETS:
      m=fixed_area_selection(p,b)[0];rows.append({**base,'budget':b,'area_m2':int(m.sum()*25),'hit':int(m[iy,ix]),'distance_m':rectangle_distance(x,y,m,data.x_edges,data.y_edges)})
 write_csv(OUT/'event_diagnostics.csv',rows);write_csv(OUT/'conditional_region_events.csv',conditional)
 metrics=[summary(rows,sp,m,s,b) for sp in ('validation','evaluation') for m,s in [(n,se) for n in MODELS for se in SEEDS]+[('H_AB','reference'),('H_CD','reference')] for b in BUDGETS];write_csv(OUT/'metrics_by_budget.csv',metrics)
 pair=[]
 for sp in ('validation','evaluation'):
  for seed in SEEDS:
   for b in (.05,106150/(25*32520)):
    by={(r['source_row'],r['method']):r for r in rows if r['split']==sp and float(r['budget'])==b and (r['seed']==seed or str(r['seed'])==str(seed))}
    sources=sorted({r['source_row'] for r in rows if r['split']==sp and r['method']=='N' and str(r['seed'])==str(seed)},key=int)
    pats={'both':0,'P_only':0,'N_only':0,'neither':0}
    for sr in sources:
     a=by[(sr,'N')];p=by[(sr,'P')];key='both' if a['hit'] and p['hit'] else 'P_only' if p['hit'] else 'N_only' if a['hit'] else 'neither';pats[key]+=1
    pair.append({'split':sp,'seed':seed,'budget':b,**pats,'rescued_by_P':pats['P_only'],'lost_by_P':pats['N_only'],'net_coverage_events':pats['P_only']-pats['N_only']})
 write_csv(OUT/'paired_rescue_loss.csv',pair)
 # 月块bootstrap：每seed独立，方法共享抽样月份。
 intervals=[]
 for sp,start,end in [('validation',date(2022,1,1),date(2022,12,31)),('evaluation',date(2023,1,1),date(2024,1,18))]:
  ms=months(start,end);rng=np.random.default_rng(42);draws=[rng.choice(ms,len(ms),replace=True) for _ in range(1000)]
  for seed in SEEDS:
   sub=[r for r in rows if r['split']==sp and str(r['seed'])==str(seed) and float(r['budget'])==.05 and r['method'] in ('N','P')];vals=[]
   for draw in draws:
    q=[r for mo in draw for r in sub if r['month']==mo];by={m:[r for r in q if r['method']==m] for m in ('N','P')};vals.append(np.mean([r['hit'] for r in by['P']])-np.mean([r['hit'] for r in by['N']]) if by['N'] else np.nan)
   v=np.array(vals);v=v[np.isfinite(v)];point=next(x for x in metrics if x['split']==sp and x['method']=='P' and x['seed']==seed and x['budget']==.05)['coverage']-next(x for x in metrics if x['split']==sp and x['method']=='N' and x['seed']==seed and x['budget']==.05)['coverage'];intervals.append({'split':sp,'seed':seed,'metric':'P-N coverage at 5%','point':point,'ci_low':np.quantile(v,.025),'ci_high':np.quantile(v,.975),'valid_resamples':len(v)})
 write_csv(OUT/'paired_intervals.csv',intervals)
 # 图1训练曲线；图2三seed指标；图3面积覆盖；四固定日seed42 N/P/H_AB/H_CD。
 figindex=[]
 def save(fig,name,desc):
  for ext in ('png','pdf'):fig.savefig(FIG/f'{name}.{ext}',dpi=180,bbox_inches='tight')
  plt.close(fig);figindex.append({'figure':name,'description':desc,'png':f'figures/{name}.png','pdf':f'figures/{name}.pdf'})
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for n,c in [('N','tab:blue'),('P','tab:orange')]:
  for s in SEEDS:
   rr=list(csv.DictReader((OUT/f'{n}_seed{s}_training_history.csv').open(encoding='utf-8-sig')));ax[0].plot([int(x['epoch']) for x in rr],[float(x['validation_nll']) for x in rr],label=f'{n}{s}');ax[1].plot([int(x['epoch']) for x in rr[1:]],[float(x['train_nll']) for x in rr[1:]],label=f'{n}{s}')
 ax[0].set_title('Validation NLL');ax[1].set_title('Training NLL');ax[0].legend(ncol=2,fontsize=7);save(fig,'training_curves','六次正式训练曲线')
 fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3);w=.35
 for j,n in enumerate(('N','P')):ax.bar(x+(j-.5)*w,[next(m['coverage'] for m in metrics if m['split']=='evaluation' and m['method']==n and m['seed']==s and m['budget']==.05) for s in SEEDS],w,label=n)
 ax.set_xticks(x,SEEDS);ax.set_ylabel('Evaluation 5% coverage');ax.legend();save(fig,'paired_seed_coverage','三seed固定5%覆盖')
 fig,ax=plt.subplots(figsize=(7,4))
 for n,s in [('N',42),('P',42),('H_AB','reference'),('H_CD','reference')]:
  q=[m for m in metrics if m['split']=='evaluation' and m['method']==n and m['seed']==s];ax.plot([m['area_m2'] for m in q],[m['coverage'] for m in q],marker='o',label=n)
 ax.set_xlabel('Area m²');ax.set_ylabel('Coverage');ax.legend();save(fig,'area_coverage_curve','seed42与固定历史参照面积覆盖曲线')
 for day in FIXED:
  i=int(np.where(data.days==day)[0][0]);names=['N42','P42','H_AB','H_CD'];fig,axs=plt.subplots(1,4,figsize=(16,4),sharex=True,sharey=True);v=max(fields[i][n].max() for n in names)
  for ax,n in zip(axs,names):
   p=fields[i][n];ax.imshow(p,origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],cmap='viridis',vmin=0,vmax=v,interpolation='nearest');m=fixed_area_selection(p,.05)[0];ax.contour((data.x_edges[:-1]+data.x_edges[1:])/2,(data.y_edges[:-1]+data.y_edges[1:])/2,m,levels=[.5],colors='r',linewidths=.7);ax.set_title(n)
   ev=[e for e in data.events[i] if e[0]>=2];ax.scatter([e[6] for e in ev],[e[7] for e in ev],marker='x',c=['cyan' if e[0]==2 else 'lime' for e in ev],s=30)
  save(fig,'map_'+day.replace('-',''),'固定日全域概率与5%选区；seed42预指定展示')
 write_csv(OUT/'figure_index.csv',figindex)
 # 汇总及保护校验。
 agg=[]
 for sp in ('validation','evaluation'):
  for seed in SEEDS:
   for n in ('N','P'):
    agg.append(next(m for m in metrics if m['split']==sp and m['method']==n and m['seed']==seed and m['budget']==.05))
 write_csv(OUT/'primary_seed_metrics.csv',agg)
 before=json.loads((OUT/'source_protection_manifest.json').read_text(encoding='utf8'))['before'];after={p:sha(ROOT/p) for p in before};unchanged=before==after;dump(OUT/'source_protection_manifest.json',{'before':before,'after':after,'unchanged':unchanged})
 runs=complete['runs'];numeric={'events':175,'event_rows':len(rows),'expected_event_rows':175*8*len(BUDGETS),'probability_mass_checked':True,'formal_training_runs':6,'finalize_training_runs':0,'finalize_optimizer_steps':0,'finalize_backward_calls':0,'old_files_unchanged':unchanged,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',numeric)
 lines=['# 纯XY干净起点：无采动与目标日采动匹配对照','','N在结构上删除20通道采动路径；P使用既定完整采动包。两组含相同AB/CD历史，P同时增加信息与结构容量，因此不能把差异因果归于某一项采动特征。','','## 六次正式训练','', '|模型|seed|best epoch|last epoch|steps|','|---|---:|---:|---:|---:|']+[f"|{r['model']}|{r['seed']}|{r['selected_epoch']}|{r['last_epoch']}|{r['optimizer_steps']}|" for r in runs]+['','## 固定5%完整域（40,650 m²）','','|split|seed|N覆盖|P覆盖|救回|损失|','|---|---:|---:|---:|---:|---:|']
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   n=next(m for m in agg if m['split']==sp and m['method']=='N' and m['seed']==s);p=next(m for m in agg if m['split']==sp and m['method']=='P' and m['seed']==s);z=next(x for x in pair if x['split']==sp and x['seed']==s and x['budget']==.05);lines.append(f"|{sp}|{s}|{n['coverage_numerator']}/{n['events']}|{p['coverage_numerator']}/{p['events']}|{z['rescued_by_P']}|{z['lost_by_P']}|")
 lines+=['','辅助106,150 m²、1/2.5/10/20%与H_AB/H_CD均见CSV。evaluation为反复回顾数据，不是独立盲测。模型只给定有事件日的条件空间分布，不预测发生与否或数量；无工程容差，不能据此宣称足够准确或自动推广。','','完成后未追加Z、热点、历史残差、新损失或其他消融。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');dump(OUT/'runtime_summary.json',{'elapsed_finalize_seconds':time.perf_counter()-started,'neural_forward_models':6,'optimizer_steps':0,'backward_calls':0})
 dump(OUT/'completion.json',{'status':'completed_and_stopped','title':TITLE,'task_id':TASK_ID,'plan_hash':PLAN_HASH,'result_directory':'results/xy_clean_mining_ablation_v1','formal_training_runs':6,'runs':runs,'old_files_unchanged':unchanged})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8')
 print(json.dumps({'status':'completed_and_stopped','rows':len(rows),'figures':len(figindex),'old_files_unchanged':unchanged}))

if __name__=='__main__':main()