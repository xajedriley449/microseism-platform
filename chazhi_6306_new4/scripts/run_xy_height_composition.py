"""XY历史高度组成/层序分组：9次匹配训练、冻结评价与静态交付。"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from datetime import date
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
from scipy.ndimage import gaussian_filter
from xy_clean_legacy_protocol import load_history_data,history_frames,build_mining_conditions,valid_days,rng_state,restore_rng,sha
from xy_grid_ab_reference import ab_reference,rectangle_distance
from xy_height_composition import *

TASK='xy_height_composition_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';CACHE=OUT/'prediction_cache';FIG=OUT/'figures'
OLD=ROOT/'results/xy_clean_legacy_protocol_v1';PROFILE=ROOT/'stratified_count_reconstruction/profile_excerpt.csv';SEEDS=(42,43,44);RUNS=tuple((m,s) for m in METHODS for s in SEEDS)
PLAN_HASH=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest();FIXED=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');BUDGETS=(.01,.025,.05,.10,.20)
CTX={}
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);f=list(dict.fromkeys(k for r in rows for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(rows);h.close()
def atom(q,p):
 t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t);os.replace(t,p)
def months(a,b):
 y,m=a.year,a.month;z=[]
 while (y,m)<=(b.year,b.month):z.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return z
def source_hashes():
 ps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',PROFILE,ROOT/'src/xy_clean_legacy_protocol.py',OLD/'protocol.json']+[OLD/f'checkpoints/paired_seed{s}_initial.pt' for s in SEEDS]
 return {str(p.relative_to(ROOT)):sha(p) for p in ps}
def protocol_hash(src):return hashlib.sha256(json.dumps({'task':TASK,'plan':PLAN_HASH,'sources':src,'runs':RUNS,'architecture':'34->8 ConvGRU +20 mining','training':'Adam .001 wd0 clip5 effective16 AMP max50 patience8 delta1e-7'},sort_keys=True).encode()).hexdigest()
def setup():
 OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
 d=load_history_data();base,mean,std=history_frames(d);mining,audit,meta=build_mining_conditions(d);cfg=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));layers=load_borehole170_layers();groups={};spec=[]
 for m in METHODS:
  groups[m],q=build_sparse_groups(d,m,cfg['z_min_m'],cfg['z_max_m'],layers);q['raw_conservation_max_abs']=raw_conservation(d,groups[m],d.areas.shape);spec.append(q)
 src=source_hashes();ph=protocol_hash(src);write(OUT/'feature_time_audit.csv',audit);write(OUT/'group_definitions.csv',[{'method':q['method'],'group':j,**L} for q in spec for j,L in enumerate(q['intervals'])]+[{'method':m,'group':15,'bottom_z_m':'NA','top_z_m':'NA','meaning':'unknown'} for m in METHODS])
 dump(OUT/'source_manifest.json',src);dump(OUT/'protocol.json',{'task_id':TASK,'plan_sha256':PLAN_HASH,'protocol_hash':ph,'formal_runs':9,'methods':METHODS,'seeds':SEEDS,'history':'D-9..D-1; original AB/CD totals + AB16/CD16 groups','P_capacity':'n/15 repeated to groups0..14; group15 zero','P_height':'15 equal-width full-domain groups + unknown','P_layer':'borehole170 L06-L20 + unknown; horizontal conditional proxy','normalization':'original two channels unchanged; each grouped log1p channel uses old corresponding AB/CD mean/std','architecture':'34 history inputs -> 8; same gates/candidate/fusion/head and 20 mining channels; 10001 parameters','training':{'optimizer':'Adam','lr':.001,'weight_decay':0,'clip':5,'effective_batch':16,'AMP':True,'max_epochs':50,'patience':8,'min_delta':1e-7,'selection':'validation raw CD event-weighted NLL, epoch0 included'},'splits':{'train':'2020-2021','validation':'2022','evaluation':'2023+'},'geology':'170 single-borehole horizontal conditional scenario; Z datum pending','mining_meta':meta});dump(OUT/'normalization.json',{'mean':mean.tolist(),'std':std.tolist(),'shared_for_all_16_groups':True})
 return d,base,mean,std,mining,groups,layers,src,ph,spec
def initial_state(seed):
 q=torch.load(OLD/f'checkpoints/paired_seed{seed}_initial.pt',map_location='cpu',weights_only=False);return expanded_state(q['P']),q['P']
def prepare_frame_cache(method,chunk=16):
 if CTX.get('frame_cache_method')==method:return
 CTX.pop('frame_cache',None);torch.cuda.empty_cache();base=CTX['base'];daily=CTX['groups'][method];mean=np.asarray(CTX['mean']);std=np.asarray(CTX['std']);n=len(base);shape=base.shape[-2:]
 cache=torch.empty((n,34,*shape),device='cuda',dtype=torch.float16)
 for a in range(0,n,chunk):
  ids=np.arange(a,min(a+chunk,n));raw=grouped_raw(daily,ids,shape);extra=(np.log1p(raw)-mean[None,None,:,None,None])/std[None,None,:,None,None];extra=extra.transpose(0,2,1,3,4).reshape(len(ids),32,*shape);x=np.concatenate((np.asarray(base[ids],np.float32),extra),1).astype(np.float16,copy=False);cache[a:a+len(ids)].copy_(torch.from_numpy(x),non_blocking=False)
  if a==0 or a+chunk>=n or (a//chunk)%32==0:print(json.dumps({'status':'frame_cache_building','method':method,'days':min(a+chunk,n),'total_days':n}),flush=True)
 CTX['frame_cache']=cache;CTX['frame_cache_method']=method;print(json.dumps({'status':'frame_cache_ready','method':method,'bytes':cache.numel()*cache.element_size()}),flush=True)
def make_batch(method,ids):
 if CTX.get('frame_cache_method')!=method:prepare_frame_cache(method)
 q=torch.as_tensor(np.asarray(ids,int)[:,None]+np.arange(-9,0)[None],device='cuda')
 return CTX['frame_cache'][q]
def cache_check(ph):
 rows=[];ids=valid_days(CTX['data'],'train')[:16]
 for method in METHODS:
  t0=time.perf_counter();ref=make_windows(CTX['base'],CTX['groups'][method],ids,CTX['mean'],CTX['std'],'cuda');torch.cuda.synchronize();old_s=time.perf_counter()-t0;prepare_frame_cache(method);torch.cuda.synchronize();t0=time.perf_counter();got=make_batch(method,ids);torch.cuda.synchronize();new_s=time.perf_counter()-t0;err=float((ref-got).abs().max());rows.append({'method':method,'shape':list(got.shape),'dtype':str(got.dtype),'max_abs':err,'old_window_s':old_s,'cached_index_s':new_s,'speedup':old_s/new_s});assert err==0
 dump(OUT/'frame_cache_check.json',{'status':'passed','protocol_hash':ph,'rows':rows});print(json.dumps({'status':'frame_cache_check_passed','rows':rows}),flush=True)
def validate(method,model,ids,micro=4):
 model.eval();num=den=0.;target=CTX['target'];mine=CTX['mining'];la=CTX['log_area']
 with torch.inference_mode():
  for a in range(0,len(ids),micro):
   ii=list(map(int,ids[a:a+micro]));x=make_batch(method,ii)
   with torch.autocast('cuda',dtype=torch.float16):lp=model(x,la,mine[ii])
   y=target[ii];num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def benchmark_micro(ph):
 td=valid_days(CTX['data'],'train');ids=list(map(int,td[:16]));total=float(CTX['target'][ids].sum());rows=[];prepare_frame_cache('P_height')
 for micro in (4,8,16):
  try:
   st,_=initial_state(42);model=HeightXYModel().cuda();model.load_state_dict(st);sc=torch.cuda.amp.GradScaler();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
   timings=[]
   for rep in range(8):
    torch.cuda.synchronize();t0=time.perf_counter();model.zero_grad(set_to_none=True)
    for a in range(0,len(ids),micro):
     ii=ids[a:a+micro];x=make_batch('P_height',ii);y=CTX['target'][ii]
     with torch.autocast('cuda',dtype=torch.float16):loss=-(y*model(x,CTX['log_area'],CTX['mining'][ii])).sum()/total
     sc.scale(loss).backward()
    torch.cuda.synchronize();dt=time.perf_counter()-t0
    if rep>=3:timings.append(dt)
   free,total_mem=torch.cuda.mem_get_info();peak=torch.cuda.max_memory_allocated();rows.append({'micro':micro,'status':'ok','mean_effective_batch_s':float(np.mean(timings)),'samples_per_s':16/float(np.mean(timings)),'peak_allocated_bytes':int(peak),'free_after_bytes':int(free),'total_bytes':int(total_mem),'reserve_2gib_ok':bool(peak<=total_mem-2*1024**3)})
   del model;torch.cuda.empty_cache()
  except torch.cuda.OutOfMemoryError as e:
   torch.cuda.empty_cache();rows.append({'micro':micro,'status':'oom','error':str(e)})
 feasible=[r for r in rows if r['status']=='ok' and r['reserve_2gib_ok']]
 if not feasible:raise RuntimeError('no benchmark microbatch preserves 2 GiB')
 selected=min(feasible,key=lambda r:r['mean_effective_batch_s'])['micro'];dump(OUT/'microbatch_benchmark.json',{'protocol_hash':ph,'effective_batch':16,'warmup':3,'timed':5,'selected_micro':selected,'rows':rows,'formal_optimizer_steps':0});print(json.dumps({'status':'benchmark_complete','selected_micro':selected,'rows':rows}),flush=True);return selected
def payload(m,s,model,opt,sc,epoch,next_batch,steps,best,bep,bad,hist,complete,ph):return {'task_id':TASK,'protocol_hash':ph,'method':m,'seed':s,'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'next_batch':next_batch,'optimizer_steps':steps,'best_val':best,'best_epoch':bep,'bad_epochs':bad,'history':hist,'rng':rng_state(),'complete':complete}
def train(method,seed,ph,micro=4):
 last=CK/f'{method}_seed{seed}_last.pt';bestp=CK/f'{method}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q and (q['task_id']!=TASK or q['protocol_hash']!=ph):raise RuntimeError('checkpoint protocol mismatch')
 if q and q['complete']:return q
 st,_=initial_state(seed);model=HeightXYModel();model.load_state_dict(st);model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();td=valid_days(CTX['data'],'train');vd=valid_days(CTX['data'],'validation')
 if q:model.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch=q['epoch'];nb=q['next_batch'];steps=q['optimizer_steps'];best=q['best_val'];bep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];restore_rng(q['rng'])
 else:
  best=validate(method,model,vd,micro);bep=0;bad=steps=0;epoch=1;nb=0;hist=[{'method':method,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'task_id':TASK,'protocol_hash':ph,'method':method,'seed':seed,'state_dict':model.state_dict(),'epoch':0,'validation_nll':best},bestp)
 started=time.perf_counter()
 while epoch<=50 and bad<8:
  model.train();order=np.random.default_rng(seed+epoch).permutation(td);batches=[list(map(int,order[a:a+16])) for a in range(0,len(order),16)];tn=tdn=0.
  for bi in range(nb,len(batches)):
   ids=batches[bi];total=float(CTX['target'][ids].sum());opt.zero_grad(set_to_none=True);bn=0.
   for a in range(0,len(ids),micro):
    ii=ids[a:a+micro];x=make_batch(method,ii);y=CTX['target'][ii]
    with torch.autocast('cuda',dtype=torch.float16):num=-(y*model(x,CTX['log_area'],CTX['mining'][ii])).sum();loss=num/total
    sc.scale(loss).backward();bn+=float(num.detach())
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);sc.step(opt);sc.update();steps+=1;tn+=bn;tdn+=total;atom(payload(method,seed,model,opt,sc,epoch,bi+1,steps,best,bep,bad,hist,False,ph),last)
  val=validate(method,model,vd,micro)
  if val<best-1e-7:best=val;bep=epoch;bad=0;atom({'task_id':TASK,'protocol_hash':ph,'method':method,'seed':seed,'state_dict':model.state_dict(),'epoch':epoch,'validation_nll':val},bestp)
  else:bad+=1
  hist.append({'method':method,'seed':seed,'epoch':epoch,'train_nll':tn/tdn,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{method}_seed{seed}_training_history.csv',hist);done=bad>=8 or epoch==50;epoch+=1;nb=0;atom(payload(method,seed,model,opt,sc,epoch,0,steps,best,bep,bad,hist,done,ph),last);print(json.dumps({'method':method,'seed':seed,'epoch':epoch-1,'best_epoch':bep,'val':val,'steps':steps,'elapsed':round(time.perf_counter()-started,1)}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def preflight(d,base,mean,std,mining,groups,layers,src,ph,spec):
 checks=[];assert len(valid_days(d,'train'))==164 and sum(int(d.counts[i,2:].sum()) for i in valid_days(d,'validation'))==36 and sum(int(d.counts[i,2:].sum()) for i in valid_days(d,'evaluation'))==139
 assert all(q['raw_conservation_max_abs']<2e-6 for q in spec);assert layers[0]['top_z_m']==json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'))['z_max_m'] and abs(layers[-1]['bottom_z_m']-json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'))['z_min_m'])<1e-8
 ids=valid_days(d,'validation')[:2]
 for s in SEEDS:
  st,oldst=initial_state(s);new=HeightXYModel();new.load_state_dict(st);from xy_clean_legacy_protocol import XYModel;old=XYModel(True);old.load_state_dict(oldst);x=make_windows(base,groups['P_height'],ids,mean,std,'cpu',torch.float32);c=torch.as_tensor(mining[ids],dtype=torch.float32);la=torch.zeros(d.areas.shape)
  with torch.inference_mode():a=new(x,la,c);b=old(x[:,:,:2],la,c)
  checks.append({'seed':s,'parameters':sum(p.numel() for p in new.parameters()),'epoch0_max_abs':float((a-b).abs().max()),'common_initial_sha':state_sha(st)})
 dump(OUT/'fixed_cases.json',{'dates':FIXED,'selection':'predeclared in current plan'});dump(OUT/'preflight.json',{'status':'passed','formal_training_started':0,'optimizer_updates':0,'ABCD':[6553,6088,637,54],'train_days':164,'validation_events':36,'evaluation_events':139,'group_specs':spec,'initial_checks':checks,'mining_equal_source':'build_mining_conditions exact reuse','future_input':'windows D-9..D-1 only','profile_sha256':sha(PROFILE),'source_hashes':src,'protocol_hash':ph,'gpu':torch.cuda.get_device_name(0)})
 assert all(x['parameters']==10001 and x['epoch0_max_abs']==0 for x in checks)
def predict_all(d):
 ids=sorted(set(valid_days(d,'validation')+valid_days(d,'evaluation')+[int(np.where(d.days==x)[0][0]) for x in FIXED]));fields={}
 for m,s in RUNS:
  q=torch.load(CK/f'{m}_seed{s}_best.pt',map_location='cpu',weights_only=False);model=HeightXYModel();model.load_state_dict(q['state_dict']);model.cuda().eval();arr=[]
  with torch.inference_mode():
   for a in range(0,len(ids),4):
    ii=ids[a:a+4];x=make_batch(m,ii)
    with torch.autocast('cuda',dtype=torch.float16):p=model(x,CTX['log_area'],CTX['mining'][ii]).exp().cpu().numpy().astype(np.float32)
    arr.append(p)
  fields[m,s]=np.concatenate(arr);print('predicted',m,s,len(ids),flush=True)
 np.savez_compressed(CACHE/'fields.npz',ids=np.array(ids),**{f'{m}__{s}':v for (m,s),v in fields.items()});return ids,fields
def load_predictions():
 q=np.load(CACHE/'fields.npz');ids=list(map(int,q['ids']));fields={(m,s):q[f'{m}__{s}'] for m,s in RUNS};print(json.dumps({'status':'prediction_cache_loaded','days':len(ids),'fields':len(fields)}),flush=True);return ids,fields
def hcd(d,i):
 raw=d.counts[i-9:i,2:].sum((0,1));q=gaussian_filter(raw.astype(float),16,mode='constant',truncate=4);return .99*q/q.sum()+.01*d.areas/d.areas.sum() if q.sum() else d.areas/d.areas.sum()
def evaluate(d,ids,fields):
 print(json.dumps({'status':'evaluation_started'}),flush=True)
 old=np.load(OLD/'prediction_cache/fields.npz');omap={int(x):j for j,x in enumerate(old['ids'])};pos={i:j for j,i in enumerate(ids)};rows=[];methods=[(m,s) for m,s in RUNS]+[('P',s) for s in SEEDS]+[('H_AB','reference'),('H_CD','reference')]
 for sp in ('validation','evaluation'):
  for i in valid_days(d,sp):
   fmap={(m,s):(fields[m,s][pos[i]] if m in METHODS else old[f'P{s}'][omap[i]] if m=='P' else ab_reference(d.counts,i,d.areas)[0] if m=='H_AB' else hcd(d,i)) for m,s in methods}
   for e in d.events[i]:
    g,iy,ix,sr,x,y,*_=e
    if g<2:continue
    for (m,s),p in fmap.items():
     for b in BUDGETS:
      mask=fixed_area_selection(p,b);hit=bool(mask[iy,ix]);rows.append({'split':sp,'month':str(d.days[i])[:7],'date':d.days[i],'source_row':sr,'event_id':e[-1],'level':'ABCD'[g],'method':m,'seed':s,'budget':b,'area_m2':int(mask.sum()*25),'probability':float(p[iy,ix]),'density_probability_per_m2':float(p[iy,ix]/25),'position_nll':-math.log(max(float(p[iy,ix]),1e-300)),'density_nll':-math.log(max(float(p[iy,ix]/25),1e-300)),'hit':int(hit),'distance_m':rectangle_distance(x,y,mask,d.x_edges,d.y_edges)})
 write(OUT/'event_metrics.csv',rows)
 summary=[]
 for sp in ('validation','evaluation'):
  for lev in ('C','D','CD'):
   for m,s in methods:
    for b in BUDGETS:
     q=[r for r in rows if r['split']==sp and r['method']==m and str(r['seed'])==str(s) and r['budget']==b and (lev=='CD' or r['level']==lev)];
     if not q:continue
     h=np.array([r['hit'] for r in q]);dist=np.array([r['distance_m'] for r in q]);summary.append({'split':sp,'subset':lev,'method':m,'seed':s,'budget':b,'area_m2':q[0]['area_m2'],'events':len(q),'position_nll':np.mean([r['position_nll'] for r in q]),'density_nll':np.mean([r['density_nll'] for r in q]),'coverage':h.mean(),'all_event_mean_distance_m':dist.mean(),'miss_mean_distance_m':dist[h==0].mean() if np.any(h==0) else 'NA','distance_p90_m':np.percentile(dist,90)})
 write(OUT/'summary_metrics.csv',summary)
 pairs=[];comparisons=(('P_height','P_capacity'),('P_layer','P_height'),('P_layer','P_capacity'),('P_capacity','P'))
 for sp in ('validation','evaluation'):
  for a,b in comparisons:
   for s in SEEDS:
    for lev in ('C','D','CD'):
     qa=[r for r in rows if r['split']==sp and r['method']==a and r['seed']==s and r['budget']==.05 and (lev=='CD' or r['level']==lev)];qb=[r for r in rows if r['split']==sp and r['method']==b and r['seed']==s and r['budget']==.05 and (lev=='CD' or r['level']==lev)];A={r['source_row']:r for r in qa};B={r['source_row']:r for r in qb};common=sorted(A.keys()&B.keys())
     pairs.append({'split':sp,'subset':lev,'comparison':a+'-'+b,'seed':s,'events':len(common),'delta_position_nll':np.mean([A[x]['position_nll']-B[x]['position_nll'] for x in common]),'delta_coverage_5pct':np.mean([A[x]['hit']-B[x]['hit'] for x in common]),'delta_all_event_distance_m':np.mean([A[x]['distance_m']-B[x]['distance_m'] for x in common]),'rescued':sum(A[x]['hit']>B[x]['hit'] for x in common),'lost':sum(A[x]['hit']<B[x]['hit'] for x in common)})
 write(OUT/'paired_summary.csv',pairs)
 print(json.dumps({'status':'event_evaluation_complete','event_metric_rows':len(rows),'summary_rows':len(summary),'paired_rows':len(pairs)}),flush=True)
 # 月份配对bootstrap：先组三seed均值，再共同抽月份。
 boots=[];rng=np.random.default_rng(20261115)
 for sp,a0,b0 in [('validation',date(2022,1,1),date(2022,12,31)),('evaluation',date(2023,1,1),date(2024,1,18))]:
  ms=months(a0,b0)
  for aa,bb in comparisons:
   for lev in ('C','D','CD'):
    # 与原定义严格相同：每次共同抽月份；每个seed按抽中月份内所有事件求均值差，再组三seed均值。
    # 预聚合每月(sum,count)后向量化，避免每个bootstrap重复扫描整张事件表。
    draw=rng.integers(0,len(ms),size=(2000,len(ms)));vals={k:np.full(2000,np.nan) for k in ('position_nll','coverage','distance_m')}
    per_metric={k:[] for k in vals}
    for s in SEEDS:
     for key,col in [('position_nll','position_nll'),('coverage','hit'),('distance_m','distance_m')]:
      sums=np.zeros((2,len(ms)));counts=np.zeros((2,len(ms)),int)
      for mi,mo in enumerate(ms):
       for side,meth in enumerate((aa,bb)):
        q=[r for r in rows if r['split']==sp and r['month']==mo and r['seed']==s and r['budget']==.05 and r['method']==meth and (lev=='CD' or r['level']==lev)];sums[side,mi]=sum(float(r[col]) for r in q);counts[side,mi]=len(q)
      sa=sums[0][draw].sum(1);sb=sums[1][draw].sum(1);ca=counts[0][draw].sum(1);cb=counts[1][draw].sum(1);z=np.full(2000,np.nan);ok=(ca>0)&(cb>0);z[ok]=sa[ok]/ca[ok]-sb[ok]/cb[ok];per_metric[key].append(z)
    for k,zs in per_metric.items():
     z=np.nanmean(np.stack(zs),axis=0);z=z[np.isfinite(z)];boots.append({'split':sp,'subset':lev,'comparison':aa+'-'+bb,'metric':k,'resamples':len(z),'ci_low':np.quantile(z,.025) if len(z) else 'NA','median':np.median(z) if len(z) else 'NA','ci_high':np.quantile(z,.975) if len(z) else 'NA'})
    print(json.dumps({'status':'bootstrap_progress','split':sp,'comparison':aa+'-'+bb,'subset':lev,'completed_groups':len(boots)//3,'total_groups':24}),flush=True)
 write(OUT/'monthly_bootstrap.csv',boots);write(OUT/'D_event_review.csv',[r for r in rows if r['split']=='evaluation' and r['level']=='D' and r['budget']==.05]);print(json.dumps({'status':'bootstrap_complete','rows':len(boots)}),flush=True);return rows,summary,pairs,boots
def figures(d,ids,fields,summary,pairs):
 print(json.dumps({'status':'figures_started'}),flush=True)
 idx=[]
 def save(fig,n,desc):
  for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=180,bbox_inches='tight')
  plt.close(fig);idx.append({'figure':n,'description':desc,'png':f'figures/{n}.png','pdf':f'figures/{n}.pdf'})
 fig,ax=plt.subplots(figsize=(10,5))
 for m,s in RUNS:
  q=list(csv.DictReader((OUT/f'{m}_seed{s}_training_history.csv').open(encoding='utf-8-sig')));ax.plot([int(x['epoch']) for x in q],[float(x['validation_nll']) for x in q],label=f'{m}-{s}')
 ax.legend(fontsize=6,ncol=3);ax.set(xlabel='epoch',ylabel='validation NLL');save(fig,'training_curves','9次训练验证曲线')
 fig,ax=plt.subplots(1,2,figsize=(11,4));ms=('P','P_capacity','P_height','P_layer');x=np.arange(3);w=.18
 for j,m in enumerate(ms):
  q=[next(r for r in summary if r['split']=='evaluation' and r['subset']=='CD' and r['method']==m and str(r['seed'])==str(s) and r['budget']==.05) for s in SEEDS];ax[0].bar(x+(j-1.5)*w,[r['position_nll'] for r in q],w,label=m);ax[1].bar(x+(j-1.5)*w,[r['coverage'] for r in q],w,label=m)
 ax[0].set_ylabel('position NLL');ax[1].set_ylabel('5% coverage');ax[0].set_xticks(x,SEEDS);ax[1].set_xticks(x,SEEDS);ax[0].legend(fontsize=7);save(fig,'main_metrics','P与三组逐seed主指标')
 pos={i:j for j,i in enumerate(ids)}
 for day in FIXED:
  i=int(np.where(d.days==day)[0][0]);ps={m:np.mean([fields[m,s][pos[i]] for s in SEEDS],0) for m in METHODS};old=np.load(OLD/'prediction_cache/fields.npz');om={int(x):j for j,x in enumerate(old['ids'])};ps['P']=np.mean([old[f'P{s}'][om[i]] for s in SEEDS],0);v=max(p.max() for p in ps.values());fig,axs=plt.subplots(1,4,figsize=(16,4))
  for a,m in zip(axs,('P','P_capacity','P_height','P_layer')):
   p=ps[m];a.imshow(p,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]],vmin=0,vmax=v);[a.contour((d.x_edges[:-1]+d.x_edges[1:])/2,(d.y_edges[:-1]+d.y_edges[1:])/2,fixed_area_selection(p,b),levels=[.5],colors='white' if b==.05 else 'cyan',linewidths=.5) for b in (.05,.10)];ev=[e for e in d.events[i] if e[0]>=2];a.scatter([e[4] for e in ev],[e[5] for e in ev],c=['lime' if e[0]==3 else 'red' for e in ev],marker='x');a.set_title(m+' 3-seed mean')
  save(fig,'case_'+day,'固定日P/三组、真实C/D与5/10%面积选区')
 # 分组组成解释图。
 fig,ax=plt.subplots(figsize=(9,4));layers=load_borehole170_layers();ax.bar(range(15),[L['top_z_m']-L['bottom_z_m'] for L in layers]);ax.set_xticks(range(15),[L['layer'] for L in layers],rotation=60);ax.set_ylabel('thickness m');save(fig,'layer_group_definition','170号孔L06-L20厚度；仅条件情景')
 write(OUT/'figure_index.csv',idx)
 print(json.dumps({'status':'figures_complete','figures':len(idx),'files':len(idx)*2}),flush=True)
def finalize(d,ids,fields,trainruns,src):
 rows,summary,pairs,boots=evaluate(d,ids,fields);figures(d,ids,fields,summary,pairs);p={r['comparison']:[x for x in pairs if x['split']=='evaluation' and x['subset']=='CD' and x['comparison']==r['comparison']] for r in pairs};means={k:{z:float(np.mean([float(r[z]) for r in v])) for z in ('delta_position_nll','delta_coverage_5pct','delta_all_event_distance_m')} for k,v in p.items() if v}
 text=['# XY历史高度组成与层序分组有限输入对照','','本轮完成P_capacity/P_height/P_layer×seeds42/43/44共9次正式训练。三组均为10001参数、34历史输入、相同20采动通道、相同旧P未训练公共初态；只改变新增32通道的组织。评价为已多次查看的追加探索，不是独立盲测。','']
 for k,v in means.items():text.append(f"- {k}：评价CD三seed均值 ΔNLL={v['delta_position_nll']:+.6f}，Δ5%覆盖={v['delta_coverage_5pct']:+.4f}，Δ全事件距离={v['delta_all_event_distance_m']:+.3f}m。")
 text+=['','P_height-P_capacity用于判断高度组成；P_layer-P_height用于判断170孔层序分组相对等宽分组。P_layer即使更好，也只支持单孔水平条件代理的输入表示，不能证明真实三维地质或岩性因果。D仅10事件，逐事件得失完整保留。Z绝对基准、监测完整性和未知地质继续pending。未自动晋级或覆盖P；不继续调分层数、时窗或融合。']
 (OUT/'stage_summary_中文.md').write_text('\n'.join(text)+'\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 固定案例分析\n\n四个预指定日期均展示P及三组的三seed均值、真实C/D和5/10%面积选区。图未按本轮增益选日。层序图只展示170号孔条件层段厚度，不表示XY空间已有静态三维地质。逐事件救回/损失见event_metrics与paired_summary。\n',encoding='utf8')
 after=source_hashes();checks={'status':'passed','formal_training_runs':len(trainruns),'all_training_complete':all(r['training_complete'] for r in trainruns),'parameters_each':10001,'validation_events':36,'evaluation_events':139,'evaluation_D_events':10,'prediction_model_split_forwards':9*2,'probability_mass_max_error':max(abs(v.sum((1,2))-1).max() for v in fields.values()),'source_hashes_unchanged':src==after,'bootstrap_rows':len(boots),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'paired_mean':means};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime_summary.json',{'status':'completed_and_stopped','gpu':torch.cuda.get_device_name(0),'formal_runs':9});dump(OUT/'completion.json',{'status':'completed_and_stopped','task_id':TASK,'formal_training_runs':9,'runs':trainruns,'paired_mean':means,'z_datum':'pending','geology_claim':'borehole170 horizontal conditional grouping only'})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8')
 print(json.dumps({'status':'numeric_checks_and_manifest_complete','files':len(files)}),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--benchmark-only',action='store_true');ap.add_argument('--cache-check-only',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();lock=OUT/'.run.lock'
 if lock.exists():raise RuntimeError('active task lock exists')
 OUT.mkdir(parents=True,exist_ok=True);lock.write_text(str(os.getpid()))
 try:
  d,base,mean,std,mining,groups,layers,src,ph,spec=setup();CTX.update(data=d,base=base,mean=mean,std=std,groups=groups,target=torch.as_tensor(d.counts[:,2:].sum(1),device='cuda',dtype=torch.float32),mining=torch.as_tensor(mining,device='cuda'),log_area=torch.zeros(d.areas.shape,device='cuda'))
  preflight(d,base,mean,std,mining,groups,layers,src,ph,spec)
  if a.preflight:print('{"status":"preflight_passed"}');return
  if a.cache_check_only:cache_check(ph);return
  if a.benchmark_only:benchmark_micro(ph);return
  bench=OUT/'microbatch_benchmark.json';micro=int(json.loads(bench.read_text(encoding='utf8'))['selected_micro']) if bench.exists() else 4
  if not a.finalize_only:
   runs=[]
   for m,s in RUNS:
    q=train(m,s,ph,micro);runs.append({'method':m,'seed':s,'selected_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'training_complete':q['complete'],'microbatch':micro})
   write(OUT/'training_runs.csv',runs);dump(OUT/'training_complete.json',{'status':'trained_waiting_finalize','formal_training_runs':9,'runs':runs})
  tr=json.loads((OUT/'training_complete.json').read_text());assert tr['formal_training_runs']==9 and all(x['training_complete'] for x in tr['runs']);ids,fields=load_predictions() if a.finalize_only and (CACHE/'fields.npz').exists() else predict_all(d);finalize(d,ids,fields,tr['runs'],src);print(json.dumps({'status':'completed_and_stopped','runs':9}),flush=True)
 finally:
  if lock.exists():lock.unlink()
if __name__=='__main__':main()