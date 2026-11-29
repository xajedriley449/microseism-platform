"""A/B普通高度与170孔层序表示的12次公平训练、统一评价和静态图。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
import numpy as np,torch
import run_vertical_projection_baseline as b
from vertical_projection_baseline import *
from vertical_mining_ablation import z_w1_center,load_borehole170_layers
from vertical_height_encoding import *
from vertical_prediction_diagnostics import components,longest_vertical
from xy_clean_legacy_protocol import load_history_data,build_mining_conditions,rng_state,restore_rng

TASK='vertical_height_encoding_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FIG=OUT/'figures';CASE=OUT/'cases';OLD=ROOT/'results/vertical_projection_baseline_v1';SEEDS=(42,43,44);METHODS=('A','B');VIEWS=('XZ','YZ');RUNS=tuple((m,v,s) for m in METHODS for v in VIEWS for s in SEEDS);PLAN_SHA=sha256(ROOT/'.ai-bridge/current-plan.md');BUDGETS=(.01,.025,.05,.10,.20);DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));f=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fields,restval='NA');w.writeheader();w.writerows(rows);f.close()
def atom(q,p):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t)
 for k in range(8):
  try:os.replace(t,p);return
  except PermissionError:
   if k==7:raise
   time.sleep(.2*2**k)
def protected():
 ps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'stratified_count_reconstruction/profile_excerpt.csv']+sorted((OLD/'checkpoints').glob('*.pt'))+sorted((ROOT/'results/vertical_mining_ablation_v1').glob('predictions_*.npz'))
 return {str(p.relative_to(ROOT)):sha256(p) for p in ps}
def setup():
 xy=load_history_data();mine,_,_=build_mining_conditions(xy);out={}
 for v in VIEWS:
  d=load_projection_data(v);frames,mean,std=history_frames(d);pm=project_mining_conditions(mine,v,len(d.z_edges)-1);enc={'A':encode_height(d.z_edges,equal_intervals()),'B':encode_height(d.z_edges,geology_intervals())}
  for m in METHODS:
   cond=LazyConditions(pm,enc[m],len(d.horizontal_edges)-1);hs={'task_id':TASK,'plan_hash':PLAN_SHA,'method':m,'view':v,'seed_scope':'42,43,44','source_hash':d.source_hash,'domain_hash':d.domain_hash,'frames_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'mining_hash':hashlib.sha256(pm.tobytes()).hexdigest(),'encoding_hash':hashlib.sha256(enc[m].tobytes()).hexdigest(),'protocol':'Adam.001-b16-amp-clip5-max50-pat8-delta1e-7'};out[m,v]=(d,frames,cond,hs,enc[m])
 return out
def batch(frames,target,cond,ids,device):
 ii=np.asarray(ids,int);return torch.as_tensor(np.stack([frames[i-9:i] for i in ii]),device=device),torch.as_tensor(target[ii],device=device,dtype=torch.float32),torch.as_tensor(cond[ii],device=device)
def validate(model,d,frames,cond,ids):
 model.eval();num=den=0.;la=torch.as_tensor(np.log(d.cell_areas),device='cuda',dtype=torch.float32)
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,y,c=batch(frames,d.counts[:,2:4].sum(1),cond,ids[a:a+16],'cuda')
   with torch.autocast(device_type='cuda',dtype=torch.float16):lp=model(x,c,la)
   num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def train(method,view,seed,ctx):
 d,frames,cond,hs,_=ctx;last=CK/f'{method}_{view}_seed{seed}_last.pt';bestp=CK/f'{method}_{view}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:
  for k,v in {**hs,'seed':seed}.items():
   if q.get(k)!=v:raise RuntimeError(f'{last} {k} mismatch')
  if q['training_complete']:return q
 model,_,_=expanded_initial(seed);model=model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler();td=valid_days(d,'train');vd=valid_days(d,'validation')
 if q:model.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch=q['epoch'];steps=q['optimizer_steps'];best=q['best_val'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];restore_rng(q['rng'])
 else:
  best=validate(model,d,frames,cond,vd);bestep=steps=bad=0;epoch=1;hist=[{'method':method,'view':view,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'state_dict':model.state_dict(),'epoch':0,'validation_nll':best,**hs,'seed':seed},bestp)
 la=torch.as_tensor(np.log(d.cell_areas),device='cuda',dtype=torch.float32);target=d.counts[:,2:4].sum(1);started=time.perf_counter()
 while epoch<=50 and bad<8:
  model.train();num=den=0.;order=np.random.default_rng(seed+epoch).permutation(td)
  for a in range(0,len(order),16):
   x,y,c=batch(frames,target,cond,order[a:a+16],'cuda');w=float(y.sum());opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.float16):n=-(y*model(x,c,la)).sum();loss=n/w
   sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);sc.step(opt);sc.update();steps+=1;num+=float(n.detach());den+=w
  val=validate(model,d,frames,cond,vd)
  if val<best-1e-7:best=val;bestep=epoch;bad=0;atom({'state_dict':model.state_dict(),'epoch':epoch,'validation_nll':val,**hs,'seed':seed},bestp)
  else:bad+=1
  hist.append({'method':method,'view':view,'seed':seed,'epoch':epoch,'train_nll':num/den,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{method}_{view}_seed{seed}_training_history.csv',hist);epoch+=1;complete=bad>=8 or epoch>50;payload={**hs,'seed':seed,'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'optimizer_steps':steps,'best_val':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'rng':rng_state(),'training_complete':complete};atom(payload,last);print(json.dumps({'method':method,'view':view,'seed':seed,'epoch':epoch-1,'best_epoch':bestep,'val':val,'elapsed_s':time.perf_counter()-started}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def preflight(ctx):
 old={(r['view'],int(r['seed'])):r for r in csv.DictReader((ROOT/'results/vertical_mining_ablation_v1/initialization_manifest.csv').open(encoding='utf-8-sig'))};man=[]
 for m,v,s in RUNS:
  d,frames,cond,hs,enc=ctx[m,v];model,base,basehash=expanded_initial(s);assert basehash==old[v,s]['initial_state_sha256'];assert sum(p.numel() for p in model.parameters())==10001;assert enc.shape==(16,75) and np.allclose(enc[:15].sum(0),1,atol=2e-6)
  x=torch.as_tensor(np.stack([frames[:9],frames[1:10]]),dtype=torch.float32);c=torch.as_tensor(cond[np.array([9,10])],dtype=torch.float32);la=torch.as_tensor(np.log(d.cell_areas),dtype=torch.float32);p=model(x,c,la).exp();assert torch.allclose(p.sum((1,2)),torch.ones(2),atol=1e-6)
  man.append({'method':m,'view':v,'seed':s,'base_initial_sha256':basehash,'expanded_initial_sha256':state_sha256(model.state_dict()),'parameters':10001,'new_weights_nonzero':0,'probability_sum_error':float(abs(p.sum((1,2))-1).max())})
 for v in VIEWS:
  for s in SEEDS:assert next(r for r in man if (r['method'],r['view'],r['seed'])==('A',v,s))['expanded_initial_sha256']==next(r for r in man if (r['method'],r['view'],r['seed'])==('B',v,s))['expanded_initial_sha256']
 assert event_keys(ctx['A','XZ'][0],'evaluation')==event_keys(ctx['B','YZ'][0],'evaluation');write(OUT/'initialization_manifest.csv',man)
 d=ctx['A','XZ'][0];np.savez_compressed(OUT/'features_A.npz',features=ctx['A','XZ'][4],z_edges=d.z_edges);np.savez_compressed(OUT/'features_B.npz',features=ctx['B','XZ'][4],z_edges=d.z_edges)
 dump(OUT/'encoding_spec.json',{'formula':'f_j=overlap/dz; r=sum f_j*(2*u_mid-1)','A':equal_intervals(),'B':geology_intervals(),'shape':[16,75],'B_source':'stratified_count_reconstruction/profile_excerpt.csv','B_source_sha256':sha256(ROOT/'stratified_count_reconstruction/profile_excerpt.csv'),'z_datum':'pending','B_role':'170-borehole horizontal conditional scenario'});write(OUT/'channel_dictionary.csv',[{'method':m,'channel':j,'meaning':('within_interval_coordinate' if j==15 else (equal_intervals() if m=='A' else geology_intervals())[j]['layer'])} for m in METHODS for j in range(16)])
 dump(OUT/'protocol.json',{'task':TASK,'plan_sha256':PLAN_SHA,'formal_runs':12,'only_change':'A equal-width boundaries vs B borehole170 L06-L20 boundaries','architecture':'[history8,mining20,height16] -> conv44x16; 10001 parameters','training':'Adam .001 wd0 batch16 AMP clip5 max50 patience8 delta1e-7','splits':{'train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139}});dump(OUT/'preflight.json',{'status':'passed','training_runs_started':0,'runs':[f'{m}_{v}_{s}' for m,v,s in RUNS],'B_full_domain_covered':True,'L06_thickness_m':270.51,'L19_thickness_m':.61,'initial_A_B_exact':True})
def predict(ctx,method,view,seed,split='evaluation',days=None):
 d,frames,cond,hs,_=ctx;cp=torch.load(CK/f'{method}_{view}_seed{seed}_best.pt',map_location='cpu',weights_only=False);model,_,_=expanded_initial(seed);model.cuda().eval().load_state_dict(cp['state_dict']);ids=valid_days(d,split) if days is None else [list(d.days).index(x) for x in days];out=[];la=torch.as_tensor(np.log(d.cell_areas),device='cuda',dtype=torch.float32)
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,_,c=batch(frames,d.counts[:,2:4].sum(1),cond,ids[a:a+16],'cuda')
   with torch.autocast(device_type='cuda',dtype=torch.float16):out.extend(model(x,c,la).exp().cpu().numpy())
 return ids,np.asarray(out),cp
def metric_rows(d,ids,preds,method,seed,split):
 rows=[]
 for i,p in zip(ids,preds):
  for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
   t=d.counts[i,list(lev)].sum(0);n=int(t.sum());
   if not n:continue
   ev=[e for e in d.events[i] if e['level_index'] in lev];tiny=np.finfo(float).tiny;pz=p.sum(1);gf=encode_height(d.z_edges,geology_intervals())[:15];lm=gf@pz;li=[next(j for j,L in enumerate(geology_intervals()) if L['bottom_z_m']-1e-8<=e['z_m']<=L['top_z_m']+1e-8) for e in ev];l06=[e['z_m'] for e,j in zip(ev,li) if j==0];zc=(d.z_edges[:-1]+d.z_edges[1:])/2;w=pz*gf[0];l06mean=float((w*zc).sum()/w.sum())
   row={'split':split,'view':d.view,'method':method,'seed':seed,'date':d.days[i],'subset':subset,'events':n,'nll':float(-(t*np.log(np.maximum(p,tiny))).sum()/n),'density_nll':float(-(t*np.log(np.maximum(p/d.cell_areas,tiny))).sum()/n),'z_w1_center_m':z_w1_center(pz,t.sum(1),d.z_edges),'layer_proxy_nll':float(-np.mean(np.log(np.maximum(lm[li],tiny)))),'layer_proxy_top1':float(np.mean(np.argmax(lm)==np.asarray(li))),'l06_events':len(l06),'l06_height_mae_m':float(np.mean(abs(np.asarray(l06)-l06mean))) if l06 else 'NA'}
   for f in BUDGETS:
    mask,meta=hard_area_prefix(p,d.cell_areas,f);dist=[point_to_selected_rectangles(e['horizontal_m'],e['z_m'],mask,d.horizontal_edges,d.z_edges) for e in ev];tag=str(f).replace('.','p');row[f'coverage_{tag}']=sum(mask[e['z_index'],e['horizontal_index']] for e in ev)/n;row[f'distance_{tag}_m']=float(np.mean(dist));row[f'p90_distance_{tag}_m']=float(np.quantile(dist,.9))
    if f in (.05,.10):co=components(mask,d.cell_areas,d.z_edges);_,long,j=longest_vertical(mask,d.z_edges);row.update({f'{k}_{tag}':v for k,v in co.items()});row[f'longest_vertical_m_{tag}']=long;row[f'longest_probability_mass_{tag}']=float(p[:,j][mask[:,j]].sum())
   rows.append(row)
 return rows
def supplemental(ctx,daily,pairs):
 # 共同P范围：严格复用旧缓存，不重推旧模型。
 ref=[];refpairs=[]
 for v in VIEWS:
  d=ctx['A',v][0]
  for s in SEEDS:
   z=np.load(ROOT/f'results/vertical_mining_ablation_v1/predictions_{v}_P_seed{s}.npz');days=[str(x) for x in z['days']];ids=[list(d.days).index(x) for x in days];ref+=metric_rows(d,ids,z['probabilities'],'P',s,'evaluation_common_P')
   for m in METHODS:
    q=np.load(OUT/f'predictions_evaluation_{m}_{v}_seed{s}.npz');pos={str(x):i for i,x in enumerate(q['days'])};pred=np.asarray([q['probabilities'][pos[x]] for x in days]);ref+=metric_rows(d,ids,pred,m,s,'evaluation_common_P')
 write(OUT/'reference_common_daily.csv',ref)
 for v in VIEWS:
  for s in SEEDS:
   for sub in ('C','D','CD'):
    rr={(r['method'],r['date']):r for r in ref if r['view']==v and r['seed']==s and r['subset']==sub};dates=sorted({k[1] for k in rr});
    for m in METHODS:
     for metric in ('nll','coverage_0p05','z_w1_center_m'):
      num=sum(rr[m,x]['events']*rr[m,x][metric] for x in dates);den=sum(rr[m,x]['events'] for x in dates);num0=sum(rr['P',x]['events']*rr['P',x][metric] for x in dates);refpairs.append({'view':v,'seed':s,'subset':sub,'comparison':f'{m}-P','metric':metric,'difference':num/den-num0/den,'events':den})
 write(OUT/'reference_common_paired.csv',refpairs)
 # 每月事件加权B-A及固定月份配对bootstrap。
 monthly=[];base=[r for r in daily if r['split']=='evaluation' and r['subset']=='CD']
 for v in VIEWS:
  for s in SEEDS:
   months=sorted({r['date'][:7] for r in base if r['view']==v and r['seed']==s})
   for month in months:
    q={(r['method'],r['date']):r for r in base if r['view']==v and r['seed']==s and r['date'].startswith(month)};ds=sorted({k[1] for k in q});row={'view':v,'seed':s,'month':month,'events':sum(q['A',x]['events'] for x in ds)}
    for metric in ('nll','coverage_0p05','z_w1_center_m'):
     row[f'B_minus_A_{metric}']=sum(q['B',x]['events']*(q['B',x][metric]-q['A',x][metric]) for x in ds)/row['events']
    monthly.append(row)
 write(OUT/'monthly_paired.csv',monthly);rng=np.random.default_rng(20261115);boot=[]
 for v in VIEWS:
  q=[]
  for mo in sorted({r['month'] for r in monthly if r['view']==v}):
   z=[r for r in monthly if r['view']==v and r['month']==mo];q.append({'month':mo,'events':sum(r['events'] for r in z),**{m:sum(r['events']*r[m] for r in z)/sum(r['events'] for r in z) for m in ('B_minus_A_nll','B_minus_A_coverage_0p05','B_minus_A_z_w1_center_m')}})
  for metric in ('B_minus_A_nll','B_minus_A_coverage_0p05','B_minus_A_z_w1_center_m'):
   vals=[]
   for _ in range(2000):
    take=rng.choice(q,len(q),replace=True);vals.append(sum(r['events']*r[metric] for r in take)/sum(r['events'] for r in take))
   boot.append({'view':v,'metric':metric,'replicates':2000,'seed':20261115,'mean':float(np.mean(vals)),'q025':float(np.quantile(vals,.025)),'q975':float(np.quantile(vals,.975)),'note':'conditional month-paired interval; seeds are not independent events'})
 write(OUT/'monthly_bootstrap.csv',boot)
 # 逐事件5/10%救回、损失与共同漏点。
 rescue=[]
 for v in VIEWS:
  d=ctx['A',v][0]
  for s in SEEDS:
   qa=np.load(OUT/f'predictions_evaluation_A_{v}_seed{s}.npz');qb=np.load(OUT/f'predictions_evaluation_B_{v}_seed{s}.npz')
   for day,pa,pb in zip(qa['days'],qa['probabilities'],qb['probabilities']):
    i=list(d.days).index(str(day));ev=[e for e in d.events[i] if e['level_index']>=2]
    for f in (.05,.10):
     ma,_=hard_area_prefix(pa,d.cell_areas,f);mb,_=hard_area_prefix(pb,d.cell_areas,f);ha=np.array([ma[e['z_index'],e['horizontal_index']] for e in ev],bool);hb=np.array([mb[e['z_index'],e['horizontal_index']] for e in ev],bool);rescue.append({'view':v,'seed':s,'date':day,'budget':f,'events':len(ev),'rescued_B':int((~ha&hb).sum()),'lost_B':int((ha&~hb).sum()),'common_miss':int((~ha&~hb).sum()),'common_hit':int((ha&hb).sum())})
 write(OUT/'rescue_loss_common_miss.csv',rescue)
 # 完整物理面积覆盖曲线（1%步长），保持密度稳定排序和前缀不超预算。
 curves=[]
 for m,v,s in RUNS:
  d=ctx[m,v][0];q=np.load(OUT/f'predictions_evaluation_{m}_{v}_seed{s}.npz')
  for day,p in zip(q['days'],q['probabilities']):
   i=list(d.days).index(str(day));ev=[e for e in d.events[i] if e['level_index']>=2]
   if not ev:continue
   for pct in range(1,101):
    mask,meta=hard_area_prefix(p,d.cell_areas,pct/100);curves.append({'method':m,'view':v,'seed':s,'date':day,'area_fraction':pct/100,'events':len(ev),'hits':sum(mask[e['z_index'],e['horizontal_index']] for e in ev),'selected_area_m2':meta['selected_area_m2']})
 write(OUT/'coverage_curve.csv',curves)
 # 事件身份、来源和案例逐日实际数值说明。
 d=ctx['A','XZ'][0];evrows=[{'date':d.days[i],**{k:e[k] for k in ('event_id','source_row','level','x_m','y_m','z_m')}} for i in valid_days(d,'evaluation') for e in d.events[i] if e['level_index']>=2];write(OUT/'event_manifest.csv',evrows)
 cr=list(csv.DictReader((OUT/'case_metrics.csv').open(encoding='utf-8-sig')));text='# 固定日期逐日数值\n\n每行按视图、日期、seed给出P/A/B在5%与10%面积预算的命中数；完整记录见case_metrics.csv。\n\n'
 for v in VIEWS:
  for day in DATES:
   text+=f'## {day} {v}\n'
   for s in SEEDS:text+='- seed%d: %s\n'%(s,'；'.join(f"{m} {int(float(f)*100)}%={next(r for r in cr if r['date']==day and r['view']==v and int(r['seed'])==s and r['method']==m and float(r['budget'])==f)['hits']}/{next(r for r in cr if r['date']==day and r['view']==v and int(r['seed'])==s and r['method']==m and float(r['budget'])==f)['events']}" for m in ('P','A','B') for f in (.05,.10)))
 (OUT/'case_analysis_中文.md').write_text(text,encoding='utf8')
 src=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'stratified_count_reconstruction/profile_excerpt.csv',ROOT/'src/vertical_height_encoding.py',ROOT/'scripts/run_vertical_height_encoding.py'];dump(OUT/'sources.json',{str(p.relative_to(ROOT)):sha256(p) for p in src})
def finalize(ctx):
 daily=[];runs=[];cache={};splits=('validation','evaluation')
 for m,v,s in RUNS:
  for sp in splits:
   ids,p,cp=predict(ctx[m,v],m,v,s,sp);daily+=metric_rows(ctx[m,v][0],ids,p,m,s,sp);np.savez_compressed(OUT/f'predictions_{sp}_{m}_{v}_seed{s}.npz',day_indices=ids,days=np.array([ctx[m,v][0].days[i] for i in ids]),probabilities=p)
   if sp=='evaluation':cache[m,v,s]=(ids,p)
  last=torch.load(CK/f'{m}_{v}_seed{s}_last.pt',map_location='cpu',weights_only=False);runs.append({'method':m,'view':v,'seed':s,'best_epoch':last['best_epoch'],'last_epoch':last['epoch']-1,'optimizer_steps':last['optimizer_steps'],'complete':last['training_complete']})
 write(OUT/'daily_metrics.csv',daily);write(OUT/'training_runs.csv',runs);summary=[]
 metrics=['nll','density_nll','z_w1_center_m','layer_proxy_nll','layer_proxy_top1']+[f'{x}_{str(f).replace(".","p")}{suf}' for f in BUDGETS for x,suf in [('coverage',''),('distance','_m'),('p90_distance','_m')]]
 for key in sorted({(r['split'],r['view'],r['method'],r['seed'],r['subset']) for r in daily}):
  rr=[r for r in daily if (r['split'],r['view'],r['method'],r['seed'],r['subset'])==key];w=np.array([r['events'] for r in rr]);q={'split':key[0],'view':key[1],'method':key[2],'seed':key[3],'subset':key[4],'events':int(w.sum())}
  for x in metrics:q[x]=float(np.average([r[x] for r in rr],weights=w))
  summary.append(q)
 write(OUT/'summary_metrics.csv',summary);pairs=[]
 for v in VIEWS:
  for s in SEEDS:
   for sp in splits:
    for sub in ('C','D','CD'):
     a=next(r for r in summary if (r['split'],r['view'],r['method'],r['seed'],r['subset'])==(sp,v,'A',s,sub));bb=next(r for r in summary if (r['split'],r['view'],r['method'],r['seed'],r['subset'])==(sp,v,'B',s,sub));pairs.append({'split':sp,'view':v,'seed':s,'subset':sub,**{f'B_minus_A_{x}':bb[x]-a[x] for x in metrics}})
 write(OUT/'paired_metrics.csv',pairs);FIG.mkdir(exist_ok=True);CASE.mkdir(exist_ok=True)
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for a,v in zip(ax,VIEWS):q=[r for r in pairs if r['split']=='evaluation' and r['view']==v and r['subset']=='CD'];a.bar(np.arange(3)-.2,[r['B_minus_A_nll'] for r in q],.4,label='NLL');a.bar(np.arange(3)+.2,[r['B_minus_A_coverage_0p05'] for r in q],.4,label='5% coverage');a.axhline(0,color='k',lw=.5);a.set(xticks=range(3),xticklabels=SEEDS,title=v);a.legend()
 fig.tight_layout();fig.savefig(FIG/'paired_B_minus_A.png',dpi=190);fig.savefig(FIG/'paired_B_minus_A.pdf');plt.close(fig)
 # fixed-date P/A/B pages; A/B infer four fixed dates, old P cache reused.
 case_rows=[]
 for v in VIEWS:
  d=ctx['A',v][0];area=d.cell_areas;zc=(d.z_edges[:-1]+d.z_edges[1:])/2;layers=load_borehole170_layers()
  for day in DATES:
   i=list(d.days).index(day);ev=[e for e in d.events[i] if e['level_index']>=2];pred={}
   for s in SEEDS:
    old=np.load(ROOT/f'results/vertical_mining_ablation_v1/conditioned_case_review/predictions_{v}_P_seed{s}.npz');pred['P',s]=old['probabilities'][list(old['days']).index(day)]
    for m in METHODS:pred[m,s]=predict(ctx[m,v],m,v,s,days=[day])[1][0]
   vmax=max(float(np.quantile(x/area,.997)) for x in pred.values())
   for s in SEEDS:
    fig,axs=plt.subplots(2,3,figsize=(14,8),sharey=True)
    for col,m in enumerate(('P','A','B')):
     p=pred[m,s];im=axs[0,col].pcolormesh(d.horizontal_edges,d.z_edges,p/area,shading='flat',cmap='magma',vmin=0,vmax=vmax)
     for L in layers:axs[0,col].axhline(L['bottom_z_m'],color='#8fd180',lw=.3)
     for e in ev:axs[0,col].scatter(e['horizontal_m'],e['z_m'],marker='o' if e['level']=='C' else '*',facecolors='none' if e['level']=='C' else 'cyan',edgecolors='cyan')
     for f,c in ((.05,'w'),(.10,'cyan')):mask,_=hard_area_prefix(p,area,f);axs[0,col].contour((d.horizontal_edges[:-1]+d.horizontal_edges[1:])/2,zc,mask,levels=[.5],colors=c,linewidths=.6);case_rows.append({'date':day,'view':v,'seed':s,'method':m,'budget':f,'events':len(ev),'hits':int(sum(mask[e['z_index'],e['horizontal_index']] for e in ev))})
     axs[0,col].set_title(f'{m} seed{s}');fig.colorbar(im,ax=axs[0,col],label='probability / m²');pz=p.sum(1);axs[1,col].plot(pz/np.diff(d.z_edges),zc,label='density');axs[1,col].plot(np.cumsum(pz),zc,label='CDF');axs[1,col].scatter(np.zeros(len(ev)),[e['z_m'] for e in ev],s=12);axs[1,col].legend(fontsize=7)
    fig.suptitle(f'{v} {day}; B uses 170-borehole scenario; A/P layer lines are overlay only; Z datum pending');fig.tight_layout();fig.savefig(CASE/f'{day}_{v}_seed{s}.png',dpi=170);fig.savefig(CASE/f'{day}_{v}_seed{s}.pdf');plt.close(fig)
 write(OUT/'case_metrics.csv',case_rows);write(OUT/'figure_index.csv',[{'file':str(p.relative_to(OUT)),'kind':'case' if CASE in p.parents else 'summary'} for p in sorted(OUT.rglob('*.png'))])
 supplemental(ctx,daily,pairs)
 mean={v:{x:float(np.mean([r[x] for r in pairs if r['split']=='evaluation' and r['view']==v and r['subset']=='CD'])) for x in ('B_minus_A_nll','B_minus_A_coverage_0p05','B_minus_A_z_w1_center_m')} for v in VIEWS};text='# 普通高度与170孔层序表示公平对照阶段总结\n\n本轮完成A/B×XZ/YZ×3seed共12次正式训练。A与B均为16通道、10001参数、相同初态与训练协议；唯一变化是15段边界。B是170号单孔层序的Z确定性重编码，不是新增观测或全域三维地质。\n\n'
 for v in VIEWS:text+=f"- {v}评价CD三seed均值B-A：NLL={mean[v]['B_minus_A_nll']:+.6f}，5%事件加权覆盖={mean[v]['B_minus_A_coverage_0p05']:+.4f}，center Z-W1={mean[v]['B_minus_A_z_w1_center_m']:+.3f}m。\n"
 text+='\n逐seed、C/D/CD、验证/评价及辅助预算见CSV；不以最佳seed替代均值。固定日期图逐seed展示P/A/B，不预设B胜出。Z基准仍pending，本结果仅检验170孔条件情景层序边界作为高度表示的价值。完成后停止。\n';(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8')
 dump(OUT/'numeric_checks.json',{'formal_training_runs':12,'all_complete':all(r['complete'] for r in runs),'parameters_each':10001,'daily_rows':len(daily),'paired_rows':len(pairs),'case_rows':len(case_rows),'case_png':len(list(CASE.glob('*.png'))),'protected_unchanged':protected()==json.loads((OUT/'protected_before.json').read_text(encoding='utf8')),'paired_mean':mean});dump(OUT/'completion.json',{'status':'completed_and_stopped','formal_training_runs':12,'runs':runs,'paired_mean':mean,'case_pages':len(list(CASE.glob('*.png'))),'z_datum':'pending','geology_claim':'conditional_170_borehole_encoding_only'})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 if not (OUT/'protected_before.json').exists():dump(OUT/'protected_before.json',protected())
 ctx=setup();preflight(ctx)
 if a.preflight:print('{"status":"preflight_passed","training_runs_started":0}');return
 if not a.finalize_only:
  for m,v,s in RUNS:train(m,v,s,ctx[m,v])
 finalize(ctx);print(json.dumps({'status':'completed_and_stopped','output':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()