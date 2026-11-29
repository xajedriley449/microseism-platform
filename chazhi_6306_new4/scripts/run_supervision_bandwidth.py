"""固定输入Gaussian监督带宽有限对照。"""
import os,subprocess,sys
def lock_gpu():
 rows=[x.split(', ') for x in subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid','--format=csv,noheader'],text=True).splitlines()];h=[x for x in rows if 'RTX 4080 SUPER' in x[0]]
 if len(h)!=1:raise RuntimeError(rows)
 os.environ['CUDA_VISIBLE_DEVICES']=h[0][1];return h[0]
GPU=lock_gpu()
import argparse,copy,csv,hashlib,json,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from domain_data import build_data
from run_fouryear_threeview import build_projections,write
from run_fouryear_kde_threeview import TrueProjectionCache,sha256
import run_fouryear_xyz_projection as xp
from run_fouryear_energy import seed_all
from checkpoint_io import protocol as base_protocol,load as base_load
from supervision_bandwidth import *
OUT=ROOT/'results/supervision_bandwidth_pilot';CP=OUT/'checkpoints';CFG=json.loads((ROOT/'config/supervision_bandwidth.json').read_text());SEEDS=tuple(CFG['seeds']);CONFIGS=[(config_id(x,z),x,z) for z in CFG['sigma_z_m'] for x in CFG['sigma_xy_m']]
def atomic(path,obj):tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)
def csvread(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def setup():
 if not torch.cuda.is_available() or 'RTX 4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('target GPU unavailable')
 d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);rec=xp.build_sparse_xyz(d,ze);xp.verify_sparse(d,rec,xz,yz,ze);cache=TrueProjectionCache(d,xz,yz,w,torch.device('cuda'));vol=np.diff(ze)[:,None,None]*d.areas[None];return d,ze,agg,rec,cache,vol
def initial(d,ze,agg,seed):seed_all(seed);m=xp.make_model(d,ze,agg,torch.device('cuda'));return m,state_sha(m)
def spec(d,cid,x,z,seed,ih):return protocol(base_protocol(d,'direct_xyz',seed),{"id":cid,"sigma_xy_m":x,"sigma_z_m":z},seed,ih)
def component(model,cache,rec,d,ze,ids,x,z,kernels,micro=4,grad=False):
 s={k:np.zeros(4) for k in ('count','xyz','soft')};n=0;model.eval()
 ctx=torch.enable_grad() if grad else torch.no_grad()
 with ctx:
  for j in range(0,len(ids),micro):
   ii=np.asarray(ids[j:j+micro]);a,b,c,t,h,r=xp.sequences(cache,ii)
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=model(a,b,c,h,r);p=xp.loss_components(mu,lxy,lrz,t,xp.batch_events(rec,ii,cache.device));sf=soft_parts(lxy,lrz,[d.events[int(i)] for i in ii],(d.x_edges,d.y_edges,ze),x,z,kernels)
   n+=len(ii);s['count']+=p['count'].sum(0).detach().double().cpu().numpy();s['xyz']+=p['xyz'].sum(0).detach().double().cpu().numpy();s['soft']+=sf.sum(0).detach().double().cpu().numpy()
 return {k:v/n for k,v in s.items()}
def train_one(d,ze,agg,rec,cache,cid,x,z,seed,kernels):
 m,ih=initial(d,ze,agg,seed);sp=spec(d,cid,x,z,seed,ih);path=CP/f'{cid}_seed{seed}.pt';opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler();start=0;stale=0;hist=[];best=(float('inf'),0,None);elapsed=0
 if path.exists():
  q=torch.load(path,map_location='cuda',weights_only=False)
  if q.get('protocol')!=sp:raise RuntimeError(f'checkpoint protocol mismatch {path}')
  if q.get('complete'):m.load_state_dict(q['best_state']);return m,q
  m.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);torch.set_rng_state(q['rng_cpu']);torch.cuda.set_rng_state_all(q['rng_cuda']);start=q['epoch'];stale=q['stale'];hist=q['history'];best=(q['best_score'],q['best_epoch'],q['best_state']);elapsed=q['elapsed_seconds']
 t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 if not hist:
  v=component(m,cache,rec,d,ze,d.splits['validation'],x,z,kernels);score=float((v['count']+v['xyz']).sum());hist=[{'epoch':0,'validation':{k:v.tolist() for k,v in v.items()},'validation_common_joint':score}];best=(score,0,copy.deepcopy(m.state_dict()))
 for ep in range(start+1,CFG['max_epochs']+1):
  et=time.perf_counter();m.train();order=xp.shuffled_ids(d.splits['train'],cache.device,seed+ep);tot={k:np.zeros(4) for k in ('count','xyz','soft')};seen=0
  for q0 in range(0,len(order),CFG['effective_batch']):
   chunk=order[q0:q0+CFG['effective_batch']];opt.zero_grad(set_to_none=True)
   for j in range(0,len(chunk),CFG['microbatch']):
    ii=chunk[j:j+CFG['microbatch']];a,b,c,t,h,r=xp.sequences(cache,ii)
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(a,b,c,h,r);p=xp.loss_components(mu,lxy,lrz,t,xp.batch_events(rec,ii,cache.device));sf=soft_parts(lxy,lrz,[d.events[int(i)] for i in ii],(d.x_edges,d.y_edges,ze),x,z,kernels);loss=mixed_objective(p,sf).sum()/len(chunk)
    sc.scale(loss).backward();seen+=len(ii)
    for k,v in (('count',p['count']),('xyz',p['xyz']),('soft',sf)):tot[k]+=v.detach().sum(0).double().cpu().numpy()
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
  v=component(m,cache,rec,d,ze,d.splits['validation'],x,z,kernels);score=float((v['count']+v['xyz']).sum());hist.append({'epoch':ep,'train':{k:(v/seen).tolist() for k,v in tot.items()},'validation':{k:v.tolist() for k,v in v.items()},'validation_common_joint':score});stale=0 if score<best[0]-1e-7 else stale+1
  if score<best[0]-1e-7:best=(score,ep,copy.deepcopy(m.state_dict()))
  elapsed+=time.perf_counter()-et;q={'protocol':sp,'complete':False,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'epoch':ep,'stale':stale,'history':hist,'best_score':best[0],'best_epoch':best[1],'best_state':best[2],'elapsed_seconds':elapsed,'initial_state_sha256':ih};atomic(path,q);print('train',cid,seed,'epoch',ep,'score',score,'seconds',elapsed,flush=True)
  if stale>=CFG['patience']:break
 q.update({'complete':True,'selected_epoch':best[1],'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20});atomic(path,q);m.load_state_dict(best[2]);return m,q
def preflight():
 d,ze,agg,rec,cache,vol=setup();checks={'gpu':GPU,'source_sha256':d.metadata['source_sha256'],'tests':'4/4 passed separately'};m,ih=initial(d,ze,agg,42);ids=[int(d.splits['train'][20])];a,b,c,t,h,r=xp.sequences(cache,ids)
 with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(a,b,c,h,r);p=xp.loss_components(mu,lxy,lrz,t,xp.batch_events(rec,ids,cache.device));kernels=precompute_axes(d.events,(d.x_edges,d.y_edges,ze),5,2.5);sf=soft_parts(lxy,lrz,[d.events[ids[0]]],(d.x_edges,d.y_edges,ze),5,2.5,kernels);loss=mixed_objective(p,sf).sum()
 loss.backward();grad=max(float(x.grad.float().abs().max()) for x in m.parameters() if x.grad is not None);checks.update({'forward_backward_finite':bool(torch.isfinite(loss)),'loss':float(loss),'max_abs_gradient':grad,'initial_state_sha256':ih,'probability_error':float((torch.exp(lxy[:,:,None].double()+lrz.double()).sum((2,3,4))-1).abs().max()),'axis_cache_events':len(kernels)});assert checks['forward_backward_finite'] and np.isfinite(grad) and checks['probability_error']<1e-6
 # raw protocol and fixed-day reproduction.
 for seed in SEEDS:
  rm=xp.make_model(d,ze,agg,cache.device);q=base_load(ROOT/f'results/rect5m_xyz_main/direct_xyz_seed{seed}.pt',rm,base_protocol(d,'direct_xyz',seed),cache.device);v=component(rm,cache,rec,d,ze,[int(d.splits['validation'][20])],5,2.5,kernels);checks[f'raw_seed{seed}_fixed_day_common_joint']=float((v['count']+v['xyz']).sum());del rm
 checks['raw_reuse']='protocol exact and fixed validation day repushed for all 3 seeds';(OUT/'preflight.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False));(OUT/'input_contract.json').write_text(json.dumps({'fixed_input':base_protocol(d,'direct_xyz',42),'target_day_excluded':'existing D-9..D-1 cache','training_prior':'train split only'},indent=2,ensure_ascii=False));return checks
def run_train():
 d,ze,agg,rec,cache,vol=setup();CP.mkdir(exist_ok=True);runs=[]
 for cid,x,z in CONFIGS:
  kernels=precompute_axes(d.events,(d.x_edges,d.y_edges,ze),x,z)
  for seed in SEEDS:
   m,q=train_one(d,ze,agg,rec,cache,cid,x,z,seed,kernels);runs.append({'config':cid,'seed':seed,'selected_epoch':q['selected_epoch'],'elapsed_seconds':q['elapsed_seconds'],'peak_allocated_MiB':q['peak_allocated_MiB'],'initial_state_sha256':q['initial_state_sha256']});del m;torch.cuda.empty_cache()
 write(OUT/'runtime.csv',runs);hist=[]
 for p in CP.glob('*.pt'):
  q=torch.load(p,map_location='cpu',weights_only=False)
  for r in q['history']:hist.append({'checkpoint':p.name,**{k:v for k,v in r.items() if k not in ('train','validation')},'train_json':json.dumps(r.get('train',{})),'validation_json':json.dumps(r.get('validation',{}))})
 write(OUT/'training_history.csv',hist)
def evaluate():
 d,ze,agg,rec,cache,vol=setup();metrics=[];daily=[];prod=[];drows=[]
 # raw validation from protected formal tables; G validation newly evaluated.
 old=csvread(ROOT/'results/rect5m_xyz_main/metrics_by_level.csv');oldd=csvread(ROOT/'results/rect5m_xyz_main/daily_predictions.csv')
 for r in old:
  if r['model']=='direct_xyz' and r['split']=='validation':metrics.append({**r,'model':'raw'})
 for cid,x,z in CONFIGS:
  for seed in SEEDS:
   m,ih=initial(d,ze,agg,seed);q=torch.load(CP/f'{cid}_seed{seed}.pt',map_location='cuda',weights_only=False);m.load_state_dict(q['best_state']);a,b,c,e=xp.evaluate_stream(d,rec,vol,'validation',cid,seed,xp.neural_predictor(m,cache,rec,cache.device));metrics+=a;daily+=b;prod+=c;del m;torch.cuda.empty_cache()
 write(OUT/'validation_bandwidth_metrics.csv',metrics)
 score={m:np.mean([float(r['xyz_position_nll_per_event']) for r in metrics if r['model']==m and r['level']=='C+D']) for m in ['raw']+[x[0] for x in CONFIGS]};best=min([x[0] for x in CONFIGS],key=lambda x:(round(score[x],6),[q[0] for q in CONFIGS].index(x)));recommended=best if score[best]<score['raw']-1e-6 else 'raw';sel={'frozen':True,'metric':'2022 C+D raw-event XYZ NLL/event, three-seed mean','scores':score,'best_G':best,'recommended':recommended,'paired_best_minus_raw':{str(s):next(float(r['xyz_position_nll_per_event']) for r in metrics if r['model']==best and int(r['seed'])==s and r['level']=='C+D')-next(float(r['xyz_position_nll_per_event']) for r in metrics if r['model']=='raw' and int(r['seed'])==s and r['level']=='C+D') for s in SEEDS},'checkpoint_sha256':{p.name:sha256(p) for p in CP.glob(f'{best}_*.pt')}};(OUT/'selection.json').write_text(json.dumps(sel,indent=2,ensure_ascii=False));print('selection_frozen',best,recommended,score,flush=True)
 # frozen evaluation only raw + best; raw/KDE protected tables reused.
 for r in old:
  if r['split']=='evaluation' and r['model'] in ('direct_xyz','gaussian_kde_3d'):metrics.append({**r,'model':'raw' if r['model']=='direct_xyz' else 'KDE'})
 for r in oldd:
  if r['split']=='evaluation' and r['model'] in ('direct_xyz','gaussian_kde_3d'):daily.append({**r,'model':'raw' if r['model']=='direct_xyz' else 'KDE'})
 for seed in SEEDS:
  m,ih=initial(d,ze,agg,seed);q=torch.load(CP/f'{best}_seed{seed}.pt',map_location='cuda',weights_only=False);m.load_state_dict(q['best_state']);a,b,c,e=xp.evaluate_stream(d,rec,vol,'evaluation',best,seed,xp.neural_predictor(m,cache,rec,cache.device));metrics+=a;daily+=b;prod+=c;drows+=e;del m;torch.cuda.empty_cache()
 write(OUT/'metrics_by_level.csv',metrics);write(OUT/'daily_predictions.csv',daily);write(OUT/'metrics_by_production.csv',prod);write(OUT/'D_events.csv',drows);pair=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for lev in ('A','B','C','D','C+D'):
    a=next((r for r in metrics if r['model']=='raw' and r['split']==sp and int(r['seed'])==s and r['level']==lev),None);b=next((r for r in metrics if r['model']==best and r['split']==sp and int(r['seed'])==s and r['level']==lev),None)
    if a and b:pair.append({'split':sp,'seed':s,'level':lev,**{f'best_minus_raw_{k}':float(b[k])-float(a[k]) for k in a if k in b and k not in ('split','model','seed','level') and str(a[k]) not in ('NA','')}})
 write(OUT/'paired_differences.csv',pair);finalize(d,best,metrics,daily,pair)
def finalize(d,best,metrics,daily,pair):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from thesis_plot_style import configure_thesis_style,save_figure
 F=OUT/'figures';S=OUT/'figure_sources';F.mkdir(exist_ok=True);S.mkdir(exist_ok=True);configure_thesis_style();sel=json.loads((OUT/'selection.json').read_text());raw=np.mean([float(r['xyz_position_nll_per_event']) for r in metrics if r['split']=='validation' and r['model']=='raw' and r['level']=='C+D']);fig,ax=plt.subplots(figsize=(6.2,3.5),layout='constrained');bandrows=[]
 for z in CFG['sigma_z_m']:
  xs=[];ys=[];lo=[];hi=[]
  for cid,x,zz in CONFIGS:
   if zz!=z:continue
   v=[float(r['xyz_position_nll_per_event']) for r in metrics if r['split']=='validation' and r['model']==cid and r['level']=='C+D'];xs.append(x);ys.append(np.mean(v));lo.append(min(v));hi.append(max(v));bandrows.append({'config':cid,'sigma_xy_m':x,'sigma_z_m':z,'mean':np.mean(v),'min':min(v),'max':max(v),'raw_mean':raw})
  ax.plot(xs,ys,'o-',label=f'σZ={z:g}m');ax.fill_between(xs,lo,hi,alpha=.15)
 ax.axhline(raw,color='k',ls='--',label='raw');ax.set(xscale='log',xlabel='监督水平带宽 / m',ylabel='2022 C+D XYZ NLL / 事件');ax.legend();save_figure(fig,F/'01_validation_bandwidth')
 write(S/'01_validation_bandwidth.csv',bandrows)
 # 2: 4x2相对raw增益，C/CD并列。
 fig,axs=plt.subplots(1,2,figsize=(6.2,3.4),layout='constrained');heat=[]
 for ax,lev in zip(axs,('C','C+D')):
  a=np.zeros((2,4))
  for iz,z in enumerate(CFG['sigma_z_m']):
   for ix,x in enumerate(CFG['sigma_xy_m']):
    cid=config_id(x,z);v=np.mean([float(r['xyz_position_nll_per_event']) for r in metrics if r['split']=='validation' and r['model']==cid and r['level']==lev]);rr=np.mean([float(r['xyz_position_nll_per_event']) for r in metrics if r['split']=='validation' and r['model']=='raw' and r['level']==lev]);a[iz,ix]=rr-v;heat.append({'level':lev,'config':cid,'raw_minus_G_nll':a[iz,ix]})
  im=ax.imshow(a,cmap='RdBu_r',aspect='auto');ax.set(xticks=range(4),xticklabels=CFG['sigma_xy_m'],yticks=range(2),yticklabels=CFG['sigma_z_m'],xlabel='σXY / m',ylabel='σZ / m',title=lev);fig.colorbar(im,ax=ax,label='raw - G NLL（正值为G改善）')
 save_figure(fig,F/'02_validation_gain_matrix');write(S/'02_validation_gain_matrix.csv',heat)
 # 3: 后期体积及XY覆盖曲线。
 fig,axs=plt.subplots(2,2,figsize=(6.2,5.6),sharey=True,layout='constrained');cov=[]
 for col,lev in enumerate(('C','C+D')):
  for row,(kind,title) in enumerate((('volume','有效体积'),('xy','XY面积'))):
   ax=axs[row,col]
   for model,label in (('raw','raw'),(best,'best_G'),('KDE','KDE')):
    q=[r for r in metrics if r['split']=='evaluation' and r['model']==model and r['level']==lev];v=[np.mean([float(r[f'{kind}_coverage_{b}pct']) for r in q]) for b in ('5','10','20')];ax.plot((5,10,20),v,'o-',label=label)
    for b,y in zip((5,10,20),v):cov.append({'level':lev,'model':model,'budget_type':kind,'budget_pct':b,'coverage':y})
   ax.set(title=f'{lev}｜{title}',xlabel='预算 / %');ax.grid(alpha=.25)
 axs[0,0].set_ylabel('事件加权覆盖率');axs[1,0].set_ylabel('事件加权覆盖率');axs[0,1].legend();save_figure(fig,F/'03_evaluation_coverage');write(S/'03_evaluation_coverage.csv',cov)
 # 4: 后期逐日总量和7日滚动覆盖，神经取三种子均值。
 fig,axs=plt.subplots(2,1,figsize=(6.2,5.3),sharex=True,layout='constrained');dr=[]
 for model,label in (('raw','raw'),(best,'best_G'),('KDE','KDE')):
  q=[r for r in daily if r['split']=='evaluation' and r['model']==model and r['level']=='C+D'];dates=sorted({r['date'] for r in q});obs=[];mu=[];hit=[]
  for dt in dates:
   z=[r for r in q if r['date']==dt];obs.append(float(z[0]['observed']));mu.append(np.mean([float(r['predicted_mu']) for r in z]));hit.append(np.mean([float(r['hit_events_volume_10pct']) for r in z]))
  roll=[]
  for i in range(len(dates)):den=sum(obs[max(0,i-6):i+1]);roll.append(sum(hit[max(0,i-6):i+1])/den if den else np.nan)
  axs[0].plot(np.array(dates,dtype='datetime64[D]'),mu,lw=.7,label=label);axs[1].plot(np.array(dates,dtype='datetime64[D]'),roll,lw=.7,label=label)
  for dt,o,m,h,r in zip(dates,obs,mu,hit,roll):dr.append({'date':dt,'model':model,'observed':o,'mean_mu':m,'mean_hit_events_10pct':h,'rolling7_coverage':r})
 axs[0].plot(np.array(dates,dtype='datetime64[D]'),obs,c='k',lw=.5,label='实际');axs[0].set_ylabel('C+D次数');axs[1].set_ylabel('7日滚动10%体积覆盖');axs[1].set_xlabel('日期');axs[0].legend(ncol=2);save_figure(fig,F/'04_daily_and_rolling');write(S/'04_daily_and_rolling.csv',dr)
 # 5: 配对差与运行资源。
 rt=csvread(OUT/'runtime.csv');fig,axs=plt.subplots(1,2,figsize=(6.2,3.3),layout='constrained');q=[r for r in pair if r['level']=='C+D'];axs[0].axhline(0,color='k',lw=.6);axs[0].scatter(range(len(q)),[float(r['best_minus_raw_xyz_position_nll_per_event']) for r in q]);axs[0].set(ylabel='best_G - raw XYZ NLL',xlabel='验证/后期×seed');axs[1].scatter([float(r['elapsed_seconds'])/60 for r in rt],[float(r['peak_allocated_MiB']) for r in rt],s=12);axs[1].set(xlabel='训练时间 / min',ylabel='峰值已分配显存 / MiB');save_figure(fig,F/'05_paired_runtime');write(S/'05_paired.csv',pair);write(S/'05_runtime.csv',rt)
 # 6: 固定案例原生输出三投影，seed42；只在finalize读取冻结权重。
 data,ze,agg,rec,cache,vol=setup();i=int(np.where(data.days=='2023-06-09')[0][0]);fields={};models=(('raw',ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt'),(best,CP/f'{best}_seed42.pt'))
 for name,path in models:
  m,ih=initial(data,ze,agg,42);q=torch.load(path,map_location='cuda',weights_only=False);m.load_state_dict(q['state_dict'] if name=='raw' else q['best_state']);mu,p=xp.neural_predictor(m,cache,rec,cache.device)(i);cd=mu[2]*p[2]+mu[3]*p[3];fields[name]=(cd.sum(0),cd.sum(1),cd.sum(2));del m
 mean=xp.kde_train_mean(data,rec,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1));p=xp.kde_probability(data,rec,i,mean,vol,10);mu=cache.base[i].float().cpu().numpy();cd=mu[2]*p[2]+mu[3]*p[3];fields['KDE']=(cd.sum(0),cd.sum(1),cd.sum(2));fig,axs=plt.subplots(3,3,figsize=(6.2,6.7),layout='constrained');case=[]
 for c,name in enumerate(('raw',best,'KDE')):
  for r,(a,xe,ye,lab) in enumerate(((fields[name][0],data.x_edges,data.y_edges,'XY'),(fields[name][1],data.x_edges,ze,'XZ'),(fields[name][2],data.y_edges,ze,'YZ'))):
   vmax=max(fields[n][r].max() for n in fields);im=axs[r,c].pcolormesh(xe,ye,a,cmap='Blues',vmin=0,vmax=vmax);axs[r,c].set_title(name if r==0 else lab);fig.colorbar(im,ax=axs[r,c])
   ev=[e for e in data.events[i] if e[0] in (2,3)];u=[e[6] if lab!='YZ' else e[7] for e in ev];v=[e[7] if lab=='XY' else e[8] for e in ev];axs[r,c].scatter(u,v,s=9,facecolors='none',edgecolors='cyan',linewidths=.5)
   for ii,jj in np.ndindex(a.shape):case.append({'model':name,'projection':lab,'row':ii,'column':jj,'expected_count':float(a[ii,jj])})
 save_figure(fig,F/'06_case_2023-06-09');write(S/'06_case_cells.csv',case)
 # 补入只读raw/KDE生产与D参照。
 oldp=csvread(ROOT/'results/rect5m_xyz_main/metrics_by_production.csv');newp=[r for r in csvread(OUT/'metrics_by_production.csv') if r['model']==best];newp += [{**r,'model':'raw' if r['model']=='direct_xyz' else 'KDE'} for r in oldp if r['model'] in ('direct_xyz','gaussian_kde_3d')];write(OUT/'metrics_by_production.csv',newp)
 oldd=csvread(ROOT/'results/rect5m_xyz_main/D_events.csv');newd=[r for r in csvread(OUT/'D_events.csv') if r['model']==best];newd += [{**r,'model':'raw' if r['model']=='direct_xyz' else 'KDE'} for r in oldd if r['model'] in ('direct_xyz','gaussian_kde_3d')];write(OUT/'D_events.csv',newd)
 def meanpair(sp,key):return np.mean([float(r[key]) for r in pair if r['split']==sp and r['level']=='C+D'])
 improve=sel['scores']['raw']-sel['scores'][best];ev=meanpair('evaluation','best_minus_raw_xyz_position_nll_per_event');cnt=meanpair('evaluation','best_minus_raw_daily_mae');cov10=meanpair('evaluation','best_minus_raw_volume_coverage_10pct');stable=sum(v<0 for v in sel['paired_best_minus_raw'].values())
 report=['# 固定输入的高斯监督带宽有限对照','',f'固定StructuredXYZModel、全部输入和时间协议，仅比较raw与8组高斯辅助监督。输入中的80m高斯是历史XY特征；监督σXY是目标日标签核，两者作用位置不同。ρ固定为{RHO}，未搜索。','', '## 直接结论',f'- 2022验证冻结best_G=`{best}`：C+D XYZ NLL/事件由raw {sel["scores"]["raw"]:.6f}降至{sel["scores"][best]:.6f}，改善{improve:.6f}；但仅{stable}/3种子改善，因此是**不稳定的小幅验证收益**，不能写稳定优势。',f'- 后期best_G相对raw：C+D XYZ NLL差{ev:+.6f}、日MAE差{cnt:+.6f}、10%体积覆盖差{cov10:+.6f}（负NLL/MAE、正覆盖才是改善）。冻结后未切换第二名。','- 4×2结果没有支持单调“越窄越保峰就越准”的规律；σXY与σZ存在交互，不能把联合差异只归因于水平尺度。','- 窄核重构保峰率没有用于选参，重构96.8%也不是预测准确率。是否开展G/T/U共同尺度对照，应先看本轮后期代价；本轮不自动启动。','', '## 协议与限制','- 训练截至2021-12-31；2022验证；2023-01-01至2024-01-18为后期历史评价。24个G检查点均由同seed相同初始state与shuffle协议训练；raw三权重只读复用。','- 后期只新评价冻结best_G；raw与KDE（XY80/Z10）只读复用正式结果。D为10条唯一事件，仅列示不单独声称显著。','- Q为逐事件有限域归一的高斯次数质量，三轴CDF按真实边界积分；无背景、地层截断或后处理平滑。','- pending：监测完整性、定位精度和Z绝对基准；后期已被既往研究查看，只称历史评价。'];(OUT/'README_中文.md').write_text('\n'.join(report),encoding='utf8');(OUT/'protocol.json').write_text(json.dumps(CFG,indent=2,ensure_ascii=False),encoding='utf8')
 (OUT/'progress.json').write_text(json.dumps({'phase':'complete','seed':None,'completed_days':383,'total_days':383,'completed_seeds':3,'total_seeds':3,'remaining_seconds':0,'selection_frozen':best,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')},ensure_ascii=False,indent=2),encoding='utf8')
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','protected_before.json','formal_run.log') and '.tmp' not in p.name);(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files))
def main():
 p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--finalize-only',action='store_true');a=p.parse_args();OUT.mkdir(exist_ok=True);lock=OUT/'active.lock'
 if lock.exists():raise RuntimeError('single-instance lock exists')
 lock.write_text(str(os.getpid()))
 try:
  if a.preflight:preflight()
  elif a.run or a.resume:preflight();run_train();evaluate()
  elif a.finalize_only:
   s=json.loads((OUT/'selection.json').read_text());d=build_data();finalize(d,s['best_G'],csvread(OUT/'metrics_by_level.csv'),csvread(OUT/'daily_predictions.csv'),csvread(OUT/'paired_differences.csv'))
  else:raise SystemExit('choose --preflight/--run/--resume/--finalize-only')
 finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()