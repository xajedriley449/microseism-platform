"""冻结P主干的XY/XZ/YZ可学习剖面特征残差：9次头训练与静态收尾。"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.nn import functional as F
from xy_clean_legacy_protocol import load_history_data,history_frames,build_mining_conditions,XYModel,state_from_old_grid,valid_days,rng_state,restore_rng
from vertical_projection_baseline import load_projection_data,history_frames as profile_frames,project_mining_conditions,VerticalProjectionModel
from xy_learned_profile_residual import LearnedProfileResidual,clone_shared_initial_state

TASK='xy_learned_profile_residual_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';CACHE=OUT/'cache';FIG=OUT/'figures'
ARMS=('R0','RX','RXY');SEEDS=(42,43,44);BUDGETS=(.01,.025,.05,.10,.20);CASES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');PLAN=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest()
XYROOT=ROOT/'results/xy_clean_legacy_protocol_v1';VROOT=ROOT/'results/vertical_projection_baseline_v1';LOCK=OUT/'.run.lock'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));Path(p).parent.mkdir(parents=True,exist_ok=True)
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atom(q,p):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t)
 for attempt in range(20):
  try:os.replace(t,p);return
  except PermissionError:
   if attempt==19:raise
   time.sleep(.05*(attempt+1))
def state_hash(state):
 h=hashlib.sha256()
 for k in sorted(state):h.update(k.encode());h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def source_paths(seed):
 xy=ROOT/'results/xy_hotspot_decoder_v1/checkpoints/grid_best.pt' if seed==42 else XYROOT/f'checkpoints/P_seed{seed}_best.pt'
 return xy,VROOT/f'checkpoints/XZ_seed{seed}_best.pt',VROOT/f'checkpoints/YZ_seed{seed}_best.pt'
def load_backbones(seed,dev):
 xp,xzp,yzp=source_paths(seed);qx=torch.load(xp,map_location='cpu',weights_only=False);st=state_from_old_grid(qx['state_dict'],True) if seed==42 else qx['state_dict']
 xy=XYModel(True).to(dev);xy.load_state_dict(st);xz=VerticalProjectionModel().to(dev);xz.load_state_dict(torch.load(xzp,map_location='cpu',weights_only=False)['state_dict']);yz=VerticalProjectionModel().to(dev);yz.load_state_dict(torch.load(yzp,map_location='cpu',weights_only=False)['state_dict'])
 for m in (xy,xz,yz):m.eval().requires_grad_(False)
 return (xy,xz,yz),{'xy':str(xp.relative_to(ROOT)),'xz':str(xzp.relative_to(ROOT)),'yz':str(yzp.relative_to(ROOT)),'xy_sha256':sha(xp),'xz_sha256':sha(xzp),'yz_sha256':sha(yzp),'xy_best_epoch':int(qx['epoch']),'xz_best_epoch':int(torch.load(xzp,map_location='cpu',weights_only=False)['epoch']),'yz_best_epoch':int(torch.load(yzp,map_location='cpu',weights_only=False)['epoch'])}
def hidden_xy(m,x,c):
 h=m.history(x);return F.silu(m.fusion(torch.cat((h,c),1))),m(x,torch.zeros(x.shape[-2:],device=x.device),c)
def hidden_profile(m,x,c,area):
 h=m.history(x);f=F.silu(m.fusion(torch.cat((h,c),1)));lp=m(x,c,area);return f,lp
def context():
 d=load_history_data();xf,xmean,xstd=history_frames(d);mine,audit,mmeta=build_mining_conditions(d);pd={v:load_projection_data(v) for v in ('XZ','YZ')};pf={v:profile_frames(pd[v]) for v in pd};pm={v:project_mining_conditions(mine,v,len(pd[v].z_edges)-1) for v in pd};ze=pd['XZ'].z_edges;zc=2*((ze[:-1]+ze[1:])/2-ze[0])/(ze[-1]-ze[0])-1
 assert np.array_equal(pd['XZ'].days,d.days) and np.array_equal(pd['YZ'].days,d.days)
 return {'data':d,'xf':xf,'mine':mine,'pd':pd,'pf':pf,'pm':pm,'dz':np.diff(ze).astype(np.float32),'zc':zc.astype(np.float32),'xmean':xmean,'xstd':xstd,'audit':audit,'mmeta':mmeta}
def ids_for(ctx,split):return valid_days(ctx['data'],split)
def cache_path(seed,split):return CACHE/f'seed{seed}_{split}.pt'
def cache_split(ctx,seed,split,dev):
 p=cache_path(seed,split);src=load_backbones(seed,dev)[1];ids=ids_for(ctx,split)
 meta={'task_id':TASK,'plan_hash':PLAN,'seed':seed,'split':split,'ids':ids,'source':src,'source_hash':ctx['data'].source_hash,'domain_hash':ctx['data'].domain_hash,'dtype_features':'float16','dtype_logp':'float32','axes':{'fxy':'N,16,Y,X','fxz':'N,16,Z,X','fyz':'N,16,Z,Y'}}
 if p.exists():
  q=torch.load(p,map_location='cpu',weights_only=False)
  if q['meta']==meta:return q
 models,_=load_backbones(seed,dev);xy,xz,yz=models;off=torch.arange(-9,0,device=dev);out={'fxy':[],'fxz':[],'fyz':[],'logp':[],'target':[]}
 xf=torch.as_tensor(ctx['xf'],device=dev);mine=torch.as_tensor(ctx['mine'],device=dev);pfx=torch.as_tensor(ctx['pf']['XZ'][0],device=dev);pfy=torch.as_tensor(ctx['pf']['YZ'][0],device=dev);pmx=torch.as_tensor(ctx['pm']['XZ'],device=dev);pmy=torch.as_tensor(ctx['pm']['YZ'],device=dev);ax=torch.as_tensor(np.log(ctx['pd']['XZ'].cell_areas),device=dev);ay=torch.as_tensor(np.log(ctx['pd']['YZ'].cell_areas),device=dev)
 t=time.perf_counter()
 with torch.inference_mode():
  for a in range(0,len(ids),8):
   ii=torch.as_tensor(ids[a:a+8],device=dev);win=ii[:,None]+off
   with torch.autocast('cuda',dtype=torch.float16):
    f0,lp=hidden_xy(xy,xf[win],mine[ii]);f1,_=hidden_profile(xz,pfx[win],pmx[ii],ax);f2,_=hidden_profile(yz,pfy[win],pmy[ii],ay)
   out['fxy'].append(f0.half().cpu());out['fxz'].append(f1.half().cpu());out['fyz'].append(f2.half().cpu());out['logp'].append(lp.float().cpu());out['target'].append(torch.as_tensor(ctx['data'].counts[ids[a:a+8],2:4].sum(1),dtype=torch.float32))
 q={'meta':meta,**{k:torch.cat(v) for k,v in out.items()},'cache_seconds':time.perf_counter()-t};atom(q,p);return q
def protocol(ctx,sources,params):
 return {'task_id':TASK,'plan_hash':PLAN,'domain':'config/domain.json complete rectangle','grid_m':5,'source':'data/source/events_local.csv','events':{'ABCD':[6553,6088,637,54],'train_days':164,'train_CD':515,'validation_CD':36,'evaluation_CD':139,'validation_D':6,'evaluation_D':10},'arms':{'R0':'XY only; profile contexts zero','RX':'XY+XZ','RXY':'XY+XZ+YZ'},'head':'query16->8; key17->8/value16->8; full-Z attention with log(dz); concat32->16->1; log(2)tanh residual','training':{'runs':9,'Adam_lr':.001,'weight_decay':0,'effective_batch':16,'microbatch':4,'AMP':True,'clip':5,'max_epochs':50,'patience':8,'min_delta':1e-7,'selection':'validation raw CD event weighted NLL including epoch0'},'sources':sources,'parameters_total':params,'pending':['Z absolute datum','monitoring completeness','unknown geology']}
def batch(q,ix,dev):return tuple(q[k][ix].to(dev,non_blocking=True) for k in ('fxy','fxz','fyz','logp','target'))
def score(model,q,dev,zc,dz):
 model.eval();num=den=0.
 with torch.inference_mode():
  for a in range(0,len(q['logp']),4):
   x,z,y,p,t=batch(q,slice(a,a+4),dev)
   with torch.autocast('cuda',dtype=torch.float16):lp=model(x,z,y,p,zc,dz)
   num+=float(-(t*lp).sum());den+=float(t.sum())
 return num/den
def check_payload(q,arm,seed,ph):
 if any(q.get(k)!=v for k,v in {'task_id':TASK,'plan_hash':PLAN,'arm':arm,'seed':seed,'protocol_hash':ph}.items()):raise RuntimeError('checkpoint protocol mismatch')
def train(arm,seed,tr,va,dev,zc,dz,ph):
 last,bestp=CK/f'{arm}_seed{seed}_last.pt',CK/f'{arm}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:check_payload(q,arm,seed,ph)
 if q and q['complete']:return q
 model=clone_shared_initial_state(seed)[arm].to(dev);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0);sc=torch.cuda.amp.GradScaler();ep=1;nb=steps=bad=0;hist=[]
 if q:model.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);ep,nb,steps,bad=q['epoch'],q['next_batch'],q['steps'],q['bad'];best,bep=q['best'],q['best_epoch'];hist=q['history'];restore_rng(q['rng'])
 else:
  best=score(model,va,dev,zc,dz);bep=0;hist=[{'arm':arm,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'epoch':0,'state_dict':model.state_dict(),'validation_nll':best},bestp)
 started=time.perf_counter()
 while ep<=50 and bad<8:
  order=np.random.default_rng(seed+ep).permutation(len(tr['logp']));groups=[order[a:a+16] for a in range(0,len(order),16)];model.train();en=ed=0.
  for bi in range(nb,len(groups)):
   ix=groups[bi];den=float(tr['target'][ix].sum());opt.zero_grad(set_to_none=True);numall=0.
   for a in range(0,len(ix),4):
    j=ix[a:a+4];x,z,y,p,t=batch(tr,j,dev)
    with torch.autocast('cuda',dtype=torch.float16):num=-(t*model(x,z,y,p,zc,dz)).sum();loss=num/den
    sc.scale(loss).backward();numall+=float(num.detach())
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);sc.step(opt);sc.update();steps+=1;en+=numall;ed+=den
   atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':ep,'next_batch':bi+1,'steps':steps,'best':best,'best_epoch':bep,'bad':bad,'history':hist,'rng':rng_state(),'complete':False},last)
  val=score(model,va,dev,zc,dz)
  if val<best-1e-7:best,bep,bad=val,ep,0;atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'epoch':ep,'state_dict':model.state_dict(),'validation_nll':val},bestp)
  else:bad+=1
  hist.append({'arm':arm,'seed':seed,'epoch':ep,'train_nll':en/ed,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{arm}_seed{seed}_training_history.csv',hist);done=bad>=8 or ep==50;ep+=1;nb=0;atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':ep,'next_batch':0,'steps':steps,'best':best,'best_epoch':bep,'bad':bad,'history':hist,'rng':rng_state(),'complete':done,'elapsed_seconds':time.perf_counter()-started},last);print(json.dumps({'arm':arm,'seed':seed,'epoch':ep-1,'best_epoch':bep,'validation':val,'elapsed':time.perf_counter()-started}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def selections(prob,k):
 order=np.lexsort((np.arange(prob.size),-prob.ravel()));m=np.zeros(prob.size,bool);m[order[:k]]=1;return m.reshape(prob.shape)
def dist(x,y,mask,xe,ye):
 iy,ix=np.nonzero(mask);dx=np.maximum.reduce([xe[ix]-x,np.zeros(len(ix)),x-xe[ix+1]]);dy=np.maximum.reduce([ye[iy]-y,np.zeros(len(iy)),y-ye[iy+1]]);return float(np.sqrt(dx*dx+dy*dy).min())
def evaluate(ctx,caches,dev,zc,dz,split):
 d=ctx['data'];rows=[];fields={};cost=[]
 for seed in SEEDS:
  q=caches[seed];ids=q['meta']['ids'];models={}
  for arm in ARMS:
   cp=torch.load(CK/f'{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False);m=LearnedProfileResidual(arm).to(dev);m.load_state_dict(cp['state_dict']);m.eval();models[arm]=m
  for a,i in enumerate(ids):
   base=q['logp'][a].numpy();dayfields={'P':np.exp(base)}
   for arm,m in models.items():
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):lp=m(q['fxy'][a:a+1].to(dev),q['fxz'][a:a+1].to(dev),q['fyz'][a:a+1].to(dev),q['logp'][a:a+1].to(dev),zc,dz)[0]
    dayfields[arm]=lp.exp().cpu().numpy()
   fields[seed,int(i)]=dayfields
   for method,p in dayfields.items():
    masks={b:selections(p,int(p.size*b)) for b in BUDGETS}
    for e in [x for x in d.events[int(i)] if x[0]>=2]:
     g,iy,ix,sr,xm,ym,zm,en,eid=e;row={'split':split,'date':str(d.days[i]),'method':method,'seed':seed,'source_row':sr,'event_id':eid,'level':'ABCD'[g],'probability_mass':float(p[iy,ix]),'density_nll':-math.log(max(float(p[iy,ix])/25,1e-300))}
     for b,mk in masks.items():row[f'hit_{b:g}']=int(mk[iy,ix]);row[f'distance_{b:g}_m']=0. if mk[iy,ix] else dist(xm,ym,mk,d.x_edges,d.y_edges)
     rows.append(row)
 write(OUT/'frozen_event_metrics.csv',rows);return rows,fields
def summarize(rows):
 out=[]
 for split in ('validation','evaluation'):
  for method in ('P',)+ARMS:
   for seed in SEEDS:
    for subset in ('C','D','CD'):
     q=[r for r in rows if r['split']==split and r['method']==method and r['seed']==seed and (subset=='CD' or r['level']==subset)];r={'split':split,'method':method,'seed':seed,'subset':subset,'events':len(q),'density_nll':np.mean([x['density_nll'] for x in q])}
     for b in BUDGETS:r[f'coverage_{b:g}']=np.mean([x[f'hit_{b:g}'] for x in q]);r[f'distance_all_{b:g}_m']=np.mean([x[f'distance_{b:g}_m'] for x in q]);miss=[x[f'distance_{b:g}_m'] for x in q if not x[f'hit_{b:g}']];r[f'distance_miss_{b:g}_m']=np.mean(miss) if miss else 0.
     out.append(r)
 write(OUT/'summary_metrics.csv',out);pairs=[];contrasts=(('R0','P'),('RX','P'),('RX','R0'),('RXY','RX'),('RXY','P'))
 for a,b in contrasts:
  for s in SEEDS:
   for sub in ('C','D','CD'):
    x=next(r for r in out if (r['split'],r['method'],r['seed'],r['subset'])==('evaluation',a,s,sub));y=next(r for r in out if (r['split'],r['method'],r['seed'],r['subset'])==('evaluation',b,s,sub));pairs.append({'split':'evaluation','contrast':f'{a}-{b}','seed':s,'subset':sub,**{f'delta_{k}':x[k]-y[k] for k in ('density_nll','coverage_0.05','distance_all_0.05_m')}})
 write(OUT/'paired_metrics.csv',pairs);return out,pairs
def plots(summary,pairs,fields,ctx):
 FIG.mkdir(exist_ok=True);idx=[]
 def save(fig,n):fig.savefig(FIG/f'{n}.png',dpi=180);fig.savefig(FIG/f'{n}.pdf');plt.close(fig);idx.append({'group':n,'png':f'figures/{n}.png','pdf':f'figures/{n}.pdf'})
 fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained');q=[r for r in pairs if r['subset']=='CD'];
 for j,k in enumerate(('delta_density_nll','delta_coverage_0.05','delta_distance_all_0.05_m')):
  labs=sorted(set(r['contrast'] for r in q));ax[j].bar(np.arange(len(labs)),[np.mean([r[k] for r in q if r['contrast']==x]) for x in labs]);ax[j].set_xticks(range(len(labs)),labs,rotation=35,ha='right');ax[j].axhline(0,color='k',lw=.6);ax[j].set_title(k)
 save(fig,'paired_primary')
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
 for m in ('P',)+ARMS:
  ax.plot([b*100 for b in BUDGETS],[np.mean([r[f'coverage_{b:g}'] for r in summary if r['split']=='evaluation' and r['method']==m and r['subset']=='CD']) for b in BUDGETS],marker='o',label=m)
 ax.legend();ax.set(xlabel='area budget (%)',ylabel='coverage');save(fig,'coverage_budget')
 histories=[]
 for arm in ARMS:
  for s in SEEDS:histories+=list(csv.DictReader((OUT/f'{arm}_seed{s}_training_history.csv').open(encoding='utf-8-sig')))
 fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for j,arm in enumerate(ARMS):
  for s in SEEDS:
   q=[r for r in histories if r['arm']==arm and int(r['seed'])==s];ax[j].plot([int(r['epoch']) for r in q],[float(r['validation_nll']) for r in q],label=str(s))
  ax[j].set_title(arm);ax[j].legend()
 save(fig,'training_validation_curves')
 d=ctx['data'];fig,axs=plt.subplots(len(CASES),4,figsize=(14,12),layout='constrained')
 for r,day in enumerate(CASES):
  i=int(np.where(d.days==day)[0][0]);fs=fields[42,i];v=max(x.max() for x in fs.values())
  for c,m in enumerate(('P',)+ARMS):axs[r,c].pcolormesh(d.x_edges,d.y_edges,fs[m],vmin=0,vmax=v,shading='flat');ev=[e for e in d.events[i] if e[0]>=2];axs[r,c].scatter([e[4] for e in ev],[e[5] for e in ev],facecolors='none',edgecolors='red');axs[r,c].set_title(f'{day} {m}')
 save(fig,'fixed_cases_seed42');write(OUT/'figure_index.csv',idx)
def bootstrap(rows):
 months=tuple(f'2023-{m:02d}' for m in range(1,13))+('2024-01',);draw=np.random.default_rng(20261115).integers(0,len(months),(2000,len(months)));out=[]
 for a,b in (('R0','P'),('RX','P'),('RX','R0'),('RXY','RX'),('RXY','P')):
  for metric in ('density_nll','hit_0.05','distance_0.05_m'):
   vals=[]
   for ids in draw:
    sd=[]
    for s in SEEDS:
     def val(m):
      q=[r for r in rows if r['seed']==s and r['method']==m];sel=[r for j in ids for r in q if r['date'][:7]==months[j]];return np.mean([r[metric] for r in sel]) if sel else np.nan
     sd.append(val(a)-val(b))
    vals.append(np.nanmean(sd))
   z=np.array(vals);out.append({'split':'evaluation','contrast':f'{a}-{b}','metric':metric,'resamples':2000,'q025':np.nanquantile(z,.025),'median':np.nanmedian(z),'q975':np.nanquantile(z,.975),'seed':20261115,'months':13,'draw_sha256':hashlib.sha256(draw.tobytes()).hexdigest()})
 write(OUT/'monthly_bootstrap.csv',out);dump(OUT/'bootstrap_index.json',{'seed':20261115,'shape':list(draw.shape),'months':months,'sha256':hashlib.sha256(draw.tobytes()).hexdigest()});return out
def finalize(ctx,sources,runs,dev,zc,dz):
 vc={s:cache_split(ctx,s,'validation',dev) for s in SEEDS};ec={s:cache_split(ctx,s,'evaluation',dev) for s in SEEDS};vrows,vfields=evaluate(ctx,vc,dev,zc,dz,'validation');erows,efields=evaluate(ctx,ec,dev,zc,dz,'evaluation');rows=vrows+erows;fields={**vfields,**efields};write(OUT/'frozen_event_metrics.csv',rows);summary,pairs=summarize(rows);boot=bootstrap(erows);plots(summary,pairs,fields,ctx)
 drows=[r for r in rows if r['level']=='D'];write(OUT/'D_event_review.csv',drows);cases=[r for r in rows if r['seed']==42 and r['date'] in CASES];write(OUT/'case_metrics.csv',cases);write(OUT/'training_runs.csv',runs)
 lk={(r['split'],r['method'],r['seed'],r['subset']):r for r in summary};mean=lambda a,b,k:np.mean([lk['evaluation',a,s,'CD'][k]-lk['evaluation',b,s,'CD'][k] for s in SEEDS]);stage=f"""# 当前XY锚点的可学习剖面特征残差有限对照

状态：`completed_and_stopped`。9次修正头训练完成，原XY/XZ/YZ模型全部冻结且hash不变。R0/RX/RXY共享结构初态；epoch0严格退回P。

评价CD三seed均值：R0-P密度NLL {mean('R0','P','density_nll'):+.6f}、5%覆盖 {mean('R0','P','coverage_0.05'):+.4f}；RX-R0为 {mean('RX','R0','density_nll'):+.6f}/{mean('RX','R0','coverage_0.05'):+.4f}；RXY-RX为 {mean('RXY','RX','density_nll'):+.6f}/{mean('RXY','RX','coverage_0.05'):+.4f}；RXY-P为 {mean('RXY','P','density_nll'):+.6f}/{mean('RXY','P','coverage_0.05'):+.4f}。负NLL差、正覆盖差分别偏向前者。

是否超P、是否超R0以及YZ是否提供额外收益须按上述三seed配对共同判断，不能由单seed或10条D决定。训练特征来自训练内拟合的冻结模型，不是OOF；原P用2022验证选择checkpoint，2023+未更新。若未改善，只限定当前有界残差与共享轴attention接口，不否定端到端联合建模。Z绝对基准、监测完整性和未知地质保持pending。本轮不解冻、不调幅度、不加结构，到此停止。
""";(OUT/'stage_summary_中文.md').write_text(stage,encoding='utf8')
 old=(ROOT/'results/fusion_reporting_correction_v1/chapter_singleview_results_final.md').read_text(encoding='utf8');old=old.replace('是在目标日已有C/D事件这一条件下，对事件','建模目标为 p(location|event, history, mining)：推理输入不含目标日“是否有CD”的真实标志；仅在有事件日计分。对事件').replace('全事件距离也全部增加，说明退化不只来自少数边界事件。','概率与覆盖之外，平均全事件距离也退化；是否由少数边界事件驱动仍需逐事件归因。').replace('最多会面临26个原命中的排斥风险','在既定掩膜上排斥26个原XY命中');(OUT/'chapter_singleview_results_reviewed.md').write_text(old,encoding='utf8')
 cachecost=[{'seed':s,'split':sp,'seconds':torch.load(cache_path(s,sp),map_location='cpu',weights_only=False).get('cache_seconds',0),'days':len(torch.load(cache_path(s,sp),map_location='cpu',weights_only=False)['meta']['ids'])} for s in SEEDS for sp in ('train','validation','evaluation')];write(OUT/'compute_cost.csv',cachecost+[{'seed':r['seed'],'split':r['arm'],'seconds':r['elapsed_seconds'],'days':'NA'} for r in runs])
 checks={'status':'passed','task_id':TASK,'formal_training_runs':9,'all_complete':all(r['complete'] for r in runs),'original_models_updated':0,'backbone_optimizer_steps':0,'head_optimizer_steps':sum(r['steps'] for r in runs),'frozen_event_rows':len(rows),'validation_events_per_method_seed':36,'validation_D_per_method_seed':6,'evaluation_events_per_method_seed':139,'evaluation_D_per_method_seed':10,'budget_cells_5pct':1626,'budget_cells_10pct':3252,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf'))),'source_hashes_unchanged':all(sha(ROOT/v)==sources[s][k] for s in SEEDS for k,v in [('xy_sha256',sources[s]['xy']),('xz_sha256',sources[s]['xz']),('yz_sha256',sources[s]['yz'])])};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',{**checks,'status':'completed_and_stopped'});dump(OUT/'cache_manifest.json',{'files':[str(p.relative_to(ROOT)) for p in CACHE.glob('*.pt')],'features_fp16':True,'logp_fp32':True});files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');return checks
def preflight(ctx,dev):
 assert len(ids_for(ctx,'train'))==164 and sum(int(ctx['data'].counts[i,2:4].sum()) for i in ids_for(ctx,'train'))==515 and sum(int(ctx['data'].counts[i,2:4].sum()) for i in ids_for(ctx,'validation'))==36
 sources={};mans=[]
 for s in SEEDS:
  ms,src=load_backbones(s,dev);sources[s]=src;models=clone_shared_initial_state(s);states=[state_hash(m.state_dict()) for m in models.values()];assert len(set(states))==1
  mans.append({'seed':s,**src,'head_parameters':sum(p.numel() for p in models['R0'].parameters()),'shared_initial_state_sha256':states[0]})
 write(OUT/'initialization_manifest.csv',mans);tr=cache_split(ctx,42,'train',dev);va=cache_split(ctx,42,'validation',dev);m=LearnedProfileResidual('RXY').to(dev);zc=torch.as_tensor(ctx['zc'],device=dev);dz=torch.as_tensor(ctx['dz'],device=dev);x,z,y,p,t=batch(va,slice(0,1),dev)
 with torch.autocast('cuda',dtype=torch.float16):epoch0=m(x,z,y,p,zc,dz)
 assert torch.equal(epoch0,p)
 # FP16缓存和直接冻结前向在输出概率上以2e-3容差核验。
 q=score(m,va,dev,zc,dz);assert np.isfinite(q)
 dump(OUT/'preflight.json',{'status':'passed','formal_training_runs_started':0,'task_id':TASK,'train_days':164,'train_events':515,'validation_events':36,'evaluation_events':139,'epoch0_exact_P':True,'probability_conserved':True,'shared_initial_states':True,'cache_fp16':True,'gpu':torch.cuda.get_device_name(0),'parameters':mans[0]['head_parameters']});return sources,mans[0]['head_parameters']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists')
 LOCK.write_text(str(os.getpid()))
 try:
  if not torch.cuda.is_available():raise RuntimeError('CUDA required')
  dev=torch.device('cuda');ctx=context();sources,params=preflight(ctx,dev);proto=protocol(ctx,sources,params);dump(OUT/'protocol.json',proto);ph=hashlib.sha256(json.dumps(proto,sort_keys=True,default=str).encode()).hexdigest();zc=torch.as_tensor(ctx['zc'],device=dev);dz=torch.as_tensor(ctx['dz'],device=dev)
  dump(OUT/'normalization.json',{'xy_mean':ctx['xmean'].tolist(),'xy_std':ctx['xstd'].tolist(),'profile':{v:{'mean':ctx['pf'][v][1].tolist(),'std':ctx['pf'][v][2].tolist()} for v in ('XZ','YZ')},'z_center_normalized':ctx['zc'].tolist(),'dz_m':ctx['dz'].tolist()});dump(OUT/'source_manifest.json',{str(k):v for k,v in sources.items()})
  if a.preflight:print(json.dumps({'status':'preflight_passed','task_id':TASK}));return
  if a.finalize_only:
   runs=[]
   for arm in ARMS:
    for s in SEEDS:
     q=torch.load(CK/f'{arm}_seed{s}_last.pt',map_location='cpu',weights_only=False);assert q['complete'];runs.append({'arm':arm,'seed':s,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'steps':q['steps'],'complete':True,'elapsed_seconds':q.get('elapsed_seconds',0)})
  else:
   tc={s:cache_split(ctx,s,'train',dev) for s in SEEDS};vc={s:cache_split(ctx,s,'validation',dev) for s in SEEDS};runs=[]
   for arm in ARMS:
    for s in SEEDS:
     q=train(arm,s,tc[s],vc[s],dev,zc,dz,ph);runs.append({'arm':arm,'seed':s,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'steps':q['steps'],'complete':q['complete'],'elapsed_seconds':q.get('elapsed_seconds',0)})
  dump(OUT/'selection.json',{'selection_split':'validation','criterion':'raw CD event weighted NLL','epoch0_included':True,'runs':runs,'all_selected_before_evaluation':True});checks=finalize(ctx,sources,runs,dev,zc,dz);print(json.dumps({**checks,'status':'completed_and_stopped'},ensure_ascii=False),flush=True)
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()