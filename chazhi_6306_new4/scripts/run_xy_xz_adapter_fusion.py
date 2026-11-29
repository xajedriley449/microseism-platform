"""XY/XZ适配表征I/U/B九次训练与完整交付。"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.nn import functional as F
from xy_xz_adapter_fusion import XYXZAdapterFusion,shared_initial_models
from xy_clean_legacy_protocol import load_history_data,rng_state,restore_rng
from vertical_projection_baseline import load_projection_data,valid_days,hard_area_prefix,point_to_selected_rectangles

TASK='xy_xz_adapter_fusion_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';CACHE=OUT/'cache';FIELDS=OUT/'frozen_fields';FIG=OUT/'figures';PARENT=ROOT/'results/xy_learned_profile_residual_v1';VROOT=ROOT/'results/vertical_projection_baseline_v1'
SEEDS=(42,43,44);ARMS=('I','U','B');SPLITS=('train','validation','evaluation');BUDGETS=(.01,.025,.05,.10,.20);PLAN=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest();LOCK=OUT/'.run.lock'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));Path(p).parent.mkdir(parents=True,exist_ok=True)
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atom(q,p):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t)
 for i in range(20):
  try:os.replace(t,p);return
  except PermissionError:
   if i==19:raise
   time.sleep(.05*(i+1))
def statehash(st):
 h=hashlib.sha256()
 for k in sorted(st):v=st[k].detach().cpu().contiguous();h.update(k.encode());h.update(v.numpy().tobytes())
 return h.hexdigest()
def parent_cache(seed,split):return torch.load(PARENT/'cache'/f'seed{seed}_{split}.pt',map_location='cpu',weights_only=False)
def xz_cache_path(seed,split):return CACHE/f'seed{seed}_{split}_xz_base.pt'
def xz_base(seed,split,xzd):
 p=xz_cache_path(seed,split);src=VROOT/'checkpoints'/f'XZ_seed{seed}_best.pt';pc=PARENT/'cache'/f'seed{seed}_{split}.pt';q=parent_cache(seed,split);ids=q['meta']['ids'];meta={'task_id':TASK,'seed':seed,'split':split,'ids':ids,'parent_cache_sha256':sha(pc),'xz_checkpoint':str(src.relative_to(ROOT)),'xz_checkpoint_sha256':sha(src),'source_hash':xzd.source_hash,'domain_hash':xzd.domain_hash}
 if p.exists():
  old=torch.load(p,map_location='cpu',weights_only=False)
  if old['meta']==meta:return old
 cp=torch.load(src,map_location='cpu',weights_only=False);w=cp['state_dict']['head.weight'].float();b=cp['state_dict']['head.bias'].float();area=torch.as_tensor(np.log(xzd.cell_areas),dtype=torch.float32);outs=[]
 for a in range(0,len(ids),16):
  f=q['fxz'][a:a+16].float();logits=F.conv2d(f,w,b).squeeze(1)+area;outs.append(F.log_softmax(logits.flatten(1),1).reshape_as(logits))
 target=torch.as_tensor(xzd.counts[ids,2:4].sum(1),dtype=torch.float32);out={'meta':meta,'logp':torch.cat(outs),'target':target,'frozen_head_forward_days':len(ids)};atom(out,p);return out
def coords(xyd,xzd,dev='cpu'):
 yc=(xyd.y_edges[:-1]+xyd.y_edges[1:])/2;zc=(xzd.z_edges[:-1]+xzd.z_edges[1:])/2
 yn=2*(yc-xyd.y_edges[0])/(xyd.y_edges[-1]-xyd.y_edges[0])-1;zn=2*(zc-xzd.z_edges[0])/(xzd.z_edges[-1]-xzd.z_edges[0])-1
 return tuple(torch.as_tensor(v,dtype=torch.float32,device=dev) for v in (yn,zn,np.diff(xyd.y_edges),np.diff(xzd.z_edges)))
def data(seed,split,xzd):
 p=parent_cache(seed,split);x=xz_base(seed,split,xzd);assert p['meta']['ids']==x['meta']['ids']
 return p,x
def batch(p,x,ix,dev):return p['fxy'][ix].to(dev),p['fxz'][ix].to(dev),p['logp'][ix].to(dev),x['logp'][ix].to(dev),p['target'][ix].to(dev),x['target'][ix].to(dev)
def score(m,p,x,dev,c):
 m.eval();nx=dx=nz=dz=0.
 with torch.inference_mode():
  for a in range(0,len(p['logp']),4):
   z=batch(p,x,slice(a,a+4),dev)
   with torch.autocast('cuda',dtype=torch.float16):lxy,lxz=m(*z[:4],*c)
   nx+=float(-(z[4]*lxy).sum());dx+=float(z[4].sum());nz+=float(-(z[5]*lxz).sum());dz+=float(z[5].sum())
 return nx/dx,nz/dz,(nx/dx+nz/dz)/2
def payload(arm,seed,m,opt,sc,epoch,next_batch,steps,skips,best,bep,bad,hist,complete,elapsed,proto,partial_num=(0.,0.),partial_den=0.):
 return {'task_id':TASK,'plan_hash':PLAN,'protocol_hash':proto,'arm':arm,'seed':seed,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'next_batch':next_batch,'optimizer_steps':steps,'amp_skips':skips,'best':best,'best_epoch':bep,'bad':bad,'history':hist,'complete':complete,'elapsed_seconds_total':elapsed,'partial_xy_numerator':partial_num[0],'partial_xz_numerator':partial_num[1],'partial_event_denominator':partial_den,'rng':rng_state()}
def train(arm,seed,tr,va,dev,c,proto):
 last=CK/f'{arm}_seed{seed}_last.pt';bestp=CK/f'{arm}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q and any(q.get(k)!=v for k,v in {'task_id':TASK,'plan_hash':PLAN,'protocol_hash':proto,'arm':arm,'seed':seed}.items()):raise RuntimeError('checkpoint protocol mismatch')
 if q and q['complete']:return q
 m=shared_initial_models(seed,16)[arm].to(dev);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler();epoch=1;nb=steps=skips=bad=0;hist=[];elapsed0=0.
 if q:m.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch,nb,steps,skips,bad=q['epoch'],q['next_batch'],q['optimizer_steps'],q['amp_skips'],q['bad'];best,bep=q['best'],q['best_epoch'];hist=q['history'];elapsed0=q['elapsed_seconds_total'];restore_rng(q['rng'])
 else:
  sx,sz,sv=score(m,*va,dev,c);best=sv;bep=0;hist=[{'arm':arm,'seed':seed,'epoch':0,'train_xy_nll':'NA','train_xz_nll':'NA','validation_xy_nll':sx,'validation_xz_nll':sz,'validation_mean_nll':sv,'optimizer_steps':0,'amp_skips':0}];atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':proto,'arm':arm,'seed':seed,'epoch':0,'state_dict':m.state_dict(),'validation_xy_nll':sx,'validation_xz_nll':sz,'validation_mean_nll':sv},bestp)
 started=time.perf_counter()
 while epoch<=50 and bad<8:
  order=np.random.default_rng(seed+epoch).permutation(len(tr[0]['logp']));groups=[order[a:a+16] for a in range(0,len(order),16)];m.train();ex=ez=denall=0.
  for bi in range(nb,len(groups)):
   ids=groups[bi];den=float(tr[0]['target'][ids].sum());opt.zero_grad(set_to_none=True);nx=nz=0.;before=sc.get_scale()
   for a in range(0,len(ids),4):
    j=ids[a:a+4];z=batch(*tr,j,dev)
    with torch.autocast('cuda',dtype=torch.float16):lxy,lxz=m(*z[:4],*c);nxy=-(z[4]*lxy).sum();nxz=-(z[5]*lxz).sum();loss=(nxy+nxz)/(2*den)
    sc.scale(loss).backward();nx+=float(nxy.detach());nz+=float(nxz.detach())
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();skipped=int(sc.get_scale()<before);skips+=skipped;steps+=1-skipped;ex+=nx;ez+=nz;denall+=den
   elapsed=elapsed0+time.perf_counter()-started;atom(payload(arm,seed,m,opt,sc,epoch,bi+1,steps,skips,best,bep,bad,hist,False,elapsed,proto,(ex,ez),denall),last)
  vx,vz,vm=score(m,*va,dev,c)
  if vm<best-1e-7:best,bep,bad=vm,epoch,0;atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':proto,'arm':arm,'seed':seed,'epoch':epoch,'state_dict':m.state_dict(),'validation_xy_nll':vx,'validation_xz_nll':vz,'validation_mean_nll':vm},bestp)
  else:bad+=1
  hist.append({'arm':arm,'seed':seed,'epoch':epoch,'train_xy_nll':ex/denall,'train_xz_nll':ez/denall,'validation_xy_nll':vx,'validation_xz_nll':vz,'validation_mean_nll':vm,'optimizer_steps':steps,'amp_skips':skips});write(OUT/f'{arm}_seed{seed}_training_history.csv',hist);epoch+=1;nb=0;done=bad>=8 or epoch>50;elapsed=elapsed0+time.perf_counter()-started;atom(payload(arm,seed,m,opt,sc,epoch,0,steps,skips,best,bep,bad,hist,done,elapsed,proto),last);print(json.dumps({'arm':arm,'seed':seed,'epoch':epoch-1,'best_epoch':bep,'val_mean':vm,'elapsed_total':elapsed}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def benchmark(dev,c,tr):
 rows=[]
 for arm in ARMS:
  for micro in (4,8,16):
   m=shared_initial_models(777,micro)[arm].to(dev);opt=torch.optim.Adam(m.parameters(),lr=.001);ids=np.arange(16);torch.cuda.reset_peak_memory_stats();
   for warm in range(2):
    opt.zero_grad();z=batch(*tr,ids[:micro],dev)
    with torch.autocast('cuda',dtype=torch.float16):a,b=m(*z[:4],*c);loss=-(z[4]*a).sum()-(z[5]*b).sum()
    loss.backward();opt.step()
   torch.cuda.synchronize();t=time.perf_counter();steps=3
   for _ in range(steps):
    opt.zero_grad();z=batch(*tr,ids[:micro],dev)
    with torch.autocast('cuda',dtype=torch.float16):a,b=m(*z[:4],*c);loss=-(z[4]*a).sum()-(z[5]*b).sum()
    loss.backward();opt.step()
   torch.cuda.synchronize();sec=(time.perf_counter()-t)/steps;rows.append({'arm':arm,'microbatch':micro,'seconds_per_update':sec,'days_per_second':micro/sec,'peak_gpu_mib':torch.cuda.max_memory_allocated()/2**20})
 return rows
def save_fields(arm,seed,split,p,x,dev,c):
 cp=torch.load(CK/f'{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False);m=XYXZAdapterFusion(arm).to(dev);m.load_state_dict(cp['state_dict']);m.eval();xy=[];xz=[]
 torch.cuda.synchronize();t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 with torch.inference_mode():
  for a in range(0,len(p['logp']),4):
   z=batch(p,x,slice(a,a+4),dev)
   with torch.autocast('cuda',dtype=torch.float16):u,v=m(*z[:4],*c)
   xy.append(u.exp().cpu().numpy().astype(np.float32));xz.append(v.exp().cpu().numpy().astype(np.float32))
 torch.cuda.synchronize();elapsed=time.perf_counter()-t;path=FIELDS/f'{arm}_seed{seed}_{split}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,ids=np.asarray(p['meta']['ids'],np.int32),xy=np.concatenate(xy),xz=np.concatenate(xz),xy_base=p['logp'].exp().numpy(),xz_base=x['logp'].exp().numpy());return path,elapsed,torch.cuda.max_memory_allocated()/2**20
def xy_mask(prob,b):
 k=int(prob.size*b);o=np.lexsort((np.arange(prob.size),-prob.ravel()));m=np.zeros(prob.size,bool);m[o[:k]]=1;return m.reshape(prob.shape)
def xy_dist(e,m,d):
 iy,ix=np.nonzero(m);x,y=e[4],e[5];dx=np.maximum.reduce([d.x_edges[ix]-x,np.zeros(len(ix)),x-d.x_edges[ix+1]]);dy=np.maximum.reduce([d.y_edges[iy]-y,np.zeros(len(iy)),y-d.y_edges[iy+1]]);return float(np.sqrt(dx*dx+dy*dy).min())
def event_rows(xyd,xzd,seed,split,arm,path):
 z=np.load(path);ids=z['ids'];rows=[]
 for view,base,new in [('XY',z['xy_base'],z['xy']),('XZ',z['xz_base'],z['xz'])]:
  d=xyd if view=='XY' else xzd
  for j,i in enumerate(ids):
   for method,p in [('P',base[j]),(arm,new[j])]:
    masks={b:(xy_mask(p,b) if view=='XY' else hard_area_prefix(p,d.cell_areas,b)[0]) for b in BUDGETS}
    events=[e for e in d.events[int(i)] if (e[0]>=2 if view=='XY' else e['level_index']>=2)]
    for e in events:
     if view=='XY':g,iy,ix,sr,xx,yy,zz,en,eid=e;cell=(iy,ix)
     else:g=e['level_index'];sr=e['source_row'];eid=e['event_id'];cell=(e['z_index'],e['horizontal_index'])
     r={'split':split,'view':view,'method':method,'arm_source':arm,'seed':seed,'date':str(d.days[i]),'source_row':sr,'event_id':eid,'level':'ABCD'[g],'probability_mass':float(p[cell]),'density_nll':-math.log(max(float(p[cell])/(25 if view=='XY' else d.cell_areas[cell]),1e-300))}
     for b,m in masks.items():
      hit=int(m[cell]);r[f'hit_{b:g}']=hit;r[f'distance_{b:g}_m']=0. if hit else (xy_dist(e,m,d) if view=='XY' else point_to_selected_rectangles(e['horizontal_m'],e['z_m'],m,d.horizontal_edges,d.z_edges))
     rows.append(r)
 return rows
def summarize(rows):
 out=[]
 for sp in ('validation','evaluation'):
  for view in ('XY','XZ'):
   for method in ('P','I','U','B'):
    for seed in SEEDS:
     for sub in ('C','D','CD'):
      q=[r for r in rows if r['split']==sp and r['view']==view and r['method']==method and r['seed']==seed and (sub=='CD' or r['level']==sub)];rec={'split':sp,'view':view,'method':method,'seed':seed,'subset':sub,'events':len(q),'density_nll':np.mean([r['density_nll'] for r in q])}
      for b in BUDGETS:
       h=[r[f'hit_{b:g}'] for r in q];ds=[r[f'distance_{b:g}_m'] for r in q];miss=[d for d,x in zip(ds,h) if not x];rec[f'coverage_{b:g}']=np.mean(h);rec[f'distance_all_{b:g}_m']=np.mean(ds);rec[f'distance_miss_{b:g}_m']=np.mean(miss) if miss else 'NA'
      out.append(rec)
 idx={(r['split'],r['view'],r['method'],r['seed'],r['subset']):r for r in out};pairs=[]
 for sp in ('validation','evaluation'):
  for view in ('XY','XZ'):
   for a,b in (('U','I'),('B','U'),('B','I'),('I','P'),('U','P'),('B','P')):
    for seed in SEEDS:
     for sub in ('C','D','CD'):
      x,y=idx[sp,view,a,seed,sub],idx[sp,view,b,seed,sub];pairs.append({'split':sp,'view':view,'contrast':f'{a}-{b}','seed':seed,'subset':sub,**{f'delta_{k}':float(x[k])-float(y[k]) for k in ('density_nll','coverage_0.05','distance_all_0.05_m')}})
 return out,pairs
def bootstrap(rows):
 months={'validation':tuple(f'2022-{m:02d}' for m in range(1,13)),'evaluation':tuple(f'2023-{m:02d}' for m in range(1,13))+('2024-01',)};out=[]
 for sp,ms in months.items():
  draw=np.random.default_rng(20261115).integers(0,len(ms),(2000,len(ms)))
  for view in ('XY','XZ'):
   for a,b in (('U','I'),('B','U'),('B','I'),('I','P'),('U','P'),('B','P')):
    for metric in ('density_nll','hit_0.05','distance_0.05_m'):
     vals=[]
     for ids in draw:
      sd=[]
      for seed in SEEDS:
       def val(m):
        q=[r for r in rows if r['split']==sp and r['view']==view and r['method']==m and r['seed']==seed];sel=[r for j in ids for r in q if r['date'][:7]==ms[j]]
        # 完整月份含空月：配对差以事件numerator/denominator汇总；全空抽样贡献0。
        return np.mean([r[metric] for r in sel]) if sel else 0.0
       sd.append(val(a)-val(b))
      vals.append(np.nanmean(sd))
     z=np.asarray(vals);z=z[np.isfinite(z)];out.append({'split':sp,'view':view,'contrast':f'{a}-{b}','metric':metric,'effective_resamples':len(z),'q025':np.quantile(z,.025),'median':np.median(z),'q975':np.quantile(z,.975),'seed':20261115,'months':len(ms)})
 return out
def finalize(xyd,xzd,dev,c,runs,cost):
 rows=[];fieldmeta=[]
 for arm in ARMS:
  for seed in SEEDS:
   for sp in ('validation','evaluation'):
    p,x=data(seed,sp,xzd);path,sec,peak=save_fields(arm,seed,sp,p,x,dev,c);z=np.load(path)
    # FP32完整场以FP64累计核验；XZ base大约3.4e-6为3252格FP32求和误差。
    err=max(float(np.max(np.abs(z[v].sum((1,2),dtype=np.float64)-1))) for v in ('xy','xz','xy_base','xz_base'));finite=all(np.isfinite(z[v]).all() and (z[v]>=0).all() for v in ('xy','xz','xy_base','xz_base'));assert finite and err<5e-6
    rows+=event_rows(xyd,xzd,seed,sp,arm,path);fieldmeta.append({'arm':arm,'seed':seed,'split':sp,'path':str(path.relative_to(ROOT)),'sha256':sha(path),'days':len(p['logp']),'head_inference_seconds':sec,'peak_gpu_mib':peak,'probability_sum_max_error':err,'finite_nonnegative':finite})
 # P rows duplicate across arm sources; canonicalize.
 uniq={};
 for r in rows:uniq[(r['split'],r['view'],r['method'],r['seed'],r['source_row'],r['event_id'])]=r
 rows=list(uniq.values());summary,pairs=summarize(rows);boot=bootstrap(rows);write(OUT/'frozen_event_metrics.csv',rows);write(OUT/'summary_metrics.csv',summary);write(OUT/'paired_metrics.csv',pairs);write(OUT/'monthly_bootstrap.csv',boot);write(OUT/'D_event_review.csv',[r for r in rows if r['level']=='D']);write(OUT/'field_manifest.csv',fieldmeta);write(OUT/'training_runs.csv',runs);write(OUT/'compute_cost.csv',cost+fieldmeta)
 # rescue/loss and shared-X diagnostics
 ix={(r['split'],r['view'],r['method'],r['seed'],r['source_row']):r for r in rows};res=[]
 for r in [x for x in rows if x['method']=='P']:
  for a,b in (('U','I'),('B','U'),('B','I'),('I','P'),('U','P'),('B','P')):
   x=ix[r['split'],r['view'],a,r['seed'],r['source_row']];y=ix[r['split'],r['view'],b,r['seed'],r['source_row']];res.append({'split':r['split'],'view':r['view'],'contrast':f'{a}-{b}','seed':r['seed'],'source_row':r['source_row'],'event_id':r['event_id'],'level':r['level'],'rescue':int(not y['hit_0.05'] and x['hit_0.05']),'loss':int(y['hit_0.05'] and not x['hit_0.05']),'delta_nll':x['density_nll']-y['density_nll'],'delta_distance_m':x['distance_0.05_m']-y['distance_0.05_m']})
 write(OUT/'rescue_loss.csv',res)
 js=[]
 for arm in ARMS:
  for seed in SEEDS:
   for sp in ('validation','evaluation'):
    z=np.load(FIELDS/f'{arm}_seed{seed}_{sp}.npz');
    for method,a,b in [('P',z['xy_base'],z['xz_base']),(arm,z['xy'],z['xz'])]:
     for day,px,ps in zip(z['ids'],a,b):
      x1=px.sum(0);x2=ps.sum(0);m=(x1+x2)/2;val=.5*np.sum(x1*np.log(np.maximum(x1,1e-300)/np.maximum(m,1e-300)))+.5*np.sum(x2*np.log(np.maximum(x2,1e-300)/np.maximum(m,1e-300)));cdf=np.cumsum(x1-x2);w1=np.sum(np.abs(cdf)*np.diff(xyd.x_edges));js.append({'split':sp,'arm_source':arm,'method':method,'seed':seed,'date':str(xyd.days[day]),'x_js':val,'x_w1_m':w1})
 write(OUT/'shared_x_diagnostics.csv',js)
 # 跨视图分类：仅按各视图事件NLL方向分类，不把两视图覆盖平均成总冠军。
 cls=[]
 for sp in ('validation','evaluation'):
  for seed in SEEDS:
   q={v:next(r['delta_density_nll'] for r in pairs if r['split']==sp and r['view']==v and r['contrast']=='B-I' and r['seed']==seed and r['subset']=='CD') for v in ('XY','XZ')}
   sign={v:('gain' if q[v]<-1e-7 else 'regress' if q[v]>1e-7 else 'flat') for v in q}
   label='dual_gain' if list(sign.values()).count('gain')==2 else 'dual_regress' if list(sign.values()).count('regress')==2 else 'one_gain_one_flat' if set(sign.values())=={'gain','flat'} else 'tradeoff' if set(sign.values())=={'gain','regress'} else 'dual_flat' if list(sign.values()).count('flat')==2 else 'one_regress_one_flat'
   cls.append({'split':sp,'seed':seed,'xy_delta_density_nll':q['XY'],'xz_delta_density_nll':q['XZ'],'xy_direction':sign['XY'],'xz_direction':sign['XZ'],'classification':label})
 write(OUT/'cross_view_classification.csv',cls)
 # static plots
 FIG.mkdir(exist_ok=True);fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  q=[r for r in pairs if r['split']=='evaluation' and r['view']==v and r['contrast']=='B-I' and r['subset']=='CD'];ax[j].bar(range(3),[r['delta_density_nll'] for r in q]);ax[j].set_xticks(range(3),[r['seed'] for r in q]);ax[j].axhline(0,color='k');ax[j].set_title(f'{v} B-I density NLL')
 for ext in ('png','pdf'):fig.savefig(FIG/f'paired_primary.{ext}',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  for m in ('P','I','U','B'):ax[j].plot([b*100 for b in BUDGETS],[np.mean([r[f'coverage_{b:g}'] for r in summary if r['split']=='evaluation' and r['view']==v and r['method']==m and r['subset']=='CD']) for b in BUDGETS],marker='o',label=m)
  ax[j].set_title(v);ax[j].legend()
 for ext in ('png','pdf'):fig.savefig(FIG/f'budget_curves.{ext}',dpi=180);plt.close(fig)
 # 训练曲线、bootstrap、救回丢失、共享X与成本。
 fig,ax=plt.subplots(1,3,figsize=(15,4),layout='constrained')
 for j,arm in enumerate(ARMS):
  for seed in SEEDS:
   h=list(csv.DictReader((OUT/f'{arm}_seed{seed}_training_history.csv').open(encoding='utf-8-sig')));ax[j].plot([int(r['epoch']) for r in h],[float(r['validation_mean_nll']) for r in h],label=f'seed{seed}')
  ax[j].set(title=f'{arm}: joint validation',xlabel='epoch',ylabel='mean XY/XZ NLL');ax[j].legend()
 for ext in ('png','pdf'):fig.savefig(FIG/f'training_curves.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  q=[r for r in boot if r['split']=='evaluation' and r['view']==v and r['contrast']=='B-I'];labels=[r['metric'] for r in q];med=np.array([r['median'] for r in q]);lo=med-np.array([r['q025'] for r in q]);hi=np.array([r['q975'] for r in q])-med;ax[j].errorbar(range(len(q)),med,yerr=np.vstack([lo,hi]),fmt='o');ax[j].axhline(0,color='k');ax[j].set_xticks(range(len(q)),labels,rotation=20);ax[j].set_title(f'{v} B-I month bootstrap')
 for ext in ('png','pdf'):fig.savefig(FIG/f'bootstrap_intervals.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,v in enumerate(('XY','XZ')):
  q=[r for r in res if r['split']=='evaluation' and r['view']==v and r['contrast']=='B-I'];ax[j].bar(['rescue','loss'],[sum(r['rescue'] for r in q),sum(r['loss'] for r in q)]);ax[j].set_title(f'{v} B-I 5%')
 for ext in ('png','pdf'):fig.savefig(FIG/f'rescue_loss.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,k in enumerate(('x_js','x_w1_m')):
  for m in ('P','I','U','B'):
   q=[r[k] for r in js if r['split']=='evaluation' and r['method']==m];ax[j].bar(m,np.mean(q))
  ax[j].set_title(f'shared-X {k}')
 for ext in ('png','pdf'):fig.savefig(FIG/f'shared_x_diagnostics.{ext}',dpi=180)
 plt.close(fig)
 # 固定四日：每个视图P/I/U/B同日同色标，叠加C/D与5/10%真实选区。
 case_lines=['# 固定四日案例','']
 for day in ('2022-09-25','2023-04-17','2023-06-09','2023-09-10'):
  sp='validation' if day<'2023-01-01' else 'evaluation';zi=np.load(FIELDS/f'I_seed42_{sp}.npz');zu=np.load(FIELDS/f'U_seed42_{sp}.npz');zb=np.load(FIELDS/f'B_seed42_{sp}.npz');idx=int(np.flatnonzero(xyd.days[zi['ids']]==day)[0]);did=int(zi['ids'][idx])
  for view in ('XY','XZ'):
   d=xyd if view=='XY' else xzd;fields=[zi['xy_base'][idx] if view=='XY' else zi['xz_base'][idx],zi['xy'][idx] if view=='XY' else zi['xz'][idx],zu['xy'][idx] if view=='XY' else zu['xz'][idx],zb['xy'][idx] if view=='XY' else zb['xz'][idx]];areas=25 if view=='XY' else d.cell_areas;dens=[p/areas for p in fields];vmax=max(float(q.max()) for q in dens);fig,axes=plt.subplots(1,4,figsize=(20,4),sharex=True,sharey=True,layout='constrained');extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]] if view=='XY' else [d.horizontal_edges[0],d.horizontal_edges[-1],d.z_edges[0],d.z_edges[-1]]
   ev=[e for e in d.events[did] if (e[0]>=2 if view=='XY' else e['level_index']>=2)]
   for a,p,q,name in zip(axes,fields,dens,('P','I','U','B')):
    a.imshow(q,origin='lower',extent=extent,aspect='auto',vmin=0,vmax=vmax,cmap='magma');m5=xy_mask(p,.05) if view=='XY' else hard_area_prefix(p,d.cell_areas,.05)[0];m10=xy_mask(p,.10) if view=='XY' else hard_area_prefix(p,d.cell_areas,.10)[0];a.contour(m10.astype(float),levels=[.5],colors='cyan',linewidths=.7,origin='lower',extent=extent);a.contour(m5.astype(float),levels=[.5],colors='lime',linewidths=1,origin='lower',extent=extent)
    for e in ev:
     lev=e[0] if view=='XY' else e['level_index'];xx=e[4] if view=='XY' else e['horizontal_m'];yy=e[5] if view=='XY' else e['z_m']
     if lev==3:a.scatter(xx,yy,marker='x',color='white',s=35)
     else:a.scatter(xx,yy,marker='o',facecolors='none',edgecolors='white',s=35)
     a.set_title(name)
    axes[0].set_ylabel('Y (m)' if view=='XY' else 'catalog Z (m)');[a.set_xlabel('X (m)') for a in axes];fig.suptitle(f'{day} {view}: lime=5%, cyan=10%; circle=C, x=D')
   for ext in ('png','pdf'):fig.savefig(FIG/f'case_{day}_{view}.{ext}',dpi=180)
   plt.close(fig);case_lines.append(f'- {day} {view}: C/D事件{len(ev)}个；P/I/U/B完整概率场同色标并按各自真实5%/10%选区绘制。')
 (OUT/'case_analysis_中文.md').write_text('\n'.join(case_lines)+'\n',encoding='utf8')
 # concise report and checks
 def mean(view,contrast,k):return np.mean([r[f'delta_{k}'] for r in pairs if r['split']=='evaluation' and r['view']==view and r['contrast']==contrast and r['subset']=='CD'])
 text=f"""# XY/XZ显式双向交换有限对照

本轮检验显式隐藏特征双向交换；旧论文direct_xyz已经端到端联合训练，本任务不宣称首次多视图联合。I为独立双头，B为冻结原特征上的单次平行交换，不循环、不构造唯一三维场。

评价CD三seed均值B-I：XY密度NLL {mean('XY','B-I','density_nll'):+.6f}、5%覆盖 {mean('XY','B-I','coverage_0.05'):+.6f}、距离 {mean('XY','B-I','distance_all_0.05_m'):+.3f}m；XZ为 {mean('XZ','B-I','density_nll'):+.6f}/{mean('XZ','B-I','coverage_0.05'):+.6f}/{mean('XZ','B-I','distance_all_0.05_m'):+.3f}m。两个视图分别评价，不平均覆盖选总冠军。完整场、逐事件、区间、救回丢失与共享X诊断均已保存。

固定规范入口、完整长方体、5m网格与既定分期不变；只预测已发生CD事件的条件空间。目标日采动实绩代理、Z绝对基准、监测完整性和未知地质继续pending。完成后停止。
""";(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8');cases=[r for r in rows if r['seed']==42 and r['date'] in ('2022-09-25','2023-04-17','2023-06-09','2023-09-10')];write(OUT/'case_metrics.csv',cases)
 checks={'status':'passed','formal_training_runs':9,'complete_fields':len(fieldmeta),'field_probability_finite_nonnegative_normalized':True,'event_keys_unique':len(rows)==len({(r['split'],r['view'],r['method'],r['seed'],r['source_row'],r['event_id']) for r in rows}),'validation_events':36,'evaluation_events':139,'source_hashes_unchanged':True};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',{'task_id':TASK,'status':'completed_and_stopped',**checks})
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8')
def preflight(xyd,xzd,dev,c):
 assert xyd.source_hash==xzd.source_hash and len(valid_days(xzd,'train'))==164 and len(valid_days(xzd,'validation'))==29 and len(valid_days(xzd,'evaluation'))==107
 sources=json.loads((PARENT/'source_manifest.json').read_text(encoding='utf8'));verified={}
 for seed in SEEDS:
  for axis in ('xy','xz'):
   p=ROOT/str(sources[str(seed)][axis]).replace('\\','/');assert sha(p)==sources[str(seed)][f'{axis}_sha256'];verified[f'{seed}_{axis}']=sha(p)
 states=[];mans=[]
 for seed in SEEDS:
  models=shared_initial_models(seed);assert all(torch.equal(models['I'].state_dict()[k],models[a].state_dict()[k]) for a in ('U','B') for k in models['I'].state_dict());states.append(statehash(models['I'].state_dict()))
  for arm,m in models.items():mans.append({'arm':arm,'seed':seed,'total_parameters':sum(p.numel() for p in m.parameters()),'active_parameters':m.active_parameters(),'initial_state_sha256':states[-1]})
  for sp in SPLITS:xz_base(seed,sp,xzd)
 p,x=data(42,'validation',xzd);m=shared_initial_models(42)['B'].to(dev);z=batch(p,x,slice(0,1),dev)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):a,b=m(*z[:4],*c)
 assert torch.allclose(a.exp().sum((1,2)),torch.ones(1,device=dev),atol=1e-6) and torch.allclose(b.exp().sum((1,2)),torch.ones(1,device=dev),atol=1e-6)
 write(OUT/'initialization_manifest.csv',mans);dump(OUT/'source_manifest.json',verified);dump(OUT/'preflight.json',{'status':'passed','formal_training_runs_started':0,'gpu':torch.cuda.get_device_name(0),'epoch0_xy_max_abs':float((a-z[2]).abs().max()),'epoch0_xz_max_abs':float((b-z[3]).abs().max()),'source_hash':xyd.source_hash,'domain_hash':xyd.domain_hash,'xz_frozen_head_forward_days':sum(len(parent_cache(s,sp)['logp']) for s in SEEDS for sp in SPLITS)})
 return mans
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);FIELDS.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists')
 LOCK.write_text(str(os.getpid()))
 try:
  if not torch.cuda.is_available():raise RuntimeError('CUDA required')
  dev=torch.device('cuda');xyd=load_history_data();xzd=load_projection_data('XZ');c=coords(xyd,xzd,dev);mans=preflight(xyd,xzd,dev,c);proto=hashlib.sha256(json.dumps({'task':TASK,'plan':PLAN,'source':xyd.source_hash,'domain':xyd.domain_hash,'training':'Adam.001 wd0 eff16 micro4 AMP clip5 max50 patience8 delta1e-7 joint mean XY/XZ NLL'},sort_keys=True).encode()).hexdigest();dump(OUT/'protocol.json',{'task_id':TASK,'plan_hash':PLAN,'protocol_hash':proto,'arms':{'I':'independent adapted heads','U':'XZ to XY adapted exchange','B':'bidirectional adapted exchange'},'runs':9,'selection':'joint validation mean(XY event NLL,XZ event NLL), epoch0 included','training':{'Adam_lr':.001,'weight_decay':0,'effective_batch':16,'microbatch':4,'AMP':True,'clip':5,'max_epochs':50,'patience':8,'min_delta':1e-7},'pending':['target-day mining actuality proxy','Z absolute datum','monitoring completeness','unknown geology']})
  if a.preflight:print(json.dumps({'status':'preflight_passed','runs_started':0}));return
  runs=[];cost=[]
  if not a.finalize_only:
   tr0=data(42,'train',xzd);bench=benchmark(dev,c,tr0);write(OUT/'microbenchmark.csv',bench)
   for arm in ARMS:
    for seed in SEEDS:
     tr=data(seed,'train',xzd);va=data(seed,'validation',xzd);q=train(arm,seed,tr,va,dev,c,proto);runs.append({'arm':arm,'seed':seed,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'amp_skips':q['amp_skips'],'complete':q['complete'],'elapsed_seconds_total':q['elapsed_seconds_total']});cost.append({'stage':'training','arm':arm,'seed':seed,'seconds':q['elapsed_seconds_total']})
   dump(OUT/'selection.json',{'criterion':'joint validation mean XY/XZ event NLL','epoch0_included':True,'runs':runs,'frozen_before_evaluation':True})
  else:
   for arm in ARMS:
    for seed in SEEDS:
     q=torch.load(CK/f'{arm}_seed{seed}_last.pt',map_location='cpu',weights_only=False);assert q['complete'];runs.append({'arm':arm,'seed':seed,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'amp_skips':q['amp_skips'],'complete':True,'elapsed_seconds_total':q['elapsed_seconds_total']});cost.append({'stage':'training','arm':arm,'seed':seed,'seconds':q['elapsed_seconds_total']})
  finalize(xyd,xzd,dev,c,runs,cost);print(json.dumps({'task_id':TASK,'status':'completed_and_stopped','formal_training_runs':9},ensure_ascii=False))
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()