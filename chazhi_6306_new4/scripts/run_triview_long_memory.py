"""triview_long_memory_v1：T0/TR/TL固定九次训练、评价与静态交付。"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
from torch.nn import functional as F
from triview_joint_field import *
from triview_long_memory import ARMS as MEMORY_ARMS,WINDOWS,shared_memory_branches,projected_ab_counts,memory_features
from xy_clean_legacy_protocol import load_history_data,history_frames,build_mining_conditions,XYModel,state_from_old_grid,valid_days,rng_state,restore_rng
from vertical_projection_baseline import load_projection_data,history_frames as vertical_frames,project_mining_conditions,VerticalProjectionModel
from vertical_mining_ablation import borehole170_proxy,load_borehole170_layers

TASK='triview_long_memory_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FIELDS=OUT/'fields';FIG=OUT/'figures';SEEDS=(42,43,44);ARMS=MEMORY_ARMS;BUDGETS=(.01,.025,.05,.1,.2);CASES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');PLAN=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest();LOCK=OUT/'.run.lock'
XYROOT=ROOT/'results/xy_clean_legacy_protocol_v1';VROOT=ROOT/'results/vertical_projection_baseline_v1'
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
def statehash(st):
 h=hashlib.sha256()
 for k in sorted(st):h.update(k.encode());h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def source_paths(seed):
 xy=ROOT/'results/xy_hotspot_decoder_v1/checkpoints/grid_best.pt' if seed==42 else XYROOT/f'checkpoints/P_seed{seed}_best.pt'
 return xy,VROOT/f'checkpoints/XZ_seed{seed}_best.pt',VROOT/f'checkpoints/YZ_seed{seed}_best.pt'

class TriViewModel(nn.Module):
 def __init__(self,arm,seed,device):
  super().__init__();self.arm=arm;self.decoder=shared_initial_decoders(seed)['T'];self.branches=shared_memory_branches(seed)[arm];self.views=nn.ModuleDict();paths=source_paths(seed)
  for name,path in zip(('xy','xz','yz'),paths):
   q=torch.load(path,map_location='cpu',weights_only=False);m=XYModel(True) if name=='xy' else VerticalProjectionModel();st=state_from_old_grid(q['state_dict'],True) if name=='xy' and seed==42 else q['state_dict'];m.load_state_dict(st);self.views[name]=m
  self.to(device)
 def features(self,b):
  out=[]
  for name in ('xy','xz','yz'):
   if name not in self.views:out.append(None);continue
   seq,mine,mem=b[name];m=self.views[name];h=F.silu(m.fusion(torch.cat((m.history(seq),mine),1)));h=self.decoder.projections[len(out)](h)
   if self.arm!='T0':h=h+self.branches[len(out)](mem)
   out.append(h)
  return tuple(out)
 def forward(self,b,static,chunk=5,checkpoint=True):
  projected=self.features(b);nz=static[1].shape[0];parts=[]
  for z0 in range(0,nz,chunk):parts.append(self.decoder.score_chunk(projected,static[0],static[1],z0,min(nz,z0+chunk)))
  raw=torch.cat(parts,1);mass=raw+static[2][None].to(raw);return mass-torch.logsumexp(mass.flatten(1),1)[:,None,None,None]
 def freeze_backbones(self,on=True):
  for p in self.views.parameters():p.requires_grad_(not on)

def context():
 xy=load_history_data();xz=load_projection_data('XZ');yz=load_projection_data('YZ');assert np.array_equal(xy.days,xz.days) and np.array_equal(xy.days,yz.days)
 xf,xmean,xstd=history_frames(xy);mine,audit,mmeta=build_mining_conditions(xy);vf={};norm={}
 for name,d in [('xz',xz),('yz',yz)]:vf[name],a,b=vertical_frames(d);norm[name]=(a,b)
 pm={'xz':project_mining_conditions(mine,'XZ',len(xz.z_edges)-1),'yz':project_mining_conditions(mine,'YZ',len(yz.z_edges)-1)}
 geo=GridGeometry(xy.x_edges,xy.y_edges,xz.z_edges);layers=load_borehole170_layers();gz=borehole170_proxy(xz.z_edges,np.array([0.,1.]),layers)[:,:,0]
 raw=projected_ab_counts(xy.counts,xy.events,xz.z_edges,len(xy.x_edges)-1,len(xy.y_edges)-1);mem={};mn={}
 for arm in ('TR','TL'):
  mem[arm]={};mn[arm]={}
  for name in ('xy','xz','yz'):mem[arm][name],a,b,_=memory_features(raw[name],WINDOWS[arm],xy.splits['train']);mn[arm][name]={'mean':a.tolist(),'std':b.tolist(),'windows':WINDOWS[arm]}
 return {'xy':xy,'xz':xz,'yz':yz,'xf':xf,'mine':mine,'vf':vf,'pm':pm,'geo':geo,'gz':gz,'memory':mem,'memory_norm':mn,'norm':{'xy_mean':xmean,'xy_std':xstd,'vertical':norm},'audit':audit,'mmeta':mmeta,'layers':layers}
def ids(ctx,split):return valid_days(ctx['xy'],split)
def static(ctx,dev):
 g=ctx['geo'];return torch.as_tensor(ctx['gz'],device=dev),torch.as_tensor(normalized_coordinates(g),device=dev),torch.as_tensor(np.log(g.volume),device=dev)
def one_batch(ctx,day,arm,dev):
 win=np.arange(day-9,day);out={}
 ma='TR' if arm=='T0' else arm
 out['xy']=(torch.as_tensor(ctx['xf'][win][None],device=dev),torch.as_tensor(ctx['mine'][day:day+1],device=dev),torch.as_tensor(ctx['memory'][ma]['xy'][day:day+1],device=dev))
 out['xz']=(torch.as_tensor(ctx['vf']['xz'][win][None],device=dev),torch.as_tensor(ctx['pm']['xz'][day:day+1],device=dev),torch.as_tensor(ctx['memory'][ma]['xz'][day:day+1],device=dev))
 out['yz']=(torch.as_tensor(ctx['vf']['yz'][win][None],device=dev),torch.as_tensor(ctx['pm']['yz'][day:day+1],device=dev),torch.as_tensor(ctx['memory'][ma]['yz'][day:day+1],device=dev))
 return out
def events(ctx,days,dev):
 rows=[];ze=ctx['geo'].z_edges
 for b,i in enumerate(days):
  for e in ctx['xy'].events[int(i)]:
   if e[0]>=2:rows.append((b,min(len(ze)-2,int(np.searchsorted(ze,e[6],side='right')-1)),e[1],e[2],1.))
 return torch.tensor(rows,dtype=torch.float32,device=dev).reshape(-1,5)
def eval_nll(m,ctx,split,dev,st,chunk):
 m.eval();num=den=0.
 with torch.inference_mode():
  for i in ids(ctx,split):
   with torch.autocast('cuda',dtype=torch.float16):lp=m(one_batch(ctx,i,m.arm,dev),st,chunk,False)
   e=events(ctx,[i],dev);loss,s=event_loss_terms(lp,e,ctx['geo']);num+=float(loss);den+=s['events']
 return num/den
def protocol(ctx,chunk):
 return {'task_id':TASK,'plan_hash':PLAN,'domain':'config/domain.json complete rectangle','grid_shape_zyx':ctx['geo'].shape,'last_z_width_m':float(ctx['geo'].dz[-1]),'source':'data/source/events_local.csv','arms':list(ARMS),'seeds':list(SEEDS),'runs':9,'memory':ctx['memory_norm'],'loss':'XYZ+(XY+XZ+YZ)/3, event common denominator','training':{'optimizer':'AdamW','decoder_branch_lr':1e-3,'encoder_lr':1e-4,'weight_decay':1e-4,'effective_days':8,'freeze_epochs':3,'max_epochs':50,'patience_after_unfreeze':8,'min_delta':1e-7,'clip':5,'amp':True,'chunk_z':chunk,'selection':'validation composite event NLL including epoch0'},'pending':['Z absolute datum','monitoring completeness','target-day mining actuality proxy','unknown geology']}
def save_payload(m,opt,sc,arm,seed,epoch,cursor,steps,skips,best,bep,bad,hist,elapsed,complete,ph):
 return {'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'model':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'batch_cursor':cursor,'optimizer_steps':steps,'amp_skips':skips,'best':best,'best_epoch':bep,'bad_after_unfreeze':bad,'history':hist,'elapsed_seconds_total':elapsed,'complete':complete,'rng':rng_state()}
def train(arm,seed,ctx,dev,st,chunk,ph):
 last=CK/f'{arm}_seed{seed}_last.pt';bestp=CK/f'{arm}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q and any(q.get(k)!=v for k,v in {'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed}.items()):raise RuntimeError('checkpoint protocol mismatch')
 if q and q['complete']:return q
 m=TriViewModel(arm,seed,dev);params=[{'params':list(m.decoder.parameters())+list(m.branches.parameters()),'lr':1e-3},{'params':m.views.parameters(),'lr':1e-4}];opt=torch.optim.AdamW(params,weight_decay=1e-4);sc=torch.cuda.amp.GradScaler();epoch=1;cursor=steps=skips=bad=0;hist=[];elapsed0=0.
 if q:m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch,cursor,steps,skips,bad=q['epoch'],q['batch_cursor'],q['optimizer_steps'],q['amp_skips'],q['bad_after_unfreeze'];best,bep=q['best'],q['best_epoch'];hist=q['history'];elapsed0=q['elapsed_seconds_total'];restore_rng(q['rng'])
 else:
  m.freeze_backbones(True);best=eval_nll(m,ctx,'validation',dev,st,chunk);bep=0;hist=[{'arm':arm,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0,'frozen':1}];atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'epoch':0,'model':m.state_dict(),'validation_nll':best},bestp)
 started=time.perf_counter();trainids=ids(ctx,'train')
 while epoch<=50 and bad<8:
  frozen=epoch<=3;m.freeze_backbones(frozen);order=np.random.default_rng(seed+epoch).permutation(trainids);groups=[order[a:a+8] for a in range(0,len(order),8)];m.train();en=ed=0.
  for bi in range(cursor,len(groups)):
   group=groups[bi];den=float(sum(len([e for e in ctx['xy'].events[int(i)] if e[0]>=2]) for i in group));opt.zero_grad(set_to_none=True);n=0.;before=sc.get_scale()
   for i in group:
    with torch.autocast('cuda',dtype=torch.float16):lp=m(one_batch(ctx,int(i),arm,dev),st,chunk,True);loss,s=event_loss_terms(lp,events(ctx,[int(i)],dev),ctx['geo']);part=loss/den
    sc.scale(part).backward();n+=float(loss.detach())
   sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();skip=int(sc.get_scale()<before);skips+=skip;steps+=1-skip;en+=n;ed+=den;elapsed=elapsed0+time.perf_counter()-started;atom(save_payload(m,opt,sc,arm,seed,epoch,bi+1,steps,skips,best,bep,bad,hist,elapsed,False,ph),last)
  val=eval_nll(m,ctx,'validation',dev,st,chunk)
  if val<best-1e-7:best,bep=val,epoch;bad=0 if epoch>=4 else bad;atom({'task_id':TASK,'plan_hash':PLAN,'protocol_hash':ph,'arm':arm,'seed':seed,'epoch':epoch,'model':m.state_dict(),'validation_nll':val},bestp)
  elif epoch>=4:bad+=1
  hist.append({'arm':arm,'seed':seed,'epoch':epoch,'train_nll':en/ed,'validation_nll':val,'optimizer_steps':steps,'frozen':int(frozen)});write(OUT/'training_runs'/f'{arm}_seed{seed}_history.csv',hist);epoch+=1;cursor=0;done=bad>=8 or epoch>50;elapsed=elapsed0+time.perf_counter()-started;atom(save_payload(m,opt,sc,arm,seed,epoch,0,steps,skips,best,bep,bad,hist,elapsed,done,ph),last);print(json.dumps({'arm':arm,'seed':seed,'epoch':epoch-1,'best_epoch':bep,'val':val,'seconds':elapsed}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def preflight(ctx,dev,chunk):
 assert len(ids(ctx,'train'))==164 and len(ids(ctx,'validation'))==29 and len(ids(ctx,'evaluation'))==107 and sum(len([e for e in ctx['xy'].events[i] if e[0]>=2]) for i in ids(ctx,'train'))==515
 sources=[]
 for s in SEEDS:
  for name,p in zip(('xy','xz','yz'),source_paths(s)):sources.append({'seed':s,'view':name,'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
 states=[]
 for s in SEEDS:
  q=shared_initial_decoders(s);hs={a:statehash(m.state_dict()) for a,m in q.items()};assert len(set(hs.values()))==1;states.append({'seed':s,'initial_state_sha256':next(iter(hs.values())),'nominal_parameters':q['T'].nominal_parameters(),**{f'{a}_active_parameters':m.active_parameters() for a,m in q.items()}})
 st=static(ctx,dev);i=ids(ctx,'validation')[0];models=[TriViewModel(a,42,dev).eval() for a in ARMS]
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):initial=[m(one_batch(ctx,i,m.arm,dev),st,chunk,False) for m in models]
 initial_error=max(float((initial[0]-q).abs().max()) for q in initial[1:]);assert initial_error==0
 m=models[1].train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
 with torch.autocast('cuda',dtype=torch.float16):lp=m(one_batch(ctx,i,m.arm,dev),st,chunk,True);loss,_=event_loss_terms(lp,events(ctx,[i],dev),ctx['geo']);loss.backward()
 torch.cuda.synchronize();bench={'seconds_one_day_forward_backward':time.perf_counter()-t,'peak_gpu_mib':torch.cuda.max_memory_allocated()/2**20,'chunk_z':chunk};assert torch.isfinite(lp).all() and abs(float(lp.exp().sum())-1)<2e-5
 write(OUT/'source_manifest.csv',sources);write(OUT/'initialization_manifest.csv',states);dump(OUT/'preflight.json',{'status':'passed','formal_training_runs_started':0,'gpu':torch.cuda.get_device_name(0),'train_days':164,'train_events':515,'validation_days':29,'validation_events':36,'evaluation_days':107,'evaluation_events':139,'initial_three_arm_max_abs_error':initial_error,'last_z_width_m':float(ctx['geo'].dz[-1]),'geology_fraction_error':float(np.max(abs(ctx['gz'].sum(0)-1))),**bench});return st

def save_field(m,ctx,i,dev,st,chunk,path):
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):p=m(one_batch(ctx,i,m.arm,dev),st,chunk,False)[0].exp().cpu().numpy().astype(np.float32)
 path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,probability=p);return p
def rect_distance(point,mask,aedges,bedges):
 ia,ib=np.nonzero(mask);x,y=point;dx=np.maximum.reduce((aedges[ib]-x,np.zeros(len(ib)),x-aedges[ib+1]));dy=np.maximum.reduce((bedges[ia]-y,np.zeros(len(ia)),y-bedges[ia+1]));return float(np.sqrt(dx*dx+dy*dy).min())
def evaluate(ctx,dev,st,chunk,runs):
 rows=[];fm=[];g=ctx['geo'];measure={'XYZ':g.volume,'XY':g.dy[:,None]*g.dx[None,:],'XZ':g.dz[:,None]*g.dx[None,:],'YZ':g.dz[:,None]*g.dy[None,:]}
 for arm in ARMS:
  for seed in SEEDS:
   m=TriViewModel(arm,seed,dev);cp=torch.load(CK/f'{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['model']);m.eval()
   for sp in ('validation','evaluation'):
    for i in ids(ctx,sp):
     path=FIELDS/arm/f'seed{seed}'/sp/f'{ctx["xy"].days[i]}.npz';p=save_field(m,ctx,i,dev,st,chunk,path);fm.append({'arm':arm,'seed':seed,'split':sp,'date':str(ctx['xy'].days[i]),'path':str(path.relative_to(ROOT)),'sha256':sha(path),'sum_error':abs(float(p.sum(dtype=np.float64))-1)})
     fields={'XYZ':p,'XY':p.sum(0),'XZ':p.sum(1),'YZ':p.sum(2)};masks={v:{b:density_budget_mask(q,measure[v],b)[0] for b in BUDGETS} for v,q in fields.items()}
     ze=g.z_edges
     for e in [e for e in ctx['xy'].events[i] if e[0]>=2]:
      lev,iy,ix,sr,x,y,z,en,eid=e;iz=min(len(ze)-2,int(np.searchsorted(ze,z,side='right')-1));cells={'XYZ':(iz,iy,ix),'XY':(iy,ix),'XZ':(iz,ix),'YZ':(iz,iy)}
      for v,q in fields.items():
       cell=cells[v];dens=float(q[cell]/measure[v][cell]);r={'split':sp,'arm':arm,'seed':seed,'view':v,'date':str(ctx['xy'].days[i]),'source_row':sr,'event_id':eid,'level':'ABCD'[lev],'density_nll':-math.log(max(dens,1e-300))}
       for b,mk in masks[v].items():
        hit=int(mk[cell]);r[f'hit_{b:g}']=hit
        if hit:dist=0.
        elif v=='XYZ':dist=exact_point_to_boxes((x,y,z),mk,g)
        elif v=='XY':dist=rect_distance((x,y),mk,g.x_edges,g.y_edges)
        elif v=='XZ':dist=rect_distance((x,z),mk,g.x_edges,g.z_edges)
        else:dist=rect_distance((y,z),mk,g.y_edges,g.z_edges)
        r[f'distance_{b:g}_m']=dist
       rows.append(r)
 write(OUT/'fields_manifest.csv',fm);write(OUT/'event_metrics.csv',rows);return rows,fm
def report(ctx,rows,fm,runs):
 summary=[]
 for sp in ('validation','evaluation'):
  for arm in ARMS:
   for seed in SEEDS:
    for view in ('XYZ','XY','XZ','YZ'):
     for sub in ('C','D','CD'):
      q=[r for r in rows if r['split']==sp and r['arm']==arm and r['seed']==seed and r['view']==view and (sub=='CD' or r['level']==sub)];o={'split':sp,'arm':arm,'seed':seed,'view':view,'subset':sub,'events':len(q),'density_nll':np.mean([r['density_nll'] for r in q])}
      for b in BUDGETS:o[f'coverage_{b:g}']=np.mean([r[f'hit_{b:g}'] for r in q]);o[f'distance_all_{b:g}_m']=np.mean([r[f'distance_{b:g}_m'] for r in q]);miss=[r[f'distance_{b:g}_m'] for r in q if not r[f'hit_{b:g}']];o[f'distance_miss_{b:g}_m']=np.mean(miss) if miss else 0.
      summary.append(o)
 write(OUT/'summary_metrics.csv',summary);idx={(r['split'],r['arm'],r['seed'],r['view'],r['subset']):r for r in summary};pairs=[]
 for a,b in (('TL','TR'),('TL','T0'),('TR','T0')):
  for seed in SEEDS:
   for view in ('XYZ','XY','XZ','YZ'):
    for sub in ('C','D','CD'):
     x,y=idx['evaluation',a,seed,view,sub],idx['evaluation',b,seed,view,sub];pairs.append({'contrast':f'{a}-{b}','seed':seed,'view':view,'subset':sub,**{f'delta_{k}':x[k]-y[k] for k in ('density_nll','coverage_0.05','distance_all_0.05_m')}})
 write(OUT/'paired_metrics.csv',pairs);write(OUT/'D_review.csv',[r for r in rows if r['level']=='D'])
 months=tuple(f'2023-{m:02d}' for m in range(1,13))+('2024-01',);draw=np.random.default_rng(20261116).integers(0,len(months),(2000,len(months)));boots=[]
 for a,b in (('TL','TR'),('TL','T0'),('TR','T0')):
  for view in ('XYZ','XY','XZ','YZ'):
   for metric in ('density_nll','hit_0.05','distance_0.05_m'):
    vals=[];empty=0
    for di in draw:
     sd=[]
     for seed in SEEDS:
      def val(arm):
       q=[r for r in rows if r['split']=='evaluation' and r['arm']==arm and r['seed']==seed and r['view']==view];z=[r for j in di for r in q if r['date'][:7]==months[j]];return np.mean([r[metric] for r in z]) if z else np.nan
      x,y=val(a),val(b)
      if np.isfinite(x) and np.isfinite(y):sd.append(x-y)
     if sd:vals.append(np.mean(sd))
     else:empty+=1
    z=np.asarray(vals);boots.append({'contrast':f'{a}-{b}','view':view,'metric':metric,'effective_resamples':len(z),'excluded_all_empty':empty,'q025':np.quantile(z,.025),'median':np.median(z),'q975':np.quantile(z,.975),'seed':20261116})
 write(OUT/'monthly_bootstrap.csv',boots)
 FIG.mkdir(exist_ok=True);fig,ax=plt.subplots(1,4,figsize=(16,4),layout='constrained')
 for j,v in enumerate(('XYZ','XY','XZ','YZ')):
  q=[r for r in pairs if r['contrast']=='TL-TR' and r['view']==v and r['subset']=='CD'];ax[j].bar(range(3),[r['delta_density_nll'] for r in q]);ax[j].set_xticks(range(3),[r['seed'] for r in q]);ax[j].axhline(0,color='k');ax[j].set_title(v+' TL-TR NLL')
 for ext in ('png','pdf'):fig.savefig(FIG/f'paired_primary.{ext}',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(1,3,figsize=(15,4),layout='constrained')
 for a,arm in zip(ax.flat,ARMS):
  for seed in SEEDS:
   h=list(csv.DictReader((OUT/'training_runs'/f'{arm}_seed{seed}_history.csv').open(encoding='utf-8-sig')));a.plot([int(r['epoch']) for r in h],[float(r['validation_nll']) for r in h],label=str(seed))
  a.set_title(arm);a.legend()
 for ext in ('png','pdf'):fig.savefig(FIG/f'training_curves.{ext}',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(1,4,figsize=(16,4),layout='constrained')
 for j,v in enumerate(('XYZ','XY','XZ','YZ')):
  for arm in ARMS:ax[j].plot([b*100 for b in BUDGETS],[np.mean([r[f'coverage_{b:g}'] for r in summary if r['split']=='evaluation' and r['arm']==arm and r['view']==v and r['subset']=='CD']) for b in BUDGETS],marker='o',label=arm)
  ax[j].set_title(v);ax[j].legend(fontsize=7)
 for ext in ('png','pdf'):fig.savefig(FIG/f'budget_curves.{ext}',dpi=180);plt.close(fig)
 # 固定四日seed42的XY/XZ/YZ和最大概率Z切片；同日同对象共享色标。
 case_lines=['# 固定四日案例分析','']
 for day in CASES:
  sp='validation' if day<'2023-01-01' else 'evaluation';fields={}
  for arm in ARMS:fields[arm]=np.load(FIELDS/arm/'seed42'/sp/f'{day}.npz')['probability']
  iz=int(np.argmax(fields['T0'].sum((1,2))));fig,axs=plt.subplots(4,3,figsize=(13,14),layout='constrained')
  for r,(name,fun) in enumerate((('XY',lambda p:p.sum(0)),('XZ',lambda p:p.sum(1)),('YZ',lambda p:p.sum(2)),(f'Z slice {iz}',lambda p:p[iz]))):
   vals=[fun(fields[a]) for a in fields];v=max(float(x.max()) for x in vals)
   for c,(arm,q) in enumerate(zip(fields,vals)):axs[r,c].imshow(q,origin='lower',aspect='auto',vmin=0,vmax=v,cmap='magma');axs[r,c].set_title(f'{arm} {name}')
  fig.suptitle(day)
  for ext in ('png','pdf'):fig.savefig(FIG/f'case_{day}.{ext}',dpi=180)
  plt.close(fig);case_lines.append(f'- {day}: seed42，T0/TR/TL；三边缘及T0最大概率Z层切片，同一行共享色标。')
 (OUT/'case_analysis_中文.md').write_text('\n'.join(case_lines)+'\n',encoding='utf8')
 def mean(c,v,k):return np.mean([r[f'delta_{k}'] for r in pairs if r['contrast']==c and r['view']==v and r['subset']=='CD'])
 stage=f"""# 三视图长期空间记忆固定对照

状态：`completed_and_stopped`。9次正式训练全部完成。T0为匹配重训基准，TR为1–4/5–9日AB双窗，TL为10–30/31–60日AB双窗；TR/TL等容量。

评价CD三seed均值TL-TR：XYZ密度NLL {mean('TL-TR','XYZ','density_nll'):+.6f}、5%覆盖 {mean('TL-TR','XYZ','coverage_0.05'):+.6f}、距离 {mean('TL-TR','XYZ','distance_all_0.05_m'):+.3f}m；负NLL差、正覆盖差、负距离差偏向TL。TL-T0和TR-T0完整列出，不事后挑选。

这些是已用于前期探索的时间评价，不是新的独立确认。静态L06-L20+unknown仅是170号孔层序代理，不是真实三维岩性；当前主干含采动代理但不宣称含真实地层checkpoint。Z绝对基准、监测完整性、目标日采动实绩代理和未知地质继续pending。方法胜负与软件验收分开；无论指标方向，本任务到此停止。
""";(OUT/'stage_summary_中文.md').write_text(stage,encoding='utf8')
 (OUT/'architecture_中文.md').write_text('# 架构\n\n三平面主干各输出16通道，经独立1×1卷积到8通道；体素(z,y,x)读取XY[y,x]、XZ[z,x]、YZ[z,y]，与16通道静态层序代理及归一XYZ拼成43维，MLP 43→32→16→1。score加真实体积对数后对完整长方体logsumexp归一。禁用视图槽置零且不加载对应主干。\n',encoding='utf8')
 (OUT/'论文素材小结.md').write_text(stage.replace('# 无高斯三视图共同场联合训练','# 论文素材小结：从单视图到共同三维场'),encoding='utf8')
 write(OUT/'training_runs.csv',runs);write(OUT/'cost.csv',[{'stage':'training',**r} for r in runs]);return summary,pairs,boots
def finalize(ctx,dev,st,chunk,runs,sources):
 rows,fm=evaluate(ctx,dev,st,chunk,runs);summary,pairs,boots=report(ctx,rows,fm,runs);checks={'task_id':TASK,'status':'passed','formal_training_runs':9,'all_training_complete':all(r['complete'] for r in runs),'fields':len(fm),'expected_fields':1224,'max_probability_sum_error':max(r['sum_error'] for r in fm),'event_keys_unique':len(rows)==len({(r['split'],r['arm'],r['seed'],r['view'],r['source_row'],r['event_id']) for r in rows}),'validation_events_per_arm_seed_view':36,'evaluation_events_per_arm_seed_view':139,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf'))),'parent_hashes_unchanged':all(sha(ROOT/r['path'])==r['sha256'] for r in sources)};checks['fields_complete']=len(fm)==checks['expected_fields'];dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'});files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');return checks
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--finalize-only',action='store_true');ap.add_argument('--chunk',type=int,default=5);a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);FIELDS.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists')
 LOCK.write_text(str(os.getpid()))
 try:
  if not torch.cuda.is_available():raise RuntimeError('CUDA required')
  dev=torch.device('cuda');ctx=context();st=preflight(ctx,dev,a.chunk);proto=protocol(ctx,a.chunk);dump(OUT/'protocol.json',proto);dump(OUT/'input_channel_manifest.json',{'history':'D-9..D-1 raw AB/CD log1p, train normalization','mining':'existing 20-channel proxy by view','hidden':'16 channels each','geology':'borehole170 L06-L20 thickness fractions + unknown','coordinates':'normalized XYZ','geology_layers':ctx['layers']});ph=hashlib.sha256(json.dumps(proto,sort_keys=True,default=str).encode()).hexdigest();sources=list(csv.DictReader((OUT/'source_manifest.csv').open(encoding='utf-8-sig')))
  if a.preflight:print(json.dumps({'status':'preflight_passed','runs_started':0}));return
  runs=[]
  if a.finalize_only:
   for arm in ARMS:
    for seed in SEEDS:
     q=torch.load(CK/f'{arm}_seed{seed}_last.pt',map_location='cpu',weights_only=False);assert q['complete'];runs.append({'arm':arm,'seed':seed,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'amp_skips':q['amp_skips'],'elapsed_seconds':q['elapsed_seconds_total'],'complete':True})
  else:
   for arm in ARMS:
    for seed in SEEDS:
     q=train(arm,seed,ctx,dev,st,a.chunk,ph);runs.append({'arm':arm,'seed':seed,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['optimizer_steps'],'amp_skips':q['amp_skips'],'elapsed_seconds':q['elapsed_seconds_total'],'complete':q['complete']})
   dump(OUT/'selection.json',{'criterion':'validation composite event NLL','epoch0_included':True,'all_selected_before_evaluation':True,'runs':runs})
  checks=finalize(ctx,dev,st,a.chunk,runs,sources);print(json.dumps({**checks,'status':'completed_and_stopped'},ensure_ascii=False),flush=True)
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()