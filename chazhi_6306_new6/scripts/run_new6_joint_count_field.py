"""Exactly nine formal runs for new6_joint_count_field_v1; no search or old checkpoints."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid,subprocess
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
# 必须在 import torch 前固定可见设备；物理卡身份随后仍做硬断言。
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
from joint_count_field import *
from triview_joint_field import GridGeometry,normalized_coordinates,density_budget_masks,exact_point_to_boxes
from xy_clean_legacy_protocol import load_history_data,history_frames,build_mining_conditions,rng_state,restore_rng
from vertical_projection_baseline import load_projection_data,history_frames as vframes,project_mining_conditions
from vertical_mining_ablation import borehole170_proxy,load_borehole170_layers

TASK='new6_joint_count_field_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FD=OUT/'fields';FIG=OUT/'figures';SEEDS=(42,43,44);BUDGETS=(.01,.025,.05,.1,.2);LOCK=OUT/'.run.lock'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n',encoding='utf8')
def write(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);ks=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(rows)
def readrows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def atom(x,p):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(x,t);os.replace(t,p)
def gpu_stats():
 try:
  q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(',')
  return {'gpu_util_percent':float(q[0]),'gpu_memory_mib':float(q[1]),'gpu_power_w':float(q[2])}
 except Exception:return {'gpu_util_percent':'NA','gpu_memory_mib':torch.cuda.memory_allocated()/2**20,'gpu_power_w':'NA'}
def statehash(st):
 h=hashlib.sha256()
 for k in sorted(st):h.update(k.encode());h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def split(day):return 'train' if day<'2022-01-01' else 'validation' if day<'2023-01-01' else 'evaluation'
def context():
 xy=load_history_data();xz=load_projection_data('XZ');yz=load_projection_data('YZ');assert np.array_equal(xy.days,xz.days) and np.array_equal(xy.days,yz.days)
 xf,xm,xs=history_frames(xy);mine,audit,meta=build_mining_conditions(xy);vf={};norm={}
 for n,d in [('xz',xz),('yz',yz)]:vf[n],a,b=vframes(d);norm[n]={'mean':a.tolist(),'std':b.tolist()}
 pm={'xz':project_mining_conditions(mine,'XZ',len(xz.z_edges)-1),'yz':project_mining_conditions(mine,'YZ',len(yz.z_edges)-1)};g=GridGeometry(xy.x_edges,xy.y_edges,xz.z_edges);layers=load_borehole170_layers();gz=borehole170_proxy(xz.z_edges,np.array([0.,1.]),layers)[:,:,0]
 ids=np.arange(9,len(xy.days));counts=np.array([[sum(e[0]<2 for e in xy.events[i]),sum(e[0]>=2 for e in xy.events[i])] for i in range(len(xy.days))],np.float32);raw=[];area=np.ones(mine.shape[-2:],np.float32);area/=area.sum()
 for i in ids:raw.append(np.r_[np.log1p(counts[i-9:i][::-1]).reshape(-1),np.einsum('cyx,yx->c',mine[i].astype(np.float32),area)])
 raw=np.asarray(raw,np.float32);sp=np.array([split(str(xy.days[i])) for i in ids]);tr=sp=='train';mean=raw[tr].mean(0);std=raw[tr].std(0);zero=std==0;std[zero]=1;H=((raw-mean)/std).astype(np.float32);pos={i:j for j,i in enumerate(ids)}
 return {'xy':xy,'xf':xf,'mine':mine,'vf':vf,'pm':pm,'geo':g,'gz':gz,'layers':layers,'ids':ids,'splits':sp,'H':H,'pos':pos,'norm':{'xy_mean':xm.tolist(),'xy_std':xs.tolist(),'vertical':norm,'count_mean':mean.tolist(),'count_std':std.tolist(),'zero_std':np.flatnonzero(zero).tolist()},'audit':audit,'meta':meta}
def ids(c,s):return c['ids'][c['splits']==s]
def static(c,d):g=c['geo'];return torch.tensor(c['gz'],device=d),torch.tensor(normalized_coordinates(g),device=d),torch.tensor(np.log(g.volume),device=d,dtype=torch.float32)
def measures(c,d):g=c['geo'];return tuple(torch.tensor(x,device=d) for x in (g.dy[:,None]*g.dx[None,:],g.dz[:,None]*g.dx[None,:],g.dz[:,None]*g.dy[None,:]))
def batch(c,i,d):
 w=np.arange(i-9,i);return {'xy':(torch.tensor(c['xf'][w][None],device=d,dtype=torch.float32),torch.tensor(c['mine'][i:i+1],device=d,dtype=torch.float32)),'xz':(torch.tensor(c['vf']['xz'][w][None],device=d,dtype=torch.float32),torch.tensor(c['pm']['xz'][i:i+1],device=d,dtype=torch.float32)),'yz':(torch.tensor(c['vf']['yz'][w][None],device=d,dtype=torch.float32),torch.tensor(c['pm']['yz'][i:i+1],device=d,dtype=torch.float32))}
def hm(c,i,d):return torch.tensor(c['H'][c['pos'][int(i)]][None],device=d)
def events(c,days,d):
 out=[];ze=c['geo'].z_edges
 for b,i in enumerate(days):
  cells={}
  for e in c['xy'].events[int(i)]:
   if e[0]<2:continue
   z=min(len(ze)-2,int(np.searchsorted(ze,e[6],side='right')-1));k=(b,z,e[1],e[2]);cells[k]=cells.get(k,0)+1
  out += [(*k,v) for k,v in cells.items()]
 return torch.tensor(out,dtype=torch.float32,device=d).reshape(-1,5)
def model(arm,seed,d):
 with torch.random.fork_rng(devices=[d.index or 0] if d.type=='cuda' else []):torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=JointCountField(arm)
 return m.to(d)
def forward_day(m,c,i,d,st,ms,spatial):return m(batch(c,int(i),d),hm(c,i,d),ms,st,5,spatial,spatial)
def criterion(m,c,s,d,st,ms):
 m.eval();total=0.
 with torch.inference_mode():
  for i in ids(c,s):
   ev=events(c,[i],d);mu,lp,_=forward_day(m,c,i,d,st,ms,len(ev)>0);total+=float(full_voxel_poisson(mu,lp,ev) if len(ev) else mu.sum())
 return total/len(ids(c,s))
def preflight(c,d,st,ms,ph):
 assert [len(ids(c,s)) for s in ('train','validation','evaluation')]==[678,365,383];assert [sum(sum(e[0]>=2 for e in c['xy'].events[i]) for i in ids(c,s)) for s in ('validation','evaluation')]==[36,139]
 init=[]
 for seed in SEEDS:
  hs={a:statehash(model(a,seed,torch.device('cpu')).state_dict()) for a in ARMS};assert len(set(hs.values()))==1;init.append({'seed':seed,'sha256':next(iter(hs.values()))})
 active=next(i for i in ids(c,'train') if sum(e[0]>=2 for e in c['xy'].events[i]));zero=next(i for i in ids(c,'train') if not sum(e[0]>=2 for e in c['xy'].events[i]));gr={}
 for arm in ARMS:
  m=model(arm,42,d);mu,_,fs=forward_day(m,c,zero,d,st,ms,False);mu.sum().backward();gr[arm+'_count_encoder']=sum(float(p.grad.abs().sum()) for p in m.views.parameters() if p.grad is not None)
  m.zero_grad(set_to_none=True);mu,lp,fs=forward_day(m,c,active,d,st,ms,True);ev=events(c,[active],d);(-lp[ev.long()[:,0],ev.long()[:,1],ev.long()[:,2],ev.long()[:,3]].sum()).backward();gr[arm+'_space_encoder']=sum(float(p.grad.abs().sum()) for p in m.views.parameters() if p.grad is not None)
 assert gr['SEP_count_encoder']==0 and gr['JOINT_count_encoder']>0 and gr['JOINT_NO_MINING_count_encoder']>0 and all(gr[a+'_space_encoder']>0 for a in ARMS)
 m=model('JOINT_NO_MINING',42,d);b=batch(c,active,d);h=hm(c,active,d);a=m(b,h,ms,st,5,False,True)[:2]
 for k in b:b[k]=(b[k][0],b[k][1]+17)
 h[:,18:]+=17;q=m(b,h,ms,st,5,False,True)[:2];assert torch.equal(a[0],q[0]) and torch.equal(a[1],q[1])
 syn=torch.tensor([[0,0,0,0,2.]],device=d);m=model('JOINT',42,d);mu,lp,_=forward_day(m,c,active,d,st,ms,True);assert torch.isfinite(full_voxel_poisson(mu,lp,syn));p=lp.exp();assert abs(float(p.sum())-1)<2e-5 and abs(float((mu[:,None,None,None]*p).sum()-mu.sum()))<2e-5
 src={'events':sha(ROOT/'data/source/events_local.csv'),'domain':sha(ROOT/'config/domain.json'),'plan':sha(ROOT/'.ai-bridge/current-plan.md'),'protocol':sha(OUT/'protocol.json')};dump(OUT/'input_manifest.json',{'source_hashes':src,'normalization':c['norm'],'mining_mask':{'JOINT_NO_MINING':['xy channels 0:20','xz channels 0:20','yz channels 0:20','count slots 18:38'],'bypasses':[]},'history':'D-9..D-1','target_day_mining':'proxy'});write(OUT/'initialization_manifest.csv',init);dump(OUT/'preflight.json',{'status':'passed','runs_started':0,'gpu':torch.cuda.get_device_name(0),'days':{'train':678,'validation':365,'evaluation':383},'gradients':gr,'last_z_width_m':float(c['geo'].dz[-1]),'source_hashes':src});return src
def train(arm,seed,c,d,st,ms,ph):
 lp=CK/f'{arm}_seed{seed}_last.pt';bp=CK/f'{arm}_seed{seed}_best.pt';q=torch.load(lp,map_location='cpu',weights_only=False) if lp.exists() else None
 if q and q['complete']:return q
 m=model(arm,seed,d);opt=torch.optim.AdamW([{'params':m.views.parameters(),'lr':1e-4},{'params':m.decoder.parameters(),'lr':1e-3},{'params':m.count_head.parameters(),'lr':1e-3}],weight_decay=1e-4);epoch=1;bad=steps=0;hist=[];elapsed0=0
 if q:m.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);epoch=q['epoch'];bad=q['bad'];steps=q['steps'];hist=q['history'];best=q['best'];bep=q['best_epoch'];elapsed0=q['elapsed'];restore_rng(q['rng'])
 else:
  best=criterion(m,c,'validation',d,st,ms);bep=0;atom({'model':m.state_dict(),'epoch':0,'criterion':best,'protocol_hash':ph},bp);hist=[{'epoch':0,'validation_full_voxel_poisson':best,'train_daily_objective':'NA','steps':0}]
 t=time.perf_counter();tr=ids(c,'train')
 while epoch<=50 and bad<8:
  order=np.random.default_rng(seed+epoch).permutation(tr);groups=[order[x:x+8] for x in range(0,len(order),8)];m.train();losses=0
  for group in groups:
   opt.zero_grad(set_to_none=True);n=len(group)
   for i in group:
    ev=events(c,[i],d);mu,logp,_=forward_day(m,c,int(i),d,st,ms,len(ev)>0);loss,_=joint_daily_loss(mu,logp,ev) if len(ev) else (mu.sum(),{});(loss/n).backward();losses+=float(loss)
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1
  val=criterion(m,c,'validation',d,st,ms)
  if val<best-1e-7:best,bep,bad=val,epoch,0;atom({'model':m.state_dict(),'epoch':epoch,'criterion':val,'protocol_hash':ph},bp)
  else:bad+=1
  elapsed=elapsed0+time.perf_counter()-t;stats=gpu_stats();hist.append({'epoch':epoch,'validation_full_voxel_poisson':val,'train_daily_objective':losses/len(tr),'steps':steps,'elapsed_seconds':elapsed,'train_days_per_second':len(tr)/max(elapsed-elapsed0,1e-9),**stats});write(OUT/'training_runs'/f'{arm}_seed{seed}_history.csv',hist);epoch+=1;q={'arm':arm,'seed':seed,'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'bad':bad,'steps':steps,'history':hist,'best':best,'best_epoch':bep,'elapsed':elapsed,'complete':bad>=8 or epoch>50,'rng':rng_state(),'protocol_hash':ph};atom(q,lp);print(json.dumps({'stage':'training','arm':arm,'seed':seed,'epoch':epoch-1,'best_epoch':bep,'val':val,'elapsed_seconds':elapsed,**stats}),flush=True)
 return q
def save_field_atomic(path,p,mu,date):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,p=p,mu=np.float32(mu),date=date)
 os.replace(tmp,path)
def valid_field(path):
 if not path.exists():return False
 try:
  with np.load(path) as z:return z['p'].shape==(75,107,304) and np.isfinite(z['p']).all() and np.isfinite(z['mu']).all()
 except (OSError,ValueError,EOFError,KeyError):return False
def rectdist(point,mask,ae,be):
 ia,ib=np.nonzero(mask)
 if not len(ia):return float('nan')
 a,b=point;da=np.maximum.reduce((ae[ib]-a,np.zeros(len(ib)),a-ae[ib+1]));db=np.maximum.reduce((be[ia]-b,np.zeros(len(ia)),b-be[ia+1]));return float(np.sqrt(da*da+db*db).min())
def evaluate_field(task,g,meas):
 arm,seed,sp,date,path,ev,p,mu=task
 if p is None:
  with np.load(path) as z:p=z['p'].astype('f4',copy=False);mu=float(z['mu'])
 else:save_field_atomic(path,p,mu,date)
 n=len(ev);cells3=[(min(len(g.z_edges)-2,int(np.searchsorted(g.z_edges,e[6],side='right')-1)),e[1],e[2]) for e in ev]
 spatial=-sum(math.log(max(float(p[z,y,x]),1e-300)) for z,y,x in cells3);mult=np.unique(cells3,axis=0,return_counts=True)[1] if n else []
 full=mu-n*math.log(mu)+spatial+sum(math.lgamma(v+1) for v in mult) if n else mu
 daily={'split':sp,'date':date,'arm':arm,'seed':seed,'truth':n,'mu':mu,'p_any':-math.expm1(-mu),'count_nll':mu-n*math.log(mu)+math.lgamma(n+1),'joint_voxel_poisson':full,'zero_day':int(n==0)}
 fm={'arm':arm,'seed':seed,'split':sp,'date':date,'path':str(path.relative_to(OUT)).replace('\\','/'),'sha256':sha(path),'p_sum_error':abs(float(p.sum(dtype=np.float64))-1),'lambda_sum_error':abs(float(p.sum(dtype=np.float64)*mu)-mu)}
 rows=[]
 if ev: # 零事件日无逐事件分母，不做四视图密度排序和距离计算。
  fs={'XYZ':p,'XY':p.sum(0),'XZ':p.sum(1),'YZ':p.sum(2)};masks={v:{b:x[0] for b,x in density_budget_masks(q,meas[v],BUDGETS).items()} for v,q in fs.items()}
  for e,(iz,iy,ix) in zip(ev,cells3):
   cells={'XYZ':(iz,iy,ix),'XY':(iy,ix),'XZ':(iz,ix),'YZ':(iz,iy)}
   for v,q in fs.items():
    cell=cells[v];r={'split':sp,'date':date,'arm':arm,'seed':seed,'view':v,'source_row':e[3],'event_id':e[8],'level':'ABCD'[e[0]],'density_nll':-math.log(max(float(q[cell]/meas[v][cell]),1e-300))}
    for b,mk in masks[v].items():
     hit=int(mk[cell]);r[f'hit_{b:g}']=hit;r[f'distance_{b:g}_m']=0 if hit else exact_point_to_boxes((e[4],e[5],e[6]),mk,g) if v=='XYZ' else rectdist((e[4],e[5]),mk,g.x_edges,g.y_edges) if v=='XY' else rectdist((e[4],e[6]),mk,g.x_edges,g.z_edges) if v=='XZ' else rectdist((e[5],e[6]),mk,g.y_edges,g.z_edges)
    rows.append(r)
 return daily,rows,fm
def evaluate(c,d,st,ms,runs):
 daily=[];event=[];fm=[];g=c['geo'];meas={'XYZ':g.volume,'XY':g.dy[:,None]*g.dx[None,:],'XZ':g.dz[:,None]*g.dx[None,:],'YZ':g.dz[:,None]*g.dy[None,:]};total=9*748;done=0;t0=last=time.perf_counter();pending=set()
 def collect(fs):
  nonlocal done,last
  for f in fs:
   a,b,z=f.result();daily.append(a);event.extend(b);fm.append(z);done+=1
  now=time.perf_counter()
  if now-last>=30 or done==total:
   rate=done/max(now-t0,1e-9);print(json.dumps({'stage':'field_evaluation','completed':done,'total':total,'fields_per_second':rate,'eta_seconds':(total-done)/rate if rate else None,**gpu_stats()}),flush=True);last=now
 with ThreadPoolExecutor(max_workers=2,thread_name_prefix='field-cpu') as pool:
  for arm in ARMS:
   for seed in SEEDS:
    m=model(arm,seed,d);m.load_state_dict(torch.load(CK/f'{arm}_seed{seed}_best.pt',map_location='cpu',weights_only=False)['model']);m.eval()
    for sp in ('validation','evaluation'):
     for i in ids(c,sp):
      date=str(c['xy'].days[i]);path=FD/arm/f'seed{seed}'/sp/f'{date}.npz';ev=[e for e in c['xy'].events[i] if e[0]>=2]
      if valid_field(path):task=(arm,seed,sp,date,path,ev,None,None)
      else:
       with torch.inference_mode():mu,lp,_=forward_day(m,c,int(i),d,st,ms,True);p=lp[0].exp().cpu().numpy().astype('f4');u=float(mu)
       task=(arm,seed,sp,date,path,ev,p,u)
      pending.add(pool.submit(evaluate_field,task,g,meas))
      if len(pending)>=4:
       finished,pending=wait(pending,return_when=FIRST_COMPLETED);collect(finished)
    del m;torch.cuda.empty_cache()
  while pending:
   finished,pending=wait(pending,return_when=FIRST_COMPLETED);collect(finished)
 daily.sort(key=lambda r:(ARMS.index(r['arm']),r['seed'],r['split'],r['date']));event.sort(key=lambda r:(ARMS.index(r['arm']),r['seed'],r['split'],r['date'],r['view'],r['source_row']));fm.sort(key=lambda r:(ARMS.index(r['arm']),r['seed'],r['split'],r['date']))
 write(OUT/'daily_predictions.csv',daily);write(OUT/'event_metrics.csv',event);write(OUT/'field_manifest.csv',fm);return daily,event,fm
def reports(c,daily,event,fm,runs,src):
 g=c['geo'];summary=[]
 for sp in ('validation','evaluation'):
  for arm in ARMS:
   for seed in SEEDS:
    q=[r for r in daily if r['split']==sp and r['arm']==arm and r['seed']==seed];y=np.array([r['truth'] for r in q]);mu=np.array([r['mu'] for r in q]);base={'split':sp,'arm':arm,'seed':seed,'days':len(q),'count_nll':np.mean([r['count_nll'] for r in q]),'joint_voxel_poisson':np.mean([r['joint_voxel_poisson'] for r in q]),'mae':np.mean(abs(mu-y)),'rmse':np.sqrt(np.mean((mu-y)**2)),'brier':np.mean((1-np.exp(-mu)-(y>0))**2)}
    for view in ('XYZ','XY','XZ','YZ'):
     z=[r for r in event if r['split']==sp and r['arm']==arm and r['seed']==seed and r['view']==view];summary.append({**base,'view':view,'events':len(z),'density_nll':np.mean([r['density_nll'] for r in z]),**{f'coverage_{b:g}':np.mean([r[f"hit_{b:g}"] for r in z]) for b in BUDGETS},**{f'distance_{b:g}_m':np.mean([r[f"distance_{b:g}_m"] for r in z]) for b in BUDGETS}})
 write(OUT/'summary_metrics.csv',summary);pairs=[]
 for contrast,a,b in [('JOINT-SEP','JOINT','SEP'),('JOINT-JOINT_NO_MINING','JOINT','JOINT_NO_MINING')]:
  for seed in SEEDS:
   for view in ('XYZ','XY','XZ','YZ'):
    x=next(r for r in summary if r['split']=='evaluation' and r['arm']==a and r['seed']==seed and r['view']==view);y=next(r for r in summary if r['split']=='evaluation' and r['arm']==b and r['seed']==seed and r['view']==view);pairs.append({'contrast':contrast,'seed':seed,'view':view,**{f'delta_{k}':x[k]-y[k] for k in ('joint_voxel_poisson','count_nll','mae','rmse','brier','density_nll','coverage_0.05','distance_0.05_m')}})
 write(OUT/'paired_metrics.csv',pairs)
 rng=np.random.default_rng(20261117);months=sorted({r['date'][:7] for r in daily if r['split']=='evaluation'});boot=[]
 for con,a,b in [('JOINT-SEP','JOINT','SEP'),('JOINT-JOINT_NO_MINING','JOINT','JOINT_NO_MINING')]:
  for metric in ('joint_voxel_poisson','count_nll'):
   vals=[]
   for _ in range(2000):
    draw=rng.choice(months,len(months));sd=[]
    for s in SEEDS:
     def av(arm):return np.mean([r[metric] for mo in draw for r in daily if r['split']=='evaluation' and r['arm']==arm and r['seed']==s and r['date'][:7]==mo])
     sd.append(av(a)-av(b))
    vals.append(np.mean(sd))
   boot.append({'contrast':con,'metric':metric,'resamples':2000,'seed':20261117,'q025':np.quantile(vals,.025),'median':np.median(vals),'q975':np.quantile(vals,.975)})
 write(OUT/'monthly_bootstrap.csv',boot);FIG.mkdir(exist_ok=True)
 def save(n,fig):
  for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=180,bbox_inches='tight')
  plt.close(fig)
 for sp in ('validation','evaluation'):
  fig,ax=plt.subplots(figsize=(12,4));q=[r for r in daily if r['split']==sp and r['arm']=='JOINT' and r['seed']==42];ax.plot([r['date'] for r in q],[r['truth'] for r in q],label='真实次数',c='k');ax.plot([r['date'] for r in q],[r['mu'] for r in q],label='JOINT μ');ax.set_xticks([]);ax.set_ylabel('C+D 次数');ax.legend();save('01_daily_'+sp,fig)
 fig,ax=plt.subplots(figsize=(8,4));q=[r for r in pairs if r['view']=='XYZ'];ax.bar(range(len(q)),[r['delta_joint_voxel_poisson'] for r in q]);ax.set_xticks(range(len(q)),[f"{r['contrast']} s{r['seed']}" for r in q],rotation=45,ha='right');ax.axhline(0,c='k');ax.set_ylabel('Δ联合体素Poisson');save('03_primary_contrasts',fig)
 fig,ax=plt.subplots(figsize=(8,4));
 for arm in ARMS:
  q=[r for r in summary if r['split']=='evaluation' and r['arm']==arm and r['view']=='XYZ'];ax.plot(np.array(BUDGETS)*100,[np.mean([r[f'coverage_{b:g}'] for r in q]) for b in BUDGETS],marker='o',label=arm)
 ax.set(xlabel='体积预算 %',ylabel='事件覆盖');ax.legend();save('04_budget_curves',fig)
 hs=[]
 for arm in ARMS:
  for seed in SEEDS:
   h=list(csv.DictReader((OUT/'training_runs'/f'{arm}_seed{seed}_history.csv').open(encoding='utf-8-sig')));hs.append((arm,seed,h))
 fig,ax=plt.subplots(figsize=(8,4));[ax.plot([int(r['epoch']) for r in h],[float(r['validation_full_voxel_poisson']) for r in h],label=f'{a}-{s}') for a,s,h in hs];ax.legend(ncol=3,fontsize=7);ax.set(xlabel='epoch',ylabel='验证全日联合Poisson');save('05_training_curves',fig)
 cases=['2022-09-25','2023-04-17','2023-06-09','2023-09-10','2022-01-01','2023-01-01']
 for j,day in enumerate(cases):
  sp=split(day);arr={a:np.load(FD/a/'seed42'/sp/f'{day}.npz') for a in ARMS};fig,axs=plt.subplots(3,3,figsize=(12,9));vals={(a,v):(arr[a]['p']*float(arr[a]['mu'])).sum(axis) for a in ARMS for v,axis in [('XY',0),('XZ',1),('YZ',2)]}
  truth=[e for e in c['xy'].events[np.flatnonzero(c['xy'].days==day)[0]] if e[0]>=2]
  case_dir=OUT/'case_fields'/day;case_dir.mkdir(parents=True,exist_ok=True)
  for a in ARMS:
   lam=arr[a]['p']*float(arr[a]['mu']);np.savez_compressed(case_dir/f'{a}_seed42_lambda_truth.npz',lambda_xyz=lam.astype('f4'),mu=arr[a]['mu'],date=day,truth=np.asarray([[e[4],e[5],e[6],e[0],e[3]] for e in truth],dtype=np.float64),x_edges=g.x_edges,y_edges=g.y_edges,z_edges=g.z_edges)
  for col,v in enumerate(('XY','XZ','YZ')):
   vmax=max(vals[a,v].max() for a in ARMS)
   extent={'XY':(g.x_edges[0],g.x_edges[-1],g.y_edges[0],g.y_edges[-1]),'XZ':(g.x_edges[0],g.x_edges[-1],g.z_edges[0],g.z_edges[-1]),'YZ':(g.y_edges[0],g.y_edges[-1],g.z_edges[0],g.z_edges[-1])}[v]
   for row,a in enumerate(ARMS):
    im=axs[row,col].imshow(vals[a,v],origin='lower',aspect='auto',extent=extent,vmin=0,vmax=vmax,cmap='magma');axs[row,col].set_title(f'{a} {v}；真值 {len(truth)} 次；μ={float(arr[a]["mu"]):.2f}')
    for e in truth:
     xx,yy=(e[4],e[5]) if v=='XY' else (e[4],e[6]) if v=='XZ' else (e[5],e[6]);axs[row,col].scatter(xx,yy,marker='o' if e[0]==2 else 'x',facecolors='none' if e[0]==2 else None,edgecolors='cyan' if e[0]==2 else None,c='cyan' if e[0]!=2 else None,s=28,label='C圆/D叉' if row==0 and col==0 else None)
    axs[row,col].set_xlabel('X / m' if v!='YZ' else 'Y / m');axs[row,col].set_ylabel('Y / m' if v=='XY' else 'Z / m');fig.colorbar(im,ax=axs[row,col],fraction=.046,label='期望次数 / 次')
  fig.suptitle(day+'；每列跨方法同色标；真实 C 圆、D 叉');save(f'{6+j:02d}_case_{day}',fig)
 write(OUT/'training_runs.csv',runs);write(OUT/'cost.csv',[{'stage':'training',**r} for r in runs]);delta=lambda con,k:np.mean([r['delta_'+k] for r in pairs if r['contrast']==con and r['view']=='XYZ'])
 (OUT/'method_中文.md').write_text('# 方法\n\n三个模型同结构同初始化。梯度分离计数场模型（SEP）仅在总量头前分离96维共享编码特征梯度；共享特征联合计数场模型（JOINT）允许总量与空间共同更新编码器；无采动联合计数场模型（JOINT_NO_MINING）屏蔽全部采动槽。输出 `μ` 与完整域概率质量 `p`，共同定义逐体素期望次数 `λ=μp`，因此不是只有归一概率图。MLP本身不作为创新点。\n',encoding='utf8')
 (OUT/'stage_summary_中文.md').write_text(f'# 联合完整计数场阶段总结\n\n9/9 固定正式训练完成并停止。评价 XYZ 联合Poisson三seed均值差：JOINT-SEP {delta("JOINT-SEP","joint_voxel_poisson"):+.6f}；JOINT-JOINT_NO_MINING {delta("JOINT-JOINT_NO_MINING","joint_voxel_poisson"):+.6f}。负值偏向JOINT；不以提升作为软件验收条件。评价已反复使用，结论为探索性。Z绝对基准、监测完整性、目标日实绩采动代理、未知地质仍 pending。\n',encoding='utf8')
 (OUT/'论文素材小结.md').write_text((OUT/'stage_summary_中文.md').read_text(encoding='utf8')+'\n共享梯度的贡献由 JOINT-SEP 衡量，采动条件贡献由 JOINT-JOINT_NO_MINING 衡量；旧冻结H/HM仅作既有参照，不宣称严格消融。\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 案例\n\n六个固定日期保存并绘制 λ 三投影；图列内跨方法使用同色标。原始事件键、C/D和连续坐标保存在 event_metrics.csv。\n',encoding='utf8')
 source_paths={'events':ROOT/'data/source/events_local.csv','domain':ROOT/'config/domain.json'}
 checks={'task_id':TASK,'formal_runs':len(runs),'all_complete':all(r['complete'] for r in runs),'fields':len(fm),'expected_fields':9*748,'max_p_sum_error':max(r['p_sum_error'] for r in fm),'max_lambda_sum_error':max(r['lambda_sum_error'] for r in fm),'event_keys_unique':len(event)==len({(r['arm'],r['seed'],r['view'],r['source_row'],r['event_id']) for r in event}),'selection_validation_only':True,'source_hashes_unchanged':all(sha(source_paths[k])==src[k] for k in source_paths),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'html':len(list(OUT.rglob('*.html'))),'materialized_case_fields':len(list((OUT/'case_fields').rglob('*.npz')))};checks['passed']=checks['formal_runs']==9 and checks['all_complete'] and checks['fields']==checks['expected_fields'] and checks['max_p_sum_error']<2e-5 and checks['max_lambda_sum_error']<2e-5 and checks['event_keys_unique'] and checks['source_hashes_unchanged'] and checks['png']>=8 and checks['pdf']==checks['png'] and checks['materialized_case_fields']==18 and checks['html']==0;dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped' if checks['passed'] else 'completed_with_limitations_and_stopped','next_action':'none'});return checks
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--finalize-only',action='store_true');ap.add_argument('--reports-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);FD.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists')
 LOCK.write_text(str(os.getpid()))
 try:
  if not torch.cuda.is_available():raise RuntimeError('CUDA required')
  name=torch.cuda.get_device_name(0);total=torch.cuda.get_device_properties(0).total_memory
  if name!='NVIDIA GeForce RTX 4080 SUPER' or total<15*2**30:raise RuntimeError(f'CUDA device mismatch: {name}, {total/2**30:.2f} GiB')
  d=torch.device('cuda');c=context();st=static(c,d);ms=measures(c,d);ph=sha(OUT/'protocol.json');src=preflight(c,d,st,ms,ph)
  if a.preflight:print('{"status":"preflight_passed","runs_started":0}');return
  runs=[]
  for arm in ARMS:
   for seed in SEEDS:
    q=torch.load(CK/f'{arm}_seed{seed}_last.pt',map_location='cpu',weights_only=False) if (a.finalize_only or a.reports_only) else train(arm,seed,c,d,st,ms,ph);assert q['complete'];runs.append({'run_id':f'{arm}_seed{seed}','arm':arm,'seed':seed,'best_epoch':q['best_epoch'],'last_epoch':q['epoch']-1,'optimizer_steps':q['steps'],'elapsed_seconds':q['elapsed'],'complete':q['complete']})
  assert len(runs)==9 and len({r['run_id'] for r in runs})==9;dump(OUT/'selection.json',{'criterion':'validation full-day full-voxel Poisson including lgamma','epoch0':True,'earliest_tie':True,'evaluation_used':False,'runs':runs})
  if a.reports_only:daily,event,fm=readrows(OUT/'daily_predictions.csv'),readrows(OUT/'event_metrics.csv'),readrows(OUT/'field_manifest.csv')
  else:daily,event,fm=evaluate(c,d,st,ms,runs)
  for r in daily:
   for k in ('truth','seed','zero_day'):r[k]=int(r[k])
   for k in ('mu','p_any','count_nll','joint_voxel_poisson'):r[k]=float(r[k])
  for r in event:
   r['seed']=int(r['seed']);r['density_nll']=float(r['density_nll'])
   for b in BUDGETS:r[f'hit_{b:g}']=int(r[f'hit_{b:g}']);r[f'distance_{b:g}_m']=float(r[f'distance_{b:g}_m'])
  for r in fm:r['seed']=int(r['seed']);r['p_sum_error']=float(r['p_sum_error']);r['lambda_sum_error']=float(r['lambda_sum_error'])
  checks=reports(c,daily,event,fm,runs,src);files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()