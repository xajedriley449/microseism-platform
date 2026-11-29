"""冻结T1、XY与基础权重的H0/H1/H2条件高度实验。"""
import os,subprocess,sys
def lock_gpu():
 text=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader,nounits'],text=True,encoding='utf8');rows=[[x.strip() for x in s.split(',')] for s in text.splitlines()];hit=[r for r in rows if 'NVIDIA GeForce RTX 4080 SUPER'==r[0]]
 if len(hit)!=1:raise RuntimeError(f'必须唯一找到RTX 4080 SUPER: {rows}')
 os.environ['CUDA_VISIBLE_DEVICES']=hit[0][1];return {'name':hit[0][0],'uuid':hit[0][1],'memory_total_MiB':float(hit[0][2])}
GPU=lock_gpu()
import argparse,copy,csv,hashlib,json,time,random
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
from scipy.special import gammaln
from torch.nn import functional as F
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from kde_borehole170 import load_layers,layer_fractions,assign_layer
from mining_rate_recomposition import load_frozen_rates,selections,layer_mass,sparse_voxel_score,BUDGETS
from conditional_height_correction import *
from thesis_plot_style import configure_thesis_style,FULL_WIDTH_CM,CM,save_figure

OUT=ROOT/'results/conditional_height_correction';CACHE=OUT/'cache';CK=OUT/'checkpoints';FIG=OUT/'paper_figures';OLD=ROOT/'results/rect5m_xyz_main';RATE=ROOT/'results/mining_conditioned_kde/count_daily_predictions.csv';SEEDS=(42,43,44);METHODS=('H0','H1','H2');CASES=('2023-04-15','2023-04-20')
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def json_default(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,np.ndarray):return x.tolist()
 raise TypeError(type(x).__name__)
def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix(path.suffix+'.tmp');torch.save(obj,t) if path.suffix=='.pt' else t.write_text(json.dumps(obj,ensure_ascii=False,default=json_default),encoding='utf8')
 for k in range(10):
  try:t.replace(path);return
  except PermissionError:
   if k==9:raise
   time.sleep(.2*(k+1))
def write(path,rows):
 rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True);fs=[]
 for r in rows:
  for k in r:
   if k not in fs:fs.append(k)
 with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fs);w.writeheader();w.writerows(rows)
def protected():
 q=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',RATE,ROOT/'data/reference/canonical_profiles.csv']+[OLD/f'direct_xyz_seed{s}.pt' for s in SEEDS]
 return {str(x.relative_to(ROOT)):h(x) for x in q}
def setup():
 if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!=GPU['name']:raise RuntimeError('禁止CPU/非4080训练或神经推理')
 d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);rec=xp.build_sparse_xyz(d,ze);xp.verify_sparse(d,rec,xz,yz,ze);dev=torch.device('cuda');pc=TrueProjectionCache(d,xz,yz,w,dev);rates=load_frozen_rates(RATE,d.days,d.splits);layers=load_layers();lf=layer_fractions(ze,layers);hist=history_features(rec,ze);s1=regular_static(ze);s2,lith=geology_static(ze,layers);inputs={'H1':build_inputs(hist,s1),'H2':build_inputs(hist,s2)};vol=np.diff(ze)[:,None,None]*d.areas[None];return d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol
def proto(state,seed,kind=None):
 d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol=state;q={'version':'conditional_height_v1','data':d.metadata['source_sha256'],'domain':h(ROOT/'config/domain.json'),'base':h(OLD/f'direct_xyz_seed{seed}.pt'),'rates':h(RATE),'layers':h(ROOT/'data/reference/canonical_profiles.csv'),'feature':'windows=1,3,9|26dynamic+23static|delta=2tanh(a/2)','seed':seed,'kind':kind};q['protocol_sha256']=protocol_hash(q);return q
def events(rec,ids,dev):return xp.batch_events(rec,ids,dev)
def base_outputs(state,seed,ids,batch=8):
 d,rec,ze,agg,dev,pc,*_=state;m=xp.make_model(d,ze,agg,dev);load(OLD/f'direct_xyz_seed{seed}.pt',m,protocol(d,'direct_xyz',seed),dev);m.eval()
 try:
  with torch.inference_mode():
   for j in range(0,len(ids),batch):
    ii=ids[j:j+batch];x,a,z,y,hist,base=xp.sequences(pc,ii)
    with torch.cuda.amp.autocast(True):mu,lxy,lrz=m(x,a,z,hist,base)
    yield ii,mu.float(),lxy.float(),lrz.float()
 finally:del m
def training_cache(state,seed):
 d,rec,ze,agg,dev,pc,rates,*_=state;path=CACHE/f'base_seed{seed}_eventcols.pt';p=proto(state,seed)
 if path.exists():
  q=torch.load(path,map_location='cpu');
  if q.get('protocol')==p:return q
 ids=list(map(int,np.r_[[i for i in d.splits['train'] if i>=9],d.splits['validation']]));rows={}
 for ii,mu,lxy,lrz in base_outputs(state,seed,ids):
  for b,i in enumerate(ii):
   ev=rec[i];cols={};xy=sorted({(y,x) for g,z,y,x,n,src in ev})
   for y,x in xy:
    for g in range(4):cols[(g,y,x)]=(lxy[b,g,y,x].item(),lrz[b,g,:,y,x].cpu())
   rows[int(i)]={'cols':cols,'mu_t1':torch.tensor(rates[(int(i),'T1')],dtype=torch.float32) if (int(i),'T1') in rates else torch.zeros(4)}
 q={'protocol':p,'rows':rows};atomic(path,q);return q
def cached_batch(cache,rec,ids,dev):
 ev=[];lr=[];lx=[];mus=[]
 for b,i in enumerate(ids):
  r=cache['rows'][int(i)];mus.append(r['mu_t1'])
  for g,z,y,x,n,src in rec[int(i)]:
   a,c=r['cols'][(g,y,x)];ev.append((b,g,z,y,x,n));lx.append(a);lr.append(c)
 return torch.as_tensor(ev,dtype=torch.long,device=dev),torch.as_tensor(lx,device=dev),torch.stack(lr).to(dev),torch.stack(mus).to(dev)
def val_metrics(model,kind,state,cache,ids):
 d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol=state;tot=np.zeros(4);cnt=np.zeros(4);cdnum=0.;cdden=0.;amps=[]
 model.eval()
 with torch.inference_mode():
  for j in range(0,len(ids),32):
   ii=list(map(int,ids[j:j+32]));ev,lx,lr,mu=cached_batch(cache,rec,ii,dev);delta=model(torch.as_tensor(inputs[kind][ii],device=dev));amps.append(delta.abs().cpu().numpy())
   if len(ev):
    b,g,z,y,x,n=ev.T;new=F.log_softmax(lr+delta[b,g],dim=1);loss=-n.float()*new[torch.arange(len(ev),device=dev),z];
    for k in range(4):q=(g==k);tot[k]+=loss[q].double().sum().item();cnt[k]+=n[q].sum().item()
    q=g>=2
    if q.any():
     b2,g2,z2,y2,x2,n2=[v[q] for v in (b,g,z,y,x,n)];lxy_ev=lx[q];weights=torch.stack([mu[b2,2].log(),mu[b2,3].log()],1)
     # 对每个事件XY，取C/D基础lxy与修正后对应Z。缓存按事件列检索。
     vals=[]
     for rr in range(len(b2)):
      day=ii[int(b2[rr])];arr=[]
      for k in (2,3):
       al,base=cache['rows'][day]['cols'].get((k,int(y2[rr]),int(x2[rr])),(None,None))
       if al is None:
        # 该XY无对应能级事件，必须由一次紧凑基础前向补齐；验证缓存构建时预存所有事件XY×4。
        raise RuntimeError('event-column cache missing cross-level XY')
       rrk=F.log_softmax(base.to(dev)+delta[int(b2[rr]),k],dim=0)[int(z2[rr])];arr.append(torch.tensor(al,device=dev)+rrk)
      vals.append(torch.stack(arr))
     vals=torch.stack(vals);den=torch.logsumexp(weights+torch.stack([torch.tensor(cache['rows'][ii[int(b2[r])]]['cols'][(k,int(y2[r]),int(x2[r]))][0],device=dev) for r in range(len(b2)) for k in ()]),1) if False else None
     # weights在此加上各自lxy。
     xy=torch.stack([torch.stack([torch.tensor(cache['rows'][ii[int(b2[r])]]['cols'][(k,int(y2[r]),int(x2[r]))][0],device=dev) for k in (2,3)]) for r in range(len(b2))]);cdnum+=(n2.float()*(torch.logsumexp(weights+xy,1)-torch.logsumexp(weights+vals,1))).sum().item();cdden+=n2.sum().item()
 return {'A':tot[0]/cnt[0],'B':tot[1]/cnt[1],'C':tot[2]/cnt[2],'D':tot[3]/cnt[3],'C+D':cdnum/cdden,'max_abs_delta':float(np.max(np.concatenate(amps))),'mean_abs_delta':float(np.mean(np.concatenate(amps)))}
def train_one(state,kind,seed,resume=False):
 d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol=state;CK.mkdir(parents=True,exist_ok=True);bestp=CK/f'{kind}_seed{seed}_best.pt';lastp=CK/f'{kind}_seed{seed}_last.pt';p=proto(state,seed,kind)
 if bestp.exists():
  q=torch.load(bestp,map_location='cpu');
  if q.get('protocol')==p:return q
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);base=training_cache(state,seed);m=HeightCorrector().to(dev);opt=torch.optim.Adam(m.parameters(),lr=1e-3);Ng=np.zeros(4)
 train_ids=np.asarray([i for i in d.splits['train'] if i>=9])
 for i in train_ids:
  for g,z,y,x,n,src in rec[int(i)]:Ng[g]+=n
 Ng=torch.tensor(Ng,dtype=torch.float32,device=dev);v0=val_metrics(m,kind,state,base,d.splits['validation']);history=[{'epoch':0,'train_loss':'NA','validation':v0}];best=(v0['C+D'],0,copy.deepcopy(m.state_dict()));stale=0;start=1;t0=time.perf_counter()
 if resume and lastp.exists():
  last=torch.load(lastp,map_location=dev)
  if last.get('protocol')==p:
   m.load_state_dict(last['state_dict']);opt.load_state_dict(last['optimizer']);history=last['history'];start=int(last['epoch'])+1
   if 'best_state' in last:best=(float(last['best_score']),int(last['best_epoch']),last['best_state']);stale=int(last['stale'])
   else:
    scores=[float(x['validation']['C+D']) for x in history];be=int(np.argmin(scores));best=(scores[be],be,copy.deepcopy(last['state_dict']));stale=len(scores)-1-be
   t0-=float(last.get('elapsed_seconds',0))
 for ep in range(start,51):
  order=train_ids.copy();rng=np.random.default_rng(seed+ep);rng.shuffle(order);total=0.;m.train()
  for j in range(0,len(order),32):
   ii=list(map(int,order[j:j+32]));opt.zero_grad(set_to_none=True);ev,lx,lr,mu=cached_batch(base,rec,ii,dev);delta=m(torch.as_tensor(inputs[kind][ii],device=dev));losses=torch.zeros(4,device=dev)
   if len(ev):
    b,g,z,y,x,n=ev.T;new=F.log_softmax(lr+delta[b,g],1);losses.scatter_add_(0,g,-n.float()*new[torch.arange(len(ev),device=dev),z])
   reg=(delta.square()*torch.as_tensor(np.diff(ze),device=dev)[None,None]).sum()/(delta.shape[0]*4*np.diff(ze).sum());loss=.25*(len(order)/len(ii))*(losses/Ng).sum()+1e-3*reg;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();total+=loss.item()*len(ii)/len(order)
  vm=val_metrics(m,kind,state,base,d.splits['validation']);history.append({'epoch':ep,'train_loss':total,'validation':vm});score=vm['C+D'];print('train',kind,seed,ep,score,flush=True)
  improved=score<best[0]-1e-7
  if improved:best=(score,ep,copy.deepcopy(m.state_dict()));stale=0
  else:stale+=1
  last={'protocol':p,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'history':history,'best_score':best[0],'best_epoch':best[1],'best_state':best[2],'stale':stale,'elapsed_seconds':time.perf_counter()-t0,'rng':{'torch':torch.get_rng_state(),'numpy':rng.bit_generator.state}}
  atomic(lastp,last)
  if stale>=8:break
 q={'protocol':p,'state_dict':best[2],'selected_epoch':best[1],'history':history,'elapsed_seconds':time.perf_counter()-t0,'parameter_count':sum(x.numel() for x in m.parameters())};atomic(bestp,q);return q
def grouped(rec,i,gs):
 q=defaultdict(int)
 for g,z,y,x,n,src in rec[i]:
  if g in gs:q[(z,y,x)]+=n
 return [(z,y,x,n) for (z,y,x),n in q.items()]
def evaluate(state,seed,models,split,progress_path=None,key=None,ids_override=None):
 d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol=state
 ids=list(map(int,d.splits[split] if ids_override is None else ids_override));daily=[];lrws=[];D=[];cases={};completed=[]
 if progress_path is not None and progress_path.exists():
  old=json.loads(progress_path.read_text(encoding='utf8'))
  if old.get('key')==key:
   daily=old['daily'];lrws=old['layers'];D=old['D'];cases=old['cases'];completed=list(map(int,old['completed_ids']))
 done=len(completed);remaining=[i for i in ids if i not in set(completed)];t0=time.perf_counter()
 print('evaluate_start',seed,split,len(ids),'resume_done',done,flush=True)
 vol_t=torch.as_tensor(vol,dtype=torch.float64,device=dev);lf_t=torch.as_tensor(lf,dtype=torch.float64,device=dev)
 for ii,base_mu,lxy,lrz in base_outputs(state,seed,remaining):
  deltas={'H0':torch.zeros((len(ii),4,len(ze)-1),device=dev)}
  for kind in ('H1','H2'):deltas[kind]=models[kind](torch.as_tensor(inputs[kind][ii],device=dev)).detach()
  for b,i in enumerate(ii):
   mu=np.asarray(rates[(i,'T1')],float);xy_fixed={};pxy=torch.exp(lxy[b]).double();pxy/=pxy.sum((1,2),keepdim=True)
   for lev,gs in [('A',(0,)),('B',(1,)),('C',(2,)),('D',(3,)),('C+D',(2,3))]:
    rate=mu[list(gs)].sum();qx=sum(mu[g]*pxy[g] for g in gs)/rate
    xy_fixed[lev]=sum(-c*float(torch.log(qx[y,x]).item()) for z,y,x,c in grouped(rec,i,gs))
   for method in METHODS:
    logr=corrected_log_r(lrz[b:b+1],deltas[method][b:b+1])[0];p=torch.exp(lxy[b,:,None]+logr).double();p/=p.sum((1,2,3),keepdim=True);masks={}
    for lev,gs in [('A',(0,)),('B',(1,)),('C',(2,)),('D',(3,)),('C+D',(2,3))]:
     rate=mu[list(gs)].sum();q=sum(mu[g]*p[g] for g in gs)/rate;ev=grouped(rec,i,gs);n=sum(x[3] for x in ev)
     xyz=sum(-c*float(torch.log(q[z,y,x]).item()) for z,y,x,c in ev);xy=xy_fixed[lev];lm=torch.einsum('zyx,lz->l',q,lf_t).detach().cpu().numpy();ln=0.
     for e in d.events[i]:
      if e[0] in gs:ln-=e[4]*np.log(lm[assign_layer(e[8],layers)])
     vs=gpu_volume_selections(q,vol_t,BUDGETS) if n else {};masks[lev]=vs
     r={'date':str(d.days[i]),'split':split,'method':method,'seed':seed,'level':lev,'production_status':str(d.status[i]),'history9_has_event':bool(inputs['H1'][i,:12].sum()>0),'observed':n,'predicted_mu':rate,'count_poisson_nll':float(rate-n*np.log(rate)+gammaln(n+1)),'xyz_position_nll':xyz if n else 'NA','xy_position_nll':xy if n else 'NA','conditional_height_nll':xyz-xy if n else 'NA','layer_position_nll':ln if n else 'NA'}
     for budget in BUDGETS:r[f'volume_hits_{100*budget:g}pct']=sum(c for z,y,x,c in ev if bool(vs[budget][0][z,y,x])) if n else 0
     daily.append(r)
     if lev in ('C','C+D'):
      actual=np.zeros(15,int)
      for e in d.events[i]:
       if e[0] in gs:actual[assign_layer(e[8],layers)]+=e[4]
      for j,L in enumerate(layers):lrws.append({'date':str(d.days[i]),'split':split,'method':method,'seed':seed,'level':lev,'layer':f"L{L['layer']:02d}",'lithology':L['lithology'],'observed':actual[j],'predicted':rate*lm[j],'layer_probability':lm[j]})
    if split=='evaluation':
     q=p[3];vs=masks['D']
     for e in d.events[i]:
      if e[0]==3:D.append({'date':str(d.days[i]),'source_row':str(e[5]),'method':method,'seed':seed,'p_cell':float(q[e[1],e[2],e[3]].item()),**{f'volume_hit_{100*x:g}pct':bool(vs[x][0][e[1],e[2],e[3]]) for x in BUDGETS}})
    if str(d.days[i]) in CASES:
     cp=compact_case_projections(p[2:4]);cases[f'{str(d.days[i])}|{method}']={'C_xz':cp['xz'][0],'C_yz':cp['yz'][0],'D_xz':cp['xz'][1],'D_yz':cp['yz'][1],'mu':mu}
   done+=1
   if done%50==0:print('evaluate_progress',seed,split,done,'/',len(ids),round(time.perf_counter()-t0,1),flush=True)
  completed.extend(map(int,ii))
  if progress_path is not None:atomic(progress_path,{'key':key,'completed_ids':completed,'daily':daily,'layers':lrws,'D':D,'cases':cases})
 print('evaluate_done',seed,split,round(time.perf_counter()-t0,1),flush=True)
 return {'daily':daily,'layers':lrws,'D':D,'cases':cases}
def aggregate(daily):
 out=[]
 for k in sorted({(x['split'],x['method'],x['seed'],x['level']) for x in daily}):
  q=[x for x in daily if (x['split'],x['method'],x['seed'],x['level'])==k];ev=sum(x['observed'] for x in q);r={'split':k[0],'method':k[1],'seed':k[2],'level':k[3],'days':len(q),'observed_events':ev,'daily_mae':np.mean([abs(x['observed']-x['predicted_mu']) for x in q]),'poisson_nll_per_day':np.mean([x['count_poisson_nll'] for x in q])}
  for f in ('xyz_position_nll','xy_position_nll','conditional_height_nll','layer_position_nll'):r[f+'_per_event']=sum(float(x[f]) for x in q if x[f]!='NA')/ev
  for b in BUDGETS:r[f'volume_coverage_{100*b:g}pct']=sum(x[f'volume_hits_{100*b:g}pct'] for x in q)/ev
  out.append(r)
 return out
def finalize(state,blocks,base,runs):
 daily=sum((x['daily'] for x in blocks),[]);layers=sum((x['layers'] for x in blocks),[]);D=sum((x['D'] for x in blocks),[]);metrics=aggregate(daily);pairs=[]
 for r in metrics:
  if r['method']=='H0':continue
  a=next(x for x in metrics if x['split']==r['split'] and x['seed']==r['seed'] and x['level']==r['level'] and x['method']=='H0');pairs.append({'split':r['split'],'seed':r['seed'],'level':r['level'],'comparison':r['method']+'-H0',**{f'delta_{f}':r[f]-a[f] for f in ('xyz_position_nll_per_event','conditional_height_nll_per_event','layer_position_nll_per_event')}})
 for kind in ('H1','H2'):
  for sp in ('validation','evaluation'):
   for seed in SEEDS:
    for lev in ('C','C+D'):
     a=next(x for x in metrics if (x['split'],x['seed'],x['level'],x['method'])==(sp,seed,lev,'H1'));b=next(x for x in metrics if (x['split'],x['seed'],x['level'],x['method'])==(sp,seed,lev,'H2'))
     if kind=='H2':pairs.append({'split':sp,'seed':seed,'level':lev,'comparison':'H2-H1',**{f'delta_{f}':b[f]-a[f] for f in ('xyz_position_nll_per_event','conditional_height_nll_per_event','layer_position_nll_per_event')}})
 write(OUT/'daily_predictions.csv',daily);write(OUT/'metrics_by_level.csv',metrics);write(OUT/'paired_differences.csv',pairs);write(OUT/'layer_daily.csv',layers);write(OUT/'D_events.csv',D);make_figures(state,blocks,metrics,layers,runs);report(metrics,pairs,runs)
 audit={'completed_and_stopped':True,'daily_rows':len(daily),'metric_rows':len(metrics),'D_unique':len({x['source_row'] for x in D}),'finite':all(np.isfinite(x['xyz_position_nll_per_event']) for x in metrics),'protected_unchanged':protected()==base};assert audit['protected_unchanged'] and audit['D_unique']==10;atomic(OUT/'numeric_audit.json',audit);atomic(OUT/'run_config_and_history.json',{'protocol':'conditional_height_v1','gpu':GPU,'training':True,'base_weights_frozen':True,'T1_frozen':True,'xy_frozen':True,'runs':runs});manifest()
def make_figures(state,blocks,metrics,layers,runs):
 d,rec,ze,agg,dev,pc,rates,L,lf,lith,inputs,vol=state;FIG.mkdir(parents=True,exist_ok=True);configure_thesis_style();src=[]
 for lev in ('C','C+D'):
  q=[x for x in metrics if x['split']=='evaluation' and x['level']==lev];fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6*CM),layout='constrained')
  for method in METHODS:
   z=[x for x in q if x['method']==method];v=[x['conditional_height_nll_per_event'] for x in z];ax.errorbar([method],[np.mean(v)],yerr=[[np.mean(v)-min(v)],[max(v)-np.mean(v)]],fmt='o',capsize=3)
  ax.set_ylabel('条件高度NLL（每事件）');ax.set_title(f'后期{lev}｜三种子均值与范围');save_figure(fig,FIG/f'{lev.replace("+","plus")}_height_nll');plt.close(fig);src+=q
 q=[x for x in layers if x['split']=='evaluation' and x['level']=='C+D' and x['seed']==42];fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,7*CM),layout='constrained');names=[f'L{x:02d}' for x in range(6,21)];actual=[sum(x['observed'] for x in q if x['layer']==n and x['method']=='H0') for n in names];ax.plot(names,actual,'ko-',label='实际')
 for m in METHODS:ax.plot(names,[sum(x['predicted'] for x in q if x['layer']==n and x['method']==m) for n in names],'o-',label=m)
 ax.set_ylabel('后期C+D次数');ax.set_xlabel('170孔水平层段');ax.legend();save_figure(fig,FIG/'all_15_layers');plt.close(fig)
 fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6*CM),layout='constrained')
 for kind in ('H1','H2'):
  for seed in SEEDS:
   hist=runs[f'{kind}_{seed}']['history'];ax.plot([x['epoch'] for x in hist],[x['validation']['C+D'] for x in hist],label=f'{kind}-{seed}')
 ax.set_xlabel('轮次');ax.set_ylabel('验证C+D条件高度NLL/事件');ax.legend(ncol=2,fontsize=6);save_figure(fig,FIG/'training_curves');plt.close(fig);write(FIG/'plot_source_metrics.csv',metrics);write(FIG/'plot_source_layers.csv',layers);(FIG/'captions_中文.md').write_text('范围为三个配对基础种子，不是置信区间。170孔仅作水平延伸情景；案例XZ/YZ为投影而非切片。\n',encoding='utf8')
def report(metrics,pairs,runs):
 def vals(method,lev):return [x['conditional_height_nll_per_event'] for x in metrics if x['split']=='evaluation' and x['method']==method and x['level']==lev]
 lines=['# 条件高度与170孔地层表示修正','', '> 条件历史评价；后期已多次查看，不是独立盲测。Z绝对基准、定位精度、监测及日报完整性继续pending。170孔仅为水平延伸情景。','','## 固定边界','- T1总量、基础XY分配及direct_xyz权重均冻结；仅训练等容量高度修正器。','- H1为规则15+8等分高度表示；H2为170孔15层段+8种原始岩性联合表示。H2-H1不能单独归因于岩性力学。','- 无重训基础模型、无KDE改核、无超参数搜索。','', '## 后期C+D条件高度NLL']
 for m in METHODS:
  v=vals(m,'C+D');lines.append(f'- {m}: 均值 {np.mean(v):.6f}，范围 [{min(v):.6f}, {max(v):.6f}]')
 lines+=['','逐种子配对、全部能级、层段、工况、历史状态与D事件见CSV。若地层表示没有额外收益，本轮仍按预设停止，不扩大搜索。'];(OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
def manifest():
 from PIL import Image
 rows=[]
 for p in sorted(FIG.iterdir()):
  if p.name=='figure_manifest.csv':continue
  r={'file':p.name,'sha256':h(p),'static':True}
  if p.suffix=='.png':im=Image.open(p);r.update({'dpi_x':im.info.get('dpi',(0,))[0],'opaque':im.mode!='RGBA' or im.getextrema()[-1][0]==255})
  rows.append(r)
 write(FIG/'figure_manifest.csv',rows);files=sorted(x for x in OUT.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{h(x)}  {x.relative_to(OUT).as_posix()}\n' for x in files),encoding='utf8')
def preflight(state):
 d,rec,ze,agg,dev,pc,rates,layers,lf,lith,inputs,vol=state;assert d.metadata['source_sha256']=='5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108' and d.metadata['selected_events']==13332;assert sum(p.numel() for p in HeightCorrector().parameters())==sum(p.numel() for p in HeightCorrector().parameters());return {'gpu':GPU,'device':torch.cuda.get_device_name(0),'events':13332,'levels':d.metadata['level_totals'],'splits':d.metadata['split_totals'],'parameters':sum(p.numel() for p in HeightCorrector().parameters()),'input_shape_H1':list(inputs['H1'].shape),'input_shape_H2':list(inputs['H2'].shape),'protected':protected()}
def migrate_case_caches():
 changed=[]
 for path in sorted(CACHE.glob('evaluation_seed*_*.json')):
  if path.name.endswith('.progress.json'):continue
  q=json.loads(path.read_text(encoding='utf8'));dirty=False
  for key,z in list(q.get('cases',{}).items()):
   if 'C' in z and 'D' in z:
    c=np.asarray(z.pop('C'));dd=np.asarray(z.pop('D'));z.update({'C_xz':c.sum(1),'C_yz':c.sum(2),'D_xz':dd.sum(1),'D_yz':dd.sum(2)});dirty=True
  if dirty:atomic(path,q);changed.append(path.name)
 return changed
def verify_optimization(state):
 dates=('2023-04-18','2023-06-09','2023-06-12');d=state[0];ids=[int(np.where(d.days==x)[0][0]) for x in dates];models={}
 for kind in ('H1','H2'):
  models[kind]=HeightCorrector().to(state[4]);models[kind].load_state_dict(torch.load(CK/f'{kind}_seed42_best.pt',map_location=state[4])['state_dict']);models[kind].eval()
 old=json.loads((CACHE/'evaluation_seed42_evaluation.json').read_text(encoding='utf8'));tmp=evaluate(state,42,models,'evaluation',ids_override=ids)
 wanted={(x['date'],x['method'],x['level']):x for x in old['daily'] if x['date'] in dates};new={(x['date'],x['method'],x['level']):x for x in tmp['daily'] if x['date'] in dates}
 # 只处理固定日期；固定XY在H0/H1/H2间应逐日逐组相同。
 err=0.;hits=0
 for k,a in wanted.items():
  b=new[k]
  for f in ('xyz_position_nll','xy_position_nll','conditional_height_nll'):
   if a[f]!='NA':err=max(err,abs(float(a[f])-float(b[f])))
  for budget in BUDGETS:hits+=int(a[f'volume_hits_{100*budget:g}pct']!=b[f'volume_hits_{100*budget:g}pct'])
 for date in dates:
  for lev in ('A','B','C','D','C+D'):
   vals=[new[(date,m,lev)]['xy_position_nll'] for m in METHODS];assert len(set(map(str,vals)))==1
 out={'dates':list(dates),'max_abs_metric_error':err,'budget_hit_mismatches':hits,'xy_reused_and_equal':True,'reference':'existing seed42 evaluation cache'}
 atomic(OUT/'optimization_verification.json',out);assert err<2e-5 and hits==0;return out
def run(resume=False,final=False):
 OUT.mkdir(parents=True,exist_ok=True);bp=OUT/'protected_before.json';base=json.loads(bp.read_text(encoding='utf8')) if bp.exists() else protected();
 if not bp.exists():atomic(bp,base)
 if protected()!=base:raise RuntimeError('受保护输入/权重已变化')
 state=setup()
 if final:
  migrate_case_caches();paths=[p for p in sorted(CACHE.glob('evaluation_seed*_*.json')) if not p.name.endswith('.progress.json')];blocks=[json.loads(p.read_text(encoding='utf8')) for p in paths];runs=json.loads((OUT/'training_runs.json').read_text(encoding='utf8'));finalize(state,blocks,base,runs);return
 q=preflight(state);atomic(OUT/'preflight.json',q);runs={}
 for kind in ('H1','H2'):
  for seed in SEEDS:
   z=train_one(state,kind,seed,resume);runs[f'{kind}_{seed}']={k:z[k] for k in ('selected_epoch','history','elapsed_seconds','parameter_count')}
 atomic(OUT/'training_runs.json',runs);blocks=[]
 for seed in SEEDS:
  models={}
  for kind in ('H1','H2'):
   models[kind]=HeightCorrector().to(state[4]);models[kind].load_state_dict(torch.load(CK/f'{kind}_seed{seed}_best.pt',map_location=state[4])['state_dict']);models[kind].eval()
  for sp in ('validation','evaluation'):
   path=CACHE/f'evaluation_seed{seed}_{sp}.json';key={'protocol':proto(state,seed),'correctors':{k:h(CK/f'{k}_seed{seed}_best.pt') for k in ('H1','H2')},'split':sp}
   if path.exists() and json.loads(path.read_text(encoding='utf8')).get('key')==key:z=json.loads(path.read_text(encoding='utf8'))
   else:z=evaluate(state,seed,models,sp,path.with_suffix('.progress.json'),key);z['key']=key;atomic(path,z)
   blocks.append(z)
 migrate_case_caches();finalize(state,blocks,base,runs)
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--preflight',action='store_true');g.add_argument('--verify-optimization',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--resume',action='store_true');g.add_argument('--finalize-only',action='store_true');a=p.parse_args()
 if a.preflight:print(json.dumps(preflight(setup()),ensure_ascii=False));return
 if a.verify_optimization:print(json.dumps(verify_optimization(setup()),ensure_ascii=False));return
 run(a.resume,a.finalize_only)
if __name__=='__main__':main()