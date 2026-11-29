"""历史热点保留与受约束XY残差：唯一seed42训练、冻结评价与静态报告。"""
from __future__ import annotations
import copy,csv,hashlib,json,math,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from run_fouryear_kde_input import gaussian_count
import run_fouryear_xyz_projection as xp
from xy_local_gated_spatial_head import make_model as make_v2
from history_preserving_xy_residual import HistoryPreservingXYResidual,weighted_event_loss,LOG4
from cd_location_history_diagnostic import history_indices,tie_fraction_selection,tie_rank_interval
from run_fouryear_energy import seed_all

OUT=ROOT/'results/history_preserving_xy_residual_v1';CACHE=OUT/'cache';CP=OUT/'checkpoints';FIG=OUT/'figures';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18'); XYB=(.005,.01,.025,.05,.1,.2); XYZB=(.05,.1,.2); FIXED=(1e5,5e5,1e6)
EXPECTED_V2='0fe4b33c95801febe9c1979d01b3117ebb78c097635bcc49bf857aea6df80645';EXPECTED_SOURCE='5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atomic_save(x,p):
 t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def history_xy(data,i,g):
 ids,_=history_indices(i);c=data.counts[ids][:,g].sum(0,dtype=np.int32)[None];q=gaussian_count(np.repeat(c,4,0),data.areas)[0]
 return (q/q.sum() if q.sum() else data.areas/data.areas.sum()).astype(np.float32),int(c.sum())
def event_arrays(rec,ids,device):
 d=[];g=[];y=[];x=[];w=[]
 for j,i in enumerate(ids):
  for e in rec[int(i)]:
   if e[0] in (2,3):d.append(j);g.append(e[0]-2);y.append(e[2]);x.append(e[3]);w.append(e[4])
 return tuple(torch.as_tensor(a,device=device,dtype=torch.float32 if k==4 else torch.long) for k,a in enumerate((d,g,y,x,w)))
def gpu_sampler(stop,out):
 while not stop.wait(.5):
  try:
   s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0];a,b=map(float,s.split(','));out.append((a,b))
  except Exception:pass
def main():
 for p in (OUT,CACHE,CP,FIG):p.mkdir(parents=True,exist_ok=True)
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refuse CPU fallback')
 if '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('wrong GPU: '+torch.cuda.get_device_name(0))
 if sha(V2)!=EXPECTED_V2:raise RuntimeError('v2 SHA mismatch')
 t_all=time.perf_counter();timing={};old_hashes={str(p.relative_to(ROOT)):sha(p) for p in (V2,ROOT/'data/source/events_local.csv')}
 data=build_data();assert data.metadata['source_sha256']==EXPECTED_SOURCE
 assert [sum(1 for day in data.events for e in day if e[0]==g) for g in range(4)]==[6553,6088,637,54]
 xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);dev=torch.device('cuda');proj=TrueProjectionCache(data,xz,yz,w,dev)
 q=torch.load(V2,map_location=dev,weights_only=False);v2=make_v2(data,ze,agg,dev);v2.load_state_dict(q['state_dict']);v2.eval();v2.requires_grad_(False)
 train_ids=np.array([i for i in data.splits['train'] if i>=9 and any(e[0] in (2,3) for e in rec[int(i)])],int);val_ids=np.array([i for i in data.splits['validation'] if any(e[0] in (2,3) for e in rec[int(i)])],int);eval_ids=np.array([i for i in data.splits['evaluation'] if any(e[0] in (2,3) for e in rec[int(i)])],int);case_ids=np.array([int(np.where(data.days==d)[0][0]) for d in DATES]);all_ids=np.unique(np.r_[data.splits['train'],data.splits['validation'],data.splits['evaluation'],case_ids]);all_ids=all_ids[all_ids>=9];pos={int(i):j for j,i in enumerate(all_ids)}
 protocol={'task':'history_preserving_xy_residual_v1','seed':42,'v2_sha256':sha(V2),'source_sha256':data.metadata['source_sha256'],'history':'same-level unique D-9:D-1; XY80m finite-domain 1% area background; empty uniform area','head':'Conv36-8-3x3 SiLU Conv8-2-3x3; log(4)*tanh; final zero','selection':'2022 all CD event XY NLL per event incl epoch0','epochs':50,'patience':8,'min_delta':1e-7,'effective_batch':32,'lr':.001,'amp':True,'dates':DATES};protocol['protocol_sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();dump(OUT/'protocol.json',protocol)
 t=time.perf_counter();U=[];MU=[];LXY=[];BX=[];CY=[]
 for lo in range(0,len(all_ids),16):
  ids=all_ids[lo:lo+16];xy,xz0,yz0,yy,h,b=xp.sequences(proj,ids)
  with torch.inference_mode(),torch.cuda.amp.autocast(True):
   fxy=v2.xy(xy);fx=v2.xz(xz0);fy=v2.yz(yz0);B,_,Y,X=fxy.shape;ax=torch.einsum('kz,bczx->bckx',v2.agg.to(fx.dtype),fx).reshape(B,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum('kz,bczy->bcky',v2.agg.to(fy.dtype),fy).reshape(B,16,Y)[:,:,:,None].expand(-1,-1,-1,X);gx=torch.sigmoid(v2.gate_x(fxy.float()));gy=torch.sigmoid(v2.gate_y(fxy.float()));u=torch.cat((fxy.float(),gx*ax.float(),gy*ay.float()),1);mu,lxy,_=v2(xy,xz0,yz0,h,b);bx=torch.nn.functional.conv2d(fx.float(),v2.height_x.weight.float(),v2.height_x.bias.float());cy=torch.nn.functional.conv2d(fy.float(),v2.height_y.weight.float(),v2.height_y.bias.float())
  U.append(u.half());MU.append(mu.float());LXY.append(lxy[:,2:4].float());BX.append(bx[:,2:4].half());CY.append(cy[:,2:4].half())
 u=torch.cat(U);mu=torch.cat(MU);v2_lxy=torch.cat(LXY);bx=torch.cat(BX);cy=torch.cat(CY);hist=np.stack([[history_xy(data,int(i),g)[0] for g in (2,3)] for i in all_ids]);hist_log=torch.log(torch.as_tensor(hist,device=dev).clamp_min(1e-30));valid=torch.as_tensor(data.areas>0,device=dev);timing['precompute_seconds']=time.perf_counter()-t
 cache_bytes=sum(z.numel()*z.element_size() for z in (u,mu,v2_lxy,bx,cy,hist_log));dump(OUT/'cache_manifest.json',{'protocol_sha256':protocol['protocol_sha256'],'ids':len(all_ids),'train_event_days':len(train_ids),'validation_event_days':len(val_ids),'evaluation_event_days':len(eval_ids),'resident_gpu_bytes':cache_bytes,'dtype_u':'float16','height_cache':'separable bx/cy FP16; no dense XYZ','no_dense_xyz_cache':True})
 def subset(ids):ix=torch.as_tensor([pos[int(i)] for i in ids],device=dev);return u[ix],hist_log[ix],ix
 def score(head,ids,micro=32,backward=False):
  uu,hh,_=subset(ids);ev=event_arrays(rec,ids,dev);total=uu.new_zeros((),dtype=torch.float32)
  for lo in range(0,len(ids),micro):
   hi=min(len(ids),lo+micro);mask=(ev[0]>=lo)&(ev[0]<hi);sub=(ev[0][mask]-lo,)+tuple(x[mask] for x in ev[1:]);
   with torch.cuda.amp.autocast(True):lp,_=head(uu[lo:hi],hh[lo:hi],valid)
   loss=weighted_event_loss(lp,*sub,float(ev[4].sum()));total=total+loss.detach() if not backward else total+loss
  return total
 seed_all(42);bench=[]
 for mb in (4,8,16,32):
  head=HistoryPreservingXYResidual().to(dev);ids=train_ids[:min(32,len(train_ids))];uu,hh,_=subset(ids);ev=event_arrays(rec,ids,dev);torch.cuda.reset_peak_memory_stats()
  for _ in range(3):
   head.zero_grad(set_to_none=True);mask=ev[0]<mb
   with torch.cuda.amp.autocast(True):lp,_=head(uu[:mb],hh[:mb],valid);loss=weighted_event_loss(lp,*(x[mask] for x in ev),mb)
   loss.backward()
  torch.cuda.synchronize();s=time.perf_counter()
  for _ in range(5):
   head.zero_grad(set_to_none=True);mask=ev[0]<mb
   with torch.cuda.amp.autocast(True):lp,_=head(uu[:mb],hh[:mb],valid);loss=weighted_event_loss(lp,*(x[mask] for x in ev),mb)
   loss.backward()
  torch.cuda.synchronize();dt=time.perf_counter()-s;bench.append({'microbatch':mb,'samples_per_second':5*mb/dt,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20})
 micro=max(bench,key=lambda z:z['samples_per_second'])['microbatch'];write(OUT/'microbatch_benchmark.csv',bench)
 seed_all(42);head=HistoryPreservingXYResidual().to(dev);opt=torch.optim.Adam(head.parameters(),lr=.001);scaler=torch.cuda.amp.GradScaler(True);epoch0=float(score(head,val_ids));history=[{'epoch':0,'validation_xy_nll_per_event':epoch0}];best=(epoch0,0,copy.deepcopy(head.state_dict()));stale=0;samples=[];stop=threading.Event();sampler=threading.Thread(target=gpu_sampler,args=(stop,samples),daemon=True);sampler.start();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();updates=0
 for ep in range(1,51):
  order=np.random.default_rng(42+ep).permutation(train_ids);head.train();loss_sum=0
  for lo in range(0,len(order),32):
   ids=order[lo:lo+32];uu,hh,_=subset(ids);ev=event_arrays(rec,ids,dev);opt.zero_grad(set_to_none=True)
   for m0 in range(0,len(ids),micro):
    m1=min(len(ids),m0+micro);mask=(ev[0]>=m0)&(ev[0]<m1);sub=(ev[0][mask]-m0,)+tuple(x[mask] for x in ev[1:])
    with torch.cuda.amp.autocast(True):lp,_=head(uu[m0:m1],hh[m0:m1],valid);loss=weighted_event_loss(lp,*sub,len(ids))
    scaler.scale(loss).backward();loss_sum+=float(loss.detach());updates+=1
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(head.parameters(),5);scaler.step(opt);scaler.update()
  head.eval();vs=float(score(head,val_ids));history.append({'epoch':ep,'train_loss_per_effective_batch_sum':loss_sum,'validation_xy_nll_per_event':vs});print(f'epoch {ep} validation={vs:.8f}',flush=True)
  if vs<best[0]-1e-7:best=(vs,ep,copy.deepcopy(head.state_dict()));stale=0
  else:stale+=1
  atomic_save({'complete':False,'epoch':ep,'best_epoch':best[1],'state_dict':head.state_dict(),'optimizer':opt.state_dict(),'history':history,'protocol':protocol},CP/'last.pt')
  if stale>=8:break
 torch.cuda.synchronize();timing['training_seconds']=time.perf_counter()-t;stop.set();sampler.join();head.load_state_dict(best[2]);atomic_save({'complete':True,'selected_epoch':best[1],'state_dict':head.state_dict(),'history':history,'protocol':protocol},CP/'best.pt');write(OUT/'training_history.csv',history)
 timing['formal_samples_per_second']=len(train_ids)*max(1,len(history)-1)/timing['training_seconds'];timing['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20;timing['peak_reserved_MiB']=torch.cuda.max_memory_reserved()/2**20
 # Freeze selection before historical evaluation and create cached XY outputs once.
 t=time.perf_counter();head.eval();cand=[]
 with torch.inference_mode():
  for lo in range(0,len(all_ids),32):
   with torch.cuda.amp.autocast(True):cand.append(head(u[lo:lo+32],hist_log[lo:lo+32],valid)[0].exp())
 cand=torch.cat(cand);hist_p=hist_log.exp();v2_p=v2_lxy.exp();area=data.areas;vol=np.diff(ze)[:,None,None]*area[None];metrics=[];daily=[];events=[]
 methods={'history':hist_p,'v2':v2_p,'candidate':cand}
 for sp,ids in (('validation',val_ids),('evaluation',eval_ids)):
  for i in ids:
   j=pos[int(i)];evs=[e for e in rec[int(i)] if e[0] in (2,3)];daily.append({'split':sp,'date':str(data.days[i]),'true_CD':sum(e[4] for e in evs),'mu_CD':float(mu[j,2:4].sum()),'spatial_metrics':'event_day'})
   for e in evs:
    rr={'split':sp,'date':str(data.days[i]),'source_row':e[5],'level':LEVELS[e[0]],'weight':e[4]};g=e[0]-2
    hp=hist_p[j,g].detach().cpu().numpy();lo,hi=tie_rank_interval(hp,area,(e[2],e[3]));rr['history_rank_low']=lo;rr['history_rank_high']=hi;rr['history_rank_group']='<=5%' if hi<=.05 else '5-10%' if hi<=.1 else '>10%';rr['history_nonempty']=history_xy(data,int(i),e[0])[1]>0
    for name,P in methods.items():
     pxy=P[j,g].detach().cpu().numpy();hz=(bx[j,g].float()[:,:,None,:]+cy[j,g].float()[:,:,:,None]+v2.log_thickness[None,:,None,None]).log_softmax(1)[0].exp().detach().cpu().numpy();p3=hz*pxy[None];rr[name+'_xy_nll']=-math.log(max(pxy[e[2],e[3]],1e-300));rr[name+'_xyz_nll']=-math.log(max(p3[e[1],e[2],e[3]],1e-300));rr[name+'_height_nll']=rr[name+'_xyz_nll']-rr[name+'_xy_nll'];a,b=tie_rank_interval(pxy,area,(e[2],e[3]));rr[name+'_xy_rank_low']=a;rr[name+'_xy_rank_high']=b
     for z in XYB:rr[f'{name}_xy_hit_{100*z:g}pct']=float(tie_fraction_selection(pxy,area,z)[e[2],e[3]])
     for z in XYZB:rr[f'{name}_xyz_hit_{100*z:g}pct']=float(tie_fraction_selection(p3,vol,z)[e[1],e[2],e[3]])
     for budget in FIXED:rr[f'{name}_xyz_hit_{int(budget)}m3']=float(tie_fraction_selection(p3,vol,budget/vol.sum())[e[1],e[2],e[3]])
    events.append(rr)
  for lev,gs in (('C',(2,)),('D',(3,)),('C+D',(2,3))):
   ee=[r for r in events if r['split']==sp and (r['level'] in [LEVELS[g] for g in gs])]
   for name in methods:
    truth=np.array([sum(e[4] for e in rec[int(i)] if e[0] in gs) for i in data.splits[sp]])
    predicted=np.array([float(mu[pos[int(i)],list(gs)].sum()) for i in data.splits[sp]])
    row={'split':sp,'model':name,'level':lev,'events':len(ee),'xy_nll':np.mean([r[name+'_xy_nll'] for r in ee]),'xyz_nll':np.mean([r[name+'_xyz_nll'] for r in ee]),'height_nll':np.mean([r[name+'_height_nll'] for r in ee]),'daily_total_mae':float(np.mean(np.abs(truth-predicted)))}
    for z in XYB:row[f'xy_coverage_{100*z:g}pct']=np.mean([r[f'{name}_xy_hit_{100*z:g}pct'] for r in ee])
    for z in XYZB:row[f'xyz_coverage_{100*z:g}pct']=np.mean([r[f'{name}_xyz_hit_{100*z:g}pct'] for r in ee])
    metrics.append(row)
 write(OUT/'metrics_by_period.csv',metrics);write(OUT/'daily_metrics.csv',daily);write(OUT/'event_diagnostics.csv',events)
 strat=[]
 for sp in ('validation','evaluation'):
  for group in ('<=5%','5-10%','>10%'):
   for lev in ('C','D','C+D'):
    z=[r for r in events if r['split']==sp and r['history_rank_group']==group and (lev=='C+D' or r['level']==lev)]
    if z:strat.append({'split':sp,'history_rank_group':group,'level':lev,'events':len(z),'candidate_minus_history_xy_nll':np.mean([r['candidate_xy_nll']-r['history_xy_nll'] for r in z]),'candidate_minus_v2_xy_nll':np.mean([r['candidate_xy_nll']-r['v2_xy_nll'] for r in z]),'candidate_5pct_hits':np.mean([r['candidate_xy_hit_5pct'] for r in z]),'history_5pct_hits':np.mean([r['history_xy_hit_5pct'] for r in z])})
 write(OUT/'stratified_summary.csv',strat)
 rng=np.random.default_rng(42);interval=[]
 for sp in ('validation','evaluation'):
  z=[r for r in events if r['split']==sp];months=sorted(set(r['date'][:7] for r in z))
  for other in ('history','v2'):
   vals=[]
   for _ in range(1000):
    sm=rng.choice(months,len(months),replace=True);a=[r for m in sm for r in z if r['date'].startswith(m)];vals.append(np.mean([r['candidate_xy_nll']-r[other+'_xy_nll'] for r in a]))
   interval.append({'split':sp,'contrast':'candidate_minus_'+other,'point':np.mean([r['candidate_xy_nll']-r[other+'_xy_nll'] for r in z]),'month_block_bootstrap_low':np.quantile(vals,.025),'month_block_bootstrap_high':np.quantile(vals,.975),'replicates':1000})
 write(OUT/'paired_gain_intervals.csv',interval);timing['evaluation_seconds']=time.perf_counter()-t
 # Six frozen dates, cross-date shared scale per level; global + frozen ROI.
 t=time.perf_counter();roi={r['date']:eval(r['roi']) for r in csv.DictReader((ROOT/'results/xy_cross_stripe_fix_v2/frozen_dates_and_roi.csv').open(encoding='utf-8-sig'))};figure=[]
 for lev,g in (('C',0),('D',1),('C+D',None)):
  fields={}
  for d,i in zip(DATES,case_ids):
   j=pos[int(i)];fields[d]={}
   for name,P in methods.items():
    if g is None:fields[d][name]=(mu[j,2]*P[j,0]+mu[j,3]*P[j,1]).detach().cpu().numpy()
    else:fields[d][name]=(mu[j,g+2]*P[j,g]).detach().cpu().numpy()
  vmax=max(f.max() for x in fields.values() for f in x.values())
  for d in DATES:
   sl=roi[d];fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained');im=None
   for col,name in enumerate(methods):
    f=fields[d][name];im=ax[0,col].imshow(f,origin='lower',interpolation='nearest',vmin=0,vmax=vmax,cmap='magma');ax[0,col].set_title(name+' full');ax[1,col].imshow(f[sl[0]:sl[1],sl[2]:sl[3]],origin='lower',interpolation='nearest',vmin=0,vmax=vmax,cmap='magma');ax[1,col].set_title(name+' frozen R80')
   fig.colorbar(im,ax=ax,label='expected count / XY cell');fig.suptitle(f'{d} {lev}; shared across six dates and three methods');fn=f'{d}_{lev}_XY.png';fig.savefig(FIG/fn,dpi=180);plt.close(fig);figure.append({'date':d,'level':lev,'projection':'XY','file':'figures/'+fn,'shared_vmax':vmax})
 write(OUT/'figure_index.csv',figure);timing['plot_seconds']=time.perf_counter()-t
 v2_state_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in v2.state_dict().values())).hexdigest();checks={'epoch0_history_max_abs':float((HistoryPreservingXYResidual().to(dev)(u[:8],hist_log[:8],valid)[0].exp()-hist_p[:8]).abs().max()),'candidate_probability_sum_max_abs':float((cand.sum((-2,-1))-1).abs().max()),'residual_bound':LOG4,'selected_epoch':best[1],'v2_checkpoint_sha_unchanged':sha(V2)==EXPECTED_V2,'source_sha_unchanged':sha(ROOT/'data/source/events_local.csv')==old_hashes['data/source/events_local.csv'],'mu_unchanged_by_construction':True,'conditional_height_unchanged_by_construction':True,'v2_requires_grad_any':any(p.requires_grad for p in v2.parameters()),'training_runs':1,'optimizer_steps':updates,'event_rows':len(events),'figures':len(figure)};dump(OUT/'numeric_checks.json',checks)
 timing.update({'status':'completed_and_stopped','gpu':torch.cuda.get_device_name(0),'gpu_utilization_mean_pct':float(np.mean([x[0] for x in samples])) if samples else None,'gpu_utilization_max_pct':float(np.max([x[0] for x in samples])) if samples else None,'gpu_memory_sample_max_MiB':float(np.max([x[1] for x in samples])) if samples else None,'microbatch_selected':micro,'effective_batch':32,'parameter_count':sum(p.numel() for p in head.parameters()),'selected_epoch':best[1],'total_seconds':time.perf_counter()-t_all});dump(OUT/'runtime.json',timing)
 lk={(r['split'],r['model'],r['level']):r for r in metrics};gain={(r['split'],r['contrast']):r for r in interval};lines=['# 历史热点保留与受约束XY残差：单候选GPU对照','', '> 冻结v2表示后的后续修正试验；不是与v2从头同初始化的架构消融。唯一seed42训练一次；后期为已查看历史评价。','',f"选中epoch **{best[1]}**（epoch0={epoch0:.6f}）；microbatch={micro}，训练{timing['training_seconds']:.2f}s，正式吞吐{timing['formal_samples_per_second']:.1f} event-days/s，GPU利用率均值/峰值={timing['gpu_utilization_mean_pct']}/{timing['gpu_utilization_max_pct']}%，峰值allocated/reserved={timing['peak_allocated_MiB']:.1f}/{timing['peak_reserved_MiB']:.1f}MiB。",'', '## 核心回答','']
 for sp in ('validation','evaluation'):
  h=lk[(sp,'history','C+D')];v=lk[(sp,'v2','C+D')];c=lk[(sp,'candidate','C+D')];gh=gain[(sp,'candidate_minus_history')];gv=gain[(sp,'candidate_minus_v2')];lines.append(f"- **{sp}** C+D XY NLL：历史 {h['xy_nll']:.4f}、v2 {v['xy_nll']:.4f}、候选 {c['xy_nll']:.4f}；候选-历史={gh['point']:.4f}（月块95%区间 {gh['month_block_bootstrap_low']:.4f}至{gh['month_block_bootstrap_high']:.4f}），候选-v2={gv['point']:.4f}。5%覆盖：{h['xy_coverage_5pct']:.3f}/{v['xy_coverage_5pct']:.3f}/{c['xy_coverage_5pct']:.3f}。")
 lines+=['','历史热点内（<=5%）、边缘（5-10%）和历史外（>10%）的增益与命中见 `stratified_summary.csv`；这回答“保住热点/改善热点外”，但分层使用未来事件，仅作事后归因，不能门控预测。C、D分开报告；D验证6、后期10，不能作稳定结论。','', '总量mu和逐能级条件高度冻结，日总量MAE三方必须相同；历史XYZ是历史XY×冻结v2条件高度的混合参照。联合C+D条件高度会因C/D XY权重改变，未宣称严格不变。Z绝对基准、监测完整性和未知地质仍pending。','', '静态图对同能级六日期三方法使用共同线性vmax、nearest、固定R80；不平滑、不用未来定义ROI。完成即停，不追加lambda、结构、seed、高度或发生门控。'];(OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
 dump(OUT/'source_manifest.json',{'source':str((ROOT/'data/source/events_local.csv').relative_to(ROOT)),'source_sha256':EXPECTED_SOURCE,'v2_checkpoint':str(V2.relative_to(ROOT)),'v2_sha256':EXPECTED_V2,'old_artifacts_unchanged':all(sha(ROOT/k)==v for k,v in old_hashes.items())});dump(OUT/'completion.json',{'status':'completed_and_stopped',**checks,'runtime':timing})
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','selected_epoch':best[1],'microbatch':micro,'output':str(OUT)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()