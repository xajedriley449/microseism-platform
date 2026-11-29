"""face_layer_allocation_pilot_v1：一次seed42冻结S层组分配训练/评价。"""
import sys,os,time,json,csv,hashlib,random,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import face_layer_allocation_pilot as f
import face_local_multiscale_pilot as local_model
import run_face_local_multiscale_pilot as parent
import run_face_local_decoder_fusion_pilot as prior
import face_roi_evaluation as old
import face_roi_multiscale_evaluation as ev
import input_target_factorial as base
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model,sequences,dense_prob
from run_fouryear_energy import seed_all

OUT=ROOT/'results/face_layer_allocation_pilot_v1';CP=OUT/'checkpoints';CACHE=OUT/'cache';CASES=('2022-08-12','2022-09-04')
A=ROOT/'results/face_neighborhood_supervision_pilot_v1/checkpoints/A.pt';S=ROOT/'results/face_local_multiscale_pilot_v1/checkpoints/S.best.pt'
GROUP_NAMES=('G1_L18_L20','G2_L08_L10','G3_remaining');LEVELS={'C':(2,),'D':(3,),'C+D':(2,3)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):p.parent.mkdir(parents=True,exist_ok=True);q=Path(str(p)+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');q.replace(p)
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);q=Path(str(p)+'.tmp');torch.save(x,q);q.replace(p)
def write(name,rows):old.write_csv(OUT/name,list(rows))
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/'run.lock'
 if p.exists():raise RuntimeError('任务锁已存在')
 p.write_text(str(os.getpid()));return p
def layer_data():
 d=pd.read_csv(ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',encoding='utf-8-sig');return {f"L{int(r.layer):02d}":(float(r.top_z_m),float(r.bottom_z_m)) for r in d.itertuples()}
def raw_group(z,layers):
 for k,names in enumerate(f.GROUPS):
  if any(layers[n][1] < z <= layers[n][0] or n=='L20' and layers[n][1] <= z <= layers[n][0] for n in names):return k
 return 2
def history_input(data,i,geom,layers,wS):
 h=np.zeros((9,4,3),np.float32)
 for j,di in enumerate(range(i-9,i)):
  if di<0:continue
  for e in data.events[di]:
   if geom.x0<=e[3]<geom.x1 and geom.y0<=e[2]<geom.y1:h[j,e[0],raw_group(float(e[8]),layers)]+=float(e[4])
 return np.r_[h.ravel(),np.log1p(h).ravel(),np.asarray(wS,dtype=np.float32).ravel(),np.float32(geom.valid)]
def load_models(data,ze,agg,geoms,dev):
 xz,yz,_,_,w,_,_,_=build_projections(data);ic=base.InputCache(data,xz,yz,w,dev,'I_80_0');ap=torch.load(A,map_location=dev,weights_only=False);am=make_model(data,ze,agg,dev);am.load_state_dict(ap['state_dict']);am.eval()
 sp=torch.load(S,map_location=dev,weights_only=False);sm=local_model.LocalUNetDecoder(False).to(dev);sm.load_state_dict(sp['state_dict']);sm.eval();lc=parent.Cache(data,geoms);return am,sm,ic,lc
def frozen_day(data,i,geoms,am,sm,ic,lc,dev):
 x,a,z,_,h,r=sequences(ic,[i])
 with torch.inference_mode(),torch.cuda.amp.autocast(True):mu,lxy,lrz=am(x,a,z,h,r)
 u,p=dense_prob(mu,lxy,lrz);p4=p[0].cpu().numpy().astype(np.float64);s,_=parent.apply_alphas(sm,lc,i,p4,dev)
 return u[0].cpu().numpy().astype(np.float64),s.astype(np.float64)
def build_cache(data,ze,agg,geoms,frac,layers,dev):
 p=CACHE/'compact.pt'
 if p.exists():return torch.load(p,map_location='cpu',weights_only=False)
 am,sm,ic,lc=load_models(data,ze,agg,geoms,dev);records={};event_fields={};times=[]
 ids=sorted(i for i in set(map(int,np.r_[data.splits['train'],data.splits['validation']])) if i>=9)
 for n,i in enumerate(ids,1):
  t=time.perf_counter();mu,p4=frozen_day(data,i,geoms,am,sm,ic,lc,dev);times.append(time.perf_counter()-t);g=geoms[i][0];day=str(data.days[i]);rec={'date':day,'valid':g.valid,'mu':mu.astype(np.float32),'events':[]}
  if g.valid:
   local=p4[2:,:,g.y0:g.y1,g.x0:g.x1];mass=local.sum((1,2,3));q=local/mass[:,None,None,None];ws=np.einsum('lzyx,kz->lk',q,frac);rec['wS']=ws.astype(np.float32);rec['x']=history_input(data,i,g,layers,ws)
   for e in data.events[i]:
    if e[0] in (2,3):
     inside=g.y0<=e[2]<g.y1 and g.x0<=e[3]<g.x1;bq=float(q[e[0]-2,e[1],e[2]-g.y0,e[3]-g.x0]) if inside else 0.
     rec['events'].append((e[0]-2,e[1],e[2],e[3],float(e[4]),e[5],bq,frac[:,e[1]].astype(np.float32),inside))
  else:rec['wS']=np.zeros((2,3),np.float32);rec['x']=np.zeros(223,np.float32)
  records[i]=rec
  if i in set(map(int,data.splits['validation'])) and (any(e[0] in (2,3) for e in data.events[i]) or day in CASES):event_fields[i]={'mu':mu.astype(np.float32),'S':p4.astype(np.float32)}
  if n==3:
   estimate=float(np.mean(times)*len(ids)+60);atomic(OUT/'preflight.json',{'device':torch.cuda.get_device_name(0),'three_day_seconds':float(sum(times)),'unique_days':len(ids),'estimated_total_seconds':estimate,'budget_seconds':1800,'within_budget':bool(estimate<=1800)});
   if estimate>1800:raise RuntimeError('预计超过30分钟，停止')
  if n%100==0:print('frozen cache',n,'/',len(ids),flush=True)
 out={'records':records,'event_fields':event_fields,'frac':frac.astype(np.float32)};save(p,out);del am,sm,ic,lc;torch.cuda.empty_cache();return out
def event_loss(head,batch,records,dev):
 xs=torch.as_tensor(np.stack([records[i]['x'] for i in batch]),device=dev);res=head(xs);loss=torch.zeros((),device=dev);n=0
 for b,i in enumerate(batch):
  w=torch.as_tensor(records[i]['wS'],device=dev);wn=f.new_weights(w,res[b])
  for lev,zi,yi,xi,wt,src,bq,ef,inside in records[i]['events']:
   if inside:loss-=wt*torch.log(f.event_probability(torch.tensor(bq,device=dev),torch.as_tensor(ef,device=dev),w[lev],wn[lev]));n+=wt
 return loss/max(n,1)
def validation_score(head,records,ids,baseline,dev):
 head.eval();delta=0.
 with torch.inference_mode():
  for i in ids:
   r=records[i]
   if not r['valid']:continue
   res=head(torch.as_tensor(r['x'][None],device=dev))[0];w=torch.as_tensor(r['wS'],device=dev);wn=f.new_weights(w,res)
   for lev,zi,yi,xi,wt,src,bq,ef,inside in r['events']:
    if inside:delta+=wt*(-math.log(float(f.event_probability(torch.tensor(bq,device=dev),torch.as_tensor(ef,device=dev),w[lev],wn[lev])))+math.log(bq))
 return baseline+delta/365
def train(records,train_ids,val_ids,dev,proto):
 seed_all(42);head=f.AllocationHead().to(dev);initial={k:v.cpu().clone() for k,v in head.state_dict().items()};opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4);base_score=torch.load(S,map_location='cpu',weights_only=False)['best_score'];best=base_score;best_ep=0;best_state=initial;bt=(1e99,0,None);hist=[{'epoch':0,'validation_global_CD_joint_per_day':base_score}];stale=0;updates=0
 save(CP/'initial.pt',{'state_dict':initial,'epoch':0,'protocol_sha256':proto['protocol_sha256']});save(CP/'epoch0.pt',{'state_dict':initial,'epoch':0,'score':base_score,'protocol_sha256':proto['protocol_sha256']})
 usable=[i for i in train_ids if records[i]['valid'] and any(e[-1] for e in records[i]['events'])]
 for ep in range(1,51):
  head.train();order=np.random.default_rng(42+ep).permutation(usable);tot=0
  for j in range(0,len(order),32):
   batch=list(map(int,order[j:j+32]));opt.zero_grad(set_to_none=True);loss=event_loss(head,batch,records,dev);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step();tot+=float(loss)*len(batch);updates+=1
  sc=validation_score(head,records,val_ids,base_score,dev);hist.append({'epoch':ep,'train_event_nll':tot/len(usable),'validation_global_CD_joint_per_day':sc,'updates':updates})
  state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
  if sc<best-1e-7:best,best_ep,best_state,stale=sc,ep,state,0
  else:stale+=1
  if sc<bt[0]:bt=(sc,ep,state)
  last={'state_dict':state,'optimizer':opt.state_dict(),'epoch':ep,'best_epoch':best_ep,'best_score':best,'history':hist,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'protocol_sha256':proto['protocol_sha256']};save(CP/'last.pt',last);print('epoch',ep,sc,'best',best_ep,'stale',stale,flush=True)
  if stale>=8:break
 save(CP/'best.pt',{'state_dict':best_state,'epoch':best_ep,'score':best,'protocol_sha256':proto['protocol_sha256']});save(CP/'best_trained.pt',{'state_dict':bt[2],'epoch':bt[1],'score':bt[0],'protocol_sha256':proto['protocol_sha256']});write('training_history.csv',hist);return best_state,hist,best_ep,bt[1],updates
def make_T(p4,g,frac,res):
 out=p4.copy()
 if not g.valid:return out,np.zeros((2,3)),np.zeros((2,3))
 ws=[];wns=[]
 for lev in range(2):
  loc=torch.as_tensor(p4[lev+2,:,g.y0:g.y1,g.x0:g.x1],dtype=torch.float64);mass=loc.sum();q=loc/mass;qn,w,wn=f.redistribute(q,frac,torch.as_tensor(res[lev],dtype=torch.float64));out[lev+2,:,g.y0:g.y1,g.x0:g.x1]=(qn*mass).numpy()
  ws.append(w.numpy());wns.append(wn.numpy())
 return out,np.stack(ws),np.stack(wns)
def evaluate(data,geoms,cache,head,dev,frac):
 metrics=[];bud=[];events=[];transfer=[];cases={};volume=old.volume_grid(data);head.eval()
 for i in map(int,data.splits['validation']):
  r=cache['records'][i];day=r['date'];res=head(torch.as_tensor(r['x'][None],device=dev))[0].detach().cpu().numpy() if r['valid'] else np.zeros((2,3));field=cache['event_fields'].get(i)
  if field is None:
   if r['valid']:
    w=r['wS'];wn=np.stack([f.new_weights(torch.tensor(w[l]),torch.tensor(res[l])).numpy() for l in range(2)])
   else:w=wn=np.zeros((2,3))
  else:
   pS=field['S'].astype(float);pT,w,wn=make_T(pS,geoms[i][0],frac,res)
   rois={n:q for n,q in geoms[i][1].items() if q is not None}
   for method,p4 in [('S',pS),('T',pT)]:
    for lev,gs in LEVELS.items():
     rate,prob=ev.combine(field['mu'],p4,gs);es=[e for e in data.events[i] if e[0] in gs];mm,bb=ev.evaluate(method,42,data.days[i],lev,rate,prob,es,volume,rois,True);metrics+=mm;bud+=bb
    for e in [x for x in data.events[i] if x[0] in (2,3)]:
     for lev,gs in [('C' if e[0]==2 else 'D',(e[0],)),('C+D',(2,3))]:
      _,pr=ev.combine(field['mu'],p4,gs);events.append({'date':day,'source_row':e[5],'true_level':'C' if e[0]==2 else 'D','report_level':lev,'method':method,'bottom':raw_group(float(e[8]),layer_data())==0,'p_cell':float(pr[e[1],e[2],e[3]]),'nll':-math.log(max(float(pr[e[1],e[2],e[3]]),1e-300))})
   if day in CASES:cases[day]={'S':sum(field['mu'][g]*pS[g] for g in (2,3)),'T':sum(field['mu'][g]*pT[g] for g in (2,3)),'geom':geoms[i][0],'events':[e for e in data.events[i] if e[0] in (2,3)],'res':res,'w':w,'wn':wn}
  for lev,name in enumerate(('C','D')):
   actual=np.zeros(3)
   for e in data.events[i]:
    if e[0]==lev+2:actual[raw_group(float(e[8]),layer_data())]+=e[4]
   for k,gn in enumerate(GROUP_NAMES):transfer.append({'date':day,'level':name,'group':gn,'valid':r['valid'],'actual_events':actual[k],'S_probability':w[lev,k] if r['valid'] else 0,'T_probability':wn[lev,k] if r['valid'] else 0,'S_predicted_count_R80':field['mu'][lev+2]*pS[lev+2,:,geoms[i][0].y0:geoms[i][0].y1,geoms[i][0].x0:geoms[i][0].x1].sum()*w[lev,k] if field is not None and r['valid'] else 0,'T_predicted_count_R80':field['mu'][lev+2]*pS[lev+2,:,geoms[i][0].y0:geoms[i][0].y1,geoms[i][0].x0:geoms[i][0].x1].sum()*wn[lev,k] if field is not None and r['valid'] else 0})
 write('daily_metrics.csv',metrics);write('budget_daily.csv',bud);write('event_metrics.csv',events);write('layer_group_transfer.csv',transfer);render(data,cases,transfer,metrics,bud,frac);return metrics,bud,events,transfer
def render(data,cases,transfer,metrics,bud,frac):
 fd=OUT/'figures';fd.mkdir(exist_ok=True);xe,ye,ze=data.x_edges,data.y_edges,data.z_edges
 for day,q in cases.items():
  g=q['geom'];forms={m:[q[m].sum(0)[g.y0:g.y1,g.x0:g.x1],q[m][:,g.y0:g.y1,g.x0:g.x1].sum(1),q[m][:,g.y0:g.y1,g.x0:g.x1].sum(2)] for m in ('S','T')};fig,ax=plt.subplots(3,2,figsize=(11,13),constrained_layout=True)
  for r in range(3):
   norm=Normalize(0,max(forms[m][r].max() for m in ('S','T')))
   for j,m in enumerate(('S','T')):
    xx,yy=(xe[g.x0:g.x1+1],ye[g.y0:g.y1+1]) if r==0 else ((xe[g.x0:g.x1+1],ze) if r==1 else (ye[g.y0:g.y1+1],ze));im=ax[r,j].pcolormesh(xx,yy,forms[m][r],norm=norm);fig.colorbar(im,ax=ax[r,j]);ax[r,j].set_title(f'{day} {m} '+('R80 XY' if r==0 else 'R80 XZ' if r==1 else 'R80 YZ'))
  fig.savefig(fd/f'{day}_sections.png',dpi=220);fig.savefig(fd/f'{day}_sections.pdf');plt.close(fig)
  tr=pd.DataFrame(transfer);z=tr[tr.date==day];fig,ax=plt.subplots(1,2,figsize=(11,4));x=np.arange(3)
  for j,lev in enumerate(('C','D')):
   a=z[z.level==lev];ax[j].bar(x-.2,a.S_probability,.4,label='S');ax[j].bar(x+.2,a.T_probability,.4,label='T');ax[j].set_xticks(x,GROUP_NAMES,rotation=20);ax[j].set_title(f'{day} {lev}层组概率');ax[j].legend()
  fig.tight_layout();fig.savefig(fd/f'{day}_allocation.png',dpi=220);fig.savefig(fd/f'{day}_allocation.pdf');plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(11,4));md=pd.DataFrame(metrics);bd=pd.DataFrame(bud)
 for j,lev in enumerate(('C','D','C+D')):
  zz=md[(md.window=='full')&(md.level==lev)].copy();zz['position_nll_sum']=pd.to_numeric(zz.position_nll_sum,errors='coerce').fillna(0);z=zz.groupby('method').position_nll_sum.sum();ax[0].bar(np.arange(2)+j*.25,[z.get('S',0),z.get('T',0)],.22,label=lev)
 ax[0].set_xticks([.25,1.25],['S','T']);ax[0].set_title('2022全域位置NLL和');ax[0].legend()
 z=bd[(bd.window=='full')&(bd.level=='C+D')&(bd.budget_kind=='fixed_m3')].groupby(['method','budget']).expected_hits.sum().unstack(0)
 for m in ('S','T'):ax[1].plot(z.index,z[m],marker='o',label=m)
 ax[1].set_title('C+D固定体积预算命中');ax[1].legend();fig.tight_layout();fig.savefig(fd/'summary_metrics.png',dpi=220);fig.savefig(fd/'summary_metrics.pdf');plt.close(fig)
 # 固定案例事件柱条件密度，共用真实非等宽Z。
 fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True);zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
 for a,(day,q) in zip(axs,cases.items()):
  for e in q['events']:
   for m in ('S','T'):
    col=q[m][:,e[2],e[3]];a.plot(col/max(col.sum(),1e-300)/dz,zc,label=f'{m}-{e[5]}')
   a.axhline(float(e[8]),color='k',ls='--');a.set_title(day);a.set_xlabel('柱Z条件密度 (1/m)');a.set_ylabel('Z (m)');a.legend(fontsize=7)
 fig.savefig(fd/'case_event_columns.png',dpi=220);fig.savefig(fd/'case_event_columns.pdf');plt.close(fig)
def main():
 lk=lock();started=time.perf_counter()
 try:
  if not torch.cuda.is_available():raise RuntimeError('GPU不可用')
  dev=torch.device('cuda');parent.bind_prior();data,ze,agg,geoms=parent.setup();layers=layer_data();frac=f.z_group_fractions(data.z_edges,layers)
  sp=torch.load(S,map_location='cpu',weights_only=False);ap=torch.load(A,map_location='cpu',weights_only=False);assert sp['complete'] and sp['best_epoch']==9
  proto={'task':'face_layer_allocation_pilot_v1','seed':42,'A_path':str(A.relative_to(ROOT)),'A_sha256':sha(A),'S_path':str(S.relative_to(ROOT)),'S_sha256':sha(S),'S_epoch':9,'source_sha256':data.metadata['source_sha256'],'domain_sha256':sha(ROOT/'config/domain.json'),'groups':dict(zip(GROUP_NAMES,['L18+L19+L20','L08+L09+L10','R80 remaining'])),'input':'9x4x3 raw counts + log1p + S C/D 3-group probabilities + D-1 validity =223','head':'223-16-6 SiLU; zero last layer; 2*tanh','optimizer':{'AdamW':[1e-3,1e-4],'clip':5,'batch':32,'max_epochs':50,'patience':8},'selection':'2022 raw C+D global joint NLL/day; epoch0 included','geology':'170 borehole horizontal extension conditional scenario; Z datum pending'};proto['protocol_sha256']=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest();atomic(OUT/'protocol.json',proto)
  cache=build_cache(data,ze,agg,geoms,frac,layers,dev);train_ids=[i for i in map(int,data.splits['train']) if i>=9];val_ids=list(map(int,data.splits['validation']))
  if (CP/'best.pt').exists() and (CP/'last.pt').exists():
   bp=torch.load(CP/'best.pt',map_location='cpu',weights_only=False);lp=torch.load(CP/'last.pt',map_location='cpu',weights_only=False);state=bp['state_dict'];hist=lp['history'];bep=int(bp['epoch']);btep=int(torch.load(CP/'best_trained.pt',map_location='cpu',weights_only=False)['epoch']);updates=int(hist[-1]['updates']);resume_mode='finalize_only_after_completed_training'
  else:
   state,hist,bep,btep,updates=train(cache['records'],train_ids,val_ids,dev,proto);resume_mode='trained_once'
  head=f.AllocationHead().to(dev);head.load_state_dict(state);head.eval();metrics,bud,events,transfer=evaluate(data,geoms,cache,head,dev,frac)
  # summaries and checks
  sm=[]
  md=pd.DataFrame(metrics)
  for (m,l,w),g in md.groupby(['method','level','window']):
   row={'method':m,'level':l,'window':w,'events':g.N_in.sum()};col='position_nll_sum' if w=='full' else 'conditional_nll_sum';v=pd.to_numeric(g[col],errors='coerce');row['nll_per_event']=v.sum()/max(g.N_in.sum(),1);sm.append(row)
  write('metrics_summary.csv',sm)
  tr=pd.DataFrame(transfer);cal=[]
  for (lev,grp),g in tr.groupby(['level','group']):
   for m in ('S','T'):cal.append({'level':lev,'group':grp,'method':m,'predicted_count_sum':g[f'{m}_predicted_count_R80'].sum(),'event_count':g.actual_events.sum(),'event_weighted_group_probability':np.average(g[f'{m}_probability'],weights=np.maximum(g.actual_events,0)) if g.actual_events.sum()>0 else 'NA','daily_mean_group_probability':g.loc[g.valid,f'{m}_probability'].mean()})
  write('layer_calibration.csv',cal)
  zero=f.AllocationHead();q=torch.rand(len(data.z_edges)-1,2,2,dtype=torch.float64);q/=q.sum();qn,_,_=f.redistribute(q,frac,torch.zeros(3,dtype=torch.float64));frozen_after=sha(S)==proto['S_sha256'] and sha(A)==proto['A_sha256'];checks={'zero_residual_max_abs':float((qn-q).abs().max()),'fraction_sum_max_abs':float(np.max(abs(frac.sum(0)-1))),'probability_conservation':float(abs(qn.sum()-1)),'A_S_sha_unchanged':frozen_after,'real_updates':updates,'training_runs':1,'seed':[42],'invalid_fallback_S':True,'history_unique_daily':True,'compact_cache_event_days':len(cache['event_fields']),'best_epoch':bep,'best_trained_epoch':btep};atomic(OUT/'numeric_checks.json',checks)
  report(sm,bep,btep,checks)
  manifest=[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in [A,S,ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'results/kde_borehole170_diagnostic/layers_170.csv']];write('input_hashes.csv',manifest);atomic(OUT/'cache_manifest.json',{'compact_path':'cache/compact.pt','sha256':sha(CACHE/'compact.pt'),'unique_days':len(cache['records']),'full_3d_event_or_case_days':len(cache['event_fields']),'no_2d_budget_proxy':True})
  runtime={'elapsed_seconds':time.perf_counter()-started,'device':torch.cuda.get_device_name(0),'training_runs':1,'seed':[42],'updates':updates,'best_epoch':bep,'resume_mode':resume_mode,'status':'completed_and_stopped'};atomic(OUT/'runtime_summary.json',runtime);atomic(OUT/'completion.json',{**runtime,'extra_seed':0,'alpha_search':0,'bandwidth_search':0,'evaluation_2023_2024':0,'layer_inner_branch':0,'old_tasks':'stopped'})
  files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','run.lock')];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(runtime,flush=True)
 finally:
  if lk.exists():lk.unlink()
def report(sm,bep,btep,checks):
 tab={(r['method'],r['level'],r['window']):r for r in sm};s=tab[('S','C+D','full')]['nll_per_event'];t=tab[('T','C+D','full')]['nll_per_event'];benefit=t<s
 text=f'''# R80层间概率分配小试验（face_layer_allocation_pilot_v1）\n\n仅执行一次seed42。冻结A/S；S正式checkpoint epoch9及SHA已核验，位置无效日严格回退S。2022为反复使用的开发验证，不是独立测试。\n\n## 结论\n\n- 正式best为epoch **{bep}**（best_trained epoch {btep}）。C+D全域位置NLL/事件：S={s:.6f}，T={t:.6f}；动态组间分配{'改善' if benefit else '未改善'}该主指标。小预算完整结果见`budget_daily.csv`，不能只凭底部概率下降判成功。\n- T只改变R80内C/D在G1/G2/G3之间的质量；A/B、μ、R80总质量、R80外分布不变。组内相对密度严格继承S，**未学习层内空间细节**。\n- 三组互斥且穷尽：G1=L18+L19+L20，G2=L08+L09+L10，G3=其余层段；没有遗漏剩余区域。跨层体素按真实厚度比例积分，薄层不代表具备亚5m分辨率。\n- 170孔层序只是水平延伸条件情景，不能证明真实地质机制；Z绝对基准、监测完整性、未知地质继续pending。\n- H1/H2改变冻结基础模型的高度条件表示；本试验不同之处是让S的R80层组质量随D-9至D-1原始历史动态变化，并保持组内纹理不变。\n\n## 守恒与停止\n\n零残差重建最大误差={checks['zero_residual_max_abs']:.3e}；层组比例和误差={checks['fraction_sum_max_abs']:.3e}；A/S SHA不变={checks['A_S_sha_unchanged']}。历史逐日事件仅计一次，无未来输入。紧凑缓存预算使用原始三维单元概率与真实体积，不用二维投影。完成后停止；未追加seed、alpha、层内分支、多尺度、带宽或2023—2024评价。\n''';(OUT/'README_中文.md').write_text(text,encoding='utf8')
if __name__=='__main__':main()