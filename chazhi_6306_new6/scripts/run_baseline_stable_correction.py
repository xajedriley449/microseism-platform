from __future__ import annotations
import os;os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np,torch,matplotlib.pyplot as plt
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from baseline_stable_improvement import Residual,Split,metrics,choose_epoch
OUT=ROOT/'results/new6_baseline_stable_correction_v1';CK=OUT/'checkpoints';FIG=OUT/'figures';N4=ROOT.parent/'chazhi_6306_new4';SEEDS=(42,43,44);EPS=1e-4
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def wc(p,rs):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_data():
 cat=rd(N4/'results/multiview_count_head_v1/daily_catalog.csv');dates=[r['date'] for r in cat];sp=np.array([r['split'] for r in cat]);ev=rd(ROOT/'data/source/events_local.csv');cal0=np.datetime64('2020-02-14');cal1=np.datetime64(dates[-1]);days=np.arange(cal0,cal1+np.timedelta64(1,'D'));pos={str(d):i for i,d in enumerate(days)};AB=np.zeros(len(days));CD=np.zeros(len(days));
 for e in ev:
  d=e['timestamp'][:10]
  if d in pos and e['in_study_domain']=='True':
   b=int(e['energy_band']);AB[pos[d]]+=b<2;CD[pos[d]]+=b>=2
 # CD标签及其历史必须使用权威日目录的既定过滤口径；原始事件坐标仍用于独立空间场。
 # 这样既保持完整自然日窗口，也不会把目录外/边界审核差异静默重新纳入计数标签。
 for r in cat:CD[pos[r['date']]]=float(r['n_cd'])
 z=np.load(N4/'results/multiview_count_head_v1/input_features.npz');H=z['H'];dyn=np.load(N4/'results/height_memory_count_v1/dynamic_daily_state.npz');mem=np.log1p(dyn['M'][z['ids']]);feat=[];y=[];h9=[]
 for d in dates:
  i=pos[d];q=[]
  for a in (AB,CD):
   for w in (1,3,9,30,60):q.append(a[max(0,i-w):i].sum()/w)
  prev=np.where(CD[:i]>0)[0];q += [min(60,i-prev[-1]) if len(prev) else 60,float(CD[max(0,i-9):i].sum()==0)];feat.append(q);y.append(CD[i]);h9.append(CD[max(0,i-9):i].sum()/9+1e-6)
 X=np.c_[H,mem,np.array(feat)].astype('f4');y=np.array(y);h9=np.array(h9);tr=sp=='train';mean=X[tr].mean(0);std=X[tr].std(0);std[std==0]=1;X=(X-mean)/std
 # authoritative old history9 must match because catalog itself is natural-daily and source filter is identical
 old=rd(ROOT/'results/new6_count_field_integration_v1/daily_predictions.csv');auth={r['date']:float(r['mu']) for r in old if r['method']=='history9'};err=max(abs(auth[d]-h9[i]) for i,d in enumerate(dates));return cat,ev,y,sp,X,h9,mean,std,err,AB,CD,pos
def train(cat,y,sp,X,h9,mean,std,dev,protohash):
 tr=sp=='train';va=sp=='validation';tm=y[tr].mean();r9=np.array([(y[max(0,i-9):i].sum()+tm)/10 for i in range(len(y))]);tx=torch.tensor(X,device=dev);ty=torch.tensor(y,dtype=torch.float32,device=dev);tb=torch.tensor(r9,dtype=torch.float32,device=dev);runs=[];pred={}
 for kind in ('B1','B2','C'):
  for seed in SEEDS:
   torch.manual_seed(seed);m=(Split(X.shape[1],max(.001,min(.999,(y[tr]>0).mean())),max(1.001,y[tr][y[tr]>0].mean())) if kind=='C' else Residual(X.shape[1])).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-3);hist=[];states=[];best=-1
   for ep in range(201):
    m.eval()
    with torch.inference_mode():mu=(m(tx)[0] if kind=='C' else m(tx,tb));hist.append({'epoch':ep,**metrics(mu[va].cpu().numpy(),y[va])});states.append({k:v.detach().cpu().clone() for k,v in m.state_dict().items()})
    best=choose_epoch(hist,metrics(h9[va],y[va]))['epoch']
    if ep==200 or ep-best>=20:break
    m.train();opt.zero_grad()
    if kind=='C':mu,q,mp=m(tx);loss=torch.nn.functional.binary_cross_entropy(q[tr],(ty[tr]>0).float())+torch.where(ty[tr]>0,mp[tr]-ty[tr]*torch.log(mp[tr]),torch.zeros_like(mp[tr])).mean()
    else:
     mu=m(tx,tb);delta=m.o(m.h(tx)).squeeze(1);loss=(mu[tr]-ty[tr]*torch.log(mu[tr])).mean()+.01*(delta[tr]**2).mean()
     if kind=='B2':loss+=.5*((mu[tr]-ty[tr])**2).mean()/(float((y[tr]**2).mean())+1e-6)
    loss.backward();opt.step()
   m.load_state_dict(states[best]);m.eval();
   with torch.inference_mode():pred[kind,seed]=(m(tx)[0] if kind=='C' else m(tx,tb)).cpu().numpy()
   q={'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':best,'last_epoch':ep,'history':hist,'protocol_hash':protohash,'normalization_mean':mean,'normalization_std':std};CK.mkdir(parents=True,exist_ok=True);torch.save(q,CK/f'{kind}_seed{seed}_best.pt');torch.save(q,CK/f'{kind}_seed{seed}_last.pt');runs.append({'run_id':f'{kind}_seed{seed}','best_epoch':best,'last_epoch':ep,'selection_reference':'history9','protocol_hash':protohash,'device':torch.cuda.get_device_name(0)});print(time.strftime('%H:%M:%S'),runs[-1],flush=True)
 return runs,pred,r9
def count_outputs(cat,y,sp,h9,pred,r9):
 old=rd(ROOT/'results/new6_count_field_integration_v1/daily_predictions.csv');hm0={}
 for r in old:
  if r['method']=='HM':hm0.setdefault(r['date'],[]).append(float(r['mu']))
 hm=np.array([np.mean(hm0[r['date']]) for r in cat]);cand={'history9':h9,'HM':hm,'r9s':r9}
 for a in (0,.1,.25,.5,.75,1):cand[f'HMmix_{a}']=(1-a)*h9+a*hm
 for k in ('B1','B2','C'):
  ens=np.mean([pred[k,s] for s in SEEDS],0)
  for s in SEEDS:cand[f'{k}_seed{s}']=pred[k,s]
  for a in (0,.25,.5,.75,1):cand[f'{k}_mix_{a}']=(1-a)*h9+a*ens
 va=sp=='validation';base=metrics(h9[va],y[va]);feas=[]
 for n,a in cand.items():
  z=metrics(a[va],y[va]);
  if z['nll']<=base['nll'] and z['mae']<=1.02*base['mae'] and z['rmse']<=1.02*base['rmse']:feas.append((n,a,z))
 strict=[q for q in feas if any(q[2][k]<base[k]-1e-12 for k in ('nll','mae','rmse'))];sel=min(strict,key=lambda q:(q[2]['nll'],q[2]['mae'],q[2]['rmse'])) if strict else ('history9',h9,base);name,final,_=sel
 rows=[]
 for i,r in enumerate(cat):
  base_row={'date':r['date'],'split':sp[i],'truth':y[i],'method':'final','seed':'ensemble','candidate':name,'mu':final[i],'selected':1};rows.append(base_row)
  for n,a in cand.items():rows.append({'date':r['date'],'split':sp[i],'truth':y[i],'method':n,'seed':n.split('seed')[-1] if 'seed' in n else 'ensemble','candidate':n,'mu':a[i],'selected':int(n==name)})
 wc(OUT/'count_daily_predictions.csv',rows);mets=[]
 for split in ('validation','evaluation'):
  ix=sp==split
  for n,a in cand.items():mets.append({'split':split,'method':n,**metrics(a[ix],y[ix])})
 wc(OUT/'count_metrics.csv',mets);dump(OUT/'selection_count.json',{'selected':name,'reference':'history9','history9_validation':base,'selected_validation':metrics(final[va],y[va]),'strict_improvement_required_for_nonbaseline':True});plot_count(cat,y,sp,h9,hm,final,name,cand);return name,final,mets
def plot_count(cat,y,sp,h9,hm,final,name,cand):
 FIG.mkdir(parents=True,exist_ok=True);plt.rcParams['font.family']='Times New Roman'
 for split in ('validation','evaluation'):
  ix=np.where(sp==split)[0];x=np.array([np.datetime64(cat[i]['date']) for i in ix]);fig,ax=plt.subplots(figsize=(16,4.5));ax.vlines(x,0,y[ix],color='k',lw=.5,label='True C/D count');ax.plot(x,h9[ix],'--',color='gray',lw=.8,label='history9');ax.plot(x,hm[ix],color='#2878B5',lw=.7,label='HM');ax.plot(x,final[ix],color='#D62728',lw=1,label='Final '+name);ax.set_ylabel('Daily count');ax.legend(ncol=4);fig.tight_layout();fig.savefig(FIG/f'count_daily_full_{split}.png',dpi=300);fig.savefig(FIG/f'count_daily_full_{split}.pdf');plt.close(fig)
 # true calendar quarters, all evaluation dates
 ix=np.where(sp=='evaluation')[0];qs={}
 for i in ix:
  d=cat[i]['date'];q=(int(d[5:7])-1)//3+1;qs.setdefault(f'{d[:4]}Q{q}',[]).append(i)
 fig,axs=plt.subplots(len(qs),1,figsize=(16,2.2*len(qs)),squeeze=False)
 for ax,(q,ii) in zip(axs[:,0],qs.items()):x=np.array([np.datetime64(cat[i]['date']) for i in ii]);ax.vlines(x,0,y[ii],color='k',lw=.5);ax.plot(x,h9[ii],'--',color='gray',lw=.7);ax.plot(x,final[ii],color='#D62728',lw=.8);ax.set_title(q)
 fig.tight_layout();fig.savefig(FIG/'count_daily_calendar_quarters.png',dpi=300);fig.savefig(FIG/'count_daily_calendar_quarters.pdf');plt.close(fig)
 # all predeclared .5 exploratory contrasts, not a cherry-picked winner
 fig,ax=plt.subplots(figsize=(16,4.5));x=np.array([np.datetime64(cat[i]['date']) for i in ix]);ax.vlines(x,0,y[ix],color='k',lw=.4,label='True');
 for n,c in [('B1_mix_0.5','#1f77b4'),('B2_mix_0.5','#2ca02c'),('C_mix_0.5','#9467bd')]:ax.plot(x,cand[n][ix],lw=.7,label=n,color=c)
 ax.legend();ax.set_title('Predeclared exploratory candidates; not final selection');fig.tight_layout();fig.savefig(FIG/'count_exploratory_fixed_candidates.png',dpi=300);fig.savefig(FIG/'count_exploratory_fixed_candidates.pdf');plt.close(fig)
def axes_volume():
 xe=np.r_[-50:1470:5,1470.];ye=np.r_[0:535:5,535.];ze=np.r_[np.arange(-659.61,-288.68,5),-288.68];vol=np.diff(ze)[:,None,None]*np.diff(ye)[None,:,None]*np.diff(xe)[None,None,:];return xe,ye,ze,vol
def history_field(date,events,band,vol):
 a=np.zeros(vol.shape,float);d=np.datetime64(date)
 for k in range(1,10):
  day=str(d-np.timedelta64(k,'D'))
  for e in events.get(day,[]):
   b=int(e['energy_band']);ok=(b<2 if band=='AB' else b>=2)
   if ok:a[int(e['iz']),int(e['iy']),int(e['ix'])]+=1
 prior=vol/vol.sum()
 return prior if a.sum()==0 else (1-EPS)*a/a.sum()+EPS*prior
def rank_mask(p,measure,budget):
 dens=(p/measure).ravel();order=np.lexsort((np.arange(dens.size),-dens));cum=np.cumsum(measure.ravel()[order]);k=np.searchsorted(cum,budget*measure.sum(),side='left')+1;m=np.zeros(dens.size,bool);m[order[:k]]=1;return m.reshape(p.shape)
def view_arrays(p,vol,view):
 if view=='XYZ':return p,vol
 if view=='XY':return p.sum(0),vol.sum(0)
 if view=='XZ':return p.sum(1),vol.sum(1)
 return p.sum(2),vol.sum(2)
def event_index(e,view):
 iz,iy,ix=int(e['iz']),int(e['iy']),int(e['ix']);return {'XYZ':(iz,iy,ix),'XY':(iy,ix),'XZ':(iz,ix),'YZ':(iz,iy)}[view]
def centers(view,mask,xe,ye,ze):
 xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;idx=np.argwhere(mask)
 if view=='XYZ':return np.c_[zc[idx[:,0]],yc[idx[:,1]],xc[idx[:,2]]]
 if view=='XY':return np.c_[yc[idx[:,0]],xc[idx[:,1]]]
 if view=='XZ':return np.c_[zc[idx[:,0]],xc[idx[:,1]]]
 return np.c_[zc[idx[:,0]],yc[idx[:,1]]]
def event_coord(e,view):
 z,y,x=float(e['z_m']),float(e['local_y_m']),float(e['local_x_m']);return {'XYZ':(z,y,x),'XY':(y,x),'XZ':(z,x),'YZ':(z,y)}[view]
def spatial():
 man=rd(ROOT/'imported_results/triview_joint_field_v1/fields_manifest.csv');tr=[r for r in man if r['arm']=='T'];events={}
 for e in rd(ROOT/'data/source/events_local.csv'):
  if e['in_study_domain']=='True':events.setdefault(e['timestamp'][:10],[]).append(e)
 xe,ye,ze,vol=axes_volume();groups={}
 for r in tr:groups.setdefault((r['split'],r['date']),[]).append(r)
 weights=[]
 for a in np.arange(0,1.01,.25):
  for b in np.arange(0,1-a+.01,.25):weights.append((float(a),float(b),float(1-a-b)))
 rows=[]
 for n,((split,date),rr) in enumerate(groups.items(),1):
  ps=[np.load(N4/r['path'])['probability'].astype(float) for r in rr];T=np.mean(ps,0);T/=T.sum();AB=history_field(date,events,'AB',vol);CD=history_field(date,events,'CD',vol);target=[e for e in events.get(date,[]) if int(e['energy_band'])>=2]
  for w in weights:
   p=w[0]*T+w[1]*AB+w[2]*CD;p/=p.sum()
   for view in ('XYZ','XY','XZ','YZ'):
    pv,mv=view_arrays(p,vol,view);nll=[-math.log(max(pv[event_index(e,view)]/mv[event_index(e,view)],1e-300)) for e in target]
    for budget in (.05,.1):
     mask=rank_mask(pv,mv,budget);tree=cKDTree(centers(view,mask,xe,ye,ze));dist=[];hits=[]
     for e in target:hits.append(bool(mask[event_index(e,view)]));dist.append(float(tree.query(event_coord(e,view))[0]))
     rows.append({'split':split,'date':date,'wT':w[0],'wAB':w[1],'wCD':w[2],'view':view,'budget':budget,'events':len(target),'density_nll_sum':sum(nll),'hits':sum(hits),'distance_sum_m':sum(dist),'miss_distance_sum_m':sum(d for d,h in zip(dist,hits) if not h),'misses':sum(not h for h in hits),'probability_error':abs(pv.sum()-1)})
  if n%20==0:print(time.strftime('%H:%M:%S'),'spatial dates',n,'/',len(groups),flush=True)
 wc(OUT/'spatial_daily_metrics.csv',rows);agg=[]
 for split in ('validation','evaluation'):
  for w in weights:
   for view in ('XYZ','XY','XZ','YZ'):
    for b in (.05,.1):
     q=[r for r in rows if r['split']==split and (r['wT'],r['wAB'],r['wCD'])==w and r['view']==view and r['budget']==b];ne=sum(r['events'] for r in q);mi=sum(r['misses'] for r in q);agg.append({'split':split,'wT':w[0],'wAB':w[1],'wCD':w[2],'view':view,'budget':b,'events':ne,'density_nll':sum(r['density_nll_sum'] for r in q)/ne,'coverage':sum(r['hits'] for r in q)/ne,'mean_distance_m':sum(r['distance_sum_m'] for r in q)/ne,'miss_mean_distance_m':sum(r['miss_distance_sum_m'] for r in q)/mi if mi else 0})
 wc(OUT/'spatial_budget_curves.csv',agg);val=[r for r in agg if r['split']=='validation'];refs={}
 for view in ('XYZ','XY','XZ','YZ'):
  for b in (.05,.1):
   q=[r for r in val if r['view']==view and r['budget']==b and ((r['wT']==1) or (r['wT']==0 and (r['wAB']==1 or r['wCD']==1)))];refs[view,b]={'nll':min(x['density_nll'] for x in q),'coverage':max(x['coverage'] for x in q),'distance':min(x['mean_distance_m'] for x in q)}
 feasible=[];worst=[]
 for w in weights:
  ok=True
  for view in ('XYZ','XY','XZ','YZ'):
   for b in (.05,.1):
    x=next(r for r in val if (r['wT'],r['wAB'],r['wCD'])==w and r['view']==view and r['budget']==b);r=refs[view,b];tol=1/x['events'];d={'nll':x['density_nll']-r['nll'],'coverage':x['coverage']-r['coverage'],'distance':x['mean_distance_m']-r['distance']};ok &= d['nll']<=.05 and d['coverage']>=-tol and d['distance']<=max(2,r['distance']*.05)
    worst.append({'weights':str(w),'view':view,'budget':b,**{f'delta_{k}':v for k,v in d.items()},'feasible_component':ok})
  if ok:feasible.append(w)
 sel=min(feasible,key=lambda w:next(r['density_nll'] for r in val if (r['wT'],r['wAB'],r['wCD'])==w and r['view']=='XYZ' and r['budget']==.05)) if feasible else (1.,0.,0.);wc(OUT/'worst_regression_table.csv',worst);dump(OUT/'selection_spatial.json',{'selected_weights':sel,'feasible_count':len(feasible),'rule':'all views density NLL +.05; coverage -1/N; mean distance +max(2m,5%)','unique_dates':len(groups),'model_days':len(tr),'seed_complete':all(len(x)==3 for x in groups.values()),'validation_dates':sum(k[0]=='validation' for k in groups),'evaluation_dates':sum(k[0]=='evaluation' for k in groups),'validation_events':sum(len([e for e in events.get(k[1],[]) if int(e['energy_band'])>=2]) for k in groups if k[0]=='validation'),'evaluation_events':sum(len([e for e in events.get(k[1],[]) if int(e['energy_band'])>=2]) for k in groups if k[0]=='evaluation')});plot_spatial(sel,groups,events,vol,xe,ye,ze);return sel,len(feasible),len(tr),len(groups),max(r['probability_error'] for r in rows)
def plot_spatial(sel,groups,events,vol,xe,ye,ze):
 for date in ('2023-06-09','2023-04-17'):
  rr=groups.get(('evaluation',date));
  if not rr:continue
  T=np.mean([np.load(N4/r['path'])['probability'].astype(float) for r in rr],0);T/=T.sum();p=sel[0]*T+sel[1]*history_field(date,events,'AB',vol)+sel[2]*history_field(date,events,'CD',vol);p/=p.sum();target=[e for e in events.get(date,[]) if int(e['energy_band'])>=2];fig,axs=plt.subplots(1,3,figsize=(13,3.4));spec=[('XY',p.sum(0),[xe[0],xe[-1],ye[0],ye[-1]],'local_x_m','local_y_m'),('XZ',p.sum(1),[xe[0],xe[-1],ze[0],ze[-1]],'local_x_m','z_m'),('YZ',p.sum(2),[ye[0],ye[-1],ze[0],ze[-1]],'local_y_m','z_m')]
  for ax,(view,a,extent,xk,yk) in zip(axs,spec):im=ax.imshow(a,origin='lower',extent=extent,aspect='auto',cmap='magma');
  for ax,(view,a,extent,xk,yk) in zip(axs,spec):
   for e in target:ax.scatter(float(e[xk]),float(e[yk]),marker='o' if int(e['energy_band'])==2 else 'x',facecolors='none',edgecolors='cyan',s=35)
   ax.set_title(view);ax.set_xlabel(xk+' / m');ax.set_ylabel(yk+' / m');fig.colorbar(ax.images[0],ax=ax,label='Probability mass')
  fig.suptitle(f'{date} selected ensemble {sel}; true C/D={len(target)}');fig.tight_layout();fig.savefig(FIG/f'spatial_case_{date}.png',dpi=300);fig.savefig(FIG/f'spatial_case_{date}.pdf');plt.close(fig)
def run():
 OUT.mkdir(parents=True,exist_ok=True);assert torch.cuda.is_available() and torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4080 SUPER';cat,ev,y,sp,X,h9,mean,std,herr,AB,CD,pos=load_data();proto={'task_id':'new6_baseline_stable_correction_v1','seeds':SEEDS,'candidate_set':'unchanged B1/B2/C and fixed alphas','count_reference':'history9','spatial_weights_step':.25,'spatial_tolerances':{'nll':.05,'coverage':'1/N','distance':'max(2m,5%)'},'eps_volume_prior':EPS,'event_sha256':sha(ROOT/'data/source/events_local.csv'),'old_result_read_only':str(ROOT/'results/new6_baseline_stable_improvement_v1')};dump(OUT/'protocol.json',proto);ph=sha(OUT/'protocol.json');runs,pred,r9=train(cat,y,sp,X,h9,mean,std,torch.device('cuda'),ph);wc(OUT/'training_runs.csv',runs);name,final,mets=count_outputs(cat,y,sp,h9,pred,r9);sel,nf,md,ud,perr=spatial();checks={'cuda':torch.cuda.get_device_name(0),'history9_max_error':herr,'runs':len(runs),'best':len(list(CK.glob('*_best.pt'))),'last':len(list(CK.glob('*_last.pt'))),'count_selected':name,'spatial_selected':sel,'spatial_feasible_count':nf,'spatial_model_days':md,'spatial_unique_dates':ud,'probability_max_error':perr,'software_completed':True,'protocol_conformant':bool(herr<2e-6 and len(runs)==9 and md==408 and ud==136),'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',checks);(OUT/'阶段小结.md').write_text(f'# 校正结果\n\n已修复history9选轮参照、自然日AB/CD特征、独立AB/CD三维历史、体积先验、事件加权密度NLL及四视图覆盖/距离保护。次数验证选择：{name}。空间选择：{sel}，可行候选数{nf}。评价期反复查看，结论仅为追加探索。监测完整性、Z绝对基准、目标日采动代理与未知地质仍pending。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False,indent=2))
if __name__=='__main__':run()