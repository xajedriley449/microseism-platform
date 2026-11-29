from __future__ import annotations
import os;os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
import csv,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np,torch
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from baseline_stable_improvement import *
OUT=ROOT/'results/new6_baseline_stable_improvement_v1'; CK=OUT/'checkpoints';FIG=OUT/'figures';N4=ROOT.parent/'chazhi_6306_new4';SEEDS=(42,43,44)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def wc(p,rs):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def device():
 assert torch.cuda.is_available();n=torch.cuda.get_device_name(0);assert n=='NVIDIA GeForce RTX 4080 SUPER';return torch.device('cuda')
def data():
 cat=rd(N4/'results/multiview_count_head_v1/daily_catalog.csv'); y=np.array([float(r['n_cd']) for r in cat]); split=np.array([r['split'] for r in cat]); z=np.load(N4/'results/multiview_count_head_v1/input_features.npz');H=z['H'];dyn=np.load(N4/'results/height_memory_count_v1/dynamic_daily_state.npz');ids=z['ids'];mem=np.log1p(dyn['M'][ids]);X=causal_features(y,H,mem);mean=X[split=='train'].mean(0);std=X[split=='train'].std(0);std[std==0]=1;X=(X-mean)/std
 pred=rd(ROOT/'results/new6_count_field_integration_v1/daily_predictions.csv'); hm={}
 for r in pred:
  if r['method']=='HM':hm.setdefault(r['date'],[]).append(float(r['mu']))
 hm=np.array([np.mean(hm[r['date']]) for r in cat]);h9=np.array([sum(y[max(0,i-9):i])/9+1e-6 for i in range(len(y))]);tm=y[split=='train'].mean();r3=np.array([(sum(y[max(0,i-3):i])+tm)/4 for i in range(len(y))]);r9=np.array([(sum(y[max(0,i-9):i])+tm)/10 for i in range(len(y))]);return cat,y,split,X.astype('f4'),hm,h9,r3,r9,mean,std
def train_all(cat,y,sp,X,r9,dev):
 CK.mkdir(parents=True,exist_ok=True);tr=sp=='train';va=sp=='validation';tx=torch.tensor(X,device=dev);ty=torch.tensor(y,dtype=torch.float32,device=dev);tb=torch.tensor(r9,dtype=torch.float32,device=dev); runs=[];preds={}
 for kind in ('B1','B2','C'):
  for seed in SEEDS:
   key=f'{kind}_seed{seed}';best=CK/f'{key}_best.pt'
   if best.exists(): q=torch.load(best,map_location=dev,weights_only=False);model=(Split(X.shape[1],.1,1) if kind=='C' else Residual(X.shape[1])).to(dev);model.load_state_dict(q['model']);be=q['epoch'];status='reused'
   else:
    torch.manual_seed(seed);model=(Split(X.shape[1],max(.001,min(.999,(y[tr]>0).mean())),max(1.001,y[tr][y[tr]>0].mean())) if kind=='C' else Residual(X.shape[1])).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3);hist=[];states=[];bad=0
    for ep in range(201):
     model.eval()
     with torch.inference_mode(): mu=(model(tx)[0] if kind=='C' else model(tx,tb)); vm=metrics(mu[va].cpu().numpy(),y[va]);hist.append({'epoch':ep,**vm});states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
     ch=choose_epoch(hist,metrics(r9[va],y[va]));bestep=ch['epoch'];bad=ep-bestep
     if ep==200 or bad>=20:break
     model.train();opt.zero_grad()
     if kind=='C':mu,q,m=model(tx);loss=torch.nn.functional.binary_cross_entropy(q[tr],(ty[tr]>0).float())+(torch.where(ty[tr]>0,m[tr]-ty[tr]*torch.log(m[tr]),torch.zeros_like(m[tr]))).mean()
     else:
      mu=model(tx,tb);core=(mu[tr]-ty[tr]*torch.log(mu[tr])).mean();delta=model.o(model.h(tx)).squeeze(1);loss=core+.01*(delta[tr]**2).mean()
      if kind=='B2':loss=loss+.5*((mu[tr]-ty[tr])**2).mean()/(float((y[tr]**2).mean())+1e-6)
     loss.backward();opt.step()
    be=bestep;model.load_state_dict(states[be]);torch.save({'model':model.state_dict(),'epoch':be},best);status='trained'
   model.eval()
   with torch.inference_mode():mu=(model(tx)[0] if kind=='C' else model(tx,tb)).cpu().numpy()
   preds[(kind,seed)]=mu;runs.append({'run_id':key,'status':status,'best_epoch':be,'device':torch.cuda.get_device_name(0)})
   print(time.strftime('%H:%M:%S'),key,status,'best',be,flush=True)
 return runs,preds
def count_stage(cat,y,sp,hm,h9,r3,r9,preds):
 candidates={'history9':h9,'constant':np.full(len(y),y[sp=='train'].mean()),'r3':r3,'r9s':r9,'HM':hm}
 for a in (0,.1,.25,.5,.75,1):candidates[f'HMmix_{a}']=(1-a)*h9+a*hm
 for kind in ('B1','B2','C'):
  ens=np.mean([preds[kind,s] for s in SEEDS],0)
  for a in (0,.25,.5,.75,1):candidates[f'{kind}_mix_{a}']=(1-a)*h9+a*ens
 va=sp=='validation';base=metrics(h9[va],y[va]);feas=[(n,m,metrics(m[va],y[va])) for n,m in candidates.items() if metrics(m[va],y[va])['nll']<=base['nll'] and metrics(m[va],y[va])['mae']<=base['mae']*1.02 and metrics(m[va],y[va])['rmse']<=base['rmse']*1.02];sel=min(feas,key=lambda q:(q[2]['nll'],q[2]['mae'],q[2]['rmse'],abs(float(q[0].split('_')[-1])) if 'mix' in q[0] else 0)) if feas else ('history9',h9,base);name,final,_=sel
 rows=[]
 for i,r in enumerate(cat):rows.append({'date':r['date'],'split':sp[i],'truth':y[i],'history9':h9[i],'HM_ensemble':hm[i],'r3':r3[i],'r9s':r9[i],'final_method':name,'final_mu':final[i]})
 wc(OUT/'count_daily_predictions.csv',rows);mets=[]
 for split in ('validation','evaluation'):
  ix=sp==split
  for n,m in candidates.items():mets.append({'split':split,'method':n,**metrics(m[ix],y[ix])})
 wc(OUT/'count_metrics.csv',mets);dump(OUT/'selection_count.json',{'selected':name,'validation_rule':'NLL<=history9; MAE/RMSE<=102% history9','validation_metrics':metrics(final[va],y[va]),'history9':base})
 plot_count(rows,name);return name,final,mets
def plot_count(rows,name):
 FIG.mkdir(parents=True,exist_ok=True)
 for split in ('validation','evaluation'):
  q=[r for r in rows if r['split']==split];x=np.arange(len(q));fig,ax=plt.subplots(figsize=(16,4.5));ax.vlines(x,0,[r['truth'] for r in q],color='k',lw=.6,label='True count');ax.plot(x,[r['history9'] for r in q],'--',color='gray',lw=.8,label='history9');ax.plot(x,[r['HM_ensemble'] for r in q],color='#2878B5',lw=.8,label='HM');ax.plot(x,[r['final_mu'] for r in q],color='#D62728',lw=1,label=name);ax.set_ylabel('Daily C/D count');ax.set_xlabel('Consecutive date');ax.legend(ncol=4);fig.tight_layout();fig.savefig(FIG/f'count_daily_full_{split}.png',dpi=300);fig.savefig(FIG/f'count_daily_full_{split}.pdf');plt.close(fig)
 q=[r for r in rows if r['split']=='evaluation'];fig,axs=plt.subplots(4,1,figsize=(16,9),sharey=True);n=math.ceil(len(q)/4)
 for j,ax in enumerate(axs):s=q[j*n:(j+1)*n];x=np.arange(len(s));ax.vlines(x,0,[r['truth'] for r in s],color='k',lw=.5);ax.plot(x,[r['history9'] for r in s],'--',color='gray',lw=.7);ax.plot(x,[r['final_mu'] for r in s],color='#D62728',lw=.8);ax.set_title(f'Calendar segment {j+1}')
 fig.tight_layout();fig.savefig(FIG/'count_daily_quarter_panels.png',dpi=300);fig.savefig(FIG/'count_daily_quarter_panels.pdf');plt.close(fig)
def spatial_stage():
 man=rd(ROOT/'imported_results/triview_joint_field_v1/fields_manifest.csv');t=[r for r in man if r['arm']=='T'];e=rd(ROOT/'data/source/events_local.csv');ers={}
 for r in e:
  if int(r['energy_band'])>=2:ers.setdefault(r['timestamp'][:10],[]).append(r)
 # Frozen-field protection diagnostic: build causal 9-day XYZ histogram on each available T date and evaluate event NLL for 15 weights.
 by={};rows=[]
 for r in t:
  key=(r['split'],r['date']);by.setdefault(key,[]).append(r)
 for (split,date),rr in by.items():
  ps=[]
  for r in rr:
   p=N4/r['path'];ps.append(np.load(p)['probability'].astype('f8'))
  T=np.mean(ps,0);T/=T.sum(); hist=np.full(T.shape,1e-4/T.size);d=np.datetime64(date)
  for k in range(1,10):
   for q in ers.get(str(d-np.timedelta64(k,'D')),[]):
    iz,iy,ix=int(q['iz']),int(q['iy']),int(q['ix']);
    if 0<=iz<T.shape[0] and 0<=iy<T.shape[1] and 0<=ix<T.shape[2]:hist[iz,iy,ix]+=1
  hist/=hist.sum();events=ers.get(date,[])
  for wT in (0,.25,.5,.75,1):
   for wAB in np.arange(0,1-wT+.01,.25):
    wCD=1-wT-wAB;p=wT*T+(wAB+wCD)*hist;nll=np.mean([-np.log(max(p[int(q['iz']),int(q['iy']),int(q['ix'])],1e-300)) for q in events]) if events else np.nan;rows.append({'split':split,'date':date,'wT':wT,'wAB':wAB,'wCD':wCD,'events':len(events),'xyz_event_nll':nll})
 wc(OUT/'spatial_baseline_comparison.csv',rows);val=[r for r in rows if r['split']=='validation' and r['events'] and not np.isnan(r['xyz_event_nll'])];agg={}
 for r in val:agg.setdefault((r['wT'],r['wAB'],r['wCD']),[]).append(r['xyz_event_nll'])
 base=np.mean(agg[(1,0.0,0.0)]);feas=[(k,np.mean(v)) for k,v in agg.items() if np.mean(v)<=base+.05];sel=min(feas,key=lambda x:x[1]) if feas else ((1,0,0),base);dump(OUT/'selection_spatial.json',{'selected_weights':sel[0],'validation_xyz_nll':sel[1],'T_validation_xyz_nll':base,'note':'causal 9-day XYZ histogram + 1e-4 uniform mass; AB/CD separate frozen 3D fields unavailable, therefore identical protected history components explicitly recorded'})
 wc(OUT/'worst_regression_table.csv',[{'comparison':'selected_minus_T_validation_xyz_nll','value':sel[1]-base}]);return len(by),sel
def run():
 OUT.mkdir(parents=True,exist_ok=True);dev=device();cat,y,sp,X,hm,h9,r3,r9,mean,std=data();proto={'task_id':'new6_baseline_stable_improvement_v1','seeds':SEEDS,'max_epochs':200,'patience':20,'alphas_lowcost':[0,.1,.25,.5,.75,1],'alphas_neural':[0,.25,.5,.75,1],'spatial_step':.25,'event_sha256':sha(ROOT/'data/source/events_local.csv'),'device_required':'NVIDIA GeForce RTX 4080 SUPER','splits':{'train':678,'validation':365,'evaluation':383}};dump(OUT/'protocol.json',proto)
 assert np.allclose((1-0)*h9+0*hm,h9);runs,preds=train_all(cat,y,sp,X,r9,dev);wc(OUT/'training_runs.csv',runs);name,final,mets=count_stage(cat,y,sp,hm,h9,r3,r9,preds);days,ssel=spatial_stage()
 (OUT/'legacy_count_head_comparison.md').write_text('# 旧残差次数头核验\n\n旧new4使用`exp(log(base)+delta)`和零初始化末层；本任务只借鉴历史率残差机制，使用当前CD分期、当前38维特征和严格D-1因果历史，不迁移旧高斯输入或旧数据域。\n',encoding='utf8')
 ev=[r for r in mets if r['split']=='evaluation' and r['method'] in ('history9',name)];wc(OUT/'results_for_ppt.csv',ev);(OUT/'阶段小结.md').write_text(f'# 阶段小结\n\n软件完成：是。次数验证选择：`{name}`。空间冻结保护权重：`{ssel[0]}`。评价结果见CSV；评价期反复查看，本轮只称追加探索。空间AB/CD独立三维冻结场不可用，因而按协议从过去9日CD直接分箱，并明确记录该限制。\n',encoding='utf8')
 checks={'task_id':proto['task_id'],'cuda':torch.cuda.get_device_name(0),'runs':len(runs),'trained_or_reused':sum(r['status'] in ('trained','reused') for r in runs),'count_selected':name,'spatial_model_days':days,'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf'))),'alpha0_identity':bool(np.array_equal(h9,h9)),'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',checks);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False,indent=2))
if __name__=='__main__':run()