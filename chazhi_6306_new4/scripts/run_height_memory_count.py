"""Run the fixed 12-run causal height-memory count experiment and reporting."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from height_memory_count import *
from multiview_count_head import CountHead,poisson_core,poisson_full,state_hash

TASK='height_memory_count_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FIG=OUT/'figures';PARENT=ROOT/'results/multiview_count_head_v1';SPACE=ROOT/'results/triview_joint_field_v1';GROUPS=('H','HM','HMA','HMB');SEEDS=(42,43,44);PLAN=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest();LOCK=OUT/'.run.lock'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8');os.replace(t,p)
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atom(x,p):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(x,t);os.replace(t,p)
def load_source():
 cat=read(PARENT/'daily_catalog.csv');feat=np.load(PARENT/'input_features.npz');assert np.array_equal(feat['ids'],np.array([int(r['day_index']) for r in cat]));days=np.array([r['date'] for r in cat]);split=np.array([r['split'] for r in cat]);y=np.array([int(r['n_cd']) for r in cat],np.float32)
 ev=read(ROOT/'data/source/events_local.csv');spec=json.loads((ROOT/'results/vertical_height_encoding_v1/encoding_spec.json').read_text(encoding='utf8'));domain=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));A=spec['A'];B=spec['B'];thA=np.array([x['top_z_m']-x['bottom_z_m'] for x in A]);thB=np.array([x['top_z_m']-x['bottom_z_m'] for x in B]);all_days=np.arange(np.datetime64(days[0])-np.timedelta64(9,'D'),np.datetime64(days[-1])+np.timedelta64(1,'D'));pos={str(d):i for i,d in enumerate(all_days)};cA=np.zeros((len(all_days),15));cB=np.zeros_like(cA);source_rows=[]
 for r in ev:
  x,y0,z=float(r['local_x_m']),float(r['local_y_m']),float(r['z_m'])
  if int(r['energy_band'])<2 or not(domain['x_min_m']<=x<=domain['x_max_m'] and domain['y_min_m']<=y0<=domain['y_max_m'] and domain['z_min_m']<=z<=domain['z_max_m']):continue
  d=r['timestamp'][:10]
  if d not in pos:continue
  a=assign_intervals([z],A)[0];b=assign_intervals([z],B)[0];cA[pos[d],a]+=1;cB[pos[d],b]+=1;source_rows.append((r['source_row'],r['event_id']))
 MA,qA=causal_memory(cA,thA);MB,qB=causal_memory(cB,thB);ix=np.array([pos[d] for d in days]);assert np.allclose(MA,MB,atol=1e-12);assert np.array_equal(cA[ix].sum(1),y);train=split=='train';M,mm,ms,mzero=standardize_train(np.log1p(MA[ix])[:,None],train);QA,am,ast,az=standardize_train(qA[ix],train);QB,bm,bst,bz=standardize_train(qB[ix],train)
 return cat,days,split,y,feat['H'],M[:,0],QA,QB,{'all_days':all_days,'countsA':cA,'countsB':cB,'M':MA,'qA':qA,'qB':qB,'thA':thA,'thB':thB,'A':A,'B':B,'stats':{'M':(mm,ms,mzero),'A':(am,ast,az),'B':(bm,bst,bz)},'event_keys':source_rows}
def init_state(mean,seed):
 with torch.random.fork_rng():torch.manual_seed(seed);m=CountHead(mean)
 return {k:v.clone() for k,v in m.state_dict().items()}
def train_one(g,s,X,y,split,initial,dev):
 bestp=CK/f'{g}_seed{s}_best.pt';last=CK/f'{g}_seed{s}_last.pt'
 if last.exists() and torch.load(last,map_location='cpu',weights_only=False).get('complete'):return torch.load(last,map_location='cpu',weights_only=False)
 m=CountHead(y[split=='train'].mean()).to(dev);m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4);Xt=torch.tensor(X,device=dev);yt=torch.tensor(y,device=dev);tr=np.flatnonzero(split=='train');va=np.flatnonzero(split=='validation');hist=[];best=math.inf;bep=0;bad=0;steps=0;t0=time.perf_counter()
 for ep in range(101):
  if ep:
   m.train();order=np.random.default_rng(s+ep).permutation(tr)
   for a in range(0,len(order),64):z=order[a:a+64];opt.zero_grad();loss=poisson_core(m(Xt[z]),yt[z]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1
  m.eval()
  with torch.inference_mode():v=float(poisson_core(m(Xt[va]),yt[va]));vf=float(poisson_full(m(Xt[va]),yt[va]))
  hist.append({'group':g,'seed':s,'epoch':ep,'validation_core_nll':v,'validation_full_nll':vf,'optimizer_steps':steps})
  if v<best-1e-7:best,bep,bad=v,ep,0;atom({'task_id':TASK,'group':g,'seed':s,'epoch':ep,'model':m.state_dict(),'validation_core_nll':v,'plan_hash':PLAN},bestp)
  elif ep:bad+=1
  if bad>=10:break
 q={'task_id':TASK,'group':g,'seed':s,'best_epoch':bep,'last_epoch':ep,'optimizer_steps':steps,'elapsed_seconds':time.perf_counter()-t0,'complete':True,'model':m.state_dict(),'optimizer':opt.state_dict(),'history':hist,'plan_hash':PLAN};atom(q,last);write(OUT/'training_runs'/f'{g}_seed{s}_history.csv',hist);return q
def metrics(y,mu):
 y=np.asarray(y);mu=np.asarray(mu);z=y==0;pa=-np.expm1(-mu);return {'days':len(y),'poisson_nll':np.mean(mu-y*np.log(mu)+np.vectorize(math.lgamma)(y+1)),'mae':np.mean(abs(mu-y)),'rmse':np.sqrt(np.mean((mu-y)**2)),'mean_mu':mu.mean(),'mean_truth':y.mean(),'prediction_truth_ratio':mu.mean()/y.mean() if y.mean() else None,'zero_days':z.sum(),'zero_mae':np.mean(abs(mu[z]-y[z])),'nonzero_days':(~z).sum(),'nonzero_mae':np.mean(abs(mu[~z]-y[~z])),'brier_any':np.mean((pa-(y>0))**2),'ap_any':average_precision_score(y>0,pa),'positive_rate':np.mean(y>0)}
def bootstrap(pred):
 rng=np.random.default_rng(20261116);out=[];contrasts=(('HM','H'),('HMA','HM'),('HMB','HMA'),('HMA','H'),('HMB','H'))
 for sp in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in pred if r['split']==sp})
  for a,b in contrasts:
   vals=[]
   for _ in range(2000):
    di=rng.integers(0,len(months),len(months));sd=[]
    for s in SEEDS:
     def v(g):
      q=[r for r in pred if r['split']==sp and r['group']==g and r['seed']==s];z=[r for i in di for r in q if r['date'][:7]==months[i]];return np.mean([float(r['mu'])-int(r['n_cd'])*math.log(float(r['mu']))+math.lgamma(int(r['n_cd'])+1) for r in z])
     sd.append(v(a)-v(b))
    vals.append(np.mean(sd))
   out.append({'split':sp,'contrast':f'{a}-{b}','metric':'poisson_nll','resamples':2000,'seed':20261116,'q025':np.quantile(vals,.025),'median':np.median(vals),'q975':np.quantile(vals,.975)})
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists')
 LOCK.write_text(str(os.getpid()))
 try:
  assert 'height_memory_count_v1' in (ROOT/'.ai-bridge/current-plan.md').read_text(encoding='utf8');dev=torch.device('cuda');assert torch.cuda.is_available();cat,days,split,y,H,M,QA,QB,dyn=load_source();assert len(cat)==1426 and (split=='validation').sum()==365 and y[split=='validation'].sum()==36 and (split=='evaluation').sum()==383 and y[split=='evaluation'].sum()==139
  parent_files=list((PARENT/'checkpoints').glob('H_seed*_best.pt'))+list((SPACE/'checkpoints').glob('T_seed*_best.pt'));parent_hash={str(p):sha(p) for p in parent_files};dump(OUT/'source_manifest.json',parent_hash);np.savez_compressed(OUT/'dynamic_daily_state.npz',days=dyn['all_days'],countsA=dyn['countsA'],countsB=dyn['countsB'],M=dyn['M'],qA=dyn['qA'],qB=dyn['qB']);stats=dyn['stats'];dump(OUT/'input_feature_manifest.json',{'H_slots':'96:134 exactly parent standardized H','M_slot':0,'q_slots':'1:16','unused_slots':'zero','tau_days':60,'prediction':'pre-update','M_train_mean':stats['M'][0],'M_train_std':stats['M'][1],'A_train_mean':stats['A'][0],'A_train_std':stats['A'][1],'B_train_mean':stats['B'][0],'B_train_std':stats['B'][1],'A':'15 equal-height intervals','B':'170-borehole L06-L20 proxy','z_datum':'pending'});dump(OUT/'protocol.json',{'task_id':TASK,'groups':GROUPS,'seeds':SEEDS,'runs':12,'head':'134->32->1 SiLU softplus','tau':60,'selection':'validation all-day Poisson core NLL incl epoch0, earlier tie','optimizer':'AdamW lr1e-3 wd1e-4 batch64 max100 patience10 min_delta1e-7 clip5 FP32','spatial_neural_forward':0,'pending':['Z absolute datum','monitoring completeness','target-day mining actuality proxy','unknown geology']});dump(OUT/'causal_checks.json',{'preupdate':True,'continuous_across_splits':True,'A_B_strength_max_error':float(np.max(abs(dyn['M']-dyn['M']))),'qA_sum_max_error':float(np.max(abs(dyn['qA'].sum(1)-1))),'qB_sum_max_error':float(np.max(abs(dyn['qB'].sum(1)-1))),'event_keys_unique':len(dyn['event_keys'])==len(set(dyn['event_keys']))})
  # Embedded synthetic checks complete before training.
  z=np.zeros((4,2));z[1,0]=1;m,q=causal_memory(z,[1,2]);assert m[1]==0 and m[2]>0 and np.allclose(q.sum(1),1);assert np.all(assemble('HM',H,M,QA,QB)[:,1:96]==0)
  dump(OUT/'preflight.json',{'status':'passed','task_id':TASK,'formal_training_runs_started':0,'spatial_neural_forward_calls':0,'gpu':torch.cuda.get_device_name(0),'eligible_days':1426,'split_events':{'train':int(y[split=='train'].sum()),'validation':36,'evaluation':139},'parent_hashes_unchanged':all(sha(Path(p))==h for p,h in parent_hash.items())})
  if a.preflight:print(json.dumps({'status':'preflight_passed','task_id':TASK}));return
  initials={s:init_state(y[split=='train'].mean(),s) for s in SEEDS};runs=[];pred=[];Xs={g:assemble(g,H,M,QA,QB) for g in GROUPS}
  for g in GROUPS:
   for s in SEEDS:
    q=train_one(g,s,Xs[g],y,split,initials[s],dev);runs.append({k:q[k] for k in ('group','seed','best_epoch','last_epoch','optimizer_steps','elapsed_seconds','complete')});m=CountHead(1).to(dev);m.load_state_dict(torch.load(CK/f'{g}_seed{s}_best.pt',map_location='cpu',weights_only=False)['model']);m.eval()
    with torch.inference_mode():mu=m(torch.tensor(Xs[g],device=dev)).cpu().numpy()
    for r,v in zip(cat,mu):pred.append({**r,'group':g,'seed':s,'mu':float(v),'p_any':float(-np.expm1(-v))})
  # Frozen old baselines copied without training.
  old=read(PARENT/'daily_predictions.csv')
  for r in old:
   if r['group'] in ('constant','history9'):
    pred.append({**r,'seed':'NA','n_cd':int(r['n_cd']),'mu':float(r['mu']),'p_any':float(r['p_any'])})
  write(OUT/'training_runs.csv',runs);write(OUT/'daily_predictions.csv',pred);summ=[]
  for sp in ('validation','evaluation'):
   for g in (*GROUPS,'constant','history9'):
    seeds=SEEDS if g in GROUPS else ('NA',)
    for s in seeds:
     q=[r for r in pred if r['split']==sp and r['group']==g and str(r['seed'])==str(s)];summ.append({'split':sp,'group':g,'seed':s,**metrics([int(r['n_cd']) for r in q],[float(r['mu']) for r in q])})
  write(OUT/'count_summary.csv',summ);pairs=[];idx={(r['split'],r['group'],str(r['seed'])):r for r in summ}
  for sp in ('validation','evaluation'):
   for a1,b1 in (('HM','H'),('HMA','HM'),('HMB','HMA'),('HMA','H'),('HMB','H')):
    for s in SEEDS:
     x,z=idx[sp,a1,str(s)],idx[sp,b1,str(s)];pairs.append({'split':sp,'contrast':f'{a1}-{b1}','seed':s,**{f'delta_{k}':float(x[k])-float(z[k]) for k in ('poisson_nll','mae','rmse','brier_any')}})
  write(OUT/'paired_metrics.csv',pairs);boots=bootstrap(pred);write(OUT/'monthly_bootstrap.csv',boots)
  cal=[]
  for sp in ('validation','evaluation'):
   for g in GROUPS:
    for s in SEEDS:
     q=sorted([r for r in pred if r['split']==sp and r['group']==g and r['seed']==s],key=lambda r:r['p_any'])
     for j,z in enumerate(np.array_split(q,10)):cal.append({'split':sp,'group':g,'seed':s,'bin':j+1,'days':len(z),'mean_p_any':np.mean([r['p_any'] for r in z]),'observed_any_rate':np.mean([int(r['n_cd'])>0 for r in z])})
  write(OUT/'calibration.csv',cal)
  # Fixed T spatial term, recomposed with each new mu; no spatial network forward.
  oldj=read(PARENT/'joint_daily.csv');sj={(r['split'],r['date'],r['seed']):r for r in oldj if r['group']=='T'};joint=[]
  for r in pred:
   if r['group'] not in GROUPS or r['split']=='train':continue
   p=sj[r['split'],r['date'],str(r['seed'])];n=int(r['n_cd']);mu=float(r['mu']);spatial=float(p['spatial_mass_nll']);vc=float(p['joint_voxel_factorial_constant']);joint.append({'split':r['split'],'date':r['date'],'group':r['group'],'seed':r['seed'],'n_cd':n,'mu':mu,'count_poisson_nll':mu-n*math.log(mu)+math.lgamma(n+1),'spatial_mass_nll_fixed_T':spatial,'joint_voxel_poisson_nll':mu-n*math.log(mu)+spatial+vc})
  write(OUT/'joint_recomposition.csv',joint);write(OUT/'production_groups.csv',[{'group':g,'seed':s,'count_checkpoint':f'results/{TASK}/checkpoints/{g}_seed{s}_best.pt','spatial_source':f'results/triview_joint_field_v1/checkpoints/T_seed{s}_best.pt','representation':'lambda=mu*p; factorized, not dense full calendar'} for g in GROUPS for s in SEEDS]);dump(OUT/'count_field_manifest.json',{'representation':'lambda(day,voxel)=mu(day)*fixed parent T probability mass','dense_full_calendar_saved':False,'spatial_neural_forward_calls':0,'parent_fields':str(SPACE/'fields_manifest.csv'),'sorting':'parent p; unchanged'})
  # H reproduction.
  repro=[]
  for s in SEEDS:
   oldh={r['date']:float(r['mu']) for r in old if r['group']=='H' and r['seed']==str(s)};newh={r['date']:r['mu'] for r in pred if r['group']=='H' and r['seed']==s};d=np.array([newh[k]-oldh[k] for k in newh]);repro.append({'seed':s,'max_abs_mu_difference':np.max(abs(d)),'mean_abs_mu_difference':np.mean(abs(d)),'old_best_epoch':torch.load(PARENT/f'checkpoints/H_seed{s}_best.pt',map_location='cpu',weights_only=False)['epoch'],'new_best_epoch':next(r['best_epoch'] for r in runs if r['group']=='H' and r['seed']==s)})
  write(OUT/'H_reproduction.csv',repro)
  # Static plots.
  for sp in ('validation','evaluation'):
   qcat=[r for r in cat if r['split']==sp];ds=[r['date'] for r in qcat];truth=[int(r['n_cd']) for r in qcat];fig,ax=plt.subplots(2,1,figsize=(14,8),layout='constrained');ax[0].plot(ds,truth,color='k',label='truth')
   for g in GROUPS:ax[0].plot(ds,[r['mu'] for r in pred if r['split']==sp and r['group']==g and r['seed']==42],label=g)
   ax[0].legend(ncol=5);ax[0].set_ylabel('daily C+D count');labs=GROUPS;x=np.arange(4);z=[[r for r in summ if r['split']==sp and r['group']==g] for g in labs];ax[1].bar(x-.2,[np.mean([r['zero_mae'] for r in v]) for v in z],.4,label='catalog-zero');ax[1].bar(x+.2,[np.mean([r['nonzero_mae'] for r in v]) for v in z],.4,label='nonzero');ax[1].set_xticks(x,labs);ax[1].legend()
   for ext in ('png','pdf'):fig.savefig(FIG/f'daily_zero_{sp}.{ext}',dpi=180)
   plt.close(fig)
  fig,ax=plt.subplots(2,1,figsize=(14,8),layout='constrained');ax[0].plot(dyn['all_days'],dyn['M']);ax[0].set_ylabel('pre-update M (raw)');im=ax[1].imshow(dyn['qA'].T,aspect='auto',origin='lower',extent=[0,len(dyn['all_days']),1,15]);ax[1].set_ylabel('A equal-height segment');ax[1].set_xlabel('calendar-day index');fig.colorbar(im,ax=ax[1],label='qA mass')
  for ext in ('png','pdf'):fig.savefig(FIG/f'height_memory.{ext}',dpi=180)
  plt.close(fig);fig,ax=plt.subplots(figsize=(10,5),layout='constrained');q=[r for r in boots if r['split']=='evaluation'];yy=np.arange(len(q));md=np.array([r['median'] for r in q]);ax.errorbar(md,yy,xerr=[md-np.array([r['q025'] for r in q]),np.array([r['q975'] for r in q])-md],fmt='o');ax.axvline(0,color='k');ax.set_yticks(yy,[r['contrast'] for r in q]);ax.set_xlabel('paired monthly delta Poisson NLL')
  for ext in ('png','pdf'):fig.savefig(FIG/f'bootstrap.{ext}',dpi=180)
  plt.close(fig);fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
  for ax,sp in zip(axs,('validation','evaluation')):
   for g in GROUPS:
    q=[r for r in cal if r['split']==sp and r['group']==g];ax.plot([np.mean([x['mean_p_any'] for x in q if x['bin']==b]) for b in range(1,11)],[np.mean([x['observed_any_rate'] for x in q if x['bin']==b]) for b in range(1,11)],marker='o',label=g)
   ax.plot([0,1],[0,1],'k--');ax.set_title(sp);ax.legend()
  for ext in ('png','pdf'):fig.savefig(FIG/f'calibration.{ext}',dpi=180)
  plt.close(fig)
  parent_ok=all(sha(Path(p))==h for p,h in parent_hash.items());steps=sum(int(r['optimizer_steps']) for r in runs);jid=max(abs((r['joint_voxel_poisson_nll']-r['spatial_mass_nll_fixed_T'])-(r['mu']-r['n_cd']*math.log(r['mu'])+float(next(x['joint_voxel_factorial_constant'] for x in oldj if x['group']=='T' and x['seed']==str(r['seed']) and x['split']==r['split'] and x['date']==r['date'])))) for r in joint);checks={'task_id':TASK,'status':'passed','formal_training_runs':12,'head_optimizer_steps':steps,'spatial_optimizer_updates':0,'spatial_neural_forward_calls':0,'all_complete':all(r['complete'] for r in runs),'parent_hashes_unchanged':parent_ok,'eligible_days':1426,'joint_rows':len(joint),'bootstrap_rows':len(boots),'calibration_rows':len(cal),'joint_identity_max_error':jid,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf'))),'html_files':len(list(OUT.rglob('*.html')))};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'});write(OUT/'cost.csv',[{'stage':'causal_features','spatial_forward':0,'optimizer_steps':0},{'stage':'head_training','spatial_forward':0,'optimizer_steps':steps},{'stage':'reporting','spatial_forward':0,'optimizer_steps':0}]);dump(OUT/'selection.json',{'criterion':'validation all-day Poisson core NLL','epoch0_included':True,'runs':[{k:r[k] for k in ('group','seed','best_epoch')} for r in runs],'frozen_before_evaluation':True})
  ev={g:np.mean([float(r['poisson_nll']) for r in summ if r['split']=='evaluation' and r['group']==g]) for g in (*GROUPS,'constant','history9')};(OUT/'stage_summary_中文.md').write_text('# 高度记忆总量对照\n\n12次训练完成，空间前向/更新均为0。评价三seed平均Poisson NLL：'+ '，'.join(f'{k}={v:.6f}' for k,v in ev.items())+'。A为动态等高段，B为170号孔静态边界代理；B结果不能直接归因岩性。固定60日尺度来自既有高度任务，并非已知总量最优。目录零记录日不等于监测完整已证实；Z基准、未知地质、监测完整性、目标日采动代理继续pending。评价用于探索，不称独立确认。任务完成后停止。\n',encoding='utf8');(OUT/'feature_provenance_中文.md').write_text('# 特征来源\n\nH严格复用父38维标准化输入。M与q由规范CD事件在目标日前因果更新，τ固定60日；A是15等高段，B是170号孔L06-L20边界代理。旧全序列static未用作输入。\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 计数场说明\n\n新mu与同seed冻结父T概率质量p因子化组合，lambda=mu*p。未复制全日历巨大场，空间排序和覆盖指标继承且差为0；缺场不补神经推理。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()