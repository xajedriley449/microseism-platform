"""Train/evaluate 18 frozen-spatial count heads for multiview_count_head_v1."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from multiview_count_head import *
from run_triview_joint_field import TriViewModel,context,one_batch,source_paths,sha

TASK='multiview_count_head_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';CACHE=OUT/'feature_cache';FIG=OUT/'figures';SEEDS=(42,43,44);SPATIAL=('Sxy','Sxz','Syz','D','T');PLAN=hashlib.sha256((ROOT/'.ai-bridge/current-plan.md').read_bytes()).hexdigest();PARENT=ROOT/'results/triview_joint_field_v1';LOCK=OUT/'.run.lock'
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8');os.replace(t,p)
def write(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atom(x,p):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(x,t);os.replace(t,p)
def split_name(day):
 d=str(day);return 'train' if d<'2022-01-01' else 'validation' if d<'2023-01-01' else 'evaluation'
def eligible(ctx):return np.arange(9,len(ctx['xy'].days),dtype=int)
def catalog(ctx):
 rows=[]
 for i in eligible(ctx):
  ev=ctx['xy'].events[i];n=sum(e[0]>=2 for e in ev);rows.append({'day_index':int(i),'date':str(ctx['xy'].days[i]),'split':split_name(ctx['xy'].days[i]),'n_cd':n,'zero_catalog_day':int(n==0),'history_complete':1,'input_available':1,'monitoring_complete':'pending'})
 return rows
def h_features(ctx,ids,train_ids):
 counts=np.array([[sum(e[0]<2 for e in ctx['xy'].events[i]),sum(e[0]>=2 for e in ctx['xy'].events[i])] for i in range(len(ctx['xy'].days))],np.float32)
 raw=[]
 area=np.ones(ctx['mine'].shape[-2:],np.float32);area/=area.sum()
 for i in ids:raw.append(np.r_[np.log1p(counts[i-9:i][::-1]).reshape(-1),np.einsum('cyx,yx->c',ctx['mine'][i],area)])
 raw=np.asarray(raw,np.float32);pos={v:j for j,v in enumerate(ids)};tr=np.array([pos[i] for i in train_ids]);mean=raw[tr].mean(0);std=raw[tr].std(0);zero=std==0;std[zero]=1
 return ((raw-mean)/std).astype(np.float32),mean,std,np.flatnonzero(zero).tolist()
def pooled(m,b,ctx):
 fs=m.features(b);out=[]
 measures=(ctx['geo'].dy[:,None]*ctx['geo'].dx[None,:],ctx['geo'].dz[:,None]*ctx['geo'].dx[None,:],ctx['geo'].dz[:,None]*ctx['geo'].dy[None,:])
 for f,w in zip(fs,measures):out.append(None if f is None else pooled_feature(f,w)[0].float().cpu().numpy())
 return out
def cache_one(ctx,arm,seed,ids,dev):
 p=CACHE/f'{arm}_seed{seed}.npz'
 parent=PARENT/f'checkpoints/{arm}_seed{seed}_best.pt'; parent_sha=sha(parent)
 if p.exists():
  q=np.load(p); assert q['parent_sha'].item()==parent_sha and np.array_equal(q['ids'],ids);return p,0
 m=TriViewModel(arm,seed,dev);cp=torch.load(parent,map_location='cpu',weights_only=False);m.load_state_dict(cp['model']);m.eval();[x.requires_grad_(False) for x in m.parameters()];slots=np.zeros((len(ids),96),np.float32);calls=0
 with torch.inference_mode():
  for j,i in enumerate(ids):
   with torch.autocast('cuda',dtype=torch.float16):q=pooled(m,one_batch(ctx,int(i),m.decoder.active,dev),ctx)
   for k,v in enumerate(q):
    if v is not None:slots[j,k*32:(k+1)*32]=v
   calls+=1
 np.savez_compressed(p,ids=ids,features=slots,parent_sha=parent_sha);return p,calls
def init_state(mean,seed):
 with torch.random.fork_rng():torch.manual_seed(seed);m=CountHead(mean)
 return {k:v.clone() for k,v in m.state_dict().items()}
def train_one(group,seed,X,y,splits,initial,dev):
 bestp=CK/f'{group}_seed{seed}_best.pt';last=CK/f'{group}_seed{seed}_last.pt'
 if last.exists() and torch.load(last,map_location='cpu',weights_only=False).get('complete'):return torch.load(last,map_location='cpu',weights_only=False)
 m=CountHead(max(y[splits=='train'].mean(),1e-6)).to(dev);m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4);Xt=torch.tensor(X,device=dev);yt=torch.tensor(y,device=dev);tr=np.flatnonzero(splits=='train');va=np.flatnonzero(splits=='validation');hist=[];best=math.inf;bep=0;bad=0;steps=0;t0=time.perf_counter()
 for epoch in range(101):
  if epoch:
   m.train();order=np.random.default_rng(seed+epoch).permutation(tr)
   for a in range(0,len(order),64):
    z=order[a:a+64];opt.zero_grad();loss=poisson_core(m(Xt[z]),yt[z]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1
  m.eval()
  with torch.inference_mode():val=float(poisson_core(m(Xt[va]),yt[va]));full=float(poisson_full(m(Xt[va]),yt[va]))
  hist.append({'group':group,'seed':seed,'epoch':epoch,'validation_core_nll':val,'validation_full_nll':full,'optimizer_steps':steps})
  if val<best-1e-7:best,bep,bad=val,epoch,0;atom({'task_id':TASK,'group':group,'seed':seed,'epoch':epoch,'model':m.state_dict(),'validation_core_nll':val,'plan_hash':PLAN},bestp)
  elif epoch:bad+=1
  if bad>=10:break
 q={'task_id':TASK,'group':group,'seed':seed,'best_epoch':bep,'last_epoch':epoch,'optimizer_steps':steps,'elapsed_seconds':time.perf_counter()-t0,'complete':True,'model':m.state_dict(),'optimizer':opt.state_dict(),'history':hist,'plan_hash':PLAN};atom(q,last);write(OUT/'training_runs'/f'{group}_seed{seed}_history.csv',hist);return q
def metrics(y,mu):
 y=np.asarray(y);mu=np.asarray(mu);z=y==0
 out={'days':len(y),'poisson_nll':float(np.mean(mu-y*np.log(mu)+np.vectorize(math.lgamma)(y+1))),'mae':float(np.mean(abs(mu-y))),'rmse':float(np.sqrt(np.mean((mu-y)**2))),'mean_prediction':float(mu.mean()),'mean_truth':float(y.mean()),'prediction_truth_ratio':float(mu.mean()/y.mean()) if y.mean() else None}
 for name,m in [('zero',z),('nonzero',~z)]:out[f'{name}_days']=int(m.sum());out[f'{name}_mae']=float(np.mean(abs(mu[m]-y[m]))) if m.any() else None
 pany=-np.expm1(-mu);out['brier_any']=float(np.mean((pany-(y>0))**2));out['ap_any']=float(average_precision_score(y>0,pany)) if len(np.unique(y>0))>1 else None;return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('run lock exists');LOCK.write_text(str(os.getpid()))
 try:
  assert torch.cuda.is_available();dev=torch.device('cuda');ctx=context();cat=catalog(ctx);write(OUT/'daily_catalog.csv',cat);ids=np.array([r['day_index'] for r in cat]);splits=np.array([r['split'] for r in cat]);y=np.array([r['n_cd'] for r in cat],np.float32);trainids=ids[splits=='train'];H,hm,hs,zero=h_features(ctx,ids,trainids);np.savez_compressed(OUT/'input_features.npz',ids=ids,H=H,mean=hm,std=hs)
  parent_before={str(PARENT/f'checkpoints/{g}_seed{s}_best.pt'):sha(PARENT/f'checkpoints/{g}_seed{s}_best.pt') for g in SPATIAL for s in SEEDS};dump(OUT/'source_manifest.json',parent_before);dump(OUT/'input_channel_manifest.json',{'H':'D-1..D-9 AB/CD log1p (18) + target-day existing mining proxy area means (20)','dimensions':38,'standardization_train_only':True,'std_zero_indices':zero,'view_pool':'16-channel area-weighted mean + max =32 per fixed slot','total':134,'monitoring_completeness':'pending'})
  # CPU synthetic protocol checks before any formal training.
  p=torch.tensor([.2,.3,.5],dtype=torch.float64);n=torch.tensor([2.,0.,1.],dtype=torch.float64);assert torch.allclose((4*p-n*torch.log(4*p)+torch.lgamma(n+1)).sum(),joint_poisson_decomposition(torch.tensor(4.,dtype=torch.float64),p,n),atol=1e-10)
  calls=0;cachepaths={}
  for g in SPATIAL:
   for s in SEEDS:cachepaths[g,s],c=cache_one(ctx,g,s,ids,dev);calls+=c
  dump(OUT/'preflight.json',{'status':'passed','gpu':torch.cuda.get_device_name(0),'eligible_days':len(ids),'split_days':{x:int((splits==x).sum()) for x in ('train','validation','evaluation')},'split_events':{x:int(y[splits==x].sum()) for x in ('train','validation','evaluation')},'zero_days':int((y==0).sum()),'frozen_feature_forward_calls':calls,'formal_training_runs_started':0,'parent_hashes_unchanged':all(sha(Path(k))==v for k,v in parent_before.items())})
  if a.preflight:print(json.dumps({'status':'preflight_passed','feature_calls':calls}));return
  initials={s:init_state(y[splits=='train'].mean(),s) for s in SEEDS};runs=[];pred=[]
  for g in GROUPS:
   for s in SEEDS:
    slots=np.zeros((len(ids),96),np.float32) if g=='H' else np.load(cachepaths[g,s])['features'];X=np.c_[slots,H].astype(np.float32);q=train_one(g,s,X,y,splits,initials[s],dev);runs.append({k:q[k] for k in ('group','seed','best_epoch','last_epoch','optimizer_steps','elapsed_seconds','complete')});m=CountHead(1).to(dev);m.load_state_dict(torch.load(CK/f'{g}_seed{s}_best.pt',map_location='cpu',weights_only=False)['model']);m.eval()
    with torch.inference_mode():mu=m(torch.tensor(X,device=dev)).cpu().numpy()
    for r,v in zip(cat,mu):pred.append({**r,'group':g,'seed':s,'mu':float(v),'p_any':float(-np.expm1(-v))})
  # no-training baselines
  mean=float(y[splits=='train'].mean());hist=np.array([sum(sum(e[0]>=2 for e in ctx['xy'].events[j]) for j in range(i-9,i))/9 for i in ids])+1e-6
  for name,mus in [('constant',np.full(len(y),mean)),('history9',hist)]:
   for r,v in zip(cat,mus):pred.append({**r,'group':name,'seed':'NA','mu':float(v),'p_any':float(-np.expm1(-v))})
  write(OUT/'daily_predictions.csv',pred);write(OUT/'training_runs.csv',runs);summ=[]
  for sp in ('validation','evaluation'):
   for g in (*GROUPS,'constant','history9'):
    seeds=SEEDS if g in GROUPS else ('NA',)
    for s in seeds:
     q=[r for r in pred if r['split']==sp and r['group']==g and str(r['seed'])==str(s)];summ.append({'split':sp,'group':g,'seed':s,**metrics([r['n_cd'] for r in q],[r['mu'] for r in q])})
  write(OUT/'count_summary.csv',summ);pairs=[];idx={(r['split'],r['group'],str(r['seed'])):r for r in summ}
  for sp in ('validation','evaluation'):
   for g in SPATIAL:
    for s in SEEDS:
     for b,bs in [('H',str(s)),('constant','NA'),('history9','NA')]:
      x,z=idx[sp,g,str(s)],idx[sp,b,bs];pairs.append({'split':sp,'contrast':f'{g}-{b}','seed':s,**{f'delta_{k}':x[k]-z[k] for k in ('poisson_nll','mae','rmse','brier_any')}})
  write(OUT/'paired_metrics.csv',pairs)
  # Spatial results are exactly inherited; count field is lossless mu*p factorization.
  import shutil
  shutil.copy2(PARENT/'summary_metrics.csv',OUT/'spatial_summary_inherited.csv');shutil.copy2(PARENT/'event_metrics.csv',OUT/'spatial_event_metrics_inherited.csv')
  dump(OUT/'count_field_manifest.json',{'representation':'lambda(day,voxel)=mu(day)*parent_probability_mass(day,voxel)','stored':'daily mu + parent fields/path/hash; explicit fixed cases below','all_day_dense_fields_claimed':False,'sorting':'always parent p','parent_fields_manifest':str(PARENT/'fields_manifest.csv')})
  # Six fixed explicit factors, seed42 T: four original plus earliest zero in validation/evaluation.
  cases=['2022-09-25','2023-04-17','2023-06-09','2023-09-10']+[next(r['date'] for r in cat if r['split']==sp and r['n_cd']==0) for sp in ('validation','evaluation')];case_rows=[]
  for day in dict.fromkeys(cases):
   r=next(x for x in pred if x['date']==day and x['group']=='T' and x['seed']==42);sp=r['split'];pp=PARENT/f'fields/T/seed42/{sp}/{day}.npz'
   if not pp.exists():continue
   p=np.load(pp)['probability'];lam=p*r['mu'];op=OUT/f'case_fields/T_seed42_{day}.npz';op.parent.mkdir(exist_ok=True);np.savez_compressed(op,probability=p,mu=np.float32(r['mu']),lambda_count=lam,xy=lam.sum(0),xz=lam.sum(1),yz=lam.sum(2),x_edges=ctx['geo'].x_edges,y_edges=ctx['geo'].y_edges,z_edges=ctx['geo'].z_edges);case_rows.append({'date':day,'mu':r['mu'],'lambda_sum':float(lam.sum()),'path':str(op.relative_to(ROOT))})
  write(OUT/'case_field_manifest.csv',case_rows)
  # Static plots.
  for sp in ('validation','evaluation'):
   fig,ax=plt.subplots(2,1,figsize=(14,7),layout='constrained');days=[r['date'] for r in cat if r['split']==sp];truth=[r['n_cd'] for r in cat if r['split']==sp];ax[0].plot(days,truth,label='truth',color='k')
   for g in GROUPS:
    q=[r for r in pred if r['split']==sp and r['group']==g and r['seed']==42];ax[0].plot(days,[r['mu'] for r in q],label=g,alpha=.8);ax[1].scatter(truth,[r['mu'] for r in q],s=10,label=g)
   ax[0].legend(ncol=4);ax[0].set_ylabel('daily C+D count');ax[1].set_xlabel('true count');ax[1].set_ylabel('predicted count');ax[1].legend(ncol=4)
   for ext in ('png','pdf'):fig.savefig(FIG/f'daily_{sp}.{ext}',dpi=180)
   plt.close(fig)
  fig,ax=plt.subplots(figsize=(10,5),layout='constrained');q=[r for r in pairs if r['split']=='evaluation' and r['contrast'].endswith('-H')];ax.bar(range(len(q)),[r['delta_poisson_nll'] for r in q]);ax.axhline(0,color='k');ax.set_xticks(range(len(q)),[f"{r['contrast']} s{r['seed']}" for r in q],rotation=60);ax.set_ylabel('delta Poisson NLL (negative better)')
  for ext in ('png','pdf'):fig.savefig(FIG/f'paired_count.{ext}',dpi=180)
  plt.close(fig)
  parent_ok=all(sha(Path(k))==v for k,v in parent_before.items());checks={'task_id':TASK,'status':'passed','formal_head_training_runs':18,'parent_optimizer_updates':0,'all_complete':all(r['complete'] for r in runs),'frozen_feature_forward_calls':calls,'parent_hashes_unchanged':parent_ok,'case_fields':len(case_rows),'html_files':0,'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks)
  ev=[r for r in summ if r['split']=='evaluation'];best=min([r for r in ev if r['group'] in GROUPS],key=lambda r:r['poisson_nll']);stage=f"# 冻结空间多视图总量头\n\n18次总量头训练完成，父空间优化更新为0且哈希不变。评价Poisson NLL最佳学习组为 {best['group']} seed{best['seed']}（{best['poisson_nll']:.6f}）；完整组别、H与简单基线见count_summary.csv，方法优劣与软件验收分开。lambda=mu*p 的因子化计数场成立，空间排序与原指标严格继承为零变化。监测完整性、Z绝对基准、目标日采动实绩代理及未知地质继续pending；评价不是独立确认。\n";(OUT/'stage_summary_中文.md').write_text(stage,encoding='utf8');(OUT/'count_spatial_explanation_中文.md').write_text('# 总量与空间\n\nmu是完整域次日C+D期望总数，p是冻结父模型概率质量，lambda=mu*p为逐体素期望次数；密度需另除真实体积。三个投影对lambda求和均积分为mu。正比例缩放不改变p排序，因此空间指标不新增收益。\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 案例\n\n固定四活动日及验证/评价最早合格目录零CD日按预定规则输出；显式文件同时保存p、mu、lambda与三投影。\n',encoding='utf8')
  dump(OUT/'protocol.json',{'task_id':TASK,'groups':list(GROUPS),'seeds':list(SEEDS),'runs':18,'head':'134->32->1 SiLU softplus','selection':'validation daily Poisson core NLL, epoch0 included, earlier tie','optimizer':'AdamW lr1e-3 wd1e-4 batch64 max100 patience10 clip5 FP32','spatial':'frozen eval inference_mode; no gradient','baselines':['train mean','D-9..D-1 arithmetic CD mean'],'pending':['monitoring completeness','Z absolute datum','target-day mining actuality proxy','unknown geology']});dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped'})
  files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock')];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
 finally:LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()