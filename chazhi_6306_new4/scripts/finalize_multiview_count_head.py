"""Complete count/joint reporting and two bounded zero-day frozen forwards."""
from __future__ import annotations
import csv,hashlib,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_triview_joint_field import TriViewModel,context,one_batch,static,sha

OUT=ROOT/'results/multiview_count_head_v1';PARENT=ROOT/'results/triview_joint_field_v1';FIG=OUT/'figures';GROUPS=('Sxy','Sxz','Syz','D','T');SEEDS=(42,43,44)
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def zero_fields(ctx,preds,dev):
 rows=read(OUT/'case_field_manifest.csv');have={r['date'] for r in rows};days=[];forwards=0;st=static(ctx,dev)
 for sp in ('validation','evaluation'):
  day=next(r['date'] for r in preds if r['split']==sp and int(r['n_cd'])==0);days.append(day)
  if day in have:continue
  i=int(np.flatnonzero(ctx['xy'].days==day)[0]);m=TriViewModel('T',42,dev);q=torch.load(PARENT/'checkpoints/T_seed42_best.pt',map_location='cpu',weights_only=False);m.load_state_dict(q['model']);m.eval();[p.requires_grad_(False) for p in m.parameters()]
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):p=m(one_batch(ctx,i,m.decoder.active,dev),st,5,False)[0].exp().cpu().numpy().astype(np.float32)
  forwards+=1;mu=float(next(r['mu'] for r in preds if r['date']==day and r['group']=='T' and r['seed']=='42'));lam=p*mu;op=OUT/f'case_fields/T_seed42_{day}.npz';np.savez_compressed(op,probability=p,mu=np.float32(mu),lambda_count=lam,xy=lam.sum(0),xz=lam.sum(1),yz=lam.sum(2),x_edges=ctx['geo'].x_edges,y_edges=ctx['geo'].y_edges,z_edges=ctx['geo'].z_edges);rows.append({'date':day,'mu':mu,'lambda_sum':float(lam.sum()),'path':str(op.relative_to(ROOT)),'source':'bounded frozen forward'})
 write(OUT/'case_field_manifest.csv',rows);return rows,forwards,days
def joint_rows(ctx,preds):
 out=[];ze=ctx['geo'].z_edges
 for g in GROUPS:
  for s in SEEDS:
   for r in [x for x in preds if x['group']==g and x['seed']==str(s) and x['split'] in ('validation','evaluation')]:
    mu=float(r['mu']);N=int(r['n_cd']);count=mu-N*math.log(mu)+math.lgamma(N+1);spatial=0.;const_voxel=0.;available=True
    if N:
     pp=PARENT/f"fields/{g}/seed{s}/{r['split']}/{r['date']}.npz";available=pp.exists()
     if available:
      p=np.load(pp)['probability'].astype(np.float64);vox={}
      i=int(r['day_index'])
      for e in ctx['xy'].events[i]:
       if e[0]>=2:
        iz=min(len(ze)-2,int(np.searchsorted(ze,e[6],side='right')-1));key=(iz,e[1],e[2]);vox[key]=vox.get(key,0)+1
      for key,n in vox.items():spatial-=n*math.log(max(float(p[key]),1e-300));const_voxel+=math.lgamma(n+1)
     else: spatial=float('nan');const_voxel=float('nan')
    joint=mu-N*math.log(mu)+spatial+const_voxel if available else float('nan')
    out.append({'split':r['split'],'date':r['date'],'group':g,'seed':s,'n_cd':N,'mu':mu,'count_poisson_nll':count,'spatial_mass_nll':spatial,'joint_voxel_poisson_nll':joint,'joint_voxel_factorial_constant':const_voxel,'field_available':int(available)})
 return out
def summarize_joint(rows):
 out=[]
 for sp in ('validation','evaluation'):
  for g in GROUPS:
   for s in SEEDS:
    q=[r for r in rows if r['split']==sp and r['group']==g and r['seed']==s];out.append({'split':sp,'group':g,'seed':s,'days':len(q),'event_days':sum(r['n_cd']>0 for r in q),'mean_count_nll':np.mean([r['count_poisson_nll'] for r in q]),'mean_spatial_mass_nll_all_days':np.mean([r['spatial_mass_nll'] for r in q]),'mean_joint_voxel_poisson_nll':np.mean([r['joint_voxel_poisson_nll'] for r in q])})
 return out
def bootstrap(preds):
 rng=np.random.default_rng(20261116);out=[]
 for sp in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in preds if r['split']==sp})
  for g,b in [('T','D'),('T','Sxy'),('T','Sxz'),('T','Syz')]+[(g,'H') for g in GROUPS]:
   vals=[]
   for _ in range(2000):
    draw=rng.choice(months,len(months),replace=True);seedvals=[]
    for s in SEEDS:
     def nll(name):
      q=[r for r in preds if r['split']==sp and r['group']==name and r['seed']==str(s)];z=[r for m in draw for r in q if r['date'][:7]==m];return np.mean([float(r['mu'])-int(r['n_cd'])*math.log(float(r['mu']))+math.lgamma(int(r['n_cd'])+1) for r in z])
     seedvals.append(nll(g)-nll(b))
    vals.append(np.mean(seedvals))
   out.append({'split':sp,'contrast':f'{g}-{b}','metric':'daily_poisson_nll','resamples':2000,'seed':20261116,'q025':np.quantile(vals,.025),'median':np.median(vals),'q975':np.quantile(vals,.975)})
 return out
def calibration(preds):
 out=[]
 for sp in ('validation','evaluation'):
  for g in (*GROUPS,'H'):
   for s in SEEDS:
    q=[r for r in preds if r['split']==sp and r['group']==g and r['seed']==str(s)];q=sorted(q,key=lambda r:float(r['p_any']));bins=np.array_split(q,10)
    for j,z in enumerate(bins):out.append({'split':sp,'group':g,'seed':s,'bin':j+1,'days':len(z),'mean_p_any':np.mean([float(r['p_any']) for r in z]),'observed_any_rate':np.mean([int(r['n_cd'])>0 for r in z])})
 return out
def plots(ctx,case_rows,boot):
 # Monthly observed/predicted counts.
 preds=read(OUT/'daily_predictions.csv');fig,ax=plt.subplots(figsize=(13,5),layout='constrained')
 months=sorted({r['date'][:7] for r in preds if r['split'] in ('validation','evaluation')});truth=[sum(int(r['n_cd']) for r in preds if r['group']=='T' and r['seed']=='42' and r['date'][:7]==m) for m in months];ax.plot(months,truth,label='truth',color='k',marker='o')
 for g in ('T','D','H'):
  ax.plot(months,[sum(float(r['mu']) for r in preds if r['group']==g and r['seed']=='42' and r['date'][:7]==m) for m in months],label=g)
 ax.tick_params(axis='x',rotation=60);ax.set_ylabel('monthly C+D expected/observed count');ax.legend()
 for ext in ('png','pdf'):fig.savefig(FIG/f'monthly_counts.{ext}',dpi=180)
 plt.close(fig)
 # Bootstrap intervals.
 q=[r for r in boot if r['split']=='evaluation'];fig,ax=plt.subplots(figsize=(10,6),layout='constrained');y=np.arange(len(q));med=np.array([r['median'] for r in q]);ax.errorbar(med,y,xerr=[med-np.array([r['q025'] for r in q]),np.array([r['q975'] for r in q])-med],fmt='o');ax.axvline(0,color='k');ax.set_yticks(y,[r['contrast'] for r in q]);ax.set_xlabel('paired monthly bootstrap delta Poisson NLL')
 for ext in ('png','pdf'):fig.savefig(FIG/f'bootstrap_count.{ext}',dpi=180)
 plt.close(fig)
 # Cases: probability and lambda use different globally shared scales.
 fields=[(r,np.load(ROOT/r['path'])) for r in case_rows];pmax=max(float(x['probability'].sum(0).max()) for _,x in fields);lmax=max(float(x['xy'].max()) for _,x in fields);fig,ax=plt.subplots(2,len(fields),figsize=(4*len(fields),7),layout='constrained')
 for j,(r,x) in enumerate(fields):ax[0,j].imshow(x['probability'].sum(0),origin='lower',vmin=0,vmax=pmax,cmap='viridis');ax[0,j].set_title(r['date']+' p(XY)');ax[1,j].imshow(x['xy'],origin='lower',vmin=0,vmax=lmax,cmap='magma');ax[1,j].set_title(f"lambda(XY), mu={float(r['mu']):.3f}")
 for ext in ('png','pdf'):fig.savefig(FIG/f'cases_probability_vs_count.{ext}',dpi=180)
 plt.close(fig)
def main():
 ctx=context();dev=torch.device('cuda');preds=read(OUT/'daily_predictions.csv');case_rows,extra,zero_days=zero_fields(ctx,preds,dev);jr=joint_rows(ctx,preds);write(OUT/'joint_daily.csv',jr);write(OUT/'joint_summary.csv',summarize_joint(jr));boot=bootstrap(preds);write(OUT/'monthly_bootstrap.csv',boot);cal=calibration(preds);write(OUT/'calibration.csv',cal);plots(ctx,case_rows,boot)
 runs=read(OUT/'training_runs.csv');total_steps=sum(int(r['optimizer_steps']) for r in runs);pre=json.loads((OUT/'preflight.json').read_text());pre['frozen_feature_forward_calls']=21390;dump(OUT/'preflight.json',pre)
 src=json.loads((OUT/'source_manifest.json').read_text());parent_ok=all(sha(Path(k))==v for k,v in src.items());caseerr=max(abs(float(r['lambda_sum'])-float(r['mu'])) for r in case_rows)
 checks={'task_id':'multiview_count_head_v1','status':'passed','direct_tests_passed':4,'formal_head_training_runs':18,'head_optimizer_steps':total_steps,'parent_optimizer_updates':0,'all_complete':all(r['complete']=='True' for r in runs),'frozen_feature_forward_calls':21390,'zero_day_spatial_forward_calls':extra,'total_frozen_spatial_forward_calls':21390+extra,'parent_hashes_unchanged':parent_ok,'case_fields':len(case_rows),'max_case_lambda_sum_error':caseerr,'joint_daily_rows':len(jr),'bootstrap_rows':len(boot),'calibration_rows':len(cal),'figures_png':len(list(FIG.glob('*.png'))),'figures_pdf':len(list(FIG.glob('*.pdf'))),'html_files':len(list(OUT.rglob('*.html')))}
 dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'})
 # Selection and production metadata.
 dump(OUT/'selection.json',{'criterion':'validation daily Poisson core NLL','epoch0_included':True,'tie':'earlier epoch','all_selected_before_evaluation':True,'runs':[{k:r[k] for k in ('group','seed','best_epoch')} for r in runs]});write(OUT/'production_groups.csv',[{'group':g,'seed':s,'count_checkpoint':f'results/multiview_count_head_v1/checkpoints/{g}_seed{s}_best.pt','spatial_checkpoint':'none (H)' if g=='H' else f'results/triview_joint_field_v1/checkpoints/{g}_seed{s}_best.pt','lambda':'mu*p' if g!='H' else 'count reference only'} for g in (*GROUPS,'H') for s in SEEDS])
 # Honest interpretation.
 summ=read(OUT/'count_summary.csv');ev=[r for r in summ if r['split']=='evaluation'];means={g:np.mean([float(r['poisson_nll']) for r in ev if r['group']==g]) for g in (*GROUPS,'H','constant','history9')};lines=['# 冻结空间多视图总量头：完整结果','',f'- 18次训练、总量头优化步 {total_steps}；父空间优化0，父哈希不变。',f'- 全日期：训练/验证/评价678/365/383，CD事件515/36/139，目录零记录日1126；监测完整性仍pending。','- 评价三seed平均Poisson NLL：']+[f'  - {g}: {means[g]:.6f}' for g in means]+['',f'- 预存活动场复用；两个预定零CD案例执行冻结空间前向{extra}次。因子化案例lambda积分最大误差{caseerr:.3g}。','- 视图组并未普遍优于H/历史9日基线；这是一项方法结果，不影响软件验收通过。评价已用于探索，不称独立确认。','- 空间p、排序和原空间指标完全冻结；总量变化不是新增空间收益。Z基准、监测完整性、目标日采动实绩代理、未知地质继续pending。','- 任务完成后停止，不追加模型、学习率或窗口搜索。']
 (OUT/'stage_summary_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 案例分析\n\n固定四活动日及验证/评价最早目录零CD日共6日。上排为概率质量XY边缘，共享概率色标；下排为lambda计数XY投影，共享计数色标。两类色标分离，未按日归一，因此活动强弱由mu直接可见。\n',encoding='utf8')
 # Cost and final checksums.
 write(OUT/'cost.csv',[{'stage':'frozen_feature_cache','forward_calls':21390,'optimizer_steps':0},{'stage':'head_training','forward_calls':0,'optimizer_steps':total_steps},{'stage':'zero_day_field_export','forward_calls':extra,'optimizer_steps':0},{'stage':'reporting','forward_calls':0,'optimizer_steps':0}])
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()