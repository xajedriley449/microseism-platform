"""Reporting-only closure for frozen count heads; no training or forward."""
import csv,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_multiview_count_head import sha
OUT=ROOT/'results/multiview_count_head_v1';FIG=OUT/'figures';GROUPS=('Sxy','Sxz','Syz','D','T');SEEDS=(42,43,44)
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p=Path(p)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def main():
 pred=read(OUT/'daily_predictions.csv');joint=read(OUT/'joint_daily.csv');pi={(r['group'],r['seed'],r['date']):r for r in pred};bi={(r['group'],r['date']):r for r in pred if r['group'] in ('constant','history9')};rec=[]
 for r in joint:
  g,s,d=r['group'],r['seed'],r['date'];n=int(r['n_cd']);sp=float(r['spatial_mass_nll']);vc=float(r['joint_voxel_factorial_constant'])
  for src in (g,'H','constant','history9'):
   q=bi[src,d] if src in ('constant','history9') else pi[src,s,d];mu=float(q['mu']);cn=mu-n*math.log(mu)+math.lgamma(n+1)
   rec.append({'split':r['split'],'date':d,'spatial_group':g,'seed':s,'mu_source':src,'n_cd':n,'mu':mu,'count_poisson_nll':cn,'spatial_mass_nll':sp,'joint_voxel_poisson_nll':mu-n*math.log(mu)+sp+vc})
 write(OUT/'joint_recomposition_daily.csv',rec);summary=[];paired=[]
 for split in ('validation','evaluation'):
  for g in GROUPS:
   for s in SEEDS:
    for src in (g,'H','constant','history9'):
     q=[r for r in rec if r['split']==split and r['spatial_group']==g and r['seed']==str(s) and r['mu_source']==src];summary.append({'split':split,'spatial_group':g,'seed':s,'mu_source':src,'days':len(q),'mean_count_poisson_nll':np.mean([r['count_poisson_nll'] for r in q]),'mean_spatial_mass_nll':np.mean([r['spatial_mass_nll'] for r in q]),'mean_joint_voxel_poisson_nll':np.mean([r['joint_voxel_poisson_nll'] for r in q])})
   ix={(int(r['seed']),r['mu_source']):r for r in summary if r['split']==split and r['spatial_group']==g}
   for s in SEEDS:
    for b in ('H','constant','history9'):
     x,z=ix[s,g],ix[s,b];paired.append({'split':split,'spatial_group':g,'contrast':f'{g}-{b}','seed':s,'delta_count_poisson_nll':float(x['mean_count_poisson_nll'])-float(z['mean_count_poisson_nll']),'delta_joint_voxel_poisson_nll':float(x['mean_joint_voxel_poisson_nll'])-float(z['mean_joint_voxel_poisson_nll']),'delta_spatial_mass_nll':0.})
 write(OUT/'joint_recomposition_summary.csv',summary);write(OUT/'joint_paired_metrics.csv',paired)
 rng=np.random.default_rng(20261116);boots=[]
 for split in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in rec if r['split']==split})
  for g in GROUPS:
   for b in ('H','constant','history9'):
    # Pre-aggregate monthly sums/counts; resampling repeated months then remains exactly date-weighted.
    monthly={}
    for s in SEEDS:
     for src in (g,b):
      for metric in ('count_poisson_nll','joint_voxel_poisson_nll'):
       monthly[s,src,metric]=[(sum(r[metric] for r in rec if r['split']==split and r['spatial_group']==g and r['seed']==str(s) and r['mu_source']==src and r['date'][:7]==m),sum(1 for r in rec if r['split']==split and r['spatial_group']==g and r['seed']==str(s) and r['mu_source']==src and r['date'][:7]==m)) for m in months]
    vals={m:[] for m in ('count_poisson_nll','joint_voxel_poisson_nll')}
    for _ in range(2000):
     di=rng.integers(0,len(months),len(months))
     for metric in vals:
      sd=[]
      for s in SEEDS:
       def val(src):
        z=monthly[s,src,metric];return sum(z[i][0] for i in di)/sum(z[i][1] for i in di)
       sd.append(val(g)-val(b))
      vals[metric].append(np.mean(sd))
    for metric,z in vals.items():boots.append({'split':split,'spatial_group':g,'contrast':f'{g}-{b}','metric':metric,'resamples':2000,'seed':20261116,'q025':np.quantile(z,.025),'median':np.median(z),'q975':np.quantile(z,.975)})
 write(OUT/'paired_monthly_bootstrap.csv',boots)
 cal=read(OUT/'calibration.csv');fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
 for ax,split in zip(axs,('validation','evaluation')):
  for g in (*GROUPS,'H'):
   q=[r for r in cal if r['split']==split and r['group']==g];ax.plot([np.mean([float(z['mean_p_any']) for z in q if z['bin']==str(k)]) for k in range(1,11)],[np.mean([float(z['observed_any_rate']) for z in q if z['bin']==str(k)]) for k in range(1,11)],marker='o',label=g)
  ax.plot([0,1],[0,1],'k--');ax.set_title(split);ax.set_xlabel('mean Poisson p(any)');ax.set_ylabel('observed any rate');ax.legend(fontsize=7)
 for ext in ('png','pdf'):fig.savefig(FIG/f'calibration_any.{ext}',dpi=180)
 plt.close(fig);summ=read(OUT/'count_summary.csv');fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 for ax,split in zip(axs,('validation','evaluation')):
  labels=(*GROUPS,'H','constant','history9');z=[[r for r in summ if r['split']==split and r['group']==g] for g in labels];x=np.arange(len(labels));ax.bar(x-.2,[np.mean([float(r['zero_mae']) for r in q]) for q in z],.4,label='catalog-zero');ax.bar(x+.2,[np.mean([float(r['nonzero_mae']) for r in q]) for q in z],.4,label='nonzero');ax.set_xticks(x,labels,rotation=45);ax.set_ylabel('MAE');ax.set_title(split);ax.legend()
 for ext in ('png','pdf'):fig.savefig(FIG/f'zero_nonzero_mae.{ext}',dpi=180)
 plt.close(fig)
 q=[r for r in boots if r['split']=='evaluation' and r['contrast'].endswith('-H')];fig,axs=plt.subplots(1,2,figsize=(14,7),layout='constrained')
 for ax,metric in zip(axs,('count_poisson_nll','joint_voxel_poisson_nll')):
  z=[r for r in q if r['metric']==metric];y=np.arange(len(z));m=np.array([r['median'] for r in z]);ax.errorbar(m,y,xerr=[m-np.array([r['q025'] for r in z]),np.array([r['q975'] for r in z])-m],fmt='o');ax.axvline(0,color='k');ax.set_yticks(y,[r['contrast'] for r in z]);ax.set_title(metric)
 for ext in ('png','pdf'):fig.savefig(FIG/f'count_joint_intervals.{ext}',dpi=180)
 plt.close(fig);checks=json.loads((OUT/'numeric_checks.json').read_text());checks.update(joint_recomposition_rows=len(rec),joint_paired_rows=len(paired),paired_bootstrap_rows=len(boots),figures_png=len(list(FIG.glob('*.png'))),figures_pdf=len(list(FIG.glob('*.pdf'))));dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion/final_acceptance.json',checks);dump(OUT/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks))
if __name__=='__main__':main()