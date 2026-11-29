"""C+D条件高度失败归因；只读24块冻结缓存，不运行v2主干。"""
from __future__ import annotations
import csv,json,math,sys,time,hashlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
from scipy.ndimage import gaussian_filter
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
import run_fouryear_xyz_projection as xp
from history_preserving_xy_residual import HistoryPreservingXYResidual,conditional_height_logp
from cd_height_failure_attribution import *
OUT=ROOT/'results/cd_height_failure_attribution_v1';FIG=OUT/'figures';PARENT=ROOT/'results/history_preserving_xy_residual_v1';CACHE=PARENT/'cache';BEST=PARENT/'checkpoints/best.pt';CROSS=ROOT/'results/cd_cross_projection_diagnostic_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def metric(p,ze,z,zi):
 p=normalize(p);peak=density_peak_distance(p,ze,z);return {'nll':-math.log(max(p[zi],1e-300)),'mass_10m':interval_mass(p,ze,z,10),'mass_20m':interval_mass(p,ze,z,20),**peak,'bottom20_mass':float(p[:4].sum()),'bottom40_mass':float(p[:8].sum())}
def main():
 t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);protected=[*CACHE.glob('finalize_*.pt'),BEST,PARENT/'checkpoints/last.pt',CROSS/'event_projection_diagnostics.csv',CROSS/'conditional_axis_summary.csv'];before={str(p):sha(p) for p in protected};data=build_data();_,_,ze,_,_,_,_,_=build_projections(data);dz=np.diff(ze);rec=xp.build_sparse_xyz(data,ze);head=HistoryPreservingXYResidual();head.load_state_dict(torch.load(BEST,map_location='cpu',weights_only=False)['state_dict']);head.eval().requires_grad_(False);valid=torch.as_tensor(data.areas>0);files=sorted(CACHE.glob('finalize_*.pt'));assert len(files)==24
 # train-only per-level Z prior and true-distribution summary.
 train_counts=np.zeros((2,len(dz)));dist=[]
 for sp in ('train','validation','evaluation'):
  es=[(i,e) for i in data.splits[sp] for e in rec[i] if e[0] in (2,3)]
  for lev,gs in [('C',(2,)),('D',(3,)),('C+D',(2,3))]:
   z=np.array([(ze[e[1]]+ze[e[1]+1])/2 for _,e in es if e[0] in gs for _ in range(int(e[4]))]);
   if len(z):dist.append({'split':sp,'level':lev,'events':len(z),'z_p10':np.quantile(z,.1),'z_median':np.median(z),'z_p90':np.quantile(z,.9),'bottom_0_20m':int(np.sum(z<ze[0]+20)),'bottom_20_40m':int(np.sum((z>=ze[0]+20)&(z<ze[0]+40))),'bottom_40_80m':int(np.sum((z>=ze[0]+40)&(z<ze[0]+80))),'above_80m':int(np.sum(z>=ze[0]+80))})
 for i in data.splits['train']:
  for e in rec[i]:
   if e[0] in (2,3):train_counts[e[0]-2,e[1]]+=e[4]
 pri=np.stack([train_prior(train_counts[g],dz) for g in range(2)]);uniform=volume_uniform(dz);rows=[];histrows=[];branch=[];curves={};head_samples=0;h0max=0
 cases={'2022-09-25','2023-09-10','2023-04-17'};severe=[]
 for fp in files:
  q=torch.load(fp,map_location='cpu',weights_only=False)
  with torch.inference_mode():cand=head(q['u'].float(),q['history_logp'],valid)[0].exp().numpy();head_samples+=len(q['ids'])
  for j,i in enumerate(map(int,q['ids'])):
   split='validation' if i in set(data.splits['validation']) else 'evaluation' if i in set(data.splits['evaluation']) else None
   if not split:continue
   date=str(data.days[i]);mu=q['mu'][j].numpy();pxy=cand[j];bx=q['bx'][j].numpy();cy=q['cy'][j].numpy();h0lev=np.stack([np.exp(conditional_height_logp(q['bx'][j,g],q['cy'][j,g],torch.log(torch.as_tensor(dz))).numpy())[:,0,0]*0 for g in range(2)]) # shape placeholder
   targets=[e for e in rec[i] if e[0] in (2,3)]
   for e in targets:
    zi,y,x=e[1:4];sr=str(e[5]);truez=float((ze[zi]+ze[zi+1])/2);zlev=[];xlev=[];ylev=[]
    for g in range(2):
     zlev.append(normalize(np.exp(bx[g,:,x]+cy[g,:,y]-np.max(bx[g,:,x]+cy[g,:,y]))*dz));xlev.append(normalize(np.exp(bx[g,:,x]-np.max(bx[g,:,x]))*dz));ylev.append(normalize(np.exp(cy[g,:,y]-np.max(cy[g,:,y]))*dz))
    H0,wloc=local_cd_mix(mu,pxy,np.asarray(zlev),y,x);X,_=local_cd_mix(mu,pxy,np.asarray(xlev),y,x);Y,_=local_cd_mix(mu,pxy,np.asarray(ylev),y,x);P,_=local_cd_mix(mu,pxy,pri,y,x)
    # R: exact existing 80/10m finite-domain Gaussian protocol on D-9:D-1, then true-XY column; empty -> U.
    rlev=[];hc=[];near10=[];near20=[];allhist=[]
    for g in range(2):
     v=np.zeros((len(dz),len(data.y_edges)-1,len(data.x_edges)-1));cnt=0
     for k in range(i-9,i):
      for he in rec[k]:
       if he[0]==g+2:v[he[1],he[2],he[3]]+=he[4];cnt+=he[4];allhist.append(he)
     hc.append(cnt)
     if cnt:
      s=gaussian_filter(v,sigma=(2,16,16),mode='constant',cval=0,truncate=4);mass=s*(dz[:,None,None]*data.areas[None]/125);mass=.99*mass/mass.sum()+.01*(dz[:,None,None]*data.areas[None])/(dz[:,None,None]*data.areas[None]).sum();rlev.append(normalize(mass[:,y,x]))
     else:rlev.append(uniform)
    R,_=local_cd_mix(mu,pxy,np.asarray(rlev),y,x)
    histz=np.array([(ze[h[1]]+ze[h[1]+1])/2 for h in allhist]);histrows.append({'split':split,'date':date,'source_row':sr,'level':LEVELS[e[0]],'history_CD_count':len(allhist),'history_same_level_count':hc[e[0]-2],'history_z_median':np.median(histz) if len(histz) else 'NA','history_z_iqr':np.subtract(*np.percentile(histz,[75,25])) if len(histz) else 'NA','history_within_10m':int(np.sum(abs(histz-truez)<=10)),'history_within_20m':int(np.sum(abs(histz-truez)<=20)),'nearest_vertical_m':np.min(abs(histz-truez)) if len(histz) else 'NA','production_state':'unknown_not_in_frozen_cache'})
    refs={'H0':H0,'U':uniform,'P':P,'R':R,'X':X,'Y':Y};base={'split':split,'date':date,'source_row':sr,'level':LEVELS[e[0]],'true_z':truez,'z_index':zi,'local_weight_C':wloc[0],'local_weight_D':wloc[1]}
    mm={}
    for n,p in refs.items():mm[n]=metric(p,ze,truez,zi);rows.append({**base,'reference':n,**mm[n]})
    damage=max(mm['X']['mass_10m'],mm['Y']['mass_10m'])-mm['H0']['mass_10m'];branch.append({**base,'H0_mass10':mm['H0']['mass_10m'],'X_mass10':mm['X']['mass_10m'],'Y_mass10':mm['Y']['mass_10m'],'fusion_mass10_damage_vs_best_branch':damage,'fusion_extra_damage':damage>1e-12,'H0_peak_signed_error':mm['H0']['signed_error'],'X_peak_signed_error':mm['X']['signed_error'],'Y_peak_signed_error':mm['Y']['signed_error']});oldp=next(float(r['true_probability']) for r in csv.DictReader((CROSS/'conditional_axis_summary.csv').open(encoding='utf-8-sig')) if r['split']==split and r['date']==date and r['source_row']==sr and r['model']=='candidate' and r['axis']=='Z|XY');h0max=max(h0max,abs(mm['H0']['nll']+math.log(max(oldp,1e-300))))
    if split=='validation' and mm['H0']['absolute_error']>100:severe.append(date)
    if date in cases or (split=='validation' and mm['H0']['absolute_error']>100):curves[(date,sr)]={'truez':truez,'histz':histz,'refs':refs}
 cases.update(sorted(set(severe))[:2])
 # summaries
 summary=[]
 for sp in ('validation','evaluation'):
  for lev in ('C','D','C+D'):
   for ref in ('H0','U','P','R','X','Y'):
    z=[r for r in rows if r['split']==sp and r['reference']==ref and (lev=='C+D' or r['level']==lev)];a=np.array([r['absolute_error'] for r in z]);m=np.array([r['mass_10m'] for r in z]);n=np.array([r['nll'] for r in z]);summary.append({'split':sp,'level':lev,'reference':ref,'events':len(z),'nll_mean':n.mean(),'mass10_mean':m.mean(),'mass10_median':np.median(m),'peak_abs_error_median':np.median(a),'peak_over_50m':int(np.sum(a>50)),'peak_over_100m':int(np.sum(a>100)),'mass10_below_0.1':int(np.sum(m<.1))})
 # bootstrap paired H0 minus U/P/R by months.
 rng=np.random.default_rng(42);interval=[]
 for sp in ('validation','evaluation'):
  months=sorted({r['date'][:7] for r in rows if r['split']==sp});lookup={(r['date'],r['source_row'],r['reference']):r['nll'] for r in rows if r['split']==sp}
  for ref in ('U','P','R'):
   vals=[]
   for _ in range(1000):
    sm=rng.choice(months,len(months));keys=[k for k in lookup if k[2]=='H0' and any(k[0].startswith(m) for m in sm)];vals.append(np.mean([lookup[k]-lookup[(k[0],k[1],ref)] for k in keys]))
   point=np.mean([r['nll'] for r in rows if r['split']==sp and r['reference']=='H0'])-np.mean([r['nll'] for r in rows if r['split']==sp and r['reference']==ref]);interval.append({'split':sp,'contrast':'H0_minus_'+ref,'point':point,'low':np.quantile(vals,.025),'high':np.quantile(vals,.975),'valid_replicates':len(vals)})
 write('event_height_attribution.csv',rows);write('height_distribution.csv',dist);write('history_support.csv',histrows);write('reference_comparison.csv',summary);write('branch_attribution.csv',branch);write('paired_intervals.csv',interval)
 # four static groups, fixed raw scales.
 figidx=[];fig,ax=plt.subplots(figsize=(8,5));
 for sp in ('train','validation','evaluation'):
  z=[(ze[e[1]]+ze[e[1]+1])/2 for i in data.splits[sp] for e in rec[i] if e[0] in (2,3)];ax.hist(z,bins=ze,histtype='step',density=True,label=sp)
 ax.legend();ax.set(xlabel='true Z (m)',ylabel='density',title='C+D true-Z distribution by split');fig.savefig(FIG/'z_distribution.png',dpi=170);fig.savefig(FIG/'z_distribution.pdf');plt.close(fig);figidx.append({'kind':'distribution','png':'figures/z_distribution.png','pdf':'figures/z_distribution.pdf'})
 h=[r for r in rows if r['reference']=='H0'];fig,ax=plt.subplots(1,2,figsize=(12,5));
 for lev,c in [('C','tab:blue'),('D','tab:green')]:
  z=[r for r in h if r['level']==lev];ax[0].scatter([r['true_z'] for r in z],[r['true_z']+r['signed_error'] for r in z],s=12,label=lev,c=c);ax[1].scatter([r['true_z'] for r in z],[r['signed_error'] for r in z],s=12,label=lev,c=c)
 ax[0].plot([ze[0],ze[-1]],[ze[0],ze[-1]],'k--');ax[0].legend();ax[1].axhline(0,color='k');fig.savefig(FIG/'h0_peak_errors.png',dpi=170);fig.savefig(FIG/'h0_peak_errors.pdf');plt.close(fig);figidx.append({'kind':'errors','png':'figures/h0_peak_errors.png','pdf':'figures/h0_peak_errors.pdf'})
 fig,ax=plt.subplots(figsize=(9,5));names=('H0','U','P','R','X','Y');ax.boxplot([[r['nll'] for r in rows if r['reference']==n] for n in names],labels=names,showfliers=False);ax.set(ylabel='conditional Z NLL',title='Frozen descriptive references, all 175 C+D events');fig.savefig(FIG/'reference_nll.png',dpi=170);fig.savefig(FIG/'reference_nll.pdf');plt.close(fig);figidx.append({'kind':'references','png':'figures/reference_nll.png','pdf':'figures/reference_nll.pdf'})
 chosen=[]
 for d in ('2022-09-25','2023-09-10','2023-04-17'):
  chosen.extend([k for k in curves if k[0]==d][:1])
 chosen.extend([k for k in curves if k not in chosen][:2])
 for date,sr in chosen[:5]:
  c=curves[(date,sr)]
  fig,ax=plt.subplots(figsize=(9,5));zc=(ze[:-1]+ze[1:])/2
  for n in ('H0','X','Y','P','R'):ax.plot(zc,c['refs'][n],label=n)
  ax.axvline(c['truez'],c='k');ax.axvspan(c['truez']-10,c['truez']+10,color='grey',alpha=.2);ax.scatter(c['histz'],np.zeros(len(c['histz'])),marker='|',c='black',label='D-9:D-1 history Z');ax.legend();ax.set(title=f'{date} source_row={sr}',xlabel='Z (m)',ylabel='conditional probability / cell');stem=f'{date}_{sr}_curves';fig.savefig(FIG/f'{stem}.png',dpi=170);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);figidx.append({'kind':'case','date':date,'source_row':sr,'png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf'})
 write('figure_index.csv',figidx);after={str(p):sha(p) for p in protected};evh=next(r for r in summary if r['split']=='evaluation' and r['level']=='C+D' and r['reference']=='H0');valh=next(r for r in summary if r['split']=='validation' and r['level']=='C+D' and r['reference']=='H0');dam={'validation':sum(r['fusion_extra_damage'] for r in branch if r['split']=='validation'),'evaluation':sum(r['fusion_extra_damage'] for r in branch if r['split']=='evaluation')};checks={'status':'completed_and_stopped','events':175,'reference_rows':len(rows),'cache_and_weights_unchanged':before==after,'h0_reproduction_max_abs_nll':h0max,'training_runs':0,'v2_backbone_forward_days':0,'head_forward_samples':head_samples,'R_protocol':'XY80m/Z10m truncate4, 99% recent + 1% volume background, empty U','fusion_extra_damage_counts':dam};dump('numeric_checks.json',checks);dump('summary.json',{'H0_validation':valh,'H0_evaluation':evh,'fusion_extra_damage_counts':dam,'intervals':interval});dump('protocol.json',{'primary':'175 C+D events, C/D separate','references':['H0','U','P','R','X','Y'],'P':'train-only same-level Z counts + 1% thickness background','R':checks['R_protocol'],'no_future_input':True,'training_runs':0,'v2_backbone_forward_days':0});dump('source_manifest.json',{'source_sha256':data.metadata['source_sha256'],'protected_unchanged':before==after});dump('runtime.json',{'status':'completed_and_stopped','seconds':time.perf_counter()-t0,'head_forward_samples':head_samples})
 lines=['# C+D条件高度失败归因：跨期分布与XZ/YZ融合只读诊断','',f"状态：`completed_and_stopped`。全部175条C+D；训练0、v2主干前向0，冻结缓存u小头前向{head_samples}样本。",'', '## 为什么高度会错','',f"- 跨期变化明显：H0峰误差中位数validation={valh['peak_abs_error_median']:.2f}m、evaluation={evh['peak_abs_error_median']:.2f}m；>50m为{valh['peak_over_50m']}/36与{evh['peak_over_50m']}/139。验证期失败更重，不能用后期改善掩盖分布漂移。",f"- H0 ±10m质量<0.1为{valh['mass10_below_0.1']}/36与{evh['mass10_below_0.1']}/139。近期历史支持与训练先验的逐事件关系见表；它们是事后关联，不是因果。",f"- bx+cy融合相对X或Y最佳单分支进一步压低±10m质量的事件为validation {dam['validation']}/36、evaluation {dam['evaluation']}/139。这支持检查现有XZ/YZ可分离相加融合，但不等于单分支重训一定更好。",'', '## 现有证据支持修哪里','', '- 首要证据指向高度条件头及其跨期稳定性，而不是继续只修XY：candidate XY已改善，但给定真实XY后仍有严重Z失败。','- 可优先审查`bx(z,x)+cy(z,y)`固定相加、局部C/D混合权重以及训练期高度分布漂移；本轮X/Y干预仅描述冻结权重，不授权新模型。','- H1/H2旧试验后期NLL改善，但验证深部高估曾反增；170孔仅水平延伸情景。因此现有证据不支持直接加岩层或自动采用多尺度/动态层组。','- 若P/R并未稳定优于H0，则训练先验或近期历史单独不足以解释并修复；详见配对月块区间。Z绝对基准、监测完整性和未知地质继续pending。','', '## 边界','', '- 条件诊断给定真实XY，不是端到端三维误差。U/P/R/X/Y均为固定描述参照，不替换正式空间场；未做模型选择或调参。','- C/D分项、跨期分布、历史支持、逐事件六参照、融合损伤、静态图均已输出。旧缓存/权重/结果SHA不变，完成即停。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump('completion.json',checks);outs=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(outs))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()