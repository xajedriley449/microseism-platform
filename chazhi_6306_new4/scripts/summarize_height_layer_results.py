"""条件高度已有结果的CPU纯后处理；不导入训练入口、不加载权重。"""
import csv,json,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
HC=ROOT/'results/conditional_height_correction';MR=ROOT/'results/mining_rate_recomposition'
OUT=HC/'layer_interpretation';FIG=OUT/'paper_figures';LEVELS=('A','B','C','D','C+D');SPLITS=('validation','evaluation')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_csv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True);fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def load_layers():
 rows=[]
 for r in read_csv(ROOT/'data/reference/canonical_profiles.csv'):
  if r['borehole_id']=='170' and r['bank']=='drilling':
   top,bottom=float(r['conditional_top_z_m']),float(r['conditional_bottom_z_m'])
   if top<=-288.68+1e-8 and bottom>=-659.61-1e-8:rows.append({'layer':f'L{len(rows)+6:02d}','lithology':r['raw_lithology'],'top_z_m':top,'bottom_z_m':bottom})
 assert len(rows)==15;return rows
def protected():
 files=[HC/x for x in ('metrics_by_level.csv','paired_differences.csv','daily_predictions.csv','layer_daily.csv','training_runs.json','SHA256SUMS.txt')]
 files += [MR/x for x in ('metrics_by_level.csv','layer_summary.csv','SHA256SUMS.txt')]
 files += sorted((HC/'cache').glob('evaluation_seed*_*.json'))+sorted((MR/'cache').glob('KDE_seedbaseline_*.json'))
 return {str(p.relative_to(ROOT)):sha(p) for p in files if not p.name.endswith('.progress.json')}

def layer_tables(layers):
 hd=read_csv(HC/'layer_daily.csv');kd=read_csv(MR/'layer_summary.csv');daily=read_csv(HC/'daily_predictions.csv');out=[]
 mu={(r['split'],r['method'],r['seed'],r['level']):0. for r in daily}
 for r in daily:
  k=(r['split'],r['method'],r['seed'],r['level']);mu[k]+=float(r['predicted_mu'])
 groups=defaultdict(list)
 for r in hd:groups[(r['split'],r['level'],r['method'],r['seed'],r['layer'])].append(r)
 observed_ref={}
 for k,q in groups.items():
  sp,lev,m,s,L=k;obs=sum(int(x['observed']) for x in q);pred=sum(float(x['predicted']) for x in q);avg=np.mean([float(x['layer_probability']) for x in q]);ref=(sp,lev,L)
  if ref in observed_ref:assert observed_ref[ref]==obs
  else:observed_ref[ref]=obs
  z=next(x for x in layers if x['layer']==L);out.append({'split':sp,'level':lev,'method':m,'seed':s,'layer':L,'lithology':z['lithology'],'top_z_m':z['top_z_m'],'bottom_z_m':z['bottom_z_m'],'observed':obs,'predicted':pred,'bias_predicted_minus_observed':pred-obs,'observed_event_share':obs/sum(observed_ref.get((sp,lev,x['layer']),0) for x in layers) if False else '', 'predicted_share':pred/mu[(sp,m,s,lev)],'daily_mean_layer_probability':avg})
 # 真实占比在完整参照建立后回填。
 totals={(sp,lev):sum(observed_ref[(sp,lev,x['layer'])] for x in layers) for sp in SPLITS for lev in ('C','C+D')}
 for r in out:r['observed_event_share']=r['observed']/totals[(r['split'],r['level'])] if totals[(r['split'],r['level'])] else 'NA'
 # KDE+T1已有汇总，严格选冻结T1。
 km={(r['split'],r['level']):float(r['predicted_total']) for r in read_csv(MR/'metrics_by_level.csv') if r['space_method']=='KDE' and r['rate_method']=='T1'}
 for r in kd:
  if r['space_method']!='KDE' or r['rate_method']!='T1' or r['level'] not in ('C','C+D'):continue
  L=f"L{int(r['layer']):02d}";z=next(x for x in layers if x['layer']==L);obs=int(float(r['observed']));pred=float(r['predicted']);ref=(r['split'],r['level'],L);assert observed_ref[ref]==obs
  out.append({'split':r['split'],'level':r['level'],'method':'KDE+T1','seed':'baseline','layer':L,'lithology':z['lithology'],'top_z_m':z['top_z_m'],'bottom_z_m':z['bottom_z_m'],'observed':obs,'predicted':pred,'bias_predicted_minus_observed':pred-obs,'observed_event_share':obs/totals[(r['split'],r['level'])] if totals[(r['split'],r['level'])] else 'NA','predicted_share':pred/km[(r['split'],r['level'])],'daily_mean_layer_probability':r['mean_layer_probability']})
 return out,observed_ref

def summaries(rows,layers):
 focus=[]
 for sp in SPLITS:
  for lev in ('C','C+D'):
   for method in ('H0','H1','H2','KDE+T1'):
    seeds=('baseline',) if method=='KDE+T1' else ('42','43','44')
    for seed in seeds:
     q=[x for x in rows if (x['split'],x['level'],x['method'],x['seed'])==(sp,lev,method,seed)]
     for name,ls in [('L14-L20',[f'L{x:02d}' for x in range(14,21)]),('L18',['L18'])]:
      z=[x for x in q if x['layer'] in ls];focus.append({'split':sp,'level':lev,'method':method,'seed':seed,'focus':name,'observed':sum(x['observed'] for x in z),'predicted':sum(x['predicted'] for x in z),'predicted_share':sum(x['predicted_share'] for x in z),'bias_predicted_minus_observed':sum(x['predicted']-x['observed'] for x in z)})
 red=[]
 for sp in SPLITS:
  for lev in ('C','C+D'):
   for seed in ('42','43','44'):
    for a,b in (('H1','H0'),('H2','H0'),('H2','H1')):
     for L in [x['layer'] for x in layers]:
      x=next(z for z in rows if (z['split'],z['level'],z['method'],z['seed'],z['layer'])==(sp,lev,a,seed,L));y=next(z for z in rows if (z['split'],z['level'],z['method'],z['seed'],z['layer'])==(sp,lev,b,seed,L))
      red.append({'split':sp,'level':lev,'comparison':f'{a}-{b}','seed':seed,'layer':L,'lithology':x['lithology'],'delta_predicted':x['predicted']-y['predicted'],'delta_predicted_share':x['predicted_share']-y['predicted_share']})
 return focus,red

def layer_summary_with_ranges(rows):
 out=list(rows)
 for sp in SPLITS:
  for lev in ('C','C+D'):
   for m in ('H0','H1','H2'):
    for L in sorted({x['layer'] for x in rows}):
     q=[x for x in rows if (x['split'],x['level'],x['method'],x['layer'])==(sp,lev,m,L) and x['seed'] in ('42','43','44')];r=dict(q[0]);r['seed']='mean/range';r['observed']=q[0]['observed']
     for f in ('predicted','bias_predicted_minus_observed','predicted_share','daily_mean_layer_probability'):
      v=np.array([float(x[f]) for x in q]);r[f]=v.mean();r[f+'_min']=v.min();r[f+'_max']=v.max()
     out.append(r)
 return out

def comparison():
 out=[]
 for r in read_csv(HC/'metrics_by_level.csv'):
  out.append({'split':r['split'],'level':r['level'],'method':r['method'],'seed':r['seed'],'summary':'seed','conditional_height_nll_per_event':r['conditional_height_nll_per_event'],'xyz_position_nll_per_event':r['xyz_position_nll_per_event'],'layer_position_nll_per_event':r['layer_position_nll_per_event'],'volume_coverage_5pct':r['volume_coverage_5pct'],'volume_coverage_10pct':r['volume_coverage_10pct'],'observed_events':r['observed_events']})
 for r in read_csv(MR/'metrics_by_level.csv'):
  if r['space_method']=='KDE' and r['rate_method']=='T1':out.append({'split':r['split'],'level':r['level'],'method':'KDE+T1','seed':'baseline','summary':'reference','conditional_height_nll_per_event':r['conditional_height_nll_per_event'],'xyz_position_nll_per_event':r['xyz_position_nll_per_event'],'layer_position_nll_per_event':r['layer_position_nll_per_event'],'volume_coverage_5pct':r['volume_coverage_5pct'],'volume_coverage_10pct':r['volume_coverage_10pct'],'observed_events':r['observed_events']})
 for sp in SPLITS:
  for lev in LEVELS:
   for m in ('H0','H1','H2'):
    q=[x for x in out if (x['split'],x['level'],x['method'],x['summary'])==(sp,lev,m,'seed')]
    z={'split':sp,'level':lev,'method':m,'seed':'mean/range','summary':'three_seed_summary','observed_events':q[0]['observed_events']}
    for f in ('conditional_height_nll_per_event','xyz_position_nll_per_event','layer_position_nll_per_event','volume_coverage_5pct','volume_coverage_10pct'):
     v=np.array([float(x[f]) for x in q]);z[f]=v.mean();z[f+'_min']=v.min();z[f+'_max']=v.max()
    out.append(z)
 # 逐种子完整配对差值，含覆盖率；H1-H0为高度修正，H2-H1为地层表示额外作用。
 base=[x for x in out if x['summary']=='seed']
 for sp in SPLITS:
  for lev in LEVELS:
   for seed in ('42','43','44'):
    for a,b in (('H1','H0'),('H2','H0'),('H2','H1')):
     x=next(z for z in base if (z['split'],z['level'],z['method'],z['seed'])==(sp,lev,a,seed));y=next(z for z in base if (z['split'],z['level'],z['method'],z['seed'])==(sp,lev,b,seed));r={'split':sp,'level':lev,'method':f'{a}-{b}','seed':seed,'summary':'paired_difference','observed_events':x['observed_events']}
     for f in ('conditional_height_nll_per_event','xyz_position_nll_per_event','layer_position_nll_per_event','volume_coverage_5pct','volume_coverage_10pct'):r[f]=float(x[f])-float(y[f])
     out.append(r)
 return out

def events_for_cases():
 out=[]
 for r in read_csv(ROOT/'data/source/events_local.csv'):
  date=r['timestamp'][:10]
  if date in ('2023-04-15','2023-04-20') and r['energy_band'] in ('3','4') and r['in_study_domain']=='True':out.append({'date':date,'level':'C' if r['energy_band']=='3' else 'D','x_m':float(r['local_x_m']),'y_m':float(r['local_y_m']),'z_m':float(r['z_m']),'source_row':r['source_row']})
 return out
def case_fields(date,projection):
 h=json.loads((HC/'cache/evaluation_seed42_evaluation.json').read_text(encoding='utf8'));k=json.loads((MR/'cache/KDE_seedbaseline_evaluation.json').read_text(encoding='utf8'));out={}
 z=k['cases'][date];mu=np.asarray(next(r for r in read_csv(MR/'daily_predictions.csv') if r['date']==date and r['split']=='evaluation' and r['space_method']=='KDE' and r['rate_method']=='T1' and r['level']=='C+D')['predicted_mu'],float)
 # KDE缓存C/D均为概率投影；T1 C/D总量从同表分别读取。
 mus={g:float(next(r for r in read_csv(MR/'daily_predictions.csv') if r['date']==date and r['split']=='evaluation' and r['space_method']=='KDE' and r['rate_method']=='T1' and r['level']==g)['predicted_mu']) for g in ('C','D')}
 out['KDE+T1']=mus['C']*np.asarray(z['C'][projection])+mus['D']*np.asarray(z['D'][projection])
 for m in ('H0','H1','H2'):
  z=h['cases'][f'{date}|{m}'];mu=np.asarray(z['mu']);out[m]=mu[2]*np.asarray(z[f'C_{projection.lower()}'])+mu[3]*np.asarray(z[f'D_{projection.lower()}'])
 return out

def figures(rows,red,layers):
 FIG.mkdir(parents=True,exist_ok=True)
 for p in FIG.glob('layer_counts_*.*'):p.unlink()
 plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
 source=[];x=np.arange(15);labels=[f"{z['layer']}\n{z['lithology']}" for z in layers]
 fig,axs=plt.subplots(2,1,figsize=(15.8/2.54,10.5/2.54),sharex=True,layout='constrained')
 for ax,sp in zip(axs,SPLITS):
  base=[z for z in rows if z['split']==sp and z['level']=='C+D'];obs=[next(q for q in base if q['layer']==L['layer'])['observed'] for L in layers];ax.plot(x,obs,'ko-',label='实际')
  for m,c in [('H0','#777777'),('H1','#1f77b4'),('H2','#d62728')]:
   means=[];lo=[];hi=[]
   for L in layers:
    v=[q['predicted'] for q in base if q['method']==m and q['layer']==L['layer']];means.append(np.mean(v));lo.append(np.mean(v)-min(v));hi.append(max(v)-np.mean(v))
   ax.errorbar(x,means,yerr=[lo,hi],marker='o',capsize=2,label=m,color=c)
  kde=[next(q for q in base if q['method']=='KDE+T1' and q['layer']==L['layer'])['predicted'] for L in layers];ax.plot(x,kde,'s--',label='KDE+T1');ax.set_ylabel('C+D次数');ax.set_title(('验证期' if sp=='validation' else '后期')+'（三种子范围非置信区间）');ax.legend(ncol=5,fontsize=7);source += [{'figure':'layer_counts_CplusD','split':sp,'layer':layers[i]['layer'],'observed':obs[i],'KDE+T1':kde[i]} for i in range(15)]
 axs[-1].set_xticks(x,labels,rotation=45,ha='right',fontsize=6);save(fig,FIG/'layer_counts_CplusD')
 fig,axs=plt.subplots(2,1,figsize=(15.8/2.54,10/2.54),sharex=True,layout='constrained')
 for ax,(sp,title) in zip(axs,[('validation','验证期'),('evaluation','后期')]):
  for comp,c in [('H1-H0','#1f77b4'),('H2-H1','#d62728')]:
   v=[np.mean([float(q['delta_predicted']) for q in red if (q['split'],q['level'],q['comparison'],q['layer'])==(sp,'C+D',comp,L['layer'])]) for L in layers];ax.plot(x,v,'o-',label=comp,color=c);source += [{'figure':'layer_redistribution','split':sp,'comparison':comp,'layer':layers[i]['layer'],'delta_predicted':v[i]} for i in range(15)]
  ax.axhline(0,color='k',lw=.8);ax.set_ylabel('预计次数变化');ax.set_title(title);ax.legend()
 axs[-1].set_xticks(x,labels,rotation=45,ha='right',fontsize=6);save(fig,FIG/'layer_redistribution')
 ev=events_for_cases();dom=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));z_edges=np.linspace(dom['z_min_m'],dom['z_max_m'],76)
 for date in ('2023-04-15','2023-04-20'):
  for proj in ('XZ','YZ'):
   fields=case_fields(date,proj);vmax=max(v.max() for v in fields.values());fig,axs=plt.subplots(2,2,figsize=(15.8/2.54,10/2.54),sharex=True,sharey=True,layout='constrained');axis='x_m' if proj=='XZ' else 'y_m';extent=[dom['x_min_m'],dom['x_max_m'],dom['z_min_m'],dom['z_max_m']] if proj=='XZ' else [dom['y_min_m'],dom['y_max_m'],dom['z_min_m'],dom['z_max_m']]
   pixels=[]
   for ax,m in zip(axs.flat,('KDE+T1','H0','H1','H2')):
    im=ax.imshow(fields[m],origin='lower',aspect='auto',extent=extent,vmin=0,vmax=vmax,cmap='viridis');q=[e for e in ev if e['date']==date]
    for g,mark,col in [('C','o','white'),('D','^','red')]:
     z=[e for e in q if e['level']==g];ax.scatter([e[axis] for e in z],[e['z_m'] for e in z],s=18,marker=mark,facecolors='none',edgecolors=col,label=g)
    for L in layers[:-1]:ax.axhline(L['bottom_z_m'],color='white',lw=.35,alpha=.7)
    ax.set_title(f'{m}｜期望 {fields[m].sum():.3f} 次');ax.set_xlabel(('X' if proj=='XZ' else 'Y')+' (m)');ax.set_ylabel('Z (m)');ax.legend(fontsize=6,loc='lower left')
    for iz,row in enumerate(fields[m]):
     for ia,value in enumerate(row):pixels.append({'date':date,'projection':proj,'method':m,'z_index':iz,'axis_index':ia,'expected_count':value})
   fig.colorbar(im,ax=axs,label='C+D投影期望次数（预测期1日）');fig.suptitle(f'{date} {proj}投影，非切片；170孔水平延伸假设');save(fig,FIG/f'case_{date}_{proj}')
   for m,a in fields.items():source.append({'figure':f'case_{date}_{proj}','date':date,'projection':proj,'method':m,'field_sum':a.sum(),'field_max':a.max()})
   write_csv(FIG/f'plot_source_case_{date}_{proj}.csv',pixels)
 write_csv(FIG/'plot_source_summary.csv',source)
def save(fig,path):fig.savefig(path.with_suffix('.png'),dpi=600,transparent=False);fig.savefig(path.with_suffix('.pdf'),transparent=False);plt.close(fig)

def text_outputs(rows,focus,red):
 def mean(sp,lev,m,f):return np.mean([float(x[f]) for x in focus if (x['split'],x['level'],x['method'],x['focus'])==(sp,lev,m,'L14-L20')])
 lines=['# 条件高度修正的分层解释','', '> 纯后处理；未训练、未重新选轮、未加载checkpoint推理。范围为三个种子范围，不是置信区间。','','## 口径','- T1总量固定，层段变化仅表示概率质量重分配。','- 170孔层界按水平延伸情景标注，不代表已观测三维地质真值。','- 条件历史评价且后期已查看，不是独立盲测；Z绝对基准、定位精度与监测完整性继续pending。','', '## 深部L14—L20（C+D，三种子均值）']
 for sp in SPLITS:
  for m in ('H0','H1','H2'):lines.append(f"- {sp} {m}: 预计 {mean(sp,'C+D',m,'predicted'):.3f}，偏差 {mean(sp,'C+D',m,'bias_predicted_minus_observed'):.3f}")
 lines+=['','## 五个分层问题的回答','1. **深部高估只在后期明显减轻，验证期没有。** 后期C+D的L14—L20由H0的25.971次降至H1的14.715次（减少11.256次，偏差由+24.971降至+13.715）；L18由7.182降至5.133（减少2.050次，偏差由+6.182降至+4.133）。验证期L14—L20反由22.071升至23.438，L18由6.090升至7.559，高估加重。','2. **后期减少量主要来自L20、L06、L18和L19。** H1-H0三种子均值分别约-8.751、-2.307、-2.050和-0.498次；主要增加到L08（+3.317）、L13（+2.908）、L09（+2.617）、L10（+2.478）和L11（+0.896）。','3. **后期总体更吻合，但并非所有获得概率的层都更吻合。** 概率从几乎无后期真实事件的深部层转向事件更集中的中上部，整体层位NLL随之改善；逐层仍存在过度转移，不能表述为每层都改善。','4. **存在此消彼长。** 后期深部偏差缩小，但某些中上层预计次数增加并可能扩大局部偏差；验证期深部高估本身还被加重。','5. **H2相对H1不跨种子、时期一致。** 例如后期C+D L14—L20的H2-H1逐种子为-0.883、+0.757、+0.512次，验证期为-1.481、-1.077、+0.975次；方向不一致，因此只能报告平均层位/高度指标上的额外作用，不能声称稳定的逐层地层收益。','','详细逐层、焦点层、重分配、统一指标和案例图见同目录CSV与paper_figures。D级小样本的不利结果完整保留；覆盖率是预算区域事件覆盖率，不是逐体素预测准确率。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
 (OUT/'论文结果与讨论_待整合.md').write_text('\n'.join(lines+['','## 讨论边界','H1-H0表示高度修正相对原模型的作用；H2-H1才是实际地层表示相对规则分区的额外作用。H2收益不能全部归因于地质或岩体力学，也不能声称本轮改变了KDE跨层扩散。']),encoding='utf8')

def main():
 before=protected();layers=load_layers();rows,obs=layer_tables(layers);focus,red=summaries(rows,layers);comp=comparison();OUT.mkdir(parents=True,exist_ok=True);write_csv(OUT/'layer_summary.csv',layer_summary_with_ranges(rows));write_csv(OUT/'focus_layers.csv',focus);write_csv(OUT/'layer_redistribution.csv',red);write_csv(OUT/'main_comparison.csv',comp);figures(rows,red,layers);text_outputs(rows,focus,red)
 # 有限核验：方法/种子真实参照一致；每个重分配组合15层次数与占比守恒。
 max_count=max(abs(sum(float(x['delta_predicted']) for x in red if (x['split'],x['level'],x['comparison'],x['seed'])==k)) for k in {(x['split'],x['level'],x['comparison'],x['seed']) for x in red});max_share=max(abs(sum(float(x['delta_predicted_share']) for x in red if (x['split'],x['level'],x['comparison'],x['seed'])==k)) for k in {(x['split'],x['level'],x['comparison'],x['seed']) for x in red})
 assert max_count<1e-8 and max_share<1e-10 and protected()==before
 audit={'source_protected':True,'observed_reference_unique':True,'max_layer_count_redistribution_residual':max_count,'max_layer_share_redistribution_residual':max_share,'figures':6,'no_checkpoint_or_gpu':True};(OUT/'limited_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8')
 manifest=[]
 for p in sorted(FIG.iterdir()):
  if p.name=='figure_manifest.csv':continue
  manifest.append({'file':p.name,'sha256':sha(p),'static':True,'dpi':600 if p.suffix=='.png' else 'NA','opaque':True})
 write_csv(FIG/'figure_manifest.csv',manifest);(FIG/'captions_中文.md').write_text('层段范围为三个种子范围而非置信区间。案例为期望次数投影、非切片；细线为170孔层界水平延伸参照，不表示已观测三维地质真值。\n',encoding='utf8')
 # manifest/captions写入后重建独立清单。
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()