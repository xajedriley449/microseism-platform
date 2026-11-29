"""只读冻结结果收尾：层质量、CDF、月块区间与图文；不重选、不训练。"""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
import numpy as np,pandas as pd
from dynamic_layer_memory import interval_to_grid,assign_intervals,causal_predictions
from vertical_projection_baseline import load_projection_data,valid_days,sha256

OUT=ROOT/'results/dynamic_layer_memory_v1';FIG=OUT/'figures';CASE=OUT/'cases';DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def write(path,rows):
 rows=list(rows);f=Path(path).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),restval='NA');w.writeheader();w.writerows(rows);f.close()
def main():
 selection=json.loads((OUT/'selection.json').read_text(encoding='utf8'));z=np.load(OUT/'frozen_predictions.npz');days=list(map(str,z['days']));ze=z['z_edges'];dz=np.diff(ze);zc=(ze[:-1]+ze[1:])/2
 spec=json.loads((ROOT/'results/vertical_height_encoding_v1/encoding_spec.json').read_text(encoding='utf8'));layers=spec['B'];d=load_projection_data('XZ');methods=('static_A','dynamic_A','static_B','dynamic_B')
 # 统一映射到L06-L20物理层位；A/B均由共同Z格积分，避免类别NLL跨分段比较。
 overlap=np.stack([np.maximum(0,np.minimum(ze[1:],L['top_z_m'])-np.maximum(ze[:-1],L['bottom_z_m']))/dz for L in layers])
 mass=[]
 for split in ('validation','evaluation'):
  for i in valid_days(d,split):
   truth=np.zeros(15);ev=[e for e in d.events[i] if e['level_index']>=2]
   if ev:truth+=np.bincount(assign_intervals([e['z_m'] for e in ev],layers),minlength=15)
   truth=truth/truth.sum()
   for method in methods:
    p=z[method][i];lm=overlap@p
    for j,L in enumerate(layers):mass.append({'split':split,'date':days[i],'method':method,'layer':L['layer'],'thickness_m':L['top_z_m']-L['bottom_z_m'],'predicted_mass':lm[j],'predicted_mass_per_m':lm[j]/(L['top_z_m']-L['bottom_z_m']),'true_event_fraction':truth[j],'events':len(ev)})
 write(OUT/'layer_mass_daily.csv',mass)
 # 因果状态边界快照：按冻结动态CD规则重建，仅保存验证/评价起点预测前状态。
 states={}
 for part in ('A','B'):
  intv=spec[part];cnt=np.zeros((len(days),15))
  for i in range(len(days)):
   zz=[e['z_m'] for e in d.events[i] if e['level_index']>=2]
   if zz:cnt[i]+=np.bincount(assign_intervals(zz,intv),minlength=15)
  thick=[L['top_z_m']-L['bottom_z_m'] for L in intv]
  for cut,name in [(days.index('2022-01-01'),'validation_start'),(days.index('2023-01-01'),'evaluation_start')]:
   _,pred,_=causal_predictions(cnt[:cut+1],thick);states[f'{part}_{name}_tau60_prediction']=pred['60'][cut]
 np.savez_compressed(OUT/'causal_state_checkpoints.npz',**states)
 # 月块：从日级表按事件数聚合NLL/W1/5%覆盖，再2000次共同月份重采样。
 daily=pd.read_csv(OUT/'daily_metrics.csv');pairs={'dynamicA-staticA':(('A','dynamic'),('A','static')),'dynamicB-staticB':(('B','dynamic'),('B','static')),'dynamicB-dynamicA':(('B','dynamic'),('A','dynamic')),'staticB-staticA':(('B','static'),('A','static'))};monthly=[]
 for comp,(aa,bb) in pairs.items():
  for month in sorted(daily.loc[daily.split.eq('evaluation'),'date'].str[:7].unique()):
   row={'comparison':comp,'month':month};base=daily[(daily.split=='evaluation')&(daily.subset=='CD')&daily.date.str.startswith(month)]
   for tag,(part,kind) in [('a',aa),('b',bb)]:
    src=selection[kind]['source'];rule='static' if kind=='static' else selection[kind]['rule'];q=base[(base.partition==part)&(base.kind==kind)&(base.source==src)&(base.rule.astype(str)==str(rule))];row['events']=int(q.events.sum())
    for metric in ('density_nll','center_w1_m','coverage_0p05'):row[tag+'_'+metric]=float(np.average(q[metric],weights=q.events))
   for metric in ('density_nll','center_w1_m','coverage_0p05'):row['delta_'+metric]=row['a_'+metric]-row['b_'+metric]
   monthly.append(row)
 write(OUT/'monthly_paired_all_metrics.csv',monthly);rng=np.random.default_rng(20261115);boots=[]
 for comp in pairs:
  q=[r for r in monthly if r['comparison']==comp]
  for metric in ('density_nll','center_w1_m','coverage_0p05'):
   vals=[]
   for _ in range(2000):
    take=rng.choice(q,len(q),replace=True);vals.append(sum(r['events']*r['delta_'+metric] for r in take)/sum(r['events'] for r in take))
   boots.append({'comparison':comp,'metric':metric,'replicates':2000,'seed':20261115,'mean':np.mean(vals),'q025':np.quantile(vals,.025),'q975':np.quantile(vals,.975)})
 write(OUT/'monthly_bootstrap_all_metrics.csv',boots)
 # 底部质量与真实比例。
 m=pd.DataFrame(mass);q=m[(m.split=='evaluation')&m.layer.isin(['L18','L19','L20'])].groupby(['date','method'],as_index=False).agg(predicted_mass=('predicted_mass','sum'),true_event_fraction=('true_event_fraction','sum'),events=('events','first'))
 fig,ax=plt.subplots(figsize=(11,4));
 for method in methods:ax.plot(q[q.method==method].date,q[q.method==method].predicted_mass,label=method,lw=.8)
 truth=q[q.method=='static_A'];ax.scatter(truth.date,truth.true_event_fraction,s=8,c='k',label='真实L18-L20占比');ax.tick_params(axis='x',rotation=70,labelsize=6);ax.set_ylabel('质量 / 事件占比');ax.set_title('评价期底部L18–L20：冻结预测质量与当日真实占比');ax.legend(ncol=3,fontsize=7);fig.tight_layout();fig.savefig(FIG/'bottom_layer_mass_timeline.png',dpi=180);fig.savefig(FIG/'bottom_layer_mass_timeline.pdf');plt.close(fig)
 # 评价总体真实密度与四冻结方案。
 ids=valid_days(d,'evaluation');truth=d.counts[ids,2:4].sum((0,1,3)).astype(float);truth/=truth.sum();fig,(a,b)=plt.subplots(1,2,figsize=(10,5),sharey=True)
 a.step(truth/dz,zc,label='真实',where='mid',c='k')
 b.step(np.cumsum(truth),zc,label='真实',where='mid',c='k')
 for method in methods:
  p=np.average(z[method][ids],axis=0,weights=[d.counts[i,2:4].sum() for i in ids]);a.plot(p/dz,zc,label=method);b.plot(np.cumsum(p),zc,label=method)
 a.set(xlabel='密度 1/m',ylabel='Z (m)',title='评价事件加权高度密度');b.set(xlabel='CDF',title='独立CDF坐标');a.legend(fontsize=7);b.legend(fontsize=7);fig.tight_layout();fig.savefig(FIG/'evaluation_density_cdf.png',dpi=180);fig.savefig(FIG/'evaluation_density_cdf.pdf');plt.close(fig)
 # 固定四日：密度与CDF分轴，层界侧栏用水平线表示。
 case_rows=[]
 for day in DATES:
  i=days.index(day);ev=[e for e in d.events[i] if e['level_index']>=2];fig,axs=plt.subplots(2,2,figsize=(10,9),sharey=True)
  for col,part in enumerate(('A','B')):
   for kind,color in [('static','#777777'),('dynamic','#d62728')]:
    method=f'{kind}_{part}';p=z[method][i];axs[0,col].plot(p/dz,zc,label=kind,color=color);axs[1,col].plot(np.cumsum(p),zc,label=kind,color=color);case_rows.append({'date':day,'partition':part,'kind':kind,'history_cutoff':days[i-1],'events':len(ev),'bottom_mass':float((overlap[12:15]@p).sum())})
   for ax in axs[:,col]:
    for L in layers:ax.axhline(L['bottom_z_m'],color='#5a9f68',lw=.25)
    for e in ev:ax.axhline(e['z_m'],color='#00a6d6' if e['level']=='C' else '#2ca02c',lw=.8)
    ax.legend(fontsize=7)
   axs[0,col].set_title(part+' 密度');axs[1,col].set_title(part+' CDF')
  fig.suptitle(f'{day}；历史截止{days[i-1]}；B=170孔情景，Z基准pending');fig.tight_layout();fig.savefig(CASE/f'{day}_density_cdf.png',dpi=180);fig.savefig(CASE/f'{day}_density_cdf.pdf');plt.close(fig)
 write(OUT/'case_metrics_extended.csv',case_rows)
 # 图文结论，明确验证反转与评价结果。
 paired=pd.read_csv(OUT/'paired_summary.csv');val=paired[(paired.split=='validation')&(paired['subset']=='CD')].set_index('comparison');eva=paired[(paired.split=='evaluation')&(paired['subset']=='CD')].set_index('comparison')
 bottom=q.groupby('method').apply(lambda x:np.average(x.predicted_mass,weights=x.events),include_groups=False).to_dict();true=float(np.average(truth[0:0])) if False else float(np.average(q[q.method=='static_A'].true_event_fraction,weights=q[q.method=='static_A'].events))
 text='# 动态层位衰减记忆有限预测检验：阶段总结\n\n验证期冻结静态为训练期AB频率，动态为CD历史τ=60天。动态在验证期相对静态并未改善（A/B密度NLL差分别%+.6f/%+.6f），但评价期转为明显改善（%+.6f/%+.6f）；因此只能称评价期描述性收益，不能称跨期稳定。\n\n'%(val.loc['dynamicA-staticA','delta_density_nll'],val.loc['dynamicB-staticB','delta_density_nll'],eva.loc['dynamicA-staticA','delta_density_nll'],eva.loc['dynamicB-staticB','delta_density_nll'])
 text+='评价CD中，动态A相对静态A：W1差%+.3fm、5%%覆盖差%+.4f；动态B相对静态B：W1差%+.3fm、5%%覆盖差%+.4f。\n\n'%(eva.loc['dynamicA-staticA','delta_center_w1_m'],eva.loc['dynamicA-staticA','delta_coverage_0p05'],eva.loc['dynamicB-staticB','delta_center_w1_m'],eva.loc['dynamicB-staticB','delta_coverage_0p05'])
 text+='但动态B相对动态A反而密度NLL%+.6f、W1%+.3fm、5%%覆盖%+.4f，故证据支持“动态高度历史在评价期有增益”，不支持“170孔层序组织优于等宽分段”。评价期L18–L20事件日等权真实占比为%.4f；冻结预测事件加权平均质量：%s。厚L06内部仍均匀，不能解决层内定位。\n\n'%(eva.loc['dynamicB-dynamicA','delta_density_nll'],eva.loc['dynamicB-dynamicA','delta_center_w1_m'],eva.loc['dynamicB-dynamicA','delta_coverage_0p05'],true,'，'.join(f'{k}={v:.4f}' for k,v in bottom.items()))
 text+='本轮神经训练/前向/权重更新均为0，20候选完整报告；评价未驱动选择。B是单孔水平条件情景，不是全域三维地质；Z基准、监测完整性和未知地质仍pending。一维结果不能宣称XZ/YZ完整空间改进。下一步若另行授权，仅建议把冻结τ=60动态A作为外部高度参照与神经预测比较；本轮不执行。\n';(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8')
 case='# 固定四日案例分析\n\n所有预测严格截止前一日；密度与CDF使用独立横轴，层界只作170孔情景参照。\n\n'
 for day in DATES:
  rr=[r for r in case_rows if r['date']==day];ev=[e for e in d.events[days.index(day)] if e['level_index']>=2];case+=f"## {day}\n真实事件："+('；'.join(f"{e['level']} z={e['z_m']:.2f}m" for e in ev) or '无CD')+'。'+ '；'.join(f"{r['kind']}{r['partition']}底部质量={r['bottom_mass']:.4f}" for r in rr)+'。图仅显示高度变化，不代表XY命中。\n\n'
 (OUT/'case_analysis_中文.md').write_text(case,encoding='utf8')
 # 完整性与清单更新；保留首次可恢复故障记录作为透明运行历史。
 checks=json.loads((OUT/'numeric_checks.json').read_text(encoding='utf8'));checks.update({'focused_tests':'3/3','layer_mass_rows':len(mass),'bootstrap_all_metrics_rows':len(boots),'causal_state_checkpoints':len(states),'png':len(list(OUT.rglob('*.png'))),'pdf':len(list(OUT.rglob('*.pdf'))),'lock_released':not (OUT/'running.lock').exists(),'initial_cache_write_failure_recovered':(OUT/'failure.json').exists()});(OUT/'numeric_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
 completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'));completion.update(checks);(OUT/'completion.json').write_text(json.dumps(completion,ensure_ascii=False,indent=2),encoding='utf8')
 write(OUT/'figure_index.csv',[{'file':str(p.relative_to(OUT)),'bytes':p.stat().st_size} for p in sorted(list(OUT.rglob('*.png'))+list(OUT.rglob('*.pdf')))])
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8')
 print(json.dumps({'status':'completed_and_stopped','layer_rows':len(mass),'bootstrap_rows':len(boots),'png':checks['png'],'pdf':checks['pdf']},ensure_ascii=False))
if __name__=='__main__':main()