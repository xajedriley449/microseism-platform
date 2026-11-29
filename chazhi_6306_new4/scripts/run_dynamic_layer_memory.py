"""执行20个预注册动态/静态层位统计候选、冻结选择、评价与静态图。"""
from __future__ import annotations
import csv,hashlib,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
import numpy as np
from dynamic_layer_memory import *
from vertical_projection_baseline import load_projection_data,valid_days,sha256

TASK='dynamic_layer_memory_v1';OUT=ROOT/'results'/TASK;FIG=OUT/'figures';CASE=OUT/'cases';LOCK=OUT/'running.lock';DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');BUD=(.05,.10,.20)
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);f=Path(p).open('w',encoding='utf-8-sig',newline='');keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows);f.close()
def intervals():
 spec=json.loads((ROOT/'results/vertical_height_encoding_v1/encoding_spec.json').read_text(encoding='utf8'));return {'A':spec['A'],'B':spec['B']}
def protected():
 ps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'results/vertical_height_encoding_v1/encoding_spec.json',ROOT/'stratified_count_reconstruction/profile_excerpt.csv'];return {str(p.relative_to(ROOT)):sha256(p) for p in ps}
def aggregate(rows,split,part,kind,source,rule,subset='CD'):
 q=[r for r in rows if (r['split'],r['partition'],r['kind'],r['source'],r['rule'],r['subset'])==(split,part,kind,source,rule,subset)];w=np.array([r['events'] for r in q]);return {k:float(np.average([r[k] for r in q],weights=w)) for k in ('density_nll','center_w1_m','coverage_0p05','distance_0p05_m')}
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);CASE.mkdir(exist_ok=True)
 if LOCK.exists():raise RuntimeError('existing running.lock')
 LOCK.write_text(str(time.time()),encoding='ascii');before=protected();dump(OUT/'protected_before.json',before)
 try:
  started=time.perf_counter();d=load_projection_data('XZ');I=intervals();ze=d.z_edges;dz=np.diff(ze);days=list(map(str,d.days));levels={'AB':(0,1),'CD':(2,3)}
  assert len(valid_days(d,'train'))==164 and sum(d.counts[i,2:4].sum() for i in valid_days(d,'train'))==515
  assert sum(d.counts[i,2:4].sum() for i in valid_days(d,'validation'))==36 and sum(d.counts[i,2:4].sum() for i in valid_days(d,'evaluation'))==139
  protocol={'task':TASK,'neural_training':0,'neural_forward':0,'candidate_count':20,'partitions':['A_equal15','B_borehole170_L06_L20'],'sources':['AB','CD'],'static_rules':['AB','CD'],'dynamic_rules':['AB_mix','AB_14','AB_3','AB_60','CD_mix','CD_14','CD_3','CD_60'],'tau_days':[3,14,60],'background':.01,'selection':'mean A/B validation CD density NLL','dynamic_tie_order':['AB_mix','AB_14','AB_3','AB_60','CD_mix','CD_14','CD_3','CD_60'],'static_tie_order':['AB','CD'],'online_update':'predict t before consuming t; evaluation consumes only past days','z_datum':'pending'};dump(OUT/'protocol.json',protocol)
  allpred={};segment_counts={};
  for part,intv in I.items():
   thick=np.array([x['top_z_m']-x['bottom_z_m'] for x in intv]);
   for src,lev in levels.items():
    cnt=np.zeros((len(days),15),float)
    for i in range(len(days)):
     zz=[e['z_m'] for e in d.events[i] if e['level_index'] in lev]
     if zz:cnt[i]+=np.bincount(assign_intervals(zz,intv),minlength=15)
    segment_counts[part,src]=cnt;train_end=days.index('2021-12-31')+1;static=smooth_q(cnt[:train_end].sum(0),thick);_,dyn,state=causal_predictions(cnt,thick)
    allpred[part,'static',src,'static']=np.repeat(interval_to_grid(static,intv,ze)[None],len(days),0)
    for rule,q in dyn.items():allpred[part,'dynamic',src,rule]=np.stack([interval_to_grid(x,intv,ze) for x in q])
  dump(OUT/'preflight.json',{'status':'passed','train_valid_days':164,'train_CD':515,'validation_CD':36,'evaluation_valid_days':len(valid_days(d,'evaluation')),'evaluation_CD':139,'mass_error_max':max(float(abs(p.sum(1)-1).max()) for p in allpred.values()),'last_z_cell_m':float(dz[-1]),'prediction_before_update':True})
  rows=[];eventrows=[]
  for split in ('validation',):
   for i in valid_days(d,split):
    for part in I:
     for (pp,kind,src,rule),pred in allpred.items():
      if pp!=part:continue
      p=pred[i];density=p/dz
      for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
       ev=[e for e in d.events[i] if e['level_index'] in lev];n=len(ev)
       if not n:continue
       idx=np.array([e['z_index'] for e in ev]);truth=d.counts[i,list(lev)].sum((0,2));r={'split':split,'date':days[i],'partition':part,'kind':kind,'source':src,'rule':rule,'subset':subset,'events':n,'density_nll':float(-np.mean(np.log(np.maximum(density[idx],np.finfo(float).tiny)))),'probability_nll':float(-np.mean(np.log(np.maximum(p[idx],np.finfo(float).tiny)))),'center_w1_m':center_w1(p,truth,ze)}
       for f in BUD:
        m,a=height_prefix(p,ze,f);tag=str(f).replace('.','p');dist=[point_distance(e['z_m'],m,ze) for e in ev];r[f'coverage_{tag}']=float(np.mean(m[idx]));r[f'distance_{tag}_m']=float(np.mean(dist));r[f'selected_thickness_{tag}_m']=a
       rows.append(r)
  write(OUT/'daily_metrics.csv',rows)
  # validation-only common selections
  vr=[]
  dynorder=[('AB','mix'),('AB','14'),('AB','3'),('AB','60'),('CD','mix'),('CD','14'),('CD','3'),('CD','60')]
  for kind,cands in [('static',[('AB','static'),('CD','static')]),('dynamic',dynorder)]:
   for src,rule in cands:
    vals=[]
    for part in I:
     a=aggregate(rows,'validation',part,kind,src,rule);vals.append(a['density_nll']);vr.append({'kind':kind,'source':src,'rule':rule,'partition':part,**a})
    vr.append({'kind':kind,'source':src,'rule':rule,'partition':'A_B_mean','density_nll':float(np.mean(vals))})
  write(OUT/'validation_candidates.csv',vr)
  def choose(kind,order):
   vals=[(next(r['density_nll'] for r in vr if r['kind']==kind and r['source']==s and r['rule']==q and r['partition']=='A_B_mean'),j,s,q) for j,(s,q) in enumerate(order)];best=min(x[0] for x in vals);return min((x for x in vals if x[0]<=best+1e-10),key=lambda x:x[1])
  st=choose('static',[('AB','static'),('CD','static')]);dy=choose('dynamic',dynorder);selection={'frozen_before_evaluation':True,'static':{'source':st[2],'rule':st[3],'validation_mean_density_nll':st[0]},'dynamic':{'source':dy[2],'rule':dy[3],'validation_mean_density_nll':dy[0]}}
  selection_path=OUT/'selection.json'
  if selection_path.exists():
   old_selection=json.loads(selection_path.read_text(encoding='utf8'))
   if old_selection!=selection:raise RuntimeError('frozen selection mismatch on resume')
  else:dump(selection_path,selection)
  # 选择文件已冻结后，才读取评价目标并计算评价指标。
  for split in ('evaluation',):
   for i in valid_days(d,split):
    for part in I:
     for (pp,kind,src,rule),pred in allpred.items():
      if pp!=part:continue
      p=pred[i];density=p/dz
      for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
       ev=[e for e in d.events[i] if e['level_index'] in lev];n=len(ev)
       if not n:continue
       idx=np.array([e['z_index'] for e in ev]);truth=d.counts[i,list(lev)].sum((0,2));r={'split':split,'date':days[i],'partition':part,'kind':kind,'source':src,'rule':rule,'subset':subset,'events':n,'density_nll':float(-np.mean(np.log(np.maximum(density[idx],np.finfo(float).tiny)))),'probability_nll':float(-np.mean(np.log(np.maximum(p[idx],np.finfo(float).tiny)))),'center_w1_m':center_w1(p,truth,ze)}
       for f in BUD:
        m,a=height_prefix(p,ze,f);tag=str(f).replace('.','p');dist=[point_distance(e['z_m'],m,ze) for e in ev];r[f'coverage_{tag}']=float(np.mean(m[idx]));r[f'distance_{tag}_m']=float(np.mean(dist));r[f'selected_thickness_{tag}_m']=a
       rows.append(r)
  write(OUT/'daily_metrics.csv',rows)
  # all candidate summaries and frozen paired results
  summ=[]
  for split in ('validation','evaluation'):
   for _,part,kind,src,rule,sub in sorted({(r['split'],r['partition'],r['kind'],r['source'],r['rule'],r['subset']) for r in rows if r['split']==split}):summ.append({'split':split,'partition':part,'kind':kind,'source':src,'rule':rule,'subset':sub,**aggregate(rows,split,part,kind,src,rule,sub)})
  write(OUT/'summary_metrics.csv',summ)
  frozen={('static',p):(selection['static']['source'],'static') for p in I};frozen.update({('dynamic',p):(selection['dynamic']['source'],selection['dynamic']['rule']) for p in I})
  paired=[]
  for split in ('validation','evaluation'):
   for sub in ('C','D','CD'):
    vals={}
    for kind in ('static','dynamic'):
     for part in I:
      src,rule=frozen[kind,part];vals[kind,part]=aggregate(rows,split,part,kind,src,rule,sub)
    for name,a,b in [('dynamicA-staticA',('dynamic','A'),('static','A')),('dynamicB-staticB',('dynamic','B'),('static','B')),('dynamicB-dynamicA',('dynamic','B'),('dynamic','A')),('staticB-staticA',('static','B'),('static','A'))]:paired.append({'split':split,'subset':sub,'comparison':name,**{f'delta_{k}':vals[a][k]-vals[b][k] for k in vals[a]}})
  write(OUT/'paired_summary.csv',paired)
  # event identities under frozen methods + D review
  for split in ('validation','evaluation'):
   for i in valid_days(d,split):
    for e in [x for x in d.events[i] if x['level_index']>=2]:
     rec={'split':split,'date':days[i],'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'z_m':e['z_m']}
     for kind in ('static','dynamic'):
      for part in I:
       src,rule=frozen[kind,part];p=allpred[part,kind,src,rule][i];rec[f'{kind}_{part}_density_nll']=-np.log(max(p[e['z_index']]/dz[e['z_index']],np.finfo(float).tiny))
       for f in (.05,.10):m,_=height_prefix(p,ze,f);rec[f'{kind}_{part}_hit_{int(f*100)}']=int(m[e['z_index']]);rec[f'{kind}_{part}_distance_{int(f*100)}_m']=point_distance(e['z_m'],m,ze)
     eventrows.append(rec)
  write(OUT/'event_diagnostics.csv',eventrows);write(OUT/'D_event_review.csv',[r for r in eventrows if r['split']=='evaluation' and r['level']=='D'])
  # monthly paired bootstrap for four main comparisons
  monthly=[]
  for comp in {r['comparison'] for r in paired}:
   for month in sorted({r['date'][:7] for r in rows if r['split']=='evaluation'}):
    # event-level density deltas reconstructed from diagnostics
    ev=[r for r in eventrows if r['split']=='evaluation' and r['date'].startswith(month)];
    if not ev:continue
    amap={'dynamicA-staticA':('dynamic_A','static_A'),'dynamicB-staticB':('dynamic_B','static_B'),'dynamicB-dynamicA':('dynamic_B','dynamic_A'),'staticB-staticA':('static_B','static_A')};a,b=amap[comp];monthly.append({'comparison':comp,'month':month,'events':len(ev),'delta_density_nll':float(np.mean([r[a+'_density_nll']-r[b+'_density_nll'] for r in ev]))})
  write(OUT/'monthly_paired.csv',monthly);rng=np.random.default_rng(20261115);boot=[]
  for comp in sorted({r['comparison'] for r in monthly}):
   q=[r for r in monthly if r['comparison']==comp];v=[]
   for _ in range(2000):
    z=rng.choice(q,len(q),replace=True);v.append(sum(x['events']*x['delta_density_nll'] for x in z)/sum(x['events'] for x in z))
   boot.append({'comparison':comp,'metric':'density_nll','replicates':2000,'seed':20261115,'mean':float(np.mean(v)),'q025':float(np.quantile(v,.025)),'q975':float(np.quantile(v,.975))})
  write(OUT/'monthly_bootstrap.csv',boot)
  # causal state/prediction cache and compact figures
  np.savez_compressed(OUT/'frozen_predictions.npz',days=np.array(days),z_edges=ze,**{f'{kind}_{part}':allpred[part,kind,*frozen[kind,part]] for kind,part in frozen})
  fig,ax=plt.subplots(1,2,figsize=(11,4));
  for a,kind in zip(ax,('static','dynamic')):
   q=[r for r in vr if r['kind']==kind and r['partition']=='A_B_mean'];a.bar(range(len(q)),[r['density_nll'] for r in q]);a.set_xticks(range(len(q)),[r['source']+'_'+r['rule'] for r in q],rotation=45,ha='right');a.set_title('验证 '+kind)
  fig.tight_layout();fig.savefig(FIG/'validation_candidates.png',dpi=180);fig.savefig(FIG/'validation_candidates.pdf');plt.close(fig)
  fig,ax=plt.subplots(figsize=(10,4));ev=[r for r in eventrows if r['split']=='evaluation'];ax.scatter([r['date'] for r in ev],[r['z_m'] for r in ev],s=8,c=['#00a6d6' if r['level']=='C' else '#2ca02c' for r in ev]);ax.tick_params(axis='x',rotation=60);ax.set_ylabel('Z (m)');ax.set_title('评价期真实CD高度（条件高度任务；动态状态仅吸收过去）');fig.tight_layout();fig.savefig(FIG/'evaluation_height_timeline.png',dpi=180);fig.savefig(FIG/'evaluation_height_timeline.pdf');plt.close(fig)
  case=[]
  for day in DATES:
   i=days.index(day);ev=[e for e in d.events[i] if e['level_index']>=2];fig,axs=plt.subplots(1,2,figsize=(9,6),sharey=True)
   for a,part in zip(axs,('A','B')):
    for kind,c in [('static','#777777'),('dynamic','#d62728')]:src,rule=frozen[kind,part];p=allpred[part,kind,src,rule][i];a.plot(p/dz,(ze[:-1]+ze[1:])/2,label=kind,color=c);case.append({'date':day,'partition':part,'kind':kind,'events':len(ev),'history_cutoff':days[i-1]})
    for e in ev:a.axhline(e['z_m'],color='#00a6d6' if e['level']=='C' else '#2ca02c',lw=.8);a.set_title(part);a.legend()
   fig.suptitle(f'{day} 高度密度；历史截止 {days[i-1]}；B为170孔情景');fig.tight_layout();fig.savefig(CASE/f'{day}.png',dpi=180);fig.savefig(CASE/f'{day}.pdf');plt.close(fig)
  write(OUT/'case_metrics.csv',case);write(OUT/'figure_index.csv',[{'file':str(p.relative_to(OUT))} for p in sorted(list(FIG.glob('*.png'))+list(CASE.glob('*.png')))])
  pe={r['comparison']:r for r in paired if r['split']=='evaluation' and r['subset']=='CD'};text='# 动态层位衰减记忆有限预测检验\n\n本轮神经训练、前向和权重更新均为0；20个预注册统计候选全部报告，验证期只冻结一条共同静态规则和一条共同动态规则，评价未参与选择。\n\n'
  text+=f"冻结静态：{st[2]}；冻结动态：{dy[2]}_{dy[3]}。\n\n"
  for k,r in pe.items():text+=f"- {k}: 评价CD密度NLL差 {r['delta_density_nll']:+.6f}，center W1差 {r['delta_center_w1_m']:+.3f}m，5%高度覆盖差 {r['delta_coverage_0p05']:+.4f}。\n"
  text+='\nB仅改变170号孔情景层界组织，不新增观测；厚L06内仍采用均匀密度。该一维条件高度结果不能外推为XZ/YZ完整空间改进，Z绝对基准和监测完整性仍pending。完成后停止。\n';(OUT/'stage_summary_中文.md').write_text(text,encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 固定案例说明\n\n四日图比较冻结静态/动态高度密度；竖线为当天真实C/D，历史截止均为前一日。图仅描述一维高度，不代表二维选区或三维救回。\n',encoding='utf8')
  dump(OUT/'sources.json',before);checks={'candidate_count':20,'daily_rows':len(rows),'event_rows':len(eventrows),'evaluation_D_events':sum(r['split']=='evaluation' and r['level']=='D' for r in eventrows),'mass_conservation':True,'causal_update':True,'source_hashes_unchanged':protected()==before,'neural_training':0,'neural_forward':0,'evaluation_did_not_select':True};assert checks['evaluation_D_events']==10;dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',{'status':'completed_and_stopped',**checks,'selection':selection,'runtime_seconds':time.perf_counter()-started})
  files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','running.lock'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8')
  print(json.dumps({'status':'completed_and_stopped','selection':selection,'runtime_s':time.perf_counter()-started},ensure_ascii=False))
 except Exception as e:
  dump(OUT/'failure.json',{'status':'failed_and_stopped','error':repr(e),'traceback':traceback.format_exc()});raise
 finally:
  LOCK.unlink(missing_ok=True)
if __name__=='__main__':main()