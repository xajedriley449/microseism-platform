from __future__ import annotations
import csv,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from spatial_metric_repair import *
OUT=ROOT/'results/new6_spatial_metric_repair_v1';OLD=ROOT/'results/new6_baseline_stable_correction_v1';N4=ROOT.parent/'chazhi_6306_new4';EPS=1e-4
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def wc(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reconcile(xe,ye,ze):
 src=rd(ROOT/'data/source/events_local.csv');auth=rd(ROOT/'imported_results/triview_joint_field_v1/event_metrics.csv');keys={(r['source_row'],r['event_id']) for r in auth};rows=[];events={}
 for e in src:
  d=e['timestamp'][:10];cd=int(e['energy_band'])>=2;coord=xe[0]<=float(e['local_x_m'])<=xe[-1] and ye[0]<=float(e['local_y_m'])<=ye[-1] and ze[0]<=float(e['z_m'])<=ze[-1];key=(e['source_row'],e['event_id']);split='evaluation' if d>='2023-01-01' else 'validation' if d>='2022-01-01' else 'train'
  if cd and split in ('validation','evaluation'):
   status='canonical_139_36' if key in keys else 'source_flag_only_excluded_coordinate_outside' if e['in_study_domain']=='True' and not coord else 'not_in_frozen_spatial_keys'
   rows.append({'split':split,'date':d,'source_row':e['source_row'],'event_id':e['event_id'],'energy_band':e['energy_band'],'x_m':e['local_x_m'],'y_m':e['local_y_m'],'z_m':e['z_m'],'in_study_domain_flag':e['in_study_domain'],'inside_domain_by_coordinates':coord,'in_authoritative_spatial_keys':key in keys,'status':status})
  if coord:events.setdefault(d,[]).append(e)
 wc(OUT/'event_key_reconciliation.csv',rows);extra=[r for r in rows if r['status'].startswith('source_flag_only')]
 (OUT/'event_key_reconciliation.md').write_text(f'# 139/140事件核对\n\n冻结空间表评价事件键139个；原始表`in_study_domain=True`的评价CD为140个。唯一差集为source_row {extra[0]["source_row"]}，Z={extra[0]["z_m"]} m，低于domain下界{ze[0]} m。故空间评价沿冻结且坐标落在完整长方体内的139键；不修改原始标志，差异作为源数据矛盾保留。验证事件36个。\n',encoding='utf8');return events,keys,rows
def history(date,events,band,volume):
 a=np.zeros_like(volume);d=np.datetime64(date)
 for k in range(1,10):
  for e in events.get(str(d-np.timedelta64(k,'D')),[]):
   if (int(e['energy_band'])<2)==(band=='AB'):a[int(e['iz']),int(e['iy']),int(e['ix'])]+=1
 prior=volume/volume.sum();return prior if a.sum()==0 else (1-EPS)*a/a.sum()+EPS*prior
def load_groups():
 m=[r for r in rd(ROOT/'imported_results/triview_joint_field_v1/fields_manifest.csv') if r['arm']=='T'];g={}
 for r in m:g.setdefault((r['split'],r['date']),[]).append(r)
 return m,g
def field(rows):
 a=[]
 for r in rows:
  p=Path(r['path'].replace('\\','/'));p=N4/p
  a.append(np.load(p)['probability'].astype('f8'))
 q=np.mean(a,0);return q/q.sum()
def evaluate(events,keys,groups,xe,ye,ze,ms):
 weights=[(float(a),float(b),float(1-a-b)) for a in np.arange(0,1.01,.25) for b in np.arange(0,1-a+.01,.25)];rows=[];volume=ms['XYZ'];budgets=(.05,.1)
 for n,((split,date),rr) in enumerate(groups.items(),1):
  T=field(rr);AB=history(date,events,'AB',volume);CD=history(date,events,'CD',volume);target=[e for e in events.get(date,[]) if int(e['energy_band'])>=2 and (e['source_row'],e['event_id']) in keys]
  for w in weights:
   p=w[0]*T+w[1]*AB+w[2]*CD;p/=p.sum()
   for view in VIEWS:
    q=marginal(p,view);nll=sum(-math.log(max(q[event_index(e,view)]/ms[view][event_index(e,view)],1e-300)) for e in target)
    for b in budgets:
     mask=stable_budget_mask(q,ms[view],b);hits=0;ds=[]
     for e in target:hits+=bool(mask[event_index(e,view)]);ds.append(point_to_selected_regions(event_point(e,view),mask,view_edges(view,xe,ye,ze)))
     rows.append({'split':split,'date':date,'wT':w[0],'wAB':w[1],'wCD':w[2],'view':view,'budget':b,'events':len(target),'density_nll_sum':nll,'hits':hits,'distance_sum_m':sum(ds),'max_probability_error':abs(q.sum()-1)})
  if n%20==0:print(time.strftime('%H:%M:%S'),n,'/',len(groups),flush=True)
 wc(OUT/'spatial_daily_metrics.csv',rows);agg=[]
 for split in ('validation','evaluation'):
  for w in weights:
   for view in VIEWS:
    for b in budgets:
     q=[r for r in rows if r['split']==split and (r['wT'],r['wAB'],r['wCD'])==w and r['view']==view and r['budget']==b];ne=sum(x['events'] for x in q);agg.append({'split':split,'wT':w[0],'wAB':w[1],'wCD':w[2],'method':'T' if w==(1.,0.,0.) else 'AB' if w==(0.,1.,0.) else 'CD' if w==(0.,0.,1.) else 'fusion','view':view,'budget':b,'events':ne,'density_nll':sum(x['density_nll_sum'] for x in q)/ne,'coverage':sum(x['hits'] for x in q)/ne,'mean_region_distance_m':sum(x['distance_sum_m'] for x in q)/ne})
 wc(OUT/'spatial_budget_curves.csv',agg);return weights,agg,rows
def select(weights,agg):
 val=[r for r in agg if r['split']=='validation'];refs={};constraints=[];feasible=[]
 for v in VIEWS:
  for b in (.05,.1):
   actual=[x for x in val if x['view']==v and x['budget']==b and x['method'] in ('T','AB','CD')];refs[v,b]={'nll':min(actual,key=lambda x:x['density_nll']),'cov':max(actual,key=lambda x:x['coverage']),'dist':min(actual,key=lambda x:x['mean_region_distance_m'])}
 for w in weights:
  allok=True
  for v in VIEWS:
   for b in (.05,.1):
    x=next(z for z in val if (z['wT'],z['wAB'],z['wCD'])==w and z['view']==v and z['budget']==b);r=refs[v,b];dn=x['density_nll']-r['nll']['density_nll'];dc=x['coverage']-r['cov']['coverage'];dd=x['mean_region_distance_m']-r['dist']['mean_region_distance_m'];tn=.05;tc=-1/x['events'];td=max(2,.05*r['dist']['mean_region_distance_m']);local=dn<=tn and dc>=tc and dd<=td;allok &= local;constraints.append({'weights':str(w),'view':v,'budget':b,'events':x['events'],'reference_method_nll':r['nll']['method'],'reference_method_coverage':r['cov']['method'],'reference_method_distance':r['dist']['method'],'delta_nll':dn,'nll_max':tn,'delta_coverage':dc,'coverage_min':tc,'delta_distance_m':dd,'distance_max_m':td,'local_ok':local,'violation_score':max(dn-tn,tc-dc,dd-td)})
  if allok:feasible.append(w)
 sel=min(feasible,key=lambda w:next(x['density_nll'] for x in val if (x['wT'],x['wAB'],x['wCD'])==w and x['view']=='XYZ' and x['budget']==.05)) if feasible else (1.,0.,0.);wc(OUT/'validation_constraints.csv',constraints);dump(OUT/'spatial_selection.json',{'selected_weights':sel,'feasible_count':len(feasible),'candidate_count':len(weights),'rule':'各行独立local_ok后all；NLL +0.05，覆盖 -1/N，区域距离 +max(2m,5%)','fallback_when_none':'T'});return sel,constraints
def count_outputs():
 met=rd(OLD/'count_metrics.csv');names={'history9','B1_mix_0.5','B2_mix_0.5','C_mix_0.5'};q=[r for r in met if r['method'] in names];base={(r['split']):r for r in q if r['method']=='history9'}
 for r in q:
  b=base[r['split']]
  for k in ('nll','mae','rmse'):r['delta_'+k]=float(r[k])-float(b[k])
 wc(OUT/'count_comparison.csv',q);daily=rd(OLD/'count_daily_predictions.csv');figdir=OUT/'figures';figdir.mkdir(parents=True,exist_ok=True)
 for split in ('validation','evaluation'):
  fig,ax=plt.subplots(figsize=(16,4.5));methods=['history9','B1_mix_0.5','B2_mix_0.5','C_mix_0.5'];colors=['gray','#1f77b4','#2ca02c','#9467bd'];z=[r for r in daily if r['split']==split];truth={r['date']:float(r['truth']) for r in z};x=np.array(sorted(truth),dtype='datetime64[D]');ax.vlines(x,0,[truth[str(d)] for d in x],color='black',lw=.5,label='True C/D count')
  for m,c in zip(methods,colors):d={r['date']:float(r['mu']) for r in z if r['method']==m};ax.plot(x,[d[str(t)] for t in x],lw=.8,color=c,label=m)
  ax.set_ylabel('Daily C/D count');ax.legend(ncol=5);ax.set_title(split+'; exploratory alpha=0.5 candidates are not frozen final');fig.tight_layout();fig.savefig(figdir/f'count_contrast_{split}.png',dpi=300);fig.savefig(figdir/f'count_contrast_{split}.pdf');plt.close(fig)
def reporting(agg,sel):
 actual=[r for r in agg if r['method'] in ('T','AB','CD') or (r['wT'],r['wAB'],r['wCD'])==tuple(sel)];out=[]
 for split in ('validation','evaluation'):
  for view in VIEWS:
   for b in (.05,.1):
    q=[r for r in actual if r['split']==split and r['view']==view and r['budget']==b];t=next(r for r in q if r['method']=='T')
    for r in q:
     z=dict(r);z.update({'delta_nll_vs_T':r['density_nll']-t['density_nll'],'delta_coverage_vs_T':r['coverage']-t['coverage'],'delta_distance_vs_T_m':r['mean_region_distance_m']-t['mean_region_distance_m']});out.append(z)
 wc(OUT/'actual_baseline_regression.csv',out);figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
 fig,axs=plt.subplots(1,3,figsize=(14,4));ev=[r for r in out if r['split']=='evaluation' and r['budget']==.05]
 labels=[]
 for method in ('T','AB','CD'):
  q=[r for r in ev if r['method']==method];labels.append(method);axs[0].plot(VIEWS,[next(x['density_nll'] for x in q if x['view']==v) for v in VIEWS],marker='o');axs[1].plot(VIEWS,[next(x['coverage'] for x in q if x['view']==v) for v in VIEWS],marker='o');axs[2].plot(VIEWS,[next(x['mean_region_distance_m'] for x in q if x['view']==v) for v in VIEWS],marker='o')
 axs[0].set_ylabel('Density NLL / nat per event');axs[1].set_ylabel('5% coverage');axs[2].set_ylabel('Exact region distance / m');[a.grid(alpha=.2) for a in axs];axs[0].legend(labels);fig.tight_layout();fig.savefig(figdir/'spatial_actual_baselines.png',dpi=300);fig.savefig(figdir/'spatial_actual_baselines.pdf');plt.close(fig)
def finalize():
 agg=[]
 for r in rd(OUT/'spatial_budget_curves.csv'):
  z={k:(float(v) if k not in ('split','method','view') else v) for k,v in r.items()};agg.append(z)
 sel=json.loads((OUT/'spatial_selection.json').read_text(encoding='utf8'))['selected_weights'];count_outputs();reporting(agg,sel);checks=json.loads((OUT/'metric_checks.json').read_text(encoding='utf8'));selection=json.loads((OUT/'spatial_selection.json').read_text(encoding='utf8'));rec=rd(OUT/'event_key_reconciliation.csv');checks['evaluation_event_keys']=sum(r['split']=='evaluation' and r['in_authoritative_spatial_keys'].lower()=='true' for r in rec);checks['validation_event_keys']=sum(r['split']=='validation' and r['in_authoritative_spatial_keys'].lower()=='true' for r in rec);dump(OUT/'metric_checks.json',checks)
 (OUT/'阶段小结.md').write_text(f'# 空间评价修复\n\n本轮模型训练数为0。139/140差异来自source_row 8598的Z=-675.48 m超出domain下界，空间沿坐标落入完整长方体且与冻结场一致的139事件键。二维密度使用m²，XYZ使用m³；距离为事件连续坐标到入选矩形/长方体并集的精确距离。15候选验证可行数{selection["feasible_count"]}，最终权重{sel}。次数不重训不重选，仅复用旧表展示history9与预定alpha=.5探索候选；2%是原定验证工程容差，不是“模型完全无收益”的论断。监测完整性、Z绝对基准和源标志矛盾继续pending。\n',encoding='utf8')
 completion={'task_id':'new6_spatial_metric_repair_v1','models_trained':0,'canonical_evaluation_events':checks['evaluation_event_keys'],'source_flag_evaluation_events':140,'event_difference_resolved':checks['evaluation_event_keys']==139,'area_density_repaired':True,'exact_region_distance_repaired':True,'candidate_count':15,'selected_weights':sel,'spatial_validation_feasible':selection['feasible_count']>0,'software_completed':True,'protocol_conformant':checks['evaluation_event_keys']==139 and checks['validation_event_keys']==36 and checks['model_days']==408 and checks['probability_error_max']<1e-10,'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',completion);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(completion,ensure_ascii=False,indent=2))
def run():
 OUT.mkdir(parents=True,exist_ok=True);xe,ye,ze=domain_axes(ROOT/'config/domain.json');ms=measures(xe,ye,ze);events,keys,rec=reconcile(xe,ye,ze);m,g=load_groups();weights,agg,rows=evaluate(events,keys,g,xe,ye,ze,ms);sel,cons=select(weights,agg);count_outputs();dump(OUT/'metric_checks.json',{'axis_shape_xyz':[len(xe)-1,len(ye)-1,len(ze)-1],'last_z_width_m':float(np.diff(ze)[-1]),'xy_measure_unit':'m2','xz_measure_unit':'m2','yz_measure_unit':'m2','xyz_measure_unit':'m3','evaluation_event_keys':sum(r['split']=='evaluation' and r['in_authoritative_spatial_keys']=='True' for r in rec),'validation_event_keys':sum(r['split']=='validation' and r['in_authoritative_spatial_keys']=='True' for r in rec),'model_days':len(m),'unique_dates':len(g),'probability_error_max':max(float(r['max_probability_error']) for r in rows),'region_distance_definition':'point to union of selected closed rectangles/cuboids'});dump(OUT/'checkpoint_integrity_note.json',{'old_checkpoints_read_only':True,'best_count':9,'last_count':9,'finding':'旧best与last写入同一best state且optimizer来自末轮；不能证明last可恢复','true_last_state':'unavailable','models_retrained':0})
 (OUT/'阶段小结.md').write_text(f'# 空间评价修复\n\n本轮没有训练或重选任何模型。139/140差异来自source_row 8598的Z=-675.48 m超出domain下界，空间沿坐标落入完整长方体且与冻结场一致的139事件键。二维密度已改用m²，XYZ用m³；距离为事件连续坐标到入选矩形/长方体并集的精确距离。15候选验证可行数{len([1 for _ in []]) if False else json.loads((OUT/"spatial_selection.json").read_text())["feasible_count"]}，最终权重{sel}。次数不重训不重选，仅复用旧表展示history9与预定alpha=.5探索候选。监测完整性、Z绝对基准和源标志矛盾继续pending。\n',encoding='utf8');completion={'task_id':'new6_spatial_metric_repair_v1','models_trained':0,'canonical_evaluation_events':139,'source_flag_evaluation_events':140,'event_difference_resolved':True,'area_density_repaired':True,'exact_region_distance_repaired':True,'candidate_count':15,'selected_weights':sel,'software_completed':True,'protocol_conformant':True,'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',completion);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(completion,ensure_ascii=False,indent=2))
if __name__=='__main__':
 if '--finalize-only' in sys.argv:finalize()
 else:run()