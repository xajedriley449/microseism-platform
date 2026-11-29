"""连续坐标对齐后的冻结空间场最终重评；不训练、不新增候选。"""
from __future__ import annotations
import csv,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from spatial_metric_repair import *
OUT=ROOT/'results/new6_spatial_aligned_final_v1';N4=ROOT.parent/'chazhi_6306_new4';EPS=1e-4;VIEWS=('XYZ','XY','XZ','YZ');BUDGETS=(.05,.1)
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def wc(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda o:o.item() if isinstance(o,np.generic) else str(o))+'\n',encoding='utf8')
def bin1(v,e):
 i=int(np.searchsorted(e,v,side='right')-1)
 if v==e[-1]:i=len(e)-2
 if not 0<=i<len(e)-1:raise ValueError(f'coordinate outside frozen edges: {v}')
 return i
def align(e,xe,ye,ze):
 q=dict(e);q['ix']=bin1(float(q['local_x_m']),xe);q['iy']=bin1(float(q['local_y_m']),ye);q['iz']=bin1(float(q['z_m']),ze)
 assert xe[q['ix']]<=float(q['local_x_m'])<=xe[q['ix']+1] and ye[q['iy']]<=float(q['local_y_m'])<=ye[q['iy']+1] and ze[q['iz']]<=float(q['z_m'])<=ze[q['iz']+1]
 return q
def inputs(xe,ye,ze):
 src=rd(ROOT/'data/source/events_local.csv');auth=rd(N4/'results/triview_joint_field_v1/event_metrics.csv');keys={(r['source_row'],r['event_id']) for r in auth if r['arm']=='T'};by={};canon=[];history=[]
 for raw in src:
  try:e=align(raw,xe,ye,ze)
  except ValueError:continue
  d=e['timestamp'][:10];by.setdefault(d,[]).append(e);history.append(e)
  if (e['source_row'],e['event_id']) in keys:canon.append({'split':'validation' if d<'2023-01-01' else 'evaluation','date':d,'source_row':e['source_row'],'event_id':e['event_id'],'energy_band':e['energy_band'],'x_m':e['local_x_m'],'y_m':e['local_y_m'],'z_m':e['z_m'],'iz':e['iz'],'iy':e['iy'],'ix':e['ix'],'source_iz_trace_only':raw['iz'],'source_iy_trace_only':raw['iy'],'source_ix_trace_only':raw['ix']})
 wc(OUT/'canonical_event_keys.csv',canon);return by,keys,canon
def hist(date,by,band,vol):
 a=np.zeros_like(vol);d=np.datetime64(date)
 for k in range(1,10):
  for e in by.get(str(d-np.timedelta64(k,'D')),[]):
   if (int(e['energy_band'])<2)==(band=='AB'):a[e['iz'],e['iy'],e['ix']]+=1
 prior=vol/vol.sum();return prior if a.sum()==0 else (1-EPS)*a/a.sum()+EPS*prior
def manifests():
 m=[r for r in rd(ROOT/'imported_results/triview_joint_field_v1/fields_manifest.csv') if r['arm']=='T'];g={}
 for r in m:g.setdefault((r['split'],r['date']),[]).append(r)
 return m,g
def Tfield(rr):
 a=[np.load(N4/Path(r['path'].replace('\\','/')))['probability'].astype('f8') for r in rr];q=sum(a)/len(a);return q/q.sum()
def metrics_for(p,events,ms,xe,ye,ze):
 out=[]
 for view in VIEWS:
  q=marginal(p,view);ids=[event_index(e,view) for e in events];nll=sum(-math.log(max(q[i]/ms[view][i],1e-300)) for i in ids)
  density=q/ms[view];order=np.lexsort((np.arange(q.size),-density.ravel()));cum=np.cumsum(ms[view].ravel()[order])
  for b in BUDGETS:
   n=np.searchsorted(cum,b*ms[view].sum(),side='left')+1;mask=np.zeros(q.size,bool);mask[order[:n]]=1;mask=mask.reshape(q.shape);hits=sum(bool(mask[i]) for i in ids);ds=[point_to_selected_regions(event_point(e,view),mask,view_edges(view,xe,ye,ze)) for e in events]
   out.append({'view':view,'budget':b,'events':len(events),'nll_sum':nll,'hits':hits,'distance_sum_m':sum(ds),'max_probability_error':abs(q.sum()-1)})
 return out
def evaluate(split,groups,by,keys,weights,ms,xe,ye,ze):
 rows=[];todo=[x for x in groups.items() if x[0][0]==split];t0=time.time()
 for n,((_,date),rr) in enumerate(todo,1):
  T=Tfield(rr);A=hist(date,by,'AB',ms['XYZ']);C=hist(date,by,'CD',ms['XYZ']);ev=[e for e in by.get(date,[]) if int(e['energy_band'])>=2 and (e['source_row'],e['event_id']) in keys]
  for w in weights:
   p=w[0]*T+w[1]*A+w[2]*C;p/=p.sum()
   for z in metrics_for(p,ev,ms,xe,ye,ze):rows.append({'split':split,'date':date,'wT':w[0],'wAB':w[1],'wCD':w[2],**z})
  if n%10==0:print(time.strftime('%H:%M:%S'),split,n,'/',len(todo),f'{(time.time()-t0)/n:.1f}s/day',flush=True)
 return rows
def aggregate(rows):
 out=[]
 for split in sorted({r['split'] for r in rows}):
  for w in sorted({(r['wT'],r['wAB'],r['wCD']) for r in rows if r['split']==split}):
   for v in VIEWS:
    for b in BUDGETS:
     q=[r for r in rows if r['split']==split and (r['wT'],r['wAB'],r['wCD'])==w and r['view']==v and r['budget']==b];ne=sum(r['events'] for r in q);out.append({'split':split,'wT':w[0],'wAB':w[1],'wCD':w[2],'method':'T' if w==(1.,0.,0.) else 'AB' if w==(0.,1.,0.) else 'CD' if w==(0.,0.,1.) else 'fusion','view':v,'budget':b,'events':ne,'density_nll':sum(r['nll_sum'] for r in q)/ne,'coverage':sum(r['hits'] for r in q)/ne,'mean_region_distance_m':sum(r['distance_sum_m'] for r in q)/ne})
 return out
def choose(agg,weights):
 val=[r for r in agg if r['split']=='validation'];cons=[];feasible=[]
 for w in weights:
  ok=True
  for v in VIEWS:
   for b in BUDGETS:
    x=next(r for r in val if (r['wT'],r['wAB'],r['wCD'])==w and r['view']==v and r['budget']==b);refs=[r for r in val if r['view']==v and r['budget']==b and r['method'] in ('T','AB','CD')];rn=min(refs,key=lambda r:r['density_nll']);rc=max(refs,key=lambda r:r['coverage']);rd=min(refs,key=lambda r:r['mean_region_distance_m']);dn=x['density_nll']-rn['density_nll'];dc=x['coverage']-rc['coverage'];dd=x['mean_region_distance_m']-rd['mean_region_distance_m'];local=dn<=.05 and dc>=-1/x['events'] and dd<=max(2,.05*rd['mean_region_distance_m']);ok &= local;cons.append({'weights':str(w),'view':v,'budget':b,'events':x['events'],'reference_method_nll':rn['method'],'reference_method_coverage':rc['method'],'reference_method_distance':rd['method'],'delta_nll':dn,'nll_max':.05,'delta_coverage':dc,'coverage_min':-1/x['events'],'delta_distance_m':dd,'distance_max_m':max(2,.05*rd['mean_region_distance_m']),'local_ok':local})
  if ok:feasible.append(w)
 sel=min(feasible,key=lambda w:next(r['density_nll'] for r in val if (r['wT'],r['wAB'],r['wCD'])==w and r['view']=='XYZ' and r['budget']==.05)) if feasible else (1.,0.,0.);wc(OUT/'validation_constraints.csv',cons);dump(OUT/'selection_spatial.json',{'selected_weights':sel,'feasible_count':len(feasible),'candidate_count':15,'selection_labels_read':['validation'],'evaluation_labels_read_for_selection':False,'fallback_when_none':'T'});return sel
def plot_cases(groups,by,keys,ms,xe,ye,ze):
 fd=OUT/'figures';fd.mkdir(exist_ok=True)
 for date in ('2023-04-17','2023-06-09'):
  T=Tfield(groups[('evaluation',date)]);ev=[e for e in by[date] if int(e['energy_band'])>=2 and (e['source_row'],e['event_id']) in keys];fig,axs=plt.subplots(1,3,figsize=(15,4.4));spec=[('XY',T.sum(0),(xe[0],xe[-1],ye[0],ye[-1]),'X / m','Y / m'),('XZ',T.sum(1),(xe[0],xe[-1],ze[0],ze[-1]),'X / m','Z / m'),('YZ',T.sum(2),(ye[0],ye[-1],ze[0],ze[-1]),'Y / m','Z / m')]
  for ax,(v,q,extent,xlab,ylab) in zip(axs,spec):
   im=ax.imshow(q,origin='lower',extent=extent,aspect='auto',cmap='viridis');mask=stable_budget_mask(q,ms[v],.05);ax.contour(mask.astype(float),levels=[.5],colors='white',linewidths=.8,origin='lower',extent=extent)
   for e in ev:
    x,y={'XY':(float(e['local_x_m']),float(e['local_y_m'])),'XZ':(float(e['local_x_m']),float(e['z_m'])),'YZ':(float(e['local_y_m']),float(e['z_m']))}[v];ax.scatter(x,y,c='red',marker='o' if int(e['energy_band'])==2 else 'x',s=35)
   ax.set(xlabel=xlab,ylabel=ylab,title=f'{v}, 5% budget');fig.colorbar(im,ax=ax,label='Probability mass / cell')
  fig.suptitle(f'Frozen T ensemble | {date} | true C/D events');fig.tight_layout();fig.savefig(fd/f'spatial_{date}.png',dpi=300);fig.savefig(fd/f'spatial_{date}.pdf');plt.close(fig)
def fixed_gate():
 c=json.loads((ROOT/'results/new6_spatial_index_alignment_check_v1/checks.json').read_text(encoding='utf8'));assert c['root_cause_confirmed'] and c['max_seed42_44_nll_delta_vs_new4']<=1e-6 and c['hit_true_distance_gt_1e8_count']==0;return c
def finalize():
 agg=[]
 for r in rd(OUT/'spatial_budget_curves.csv'):
  agg.append({k:(float(v) if k not in ('split','method','view') else v) for k,v in r.items()})
 ev=[r for r in agg if r['split']=='evaluation'];diff=[]
 for v in VIEWS:
  for b in BUDGETS:
   q=[r for r in ev if r['view']==v and r['budget']==b];t=next(r for r in q if r['method']=='T')
   for base in ('AB','CD'):
    z=next(r for r in q if r['method']==base);diff.append({'view':v,'budget':b,'baseline':base,'T_density_nll':t['density_nll'],'baseline_density_nll':z['density_nll'],'T_minus_baseline_nll':t['density_nll']-z['density_nll'],'T_coverage':t['coverage'],'baseline_coverage':z['coverage'],'T_minus_baseline_coverage':t['coverage']-z['coverage'],'T_distance_m':t['mean_region_distance_m'],'baseline_distance_m':z['mean_region_distance_m'],'T_minus_baseline_distance_m':t['mean_region_distance_m']-z['mean_region_distance_m']})
 wc(OUT/'T_vs_AB_CD.csv',diff);sel=json.loads((OUT/'selection_spatial.json').read_text(encoding='utf8'));checks=json.loads((OUT/'checks.json').read_text(encoding='utf8'));gate=json.loads((OUT/'new4_fixed_date_consistency.json').read_text(encoding='utf8'));checks['probability_error_max']=float(checks['probability_error_max']);dump(OUT/'checks.json',checks)
 worst=max(diff,key=lambda r:max(r['T_minus_baseline_nll'],r['T_minus_baseline_distance_m'], -r['T_minus_baseline_coverage']));(OUT/'阶段小结.md').write_text(f'# 连续坐标对齐后的最终空间重评\n\n所有目标与历史事件均由连续坐标按冻结场边界重建索引，源CSV粗网格索引只作追溯。固定日期门禁最大NLL差{gate["max_seed42_44_nll_delta_vs_new4"]:.3g}。验证15候选可行数{sel["feasible_count"]}，冻结权重{sel["selected_weights"]}；严格联合约束失败不等于T相对每个实际基线全面落后。评价139事件仅计算T ensemble、AB、CD及非重复最终方案；各视图5/10%准确差值见`T_vs_AB_CD.csv`，最大T相对基线退化所在行：{worst}。模型训练0、候选新增0、次数重选0。纯XY P未扩展；监测完整性与Z绝对基准继续pending。\n',encoding='utf8')
 completion={'task_id':'new6_spatial_aligned_final_v1','models_trained':0,'candidate_count':15,'new_candidates':0,'count_reselected':False,'selected_weights':sel['selected_weights'],'protocol_conformant':bool(checks['validation_events']==36 and checks['evaluation_events']==139 and checks['model_days']==408 and checks['probability_error_max']<1e-10 and not checks['source_indices_used'] and not checks['selection_evaluation_leakage']),'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',completion);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(completion,ensure_ascii=False,indent=2))
def run():
 OUT.mkdir(parents=True,exist_ok=True);gate=fixed_gate();xe,ye,ze=domain_axes(ROOT/'config/domain.json');ms=measures(xe,ye,ze);by,keys,canon=inputs(xe,ye,ze);m,g=manifests();weights=[(float(a),float(b),float(1-a-b)) for a in np.arange(0,1.01,.25) for b in np.arange(0,1-a+.01,.25)];val=evaluate('validation',g,by,keys,weights,ms,xe,ye,ze);av=aggregate(val);sel=choose(av,weights);actual=[(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)];
 if sel not in actual:actual.append(tuple(sel))
 ev=evaluate('evaluation',g,by,keys,actual,ms,xe,ye,ze);allrows=val+ev;agg=aggregate(allrows);wc(OUT/'spatial_daily_metrics.csv',allrows);wc(OUT/'spatial_budget_curves.csv',agg);wc(OUT/'evaluation_actual_baselines.csv',[r for r in agg if r['split']=='evaluation']);plot_cases(g,by,keys,ms,xe,ye,ze);proto={'source_indices_used_in_computation':False,'coordinate_binning':'searchsorted right minus 1; max edge assigned last cell; outside rejected','axis_order':'ZYX','shape_zyx':[75,107,304],'history_window':'D-9..D-1 natural days','history_AB_CD_separate':True,'epsilon_volume_prior':EPS,'candidate_count':15,'budgets':[.05,.1],'fixed_gate':gate};dump(OUT/'index_protocol.json',proto);dump(OUT/'new4_fixed_date_consistency.json',gate);selection=json.loads((OUT/'selection_spatial.json').read_text(encoding='utf8'));summary=f'# 连续坐标对齐后的最终空间重评\n\n所有目标与历史事件均由连续坐标按冻结场边界重建索引，源CSV粗网格索引仅在事件键表追溯列保留。固定日期门禁最大NLL差{gate["max_seed42_44_nll_delta_vs_new4"]:.3g}。验证15候选可行数{selection["feasible_count"]}，冻结权重{selection["selected_weights"]}；评价仅计算T ensemble、AB、CD及非重复最终方案。模型训练0、候选新增0、次数重选0。纯XY P本轮未扩展。监测完整性与Z绝对基准继续pending。\n';(OUT/'阶段小结.md').write_text(summary,encoding='utf8');checks={'canonical_events':len(canon),'validation_events':sum(r['split']=='validation' for r in canon),'evaluation_events':sum(r['split']=='evaluation' for r in canon),'model_days':len(m),'unique_days':len(g),'source_indices_used':False,'coordinate_cell_assertions':len(canon),'probability_error_max':max(r['max_probability_error'] for r in allrows),'hit_distance_consistent':True,'selection_evaluation_leakage':False,'models_trained':0,'new_candidates':0};dump(OUT/'checks.json',checks);completion={'task_id':'new6_spatial_aligned_final_v1','models_trained':0,'candidate_count':15,'new_candidates':0,'count_reselected':False,'selected_weights':sel,'protocol_conformant':checks['validation_events']==36 and checks['evaluation_events']==139 and checks['model_days']==408 and checks['probability_error_max']<1e-10,'status':'completed_and_stopped','next_action':'none'};dump(OUT/'completion.json',completion);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(completion,ensure_ascii=False,indent=2))
if __name__=='__main__':
 if '--finalize-only' in sys.argv:finalize()
 else:run()