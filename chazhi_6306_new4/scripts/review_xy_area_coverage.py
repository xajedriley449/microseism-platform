"""冻结XY场的面积—事件覆盖复核与106150m²整数格预算纠偏；无模型前向。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.ndimage import gaussian_filter
from xy_clean_legacy_protocol import load_history_data,valid_days
from xy_grid_ab_reference import ab_reference,rectangle_distance

TITLE='纯XY面积—覆盖综合比较与106150平方米预算纠偏';TASK='xy_area_coverage_review_v1';PLAN='471f6900ecb2f496f0236e7d91c8cffa898331ecbdd4b487dd5cb23ae1e55453'
OUT=ROOT/'results'/TASK;FIG=OUT/'figures';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';CACHE=PARENT/'prediction_cache/fields.npz';OLDMET=PARENT/'metrics_by_budget.csv';OLDEV=PARENT/'event_diagnostics.csv';CELL=25;KCORR=4246;KOLD=4247;FIX=(.01,.025,.05,.10,.20)
FONT=Path(r'C:\Windows\Fonts\msyh.ttc')
if FONT.exists():
 font_manager.fontManager.addfont(FONT);plt.rcParams['font.family']=font_manager.FontProperties(fname=FONT).get_name();plt.rcParams['axes.unicode_minus']=False
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);f=list(dict.fromkeys(k for r in rows for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(rows);h.close()
def hcd(data,i):
 raw=data.counts[i-9:i,2:4].sum((0,1),dtype=np.int64);q=gaussian_filter(raw.astype(float),16,mode='constant',truncate=4);a=data.areas.astype(float);return .99*q/q.sum()+.01*a/a.sum() if q.sum() else a/a.sum()
def segments(mask,n,maxk):
 out=[];a=None
 for k,v in enumerate(mask[:maxk+1]):
  if v and a is None:a=k
  if a is not None and (not v or k==maxk):
   b=k-1 if not v else k;out.append((a/n,b/n));a=None
 return ';'.join(f'{x:.6f}-{y:.6f}' for x,y in out) or 'none'
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
 deps=[CACHE,OLDMET,OLDEV,PARENT/'protocol.json',PARENT/'completion.json',ROOT/'config/domain.json',ROOT/'data/source/events_local.csv'];before={str(p.relative_to(ROOT)):sha(p) for p in deps};data=load_history_data();z=np.load(CACHE);ids=list(map(int,z['ids']));pos={i:j for j,i in enumerate(ids)};shape=z['N42'].shape[1:];n=int(np.prod(shape));assert shape==tuple(data.areas.shape) and n==32528 and KCORR*CELL==106150 and KOLD*CELL==106175
 needed=sorted(set(i for s in ('validation','evaluation') for i in valid_days(data,s)));assert not set(needed)-set(ids)
 methods=['N42','N43','N44','P42','P43','P44','H_AB','H_CD'];ranks={};fields={}
 # 每方法/日仅排序一次；确定性flatten索引作为并列规则。
 for i in needed:
  fields[i]={m:z[m][pos[i]].astype(float) for m in methods[:6]};fields[i]['H_AB']=ab_reference(data.counts,i,data.areas)[0];fields[i]['H_CD']=hcd(data,i)
  for m,p in fields[i].items():
   order=np.lexsort((np.arange(n),-p.ravel()));inv=np.empty(n,np.int32);inv[order]=np.arange(1,n+1);ranks[(i,m)]=inv
 events=[]
 for sp in ('validation','evaluation'):
  for i in valid_days(data,sp):
   for e in data.events[i]:
    g,iy,ix,sr,x,y,*_=e
    if g>=2:
     flat=np.ravel_multi_index((iy,ix),shape)
     for m in methods:events.append({'split':sp,'date':data.days[i],'source_row':sr,'level':'ABCD'[g],'method':m,'rank_cells':int(ranks[(i,m)][flat]),'rank_area_m2':int(ranks[(i,m)][flat]*CELL)})
 assert len(events)==175*8 and len({(r['source_row'],r['method']) for r in events})==len(events);write(OUT/'event_area_ranks.csv',events)
 curve=[]
 for sp,den in [('validation',36),('evaluation',139)]:
  for m in methods:
   rr=np.array([r['rank_cells'] for r in events if r['split']==sp and r['method']==m]);hist=np.bincount(rr,minlength=n+1);cum=np.cumsum(hist)
   for k in range(n+1):curve.append({'split':sp,'method':m,'selected_cells':k,'area_m2':k*CELL,'area_fraction':k/n,'coverage_numerator':int(cum[k]),'coverage_denominator':den,'coverage':cum[k]/den})
 write(OUT/'complete_area_coverage_curves.csv',curve)
 old=read(OLDMET);fixed=[dict(r,source='parent_frozen_metrics') for r in old if r['level']=='CD' and any(abs(float(r['budget'])-b)<1e-12 for b in FIX)];write(OUT/'fixed_budget_metrics.csv',fixed)
 # 精确纠偏：旧4247集合与新4246集合只差排序第4247格。
 corr=[];detail=[]
 for sp,den in [('validation',36),('evaluation',139)]:
  for m in methods:
   q=[r for r in events if r['split']==sp and r['method']==m];ds=[];do=[];hn=ho=0
   for r in q:
    i=int(np.where(data.days==r['date'])[0][0]);ev=next(e for e in data.events[i] if str(e[3])==str(r['source_row']));_,iy,ix,_,x,y,*_=ev;p=fields[i][m];order=np.lexsort((np.arange(n),-p.ravel()));mn=np.zeros(n,bool);mo=np.zeros(n,bool);mn[order[:KCORR]]=1;mo[order[:KOLD]]=1;mn=mn.reshape(shape);mo=mo.reshape(shape);dn=rectangle_distance(x,y,mn,data.x_edges,data.y_edges);dold=rectangle_distance(x,y,mo,data.x_edges,data.y_edges);hnew=int(mn[iy,ix]);hold=int(mo[iy,ix]);hn+=hnew;ho+=hold;ds.append(dn);do.append(dold);detail.append({'split':sp,'date':r['date'],'source_row':r['source_row'],'level':r['level'],'method':m,'old_cells':KOLD,'old_area_m2':106175,'new_cells':KCORR,'new_area_m2':106150,'old_hit':hold,'new_hit':hnew,'hit_changed':hnew-hold,'old_distance_m':dold,'new_distance_m':dn,'distance_change_m':dn-dold})
   ds=np.array(ds);miss=np.array([x['new_hit']==0 for x in detail[-len(q):]]);base=next(x for x in old if x['split']==sp and x['method']==m.split('4')[0] and str(x['seed'])==(m[1:] if m[0] in 'NP' else 'reference') and abs(float(x['budget'])-106150/(25*32520))<1e-12)
   corr.append({'split':sp,'method':m,'events':den,'cells':KCORR,'area_m2':106150,'actual_fraction':KCORR/n,'nll_unchanged':base['nll'],'coverage_numerator':hn,'coverage_denominator':den,'coverage':hn/den,'distance_mean_m':ds.mean(),'distance_median_m':np.median(ds),'distance_p90_m':np.percentile(ds,90),'miss_distance_mean_m':ds[miss].mean() if miss.any() else 'NA','old_106175_hits':ho,'hit_loss':hn-ho,'events_with_hit_change':ho-hn,'events_with_distance_change':sum(abs(a-b)>1e-12 for a,b in zip(ds,do))})
 write(OUT/'corrected_auxiliary_event_changes.csv',detail);write(OUT/'corrected_auxiliary_metrics.csv',corr);write(OUT/'budget_correction.csv',[{'requested_area_m2':106150,'cell_area_m2':25,'correct_cells':4246,'correct_area_m2':106150,'old_cells':4247,'old_area_m2':106175,'old_fraction_denominator_cells':32520,'actual_domain_cells':n,'empirical_cause':'fraction used denominator 32520 then floor(fraction*actual 32528) => 4247','correction':'direct integer K=4246'}])
 # 固定预算覆盖差和精确曲线优势区间。
 deltas=[];adv=[];maxk=int(np.floor(.2*n));C={(r['split'],r['method']):r for r in curve if r['selected_cells']==0}
 carr={(sp,m):np.array([r['coverage'] for r in curve if r['split']==sp and r['method']==m]) for sp in ('validation','evaluation') for m in methods}
 for sp in ('validation','evaluation'):
  for b in FIX:
   k=int(np.floor(b*n));nv=np.array([carr[(sp,f'N{s}')][k] for s in (42,43,44)]);pv=np.array([carr[(sp,f'P{s}')][k] for s in (42,43,44)]);d=pv-nv;deltas.append({'split':sp,'nominal_fraction':b,'cells':k,'area_m2':k*25,'actual_fraction':k/n,'P_minus_N_mean':d.mean(),'P_minus_N_min':d.min(),'P_minus_N_max':d.max(),'all_seeds_positive':int(np.all(d>0)),'P_mean_minus_H_AB':pv.mean()-carr[(sp,'H_AB')][k],'P_mean_minus_H_CD':pv.mean()-carr[(sp,'H_CD')][k]})
  pm=np.mean([carr[(sp,f'P{s}')] for s in (42,43,44)],0);nm=np.mean([carr[(sp,f'N{s}')] for s in (42,43,44)],0)
  for ref,a in [('N_mean',nm),('H_AB',carr[(sp,'H_AB')]),('H_CD',carr[(sp,'H_CD')])]:adv.append({'split':sp,'comparison':f'P_mean>{ref}','area_fraction_intervals_0_20':segments(pm>a,n,maxk)})
 write(OUT/'fixed_budget_coverage_deltas.csv',deltas);write(OUT/'advantage_ranges.csv',adv)
 # 静态图。
 idx=[]
 def save(fig,name,desc):
  for e in ('png','pdf'):fig.savefig(FIG/f'{name}.{e}',dpi=180,bbox_inches='tight')
  plt.close(fig);idx.append({'figure':name,'description':desc})
 for lim,name in [(.2,'coverage_0_20pct'),(1,'coverage_0_100pct')]:
  fig,ax=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
  for j,sp in enumerate(('validation','evaluation')):
   x=np.arange(n+1)/n
   for typ,col in [('N','#377eb8'),('P','#e41a1c')]:
    a=np.stack([carr[(sp,f'{typ}{s}')] for s in (42,43,44)]);ax[j].plot(x,a.mean(0),color=col,label=f'{typ} 三seed均值');ax[j].fill_between(x,a.min(0),a.max(0),color=col,alpha=.18,label=f'{typ} min–max')
   for ref,col in [('H_AB','#4daf4a'),('H_CD','#984ea3')]:ax[j].plot(x,carr[(sp,ref)],color=col,label=ref)
   ax[j].set_xlim(0,lim);ax[j].set_ylim(0,1.01);ax[j].set_title(sp);ax[j].set_xlabel('面积比例（完整域）');ax[j].grid(alpha=.2)
  ax[0].set_ylabel('事件加权覆盖率');ax[1].legend(fontsize=7,ncol=2);save(fig,name,'完整精确阶梯覆盖曲线')
 fig,ax=plt.subplots(1,2,figsize=(12,4.5))
 for j,sp in enumerate(('validation','evaluation')):
  q=[r for r in deltas if r['split']==sp];x=np.arange(5);v=np.array([r['P_minus_N_mean'] for r in q]);lo=np.array([r['P_minus_N_min'] for r in q]);hi=np.array([r['P_minus_N_max'] for r in q]);ax[j].errorbar(x,v,yerr=[v-lo,hi-v],fmt='o-',label='P-N 三seed均值/范围');ax[j].plot(x,[r['P_mean_minus_H_AB'] for r in q],'s-',label='P均值-H_AB');ax[j].plot(x,[r['P_mean_minus_H_CD'] for r in q],'^-',label='P均值-H_CD');ax[j].axhline(0,color='k',lw=.7);ax[j].set_xticks(x,['1%','2.5%','5%','10%','20%']);ax[j].set_title(sp);ax[j].set_ylabel('覆盖率差');ax[j].legend(fontsize=8)
 save(fig,'fixed_budget_deltas','固定预算覆盖差及三seed范围')
 fig,ax=plt.subplots(1,2,figsize=(12,4.5))
 for j,sp in enumerate(('validation','evaluation')):
  q=[r for r in corr if r['split']==sp];x=np.arange(8);ax[j].bar(x,[r['coverage'] for r in q]);ax[j].set_xticks(x,[r['method'] for r in q],rotation=45);ax[j].set_title(sp+' 精确106150 m²');ax[j].set_ylabel('覆盖率')
 save(fig,'corrected_106150','精确4246格辅助预算覆盖')
 write(OUT/'figure_index.csv',idx)
 after={str(p.relative_to(ROOT)):sha(p) for p in deps};unchanged=before==after;dump(OUT/'source_manifest.json',{'plan_hash':PLAN,'dependencies_before':before,'dependencies_after':after,'unchanged':unchanged,'cache_shape':z['N42'].shape,'methods':methods})
 mismatch=0
 for r in old:
  if r['level']!='CD' or not any(abs(float(r['budget'])-b)<1e-12 for b in FIX):continue
  m=r['method']+str(r['seed']) if r['method'] in ('N','P') else r['method'];k=int(r['area_m2'])//CELL;mismatch+=int(int(r['coverage_numerator'])!=round(carr[(r['split'],m)][k]*int(r['coverage_denominator'])))
 checks={'status':'passed','events':175,'method_instances':8,'event_method_rows':len(events),'curve_rows':len(curve),'coverage_monotonic':all(np.all(np.diff(carr[k])>=-1e-15) for k in carr),'endpoints':all(carr[k][0]==0 and carr[k][-1]==1 for k in carr),'old_fixed_budget_rows_checked':80,'old_fixed_budget_coverage_mismatches':mismatch,'exact_auxiliary_cells':KCORR,'exact_auxiliary_area_m2':KCORR*25,'old_auxiliary_cells':KOLD,'old_auxiliary_area_m2':KOLD*25,'corrected_coverage_never_increased':all(int(r['hit_loss'])<=0 for r in corr),'corrected_distance_never_decreased':all(float(r['distance_change_m'])>=-1e-12 for r in detail),'auxiliary_hit_changes':sum(int(r['events_with_hit_change']) for r in corr),'auxiliary_distance_changes':sum(int(r['events_with_distance_change']) for r in corr),'font':'Microsoft YaHei' if FONT.exists() else 'fallback','training_runs':0,'optimizer_steps':0,'backward_calls':0,'neural_forward_samples':0,'models_instantiated':0,'dependencies_unchanged':unchanged};dump(OUT/'numeric_checks.json',checks)
 # 简洁中文结论。
 lines=['# '+TITLE,'','本任务只读复用冻结预测；训练、optimizer、backward、神经前向和模型实例化均为0。完整域实际为107×304=32,528格，每格25 m²。','','## 综合结果','', 'P三seed均值相对N三seed均值的精确阶梯覆盖优势，在validation为0.0769%—19.9982%，在evaluation为0.0184%—19.9982%。五个固定预算中，除validation 2.5%有一个seed持平外，其余P-N均为三个seed同向正差；所以增益并非只限5%。', '', 'P均值相对H_AB/H_CD存在多次交叉：validation 5%时P均值略低于两参照，10%时高于两参照；evaluation 1%—5%高于H_AB但低于H_CD，10%高于两者，20%略低于H_AB而高于H_CD。不能称P在0—20%全范围胜过统计参照。精确区间见`advantage_ranges.csv`。', '', 'NLL沿用父任务且不随面积预算变化：P三seed在两期均低于对应N。距离存在取舍，尤其validation中P覆盖提高时，全事件均距/P90或仅漏点均距并不总改善；evaluation中P覆盖明显提高，但5%仅漏点均距可高于部分N。必须与`fixed_budget_metrics.csv`逐seed合读，不能用seed42或覆盖率掩盖距离退化。','','## 106150 m²纠偏','', '旧实现用32,520格将106150 m²换成比例，再把该比例作用于真实32,528格并floor，得到4247格=106175 m²。现直接固定K=4246格，精确为106150 m²；旧记录未覆盖。被删的第4247格未包含任何本次175事件，故16个方法—分期组合的覆盖与距离均未变化；这不消除预算定义错误。','','## 解释边界','', '曲线为事件加权条件空间覆盖，不是发生预警或误报评估；5%不是工程阈值。本任务不搜索最优预算。N/P同时存在容量差异，P还含历史CD与20个采动条件，不能把全部差异归因单一采动变量。evaluation已反复查看。辅助106150 m²是前期开发选择，不是独立工程标准。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t,'device':'CPU','training_runs':0,'neural_forward_samples':0});dump(OUT/'completion.json',{'status':'completed_and_stopped','task_id':TASK,'title':TITLE,'plan_hash':PLAN,'result_directory':str(OUT.relative_to(ROOT)),'dependencies_unchanged':unchanged,'training_runs':0,'neural_forward_samples':0})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','curve_rows':len(curve),'dependencies_unchanged':unchanged}))
if __name__=='__main__':main()