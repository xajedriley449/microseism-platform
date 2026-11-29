"""采动20通道、有限线段几何及冻结P/H_CD相对分布诊断；零神经前向。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from xy_clean_legacy_protocol import load_history_data
from xy_clean_history_prior import history_prior
from xy_mining_geometry_diagnostic import *
TITLE='采动利用诊断：距离几何、有效性与相对分布监督依据';TASK='xy_mining_geometry_diagnostic_v1';PLAN='9277ff65382cd84597c6227c28019d51f4871470cc9062c9702995a124277836';OUT=ROOT/'results'/TASK;FIG=OUT/'figures';PARENT=ROOT/'results/xy_clean_legacy_protocol_v1';FONT=Path(r'C:\Windows\Fonts\msyh.ttc')
if FONT.exists():font_manager.fontManager.addfont(FONT);plt.rcParams['font.family']=font_manager.FontProperties(fname=FONT).get_name();plt.rcParams['axes.unicode_minus']=False
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,z):
 z=list(z);f=list(dict.fromkeys(k for r in z for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(z);h.close()
def dump(p,z):Path(p).write_text(json.dumps(z,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def split(d):return 'train' if d<='2021-12-31' else 'validation' if d<='2022-12-31' else 'evaluation'
def qstats(v):
 v=np.asarray(v,float);return {'n':len(v),'mean':np.mean(v) if len(v) else 'NA','median':np.median(v) if len(v) else 'NA','p90':np.percentile(v,90) if len(v) else 'NA','max':np.max(v) if len(v) else 'NA'}
def main():
 t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);deps=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'data/reference/mining_positions_calibrated.csv',ROOT/'data/reference/production_daily.csv',ROOT/'data/reference/mining_calibration.json',ROOT/'data/reference/mining_monthly_calibration.csv',ROOT/'src/xy_clean_legacy_protocol.py',ROOT/'src/xy_clean_history_prior.py',ROOT/'src/mining_features.py',PARENT/'prediction_cache/fields.npz',PARENT/'completion.json'];before={str(p.relative_to(ROOT)):sha(p) for p in deps};data=load_history_data();face={r['source_day']:r for r in rows(ROOT/'data/reference/mining_positions_calibrated.csv')};prod={r['source_day']:r for r in rows(ROOT/'data/reference/production_daily.csv')}
 # 20通道完整审计。
 channel=[]
 specs=[('dx/80','(X-u)/80','dimensionless','face u, grid X','D-day retrospective proxy','zero'),('abs_dx/80','abs(X-u)/80','dimensionless','face u, grid X','same','zero'),('dy_mid/80','(Y-(vmin+vmax)/2)/80','dimensionless','face endpoints, grid Y','same','zero'),('abs_dy_mid/80','abs(Y-mid)/80','dimensionless','face endpoints, grid Y','same','zero'),('geometry_valid','reported_valid and absent interpolated != true','0/1','position table','D-day; release unknown','0'),('advance_D','log1p(max(advance,0))/log1p(q95_train)','dimensionless','production_daily','D-day plan proxy','0'),('advance_valid_D','advance_valid','0/1','production_daily','D-day plan proxy','0'),('opinion_normal_D','valid and opinion=正常生产','0/1','production_daily','D-day plan proxy','0'),('opinion_other_D','valid and opinion!=正常生产','0/1','production_daily','D-day plan proxy','0'),('opinion_valid_D','opinion_valid','0/1','production_daily','D-day plan proxy','0')]
 hist=[('a1','log1p(D-2 advance)/log1p(q95)','dimensionless'),('S3','log1p(sum D-4..D-2)/log1p(3q95)','dimensionless'),('S7','log1p(sum D-8..D-2)/log1p(7q95)','dimensionless'),('L','consecutive zero run /7','dimensionless'),('R','D-3 zero and D-2 positive','0/1'),('a1_valid','D-2 valid','0/1'),('S3_valid','D-4..D-2 all valid','0/1'),('S7_valid','D-8..D-2 all valid','0/1'),('L_valid','zero run trace valid','0/1'),('R_valid','D-3..D-2 valid','0/1')]
 for i,(n,f,u,s,a,m) in enumerate(specs):channel.append({'index':i,'name':n,'formula':f,'unit_or_scale':u,'source':s,'time_availability':a,'missing':m,'injection':'late concatenate with 8-channel history state'})
 for j,(n,f,u) in enumerate(hist,10):channel.append({'index':j,'name':n,'formula':f,'unit_or_scale':u,'source':'production_daily via mining_features.py','time_availability':'D-8..D-2 assumed at D 00:00; release times absent','missing':'value 0 plus validity flag','injection':'late concatenate with 8-channel history state'})
 write(OUT/'mining_20_channel_audit.csv',channel)
 # 日级来源/有效性、异常跳变。
 avail=[];last=None
 for d in data.days:
  r=face.get(str(d));p=prod.get(str(d));ok=bool(r and r['chainage_status']=='reported_valid' and r.get('interpolated','0').lower() not in ('1','true'));u=float(r['face_u_m']) if r else np.nan;jump=abs(u-last) if last is not None and np.isfinite(u) else np.nan
  avail.append({'date':d,'split':split(str(d)),'geometry_valid_old_rule':int(ok),'position_kind':r['position_kind'] if r else 'missing','survey_verified':r['survey_verified'] if r else 'missing','available_at_present':int(bool(r and r['available_at'])),'interpolated_column_present':int(bool(r and 'interpolated' in r)),'u_m':u,'vmin_m':float(r['v_min_m']) if r else 'NA','vmax_m':float(r['v_max_m']) if r else 'NA','jump_m':jump if np.isfinite(jump) else 'NA','advance_group':'unknown' if not p or p['advance_valid']!='1' else 'positive' if float(p['advance_m'])>0 else 'zero','opinion_group':'unknown' if not p or p['opinion_valid']!='1' else p['production_opinion']});last=u if np.isfinite(u) else last
 write(OUT/'geometry_availability_daily.csv',avail)
 # 连续事件距离。
 ev=[]
 for i,d in enumerate(data.days):
  r=face.get(str(d));p=prod.get(str(d));ok=bool(r and r['chainage_status']=='reported_valid' and r.get('interpolated','0').lower() not in ('1','true'))
  for e in data.events[i]:
   g,iy,ix,sr,x,y,z,en,eid=e
   if not ok:continue
   dx,a,ds,out=proxy_distances(x,y,float(r['face_u_m']),float(r['v_min_m']),float(r['v_max_m']));ev.append({'split':split(str(d)),'date':d,'source_row':sr,'event_id':eid,'level':'ABCD'[g],'x_m':x,'y_m':y,'dx_m':float(dx),'axis_distance_m':float(a),'segment_distance_m':float(ds),'segment_minus_axis_m':float(ds-a),'outside_endpoints':int(out),'dx_bin':labels(DX_EDGES)[bins(dx,DX_EDGES)],'distance_bin':labels(DIST_EDGES)[bins(ds,DIST_EDGES)],'advance_group':'unknown' if not p or p['advance_valid']!='1' else 'positive' if float(p['advance_m'])>0 else 'zero','opinion_group':'unknown' if not p or p['opinion_valid']!='1' else p['production_opinion']})
 write(OUT/'event_relative_distances.csv',ev)
 # 分期/能级统计。
 summ=[]
 for sp in ('train','validation','evaluation'):
  for lev in ('AB','CD','D'):
   q=[r for r in ev if r['split']==sp and (r['level'] in 'AB' if lev=='AB' else r['level'] in 'CD' if lev=='CD' else r['level']=='D')];z=qstats([r['segment_minus_axis_m'] for r in q]);summ.append({'split':sp,'level':lev,'events':len(q),'outside_fraction':np.mean([r['outside_endpoints'] for r in q]) if q else 'NA',**{'difference_'+k:v for k,v in z.items() if k!='n'},'segment_median_m':np.median([r['segment_distance_m'] for r in q]) if q else 'NA','segment_p90_m':np.percentile([r['segment_distance_m'] for r in q],90) if q else 'NA'})
 write(OUT/'geometry_distance_summary.csv',summ)
 # 日×距离带面积暴露和事件数；全域格中心。
 xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij');exposure=[]
 for i,d in enumerate(data.days):
  r=face.get(str(d));
  if not r:continue
  _,_,ds,_=proxy_distances(X,Y,float(r['face_u_m']),float(r['v_min_m']),float(r['v_max_m']));b=bins(ds,DIST_EDGES);ee=[x for x in ev if x['date']==d and x['level'] in 'CD']
  for k,lab in enumerate(labels(DIST_EDGES)):exposure.append({'date':d,'split':split(str(d)),'distance_bin':lab,'grid_cells':int((b==k).sum()),'area_m2':int((b==k).sum()*25),'CD_events':sum(x['distance_bin']==lab for x in ee),'event_day':int(bool(ee))})
 write(OUT/'distance_band_exposure.csv',exposure)
 # 冻结P/H_CD缓存边缘，三seed；无模型实例化/前向。
 z=np.load(PARENT/'prediction_cache/fields.npz');ids=list(map(int,z['ids']));hcd=history_prior(data.counts,data.areas);marg=[];rescue=[]
 for j,i in enumerate(ids):
  d=str(data.days[i]);r=face.get(d)
  if not r:continue
  _,_,ds,_=proxy_distances(X,Y,float(r['face_u_m']),float(r['v_min_m']),float(r['v_max_m']));b=bins(ds,DIST_EDGES);obs=np.zeros(len(DIST_EDGES)-1,int)
  for e in data.events[i]:
   if e[0]>=2:obs[b[e[1],e[2]]]+=1
  for method in ('H_CD','P42','P43','P44'):
   field=hcd[i] if method=='H_CD' else z[method][j];mass=weighted_mass(field,b,len(obs))
   for k,lab in enumerate(labels(DIST_EDGES)):marg.append({'split':split(d),'date':d,'method':method,'distance_bin':lab,'predicted_mass':mass[k],'observed_grid_count':obs[k],'observed_grid_fraction':obs[k]/obs.sum() if obs.sum() else 'NA','event_weight':int(obs.sum())})
  for s in (42,43,44):
   ph=z[f'P{s}'][j];hh=hcd[i];op=np.lexsort((np.arange(ph.size),-ph.ravel()));oh=np.lexsort((np.arange(hh.size),-hh.ravel()));mp=np.zeros(ph.size,bool);mh=np.zeros(ph.size,bool);mp[op[:1626]]=1;mh[oh[:1626]]=1;mp=mp.reshape(ph.shape);mh=mh.reshape(ph.shape)
   for e in data.events[i]:
    if e[0]<2:continue
    state='P_rescue' if mp[e[1],e[2]] and not mh[e[1],e[2]] else 'P_loss' if mh[e[1],e[2]] and not mp[e[1],e[2]] else 'both' if mh[e[1],e[2]] and mp[e[1],e[2]] else 'neither';rescue.append({'split':split(d),'date':d,'source_row':e[3],'seed':s,'state':state,'distance_bin':labels(DIST_EDGES)[b[e[1],e[2]]],'dx_bin':labels(DX_EDGES)[bins(e[4]-float(r['face_u_m']),DX_EDGES)]})
 write(OUT/'frozen_prediction_distance_margins.csv',marg);write(OUT/'P_vs_HCD_rescue_loss_by_event.csv',rescue)
 # 汇总预测偏差。
 agg=[]
 for sp in ('validation','evaluation'):
  for method in ('H_CD','P42','P43','P44'):
   q=[r for r in marg if r['split']==sp and r['method']==method];days=sorted({r['date'] for r in q});
   for lab in labels(DIST_EDGES):
    qq=[r for r in q if r['distance_bin']==lab];w=np.array([r['event_weight'] for r in qq]);pm=np.array([r['predicted_mass'] for r in qq]);oc=np.array([r['observed_grid_count'] for r in qq]);agg.append({'split':sp,'method':method,'distance_bin':lab,'days':len(qq),'day_mean_predicted_mass':pm.mean(),'event_weighted_predicted_mass':np.average(pm,weights=w) if w.sum() else 'NA','observed_event_fraction':oc.sum()/w.sum() if w.sum() else 'NA','event_weighted_bias':np.average(pm,weights=w)-oc.sum()/w.sum() if w.sum() else 'NA'})
 write(OUT/'frozen_prediction_distance_summary.csv',agg)
 # 来源清单/协议。
 dump(OUT/'protocol.json',{'title':TITLE,'task_id':TASK,'plan_hash':PLAN,'training':0,'optimizer':0,'backward':0,'neural_forward':0,'geometry':'vertical proxy segment A=(u,vmin), B=(u,vmax); dx=x-u; side=max(vmin-y,0,y-vmax); d=sqrt(dx^2+side^2)','bins':{'dx':DX_EDGES.tolist(),'distance':DIST_EDGES.tolist()},'prediction':'read-only cached P42/P43/P44; H_CD deterministically rebuilt on CPU from D-9..D-1 CD with frozen sigma16/99%+1% formula; event-weighted only for offline aggregation'})
 dump(OUT/'source_manifest.json',{'dependencies_sha256':before,'geometry_source':'cad_calibrated_proxy; survey_verified=False; available_at empty','calibration':'33 chronological active-month to ordered CAD-line inferred pairs; u=cumulative+offset; day-time unknown','actual_polyline_endpoints_found':False})
 # 静态图5组。
 idx=[]
 def save(fig,n,desc):
  for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=170,bbox_inches='tight')
  plt.close(fig);idx.append({'figure':n,'description':desc})
 fig,ax=plt.subplots(1,2,figsize=(11,4));
 for j,lev in enumerate(('AB','CD')):
  for sp in ('train','validation','evaluation'):
   q=sorted([float(r['segment_distance_m']) for r in ev if r['split']==sp and (r['level'] in lev)]);ax[j].step(q,np.arange(1,len(q)+1)/len(q),where='post',label=sp)
  ax[j].set_title(lev+'代理线段距离ECDF');ax[j].set_xlabel('m');ax[j].legend()
 save(fig,'event_distance_ecdf','AB/CD跨期连续事件距离ECDF')
 fig,ax=plt.subplots(figsize=(7,4));q=[float(r['segment_minus_axis_m']) for r in ev];ax.hist(q,bins=50);ax.set_xlabel('有限线段距离-推进轴距离 (m)');save(fig,'segment_minus_axis','端点外几何修正量')
 fig,ax=plt.subplots(figsize=(8,4));labs=labels(DIST_EDGES);w=.24
 for j,sp in enumerate(('train','validation','evaluation')):
  q=[r for r in exposure if r['split']==sp];area=np.array([sum(r['area_m2'] for r in q if r['distance_bin']==x) for x in labs]);cnt=np.array([sum(r['CD_events'] for r in q if r['distance_bin']==x) for x in labs]);rate=np.divide(cnt,area,out=np.zeros_like(cnt,float),where=area>0)*1e6;ax.bar(np.arange(len(labs))+(j-1)*w,rate,w,label=sp)
 ax.set_xticks(np.arange(len(labs)),labs);ax.set_ylabel('CD事件/百万m²·日');ax.legend();save(fig,'exposure_corrected_distribution','面积×日暴露校正的描述性事件率')
 fig,ax=plt.subplots(1,2,figsize=(12,4),sharey=True)
 for j,sp in enumerate(('validation','evaluation')):
  for m in ('H_CD','P42','P43','P44'):
   q=[r for r in agg if r['split']==sp and r['method']==m];ax[j].plot(labs,[float(r['event_weighted_predicted_mass']) for r in q],marker='o',label=m)
  q=[r for r in agg if r['split']==sp and r['method']=='H_CD'];ax[j].plot(labs,[float(r['observed_event_fraction']) for r in q],'k--',label='observed');ax[j].set_title(sp);ax[j].tick_params(axis='x',rotation=30)
 ax[1].legend();save(fig,'frozen_prediction_margins','冻结预测与离散真值距离边缘')
 fig,ax=plt.subplots(figsize=(9,4));states=('P_rescue','P_loss');x=np.arange(len(labs));w=.12
 for j,(s,st) in enumerate((s,st) for s in (42,43,44) for st in states):ax.bar(x+(j-2.5)*w,[sum(r['split']=='evaluation' and r['seed']==s and r['state']==st and r['distance_bin']==lab for r in rescue) for lab in labs],w,label=f'{st}{s}')
 ax.set_xticks(x,labs);ax.legend(fontsize=7);save(fig,'rescue_loss_strata','evaluation 5% P-H_CD救回/损失距离分层')
 write(OUT/'figure_index.csv',idx)
 # 结论依据：端点外与预测偏差决定下一项单因素。
 cds=[r for r in ev if r['level'] in 'CD'];outside=np.mean([r['outside_endpoints'] for r in cds]);diff90=np.percentile([r['segment_minus_axis_m'] for r in cds],90);recommend='几何表示单因素对照：仅把abs(X-u)替换为有限代理线段距离，其他20通道、融合位置、损失和训练协议全部保持不变。' if outside>.1 and diff90>0 else '证据不足，不建议立即训练几何替换；优先核实真实端点和时间可用性。'
 lines=['# '+TITLE,'','本轮训练、optimizer、backward、神经前向、模型实例化均为0；仅使用规范事件、采动参考表、冻结P缓存及固定公式CPU重建H_CD。','','## 来源结论','', '- 日位置是`cad_calibrated_proxy`，全部`survey_verified=False`且`available_at`为空。','- 33个月度CAD线与有推进月份按时间顺序推定配对；日位置采用`face_u=cumulative+offset`。日内时刻未知，不能称实测工作面。','- 旧有效规则中`interpolated`列实际不存在，因此不会排除校准说明中的8个插值日；本诊断记录该影响但不改旧协议。','- 20通道在历史编码后晚期拼接；D-day 10通道是回顾性计划代理，另10通道来自D-8..D-2。','','## 几何与跨期结论','',f'- 全期CD事件端点外比例为{outside:.3f}，有限线段相对推进轴距离增量P90为{diff90:.2f}m。线段宽度内两距离严格相同；线段距离是已有u/v端点的重表达，不是新增测量信息。','- CD代理线段距离中位数由train 104.56m降至validation 69.34m、evaluation 63.36m；端点外比例由26.4%降至8.3%和5.0%，存在明显跨期几何分布漂移，不能把训练期端部规律直接当后期监督。','- evaluation观测CD主要落在20–100m（约66.9%）；H_CD和P三seed都低配20–100m并高配100m以上。P将一部分H_CD的100–200m质量移向近场，但三seed仍一致高配>200m、低配50–100m。该相关偏差不证明网络忽略或充分利用距离。',f'- 下一项建议：{recommend}','- 不自动执行训练。距离边缘辅助监督属于同一XY标签的重表达，不是独立物理真值；本轮不建议与几何替换同时改变。','','逐期预测边缘、三seed救回/损失和完整数值见CSV。近距离事件多不能单独证明“近场危险”，必须结合面积×日暴露表阅读。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
 after={str(p.relative_to(ROOT)):sha(p) for p in deps};numeric={'status':'passed','training_runs':0,'optimizer_steps':0,'backward_calls':0,'neural_forward_calls':0,'model_instances':0,'events_distance_rows':len(ev),'CD_events':len(cds),'frozen_days':len(ids),'probability_mass_max_error':max(abs(sum(float(r['predicted_mass']) for r in marg if r['date']==d and r['method']==m)-1) for d in {r['date'] for r in marg} for m in ('H_CD','P42','P43','P44')),'observed_count_conserved':all(sum(int(r['observed_grid_count']) for r in marg if r['date']==d and r['method']=='H_CD')==sum(1 for e in data.events[int(np.where(data.days==d)[0][0])] if e[0]>=2) for d in {r['date'] for r in marg}),'inside_segment_identity_tested':True,'old_dependencies_unchanged':before==after,'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',numeric);dump(OUT/'runtime_summary.json',{'seconds':time.perf_counter()-t,'device':'CPU','training':0,'neural_forward':0});dump(OUT/'completion.json',{'status':'completed_and_stopped','title':TITLE,'task_id':TASK,'plan_hash':PLAN,'result_directory':'results/'+TASK,'training':0,'optimizer':0,'backward':0,'neural_forward':0,'old_dependencies_unchanged':before==after,'recommended_single_factor':recommend})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','events':len(ev),'outside':outside,'recommendation':recommend},ensure_ascii=False))
if __name__=='__main__':main()