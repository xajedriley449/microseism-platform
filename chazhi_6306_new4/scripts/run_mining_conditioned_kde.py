"""目标日采动条件与工况匹配KDE：有限统计对照唯一入口。"""
import sys,csv,json,hashlib,time,platform,argparse,re
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from domain_data import build_data,LEVELS
from fouryear_data import prior_recent_rate
from run_fouryear_xyz_projection import build_sparse_xyz
from kde_borehole170 import load_layers,assign_layer
from mining_features import groups as history_groups,DAILY,RAW,sha
from mining_conditioned_kde import *
from thesis_plot_style import configure_thesis_style,FULL_WIDTH_CM,CM,save_figure

OUT=ROOT/'results/mining_conditioned_kde';FIG=OUT/'paper_figures';GROUPS=[(x,(i,)) for i,x in enumerate(LEVELS)]+[('C+D',(2,3))]
PROTECTED=('rect5m_xyz_main','rect5m_mining_fusion','kde_borehole170_diagnostic','kde_prior_attribution')
METHOD_CN={'M0':'统一训练先验','MT':'训练期末加权','MC':'目标工况匹配','MTC':'时间×工况匹配'}
def hfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf8');return
 fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def read_rows(p):
 """恢复CSV的显式类型读取；NA保留为None，避免字符串布尔真值。"""
 def value(x):
  x=x.strip()
  if x in ('','NA','NaN','nan'):return None
  if x.lower() in ('true','false'):return x.lower()=='true'
  if re.fullmatch(r'[+-]?\d+',x):return int(x)
  if re.fullmatch(r'[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?',x) or re.fullmatch(r'[+-]?\d+[eE][+-]?\d+',x):return float(x)
  return x
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return [{k:value(v) for k,v in r.items()} for r in csv.DictReader(f)]
def protect():return {str(p.relative_to(ROOT)):hfile(p) for n in PROTECTED for p in (ROOT/'results'/n).rglob('*') if p.is_file()}
def fnum(x):return 'inf' if np.isinf(x) else float(x)
def setup():
 d=build_data();rec=build_sparse_xyz(d,d.z_edges);layers=load_layers();target=target_features(d.days,d.splits['train']);target['days']=d.days;k=ConditionedKDE(d,rec,layers,d.splits['train'],target);mu=prior_recent_rate(d.counts,d.splits['train'])[0];return d,rec,layers,target,k,mu
def mix_prob(k,i,gs,mu,H,h,e):
 z,y,x=e[1:4];rate=sum(mu[i,g] for g in gs);q=[k.event_prob(i,g,z,y,x,H,h) for g in gs];return sum(mu[i,g]*q[j][0] for j,g in enumerate(gs))/rate,sum(mu[i,g]*q[j][1] for j,g in enumerate(gs))/rate
def validate_candidates(d,k,mu):
 rows=[];ids=list(map(int,d.splits['validation']));events=[e for i in ids for e in d.events[i]]
 for H in HS:
  for h in HCONDS:
   loss=0.;ess=[];matched=[];fallback=defaultdict(int)
   for i in ids:
    for g in range(4):
     q=k.prior_stats(i,g,H,h)[3];ess.append(q['ess']);matched.append(q['matched_days']);fallback[q['fallback']]+=1
    for e in d.events[i]:loss-=np.log(k.event_prob(i,e[0],e[1],e[2],e[3],H,h)[0])
   rows.append({'split':'validation','H_days':fnum(H),'h':fnum(h),'events':len(events),'xyz_nll_per_event':loss/len(events),'mean_ess':np.mean(ess),'min_ess':np.min(ess),'mean_matched_days':np.mean(matched),'fallback_counts':json.dumps(fallback,ensure_ascii=False,sort_keys=True)})
 write(OUT/'candidate_validation.csv',rows);sel=select_candidates(rows);payload={'selection_basis':'2022 validation, A/B/C/D原始事件合并XYZ NLL/事件','tie_rule':'更简单，其后更大H/h','post_evaluation_used':False,'methods':{m:{'H_days':q['H_days'],'h':q['h'],'validation_xyz_nll_per_event':q['xyz_nll_per_event']} for m,q in sel.items()}};payload['selection_sha256']=hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest();(OUT/'selection.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8');return payload
def params(x):return (np.inf if x['H_days']=='inf' else float(x['H_days']),np.inf if x['h']=='inf' else float(x['h']))
def eval_spatial(d,k,layers,mu,selection):
 daily=[];ldaily=[];D=[]
 for sp in ('validation','evaluation'):
  for i in map(int,d.splits[sp]):
   actual=np.zeros((4,len(layers)),int)
   for e in d.events[i]:actual[e[0],assign_layer(e[8],layers)]+=1
   for method,s in selection['methods'].items():
    H,h=params(s);comp=[k.components(i,g,H,h,mu[i,g]) for g in range(4)]
    for lev,gs in GROUPS:
     rate=sum(mu[i,g] for g in gs);ev=[e for e in d.events[i] if e[0] in gs];xyz=xy=height=layerloss=0.;lay=sum((comp[g]['layer'] for g in gs),np.zeros(len(layers)));recent=sum((comp[g]['recent'] for g in gs),np.zeros(len(layers)));train=sum((comp[g]['train'] for g in gs),np.zeros(len(layers)));bg=sum((comp[g]['background'] for g in gs),np.zeros(len(layers)))
     for e in ev:
      p,px=mix_prob(k,i,gs,mu,H,h,e);lp=lay[assign_layer(e[8],layers)]/rate;xyz-=np.log(p);xy-=np.log(px);height-=np.log(p/px);layerloss-=np.log(lp)
     daily.append({'date':d.days[i],'split':sp,'method':method,'level':lev,'production_status':d.status[i],'target_advance_group':k.target['rows'][i]['target_advance_group'],'history_group':history_groups(k.target['history'])[i],'target_advance_valid':int(k.target['valid'][i]),'observed':len(ev),'predicted_mu':rate,'xyz_nll_sum':xyz if ev else 'NA','xy_nll_sum':xy if ev else 'NA','conditional_height_nll_sum':height if ev else 'NA','layer_nll_sum':layerloss if ev else 'NA','nll_decomposition_error':xyz-xy-height if ev else 'NA','mean_ess':np.mean([comp[g]['ess'] for g in gs]),'min_matched_days':min(comp[g]['matched_days'] for g in gs),'fallback':'|'.join(sorted({comp[g]['fallback'] for g in gs}))})
     for l,L in enumerate(layers):ldaily.append({'date':d.days[i],'split':sp,'method':method,'level':lev,'layer':L['layer'],'lithology':L['lithology'],'observed':int(actual[list(gs),l].sum()),'predicted':lay[l],'recent':recent[l],'train_prior':train[l],'background':bg[l],'volume_m3':d.areas.sum()*L['thickness_m'],'mu':rate})
    if sp=='evaluation':
     for e in d.events[i]:
      if e[0]!=3:continue
      g,z,y,x,n,row,xx,yy,zz,en,eid=e;l=assign_layer(zz,layers);p,px,fb,info=k.event_prob(i,3,z,y,x,H,h);q=comp[3]
      D.append({'date':d.days[i],'source_row':row,'event_id':eid,'x_m':xx,'y_m':yy,'z_m':zz,'energy_j':en,'layer':layers[l]['layer'],'lithology':layers[l]['lithology'],'method':method,'voxel_probability':p,'xyz_nll':-np.log(p),'xy_probability':px,'conditional_height_probability':p/px,'layer_probability':q['layer'][l]/mu[i,3],'ess':info['ess'],'matched_days':info['matched_days'],'fallback':info['fallback']})
 write(OUT/'daily_spatial_metrics.csv',daily);write(OUT/'layer_daily_metrics.csv',ldaily);write(OUT/'D_events.csv',D);return daily,ldaily,D
def agg_daily(q):
 ev=sum(int(x['observed']) for x in q);out={'days':len(q),'event_days':sum(int(x['observed'])>0 for x in q),'observed_events':ev,'predicted_total':sum(float(x['predicted_mu']) for x in q)}
 for f in ('xyz_nll','xy_nll','conditional_height_nll','layer_nll'):out[f+'_per_event']=sum(float(x[f+'_sum']) for x in q if x['observed'])/ev if ev else 'NA'
 out['max_abs_nll_decomposition_error']=max([abs(float(x['nll_decomposition_error'])) for x in q if x['observed']] or [0]);return out
def spatial_summaries(daily,ldaily):
 metrics=[]
 for key in sorted({(x['split'],x['method'],x['level']) for x in daily}):
  q0=[x for x in daily if (x['split'],x['method'],x['level'])==key]
  for subset,pred in [('all',lambda x:True),('target_valid',lambda x:x['target_advance_valid']==1),('target_missing',lambda x:x['target_advance_valid']==0)]:
   q=[x for x in q0 if pred(x)];metrics.append({'split':key[0],'method':key[1],'level':key[2],'subset':subset,**agg_daily(q)})
 states=[]
 for field,label in [('production_status','production'),('target_advance_group','target_advance'),('history_group','history_Dminus2')]:
  for key in sorted({(x['split'],x['method'],x['level'],x[field]) for x in daily}):
   q=[x for x in daily if (x['split'],x['method'],x['level'],x[field])==key];states.append({'split':key[0],'method':key[1],'level':key[2],'group_type':label,'group':key[3],**agg_daily(q)})
 layer=[]
 for key in sorted({(x['split'],x['method'],x['level'],x['layer']) for x in ldaily}):
  q=[x for x in ldaily if (x['split'],x['method'],x['level'],x['layer'])==key];layer.append({'split':key[0],'method':key[1],'level':key[2],'layer':key[3],'lithology':q[0]['lithology'],'days':len(q),'observed':sum(x['observed'] for x in q),'predicted':sum(x['predicted'] for x in q),'bias':sum(x['predicted']-x['observed'] for x in q),'recent':sum(x['recent'] for x in q),'train_prior':sum(x['train_prior'] for x in q),'background':sum(x['background'] for x in q),'volume_m3':q[0]['volume_m3'],'observed_per_day_per_Mm3':sum(x['observed'] for x in q)/len(q)/(q[0]['volume_m3']/1e6),'predicted_per_day_per_Mm3':sum(x['predicted'] for x in q)/len(q)/(q[0]['volume_m3']/1e6)})
 pairs=[]
 for sp in ('validation','evaluation'):
  for lev,_ in GROUPS:
   z={x['method']:x for x in metrics if x['split']==sp and x['level']==lev and x['subset']=='all'}
   for a,b,c in [('MC','M0','MC_minus_M0'),('MTC','MT','MTC_minus_MT'),('MT','M0','MT_minus_M0'),('MTC','M0','MTC_minus_M0')]:pairs.append({'split':sp,'level':lev,'contrast':c,**{f'delta_{f}':float(z[a][f])-float(z[b][f]) for f in ('xyz_nll_per_event','xy_nll_per_event','conditional_height_nll_per_event','layer_nll_per_event')}})
 write(OUT/'spatial_metrics.csv',metrics);write(OUT/'metrics_by_mining_state.csv',states);write(OUT/'layer_summary.csv',layer);write(OUT/'paired_differences.csv',pairs);return metrics,states,layer,pairs
def count_experiment(d,target,mu):
 rows=[];daily=[];coefs=[];pred={'b_g':mu}
 for name,inc in [('T0',False),('T1',True)]:
  c,r=fit_counts(d,target,inc);pred[name]=predict_counts(d,target,c,inc)
  for x in r:x['method']=name;x['level']=LEVELS[int(x['level'])];coefs.append(x)
 actual=d.counts.sum((2,3),dtype=np.float64)
 for sp in ('validation','evaluation'):
  ids=np.asarray(d.splits[sp],int)
  for name,m in pred.items():
   for lev,gs in GROUPS:
    y=actual[ids][:,gs].sum(1);p=m[ids][:,gs].sum(1)
    for subset,mask in [('all',np.ones(len(ids),bool)),('target_valid',target['valid'][ids]),('target_missing',~target['valid'][ids])]:rows.append({'split':sp,'method':name,'level':lev,'subset':subset,'days':int(mask.sum()),**count_scores(y[mask],p[mask])})
    for ii,yy,pp in zip(ids,y,p):daily.append({'date':d.days[ii],'split':sp,'method':name,'level':lev,'observed':yy,'predicted_mu':pp,'production_status':d.status[ii],'target_advance_group':target['rows'][ii]['target_advance_group'],'history_group':history_groups(target['history'])[ii]})
 write(OUT/'count_coefficients.csv',coefs);write(OUT/'count_metrics.csv',rows);write(OUT/'count_daily_predictions.csv',daily);return rows,daily,coefs
def support(d,target):
 out=[]
 for sp,ids in d.splits.items():
  ids=np.asarray(ids,int)
  for state in ('all','valid','zero','positive','missing'):
   m=np.ones(len(ids),bool) if state=='all' else target['valid'][ids] if state=='valid' else target['valid'][ids]&(target['advance'][ids]==0) if state=='zero' else target['valid'][ids]&(target['advance'][ids]>0) if state=='positive' else ~target['valid'][ids]
   out.append({'split':sp,'target_state':state,'days':int(m.sum()),'events':int(d.counts[ids[m]].sum())})
 write(OUT/'target_mining_features.csv',target['rows']);write(OUT/'data_support_summary.csv',out);return out
def plots(d,target,count_rows,count_daily,spatial,layer,selection,k,mu):
 FIG.mkdir(exist_ok=True);configure_thesis_style();dates=np.asarray(d.days,dtype='datetime64[D]');adv=np.where(target['valid'],target['advance'],np.nan);fig,ax=plt.subplots(2,1,figsize=(FULL_WIDTH_CM*CM,8*CM),sharex=True,layout='constrained');ax[0].plot(dates,adv,lw=.6);ax[0].set_ylabel('目标日实际进尺（m）');ax[1].plot(dates,np.where(target['history'][:,7]>0,target['history'][:,2],np.nan),lw=.6);ax[1].set_ylabel('D-8…D-2累计进尺\n规范化S7');
 for a in ax:
  a.axvline(np.datetime64('2022-01-01'),c='gray',ls='--');a.axvline(np.datetime64('2023-01-01'),c='gray',ls='--')
 save_figure(fig,FIG/'01_目标与历史进尺时间图');plt.close(fig)
 fig,axs=plt.subplots(2,1,figsize=(FULL_WIDTH_CM*CM,8*CM),sharex=True,layout='constrained')
 for a,lev in zip(axs,('C','C+D')):
  q=[x for x in count_daily if x['split']=='evaluation' and x['level']==lev];
  for name,c in zip(('b_g','T0','T1'),('#777','#2b6cb0','#dd6b20')):
   z=[x for x in q if x['method']==name];a.plot(np.asarray([x['date'] for x in z],dtype='datetime64[D]'),[x['predicted_mu'] for x in z],lw=.7,label=name,c=c)
  z=[x for x in q if x['method']=='T1'];a.plot(np.asarray([x['date'] for x in z],dtype='datetime64[D]'),[x['observed'] for x in z],c='black',lw=.6,label='实际');a.set_ylabel(f'{lev} 次数/日')
 axs[0].legend(ncol=4,fontsize=7);save_figure(fig,FIG/'02_C与C加D日总量');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6*CM),layout='constrained');methods=('M0','MT','MC','MTC')
 for ax,sp in zip(axs,('validation','evaluation')):
  q=[x for x in spatial if x['split']==sp and x['level']=='C+D' and x['subset']=='all'];base=next(x for x in q if x['method']=='M0')
  ax.bar(np.arange(4)-.18,[float(next(x for x in q if x['method']==m)['xyz_nll_per_event'])-float(base['xyz_nll_per_event']) for m in methods],.36,label='XYZ');ax.bar(np.arange(4)+.18,[float(next(x for x in q if x['method']==m)['conditional_height_nll_per_event'])-float(base['conditional_height_nll_per_event']) for m in methods],.36,label='条件高度');ax.axhline(0,c='k',lw=.5);ax.set_xticks(range(4),methods);ax.set_title(sp);ax.set_ylabel('相对M0的NLL/事件')
 axs[0].legend();save_figure(fig,FIG/'03_空间NLL差异');plt.close(fig)
 fig,axs=plt.subplots(2,1,figsize=(FULL_WIDTH_CM*CM,9*CM),layout='constrained');L=sorted({x['layer'] for x in layer});labels=[f"L{x['layer']}\n{x['lithology']}" for x in sorted([z for z in layer if z['split']=='evaluation' and z['method']=='M0' and z['level']=='C+D'],key=lambda z:z['layer'])]
 for ax,use,title in [(axs[0],L,'全层'),(axs[1],[x for x in L if x>=14],'L14—L20')]:
  xx=np.arange(len(use));baseq=[x for x in layer if x['split']=='evaluation' and x['level']=='C+D'];obs=[next(x['observed'] for x in baseq if x['method']=='M0' and x['layer']==l) for l in use];ax.plot(xx,obs,'ko-',label='实际')
  for m in methods:ax.plot(xx,[next(x['predicted'] for x in baseq if x['method']==m and x['layer']==l) for l in use],'o-',ms=3,label=m)
  ax.set_xticks(xx,[labels[L.index(l)] for l in use],fontsize=6);ax.set_ylabel('后期预计/实际次数');ax.set_title(title)
 axs[0].legend(ncol=5,fontsize=6);save_figure(fig,FIG/'04_逐层实际与预计');plt.close(fig)
 # 预定案例：最早合法零/正进尺且C+D有事件。
 cases=[]
 for kind in ('zero','positive'):
  z=next((int(i) for i in d.splits['evaluation'] if target['valid'][i] and ((target['advance'][i]==0)==(kind=='zero')) and d.counts[i,2:].sum()>0),None)
  if z is not None:cases.append((kind,z))
 src=[]
 for kind,i in cases:
  dense_cache={}
  for m in methods:
   ph=params(selection['methods'][m]);dense_cache.setdefault(ph,k.dense(i,*ph))
  fields={m:sum(mu[i,g]*dense_cache[params(selection['methods'][m])][g] for g in (2,3)) for m in methods};vmax=max(max(v.sum(1).max(),v.sum(2).max()) for v in fields.values());fig,axs=plt.subplots(2,4,figsize=(FULL_WIDTH_CM*CM,7*CM),layout='constrained');mesh=None
  for j,m in enumerate(methods):
   f=fields[m];mesh=axs[0,j].pcolormesh(d.x_edges,d.z_edges,f.sum(1),vmin=0,vmax=vmax,cmap='Blues');axs[1,j].pcolormesh(d.y_edges,d.z_edges,f.sum(2),vmin=0,vmax=vmax,cmap='Blues');axs[0,j].set_title(METHOD_CN[m])
   ev=[e for e in d.events[i] if e[0] in (2,3)];axs[0,j].scatter([e[6] for e in ev],[e[8] for e in ev],c='red',s=10,marker='x');axs[1,j].scatter([e[7] for e in ev],[e[8] for e in ev],c='red',s=10,marker='x');src.append({'date':d.days[i],'case':kind,'method':m,'advance_m':target['advance'][i],'events':len(ev),'xz_sum':f.sum(),'yz_sum':f.sum()})
   for a in (axs[0,j],axs[1,j]):
    for L in k.layers:a.axhline(L['bottom_z_m'],color='#666666',lw=.25,alpha=.45)
   axs[0,j].set_xlabel('X（m）');axs[1,j].set_xlabel('Y（m）')
  axs[0,0].set_ylabel('Z（m）');axs[1,0].set_ylabel('Z（m）');fig.colorbar(mesh,ax=axs,label='C+D预计次数投影');fig.suptitle(f"{d.days[i]}｜{'零进尺' if kind=='zero' else '正进尺'}｜C+D投影（非切片）");save_figure(fig,FIG/f'05_{d.days[i]}_{kind}_四方法投影');plt.close(fig)
 write(FIG/'plot_source_count_metrics.csv',count_rows);write(FIG/'plot_source_spatial_metrics.csv',spatial);write(FIG/'plot_source_layers.csv',layer);write(FIG/'plot_source_cases.csv',src);(FIG/'captions_中文.md').write_text('01：目标日实际进尺是计划完全实现条件；缺口为未知，不是零。历史S7仅用D-8至D-2。\n02：T0含历史采动与目标有效性，T1再加目标日进尺数值；与空间实验分开。\n03：固定b_g下空间NLL差异，负值优于M0。\n04：完整层序及预先关注L14—L20；层序为170孔水平延伸假设。\n05：预先按工况和事件存在性选择的XZ/YZ投影，投影不是切片，四方法共同色标。\n',encoding='utf8')
def report(count,spatial,pairs,selection,support_rows):
 def cm(sp,m,lev='C+D'):return next(x for x in count if x['split']==sp and x['method']==m and x['level']==lev and x['subset']=='all')
 def sm(sp,m,lev='C+D'):return next(x for x in spatial if x['split']==sp and x['method']==m and x['level']==lev and x['subset']=='all')
 def delta(sp,a,b,f):return float(sm(sp,a)[f])-float(sm(sp,b)[f])
 t0v,t1v,t0e,t1e=cm('validation','T0'),cm('validation','T1'),cm('evaluation','T0'),cm('evaluation','T1');mc=selection['methods']['MC'];mtc=selection['methods']['MTC']
 text=f"""# 目标日采动条件与工况匹配KDE：有限统计对照

> 本轮为目标日实际进尺作为“计划完全实现条件”的条件历史评价，不是可提前获得计划的盲测；实绩可能含当日微震触发停产的反馈。Z绝对基准、定位精度、监测与日报完整性仍为pending-data，170孔水平层序是授权假设。

## 直接回答
1. **每日总量**：T1相对T0的C+D日MAE变化，验证为{t1v['daily_mae']-t0v['daily_mae']:+.4f}，后期为{t1e['daily_mae']-t0e['daily_mae']:+.4f}；Poisson NLL变化分别为{t1v['poisson_nll_per_day']-t0v['poisson_nll_per_day']:+.4f}/{t1e['poisson_nll_per_day']-t0e['poisson_nll_per_day']:+.4f}。发生Brier按`(1-exp(-mu)-1[y>0])²`计算。T0并非无采动基线，它含D-8…D-2历史采动和目标日有效性。
2. **空间分配**：MC相对M0的C+D XYZ NLL变化，验证/后期为{delta('validation','MC','M0','xyz_nll_per_event'):+.4f}/{delta('evaluation','MC','M0','xyz_nll_per_event'):+.4f}；MTC相对MT为{delta('validation','MTC','MT','xyz_nll_per_event'):+.4f}/{delta('evaluation','MTC','MT','xyz_nll_per_event'):+.4f}。空间比较的每日总量固定为相同b_g，因此这些变化不能称总量改善。
3. **验证选择**：MC选H=∞、h={mc['h']}；MTC选H={mtc['H_days']}、h={mtc['h']}。选择只看2022年A/B/C/D原始事件合并XYZ NLL，冻结SHA见`selection.json`，后期未参与选参。若h=∞，即验证选择退回不使用工况。
4. **层位与取舍**：完整15层、L14—L20和L18均在`layer_summary.csv`中；降低某层预计量不自动等于改善，须与全区XYZ/层位NLL和其他层重分配合看。
5. **是否支持神经融合**：本轮只给出轻量总量条件和固定质量空间先验的有限证据；总量与空间来自两个独立受控问题，未验证最终联合模型，不能自动启动神经网络训练。

## 固定边界
- 完整长方体5m域；XY=80m、Z=10m、truncate=4、99%核+1%体积背景；事件历史D-9…D-1，采动历史D-8…D-2。
- 9候选仅H∈{{90,365,∞}}、h∈{{0.5,1,∞}}；无后期调参、无带宽搜索、无神经训练、无HTML。
- MC/MTC保持卷积和真实体积处理后的训练先验总质量；C+D先合并lambda。无事件组位置NLL为NA。
- 本轮不计算面积/体积覆盖率，不声称覆盖率改善；条件关联不解释为采动因果或岩层物理机制。
""";(OUT/'README_中文.md').write_text(text,encoding='utf8')
def manifest():
 from PIL import Image
 rows=[]
 for p in sorted(FIG.iterdir()):
  if p.is_file() and p.name!='figure_manifest.csv':
   r={'file':p.name,'sha256':hfile(p),'paper_width_cm':15.8,'static':True,'dpi_x':'NA','pixels':'NA','opaque':'NA'}
   if p.suffix=='.png':im=Image.open(p);r.update({'dpi_x':im.info.get('dpi',(0,))[0],'pixels':f'{im.width}x{im.height}','opaque':im.mode!='RGBA' or im.getextrema()[-1][0]==255})
   rows.append(r)
 write(FIG/'figure_manifest.csv',rows);files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{hfile(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8')
def verify_only(state):
 d,rec,layers,target,k,mu=state;assert sha(RAW)=='508f59eb8b829472593278501c73a1254cef4d954bdf790c1f7f0ba1d52858f3' and sha(DAILY)=='ef00172cbac60729a412769ccefbaef575a1343914f85abe9a041c88154aca00';assert k.train_index_hash==hashlib.sha256(np.asarray(d.splits['train'],np.int64).tobytes()).hexdigest();return {'events':d.metadata['selected_events'],'target_valid_train':int(target['valid'][d.splits['train']].sum()),'target_zero_train':int((target['valid'][d.splits['train']]&(target['advance'][d.splits['train']]==0)).sum()),'target_missing_all':int((~target['valid']).sum()),'train_index_sha256':k.train_index_hash,'q95':target['meta']['target_q95_train_advance_m'],'positive_median':target['meta']['positive_train_median_m']}
def audit_existing(daily,spatial,D):
 """只核验已落盘核心表，不改写数值结果。"""
 assert len({(x['date'],x['split'],x['method'],x['level']) for x in daily})==len(daily)
 assert len({(x['split'],x['method'],x['level'],x['subset']) for x in spatial})==len(spatial)
 assert len({x['source_row'] for x in D})==10 and {x['method'] for x in D}=={'M0','MT','MC','MTC'}
 assert max(float(x['max_abs_nll_decomposition_error']) for x in spatial)<1e-10
 by=defaultdict(set)
 for x in daily:by[(x['date'],x['level'])].add(round(float(x['predicted_mu']),12))
 assert max(map(len,by.values()))==1
 for rows in (daily,spatial,D):
  for x in rows:
   for v in x.values():
    if isinstance(v,float):assert np.isfinite(v)
 return {'daily_rows':len(daily),'spatial_rows':len(spatial),'D_rows':len(D),'D_unique_events':len({x['source_row'] for x in D}),'four_methods_same_mu':True,'max_nll_decomposition_error':max(float(x['max_abs_nll_decomposition_error']) for x in spatial)}
def finalize_only():
 """从冻结选择和核心CSV续接制图/报告/审计；不选参、不拟合、不评价。"""
 t0=time.perf_counter();snapshot=json.loads((OUT/'recovery_takeover_hashes.json').read_text(encoding='utf8'));before={n:hfile(OUT/n) for n in snapshot['files']};old=protect()
 selection=json.loads((OUT/'selection.json').read_text(encoding='utf8'));assert selection['selection_sha256']=='af9f2bab81d4af1d3a85fd3e0df0fc24dfeaf193f473df866deb9124f7e2d102'
 count=read_rows(OUT/'count_metrics.csv');countdaily=read_rows(OUT/'count_daily_predictions.csv');spatial=read_rows(OUT/'spatial_metrics.csv');layer=read_rows(OUT/'layer_summary.csv');daily=read_rows(OUT/'daily_spatial_metrics.csv');D=read_rows(OUT/'D_events.csv');support_rows=read_rows(OUT/'data_support_summary.csv');checks=audit_existing(daily,spatial,D)
 d,rec,layers,target,k,mu=setup();base=verify_only((d,rec,layers,target,k,mu));plots(d,target,count,countdaily,spatial,layer,selection,k,mu);report(count,spatial,read_rows(OUT/'paired_differences.csv'),selection,support_rows)
 after={n:hfile(OUT/n) for n in snapshot['files']};assert before==after;old2=protect();assert old==old2
 cfg={'protocol':'mining_conditioned_kde_v1','recovery_mode':'finalize_only','core_csv_reused':True,'selection_reused':True,'selection_sha256':selection['selection_sha256'],'source':d.metadata,'production_daily_sha256':sha(DAILY),'production_raw_sha256':sha(RAW),'target_actual_as_plan':True,'forecast_type':'conditional_retrospective','spatial':{'xy_m':80,'z_m':10,'truncate':4,'recent':'D-9..D-1','background':.01,'mu':'fixed b_g'},'training_neural':False,'execution':'CPU float64','python':platform.python_version()};(OUT/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
 numeric={**base,**checks,'finalize_elapsed_seconds':time.perf_counter()-t0,'core_hashes_unchanged_during_recovery':True,'selection_frozen_before_evaluation':True,'pending_data':'目标日实绩可用性、日报真实发布时间、Z绝对基准、定位精度与监测完整性未核实'};(OUT/'numeric_audit.json').write_text(json.dumps(numeric,ensure_ascii=False,indent=2),encoding='utf8');(OUT/'protection_audit.json').write_text(json.dumps({'recovery_snapshot_type':snapshot['snapshot_type'],'core_files_unchanged':before==after,'protected_files':len(old),'protected_unchanged':old==old2,'sha256':old},ensure_ascii=False,indent=2),encoding='utf8');manifest();return numeric
def run():
 t0=time.perf_counter();old=protect();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);state=setup();d,rec,layers,target,k,mu=state;audit=verify_only(state);support_rows=support(d,target);selection=validate_candidates(d,k,mu);frozen=json.loads((OUT/'selection.json').read_text(encoding='utf8'));assert frozen['selection_sha256']==selection['selection_sha256'];count,countdaily,coef=count_experiment(d,target,mu);daily,ldaily,D=eval_spatial(d,k,layers,mu,frozen);spatial,states,layer,pairs=spatial_summaries(daily,ldaily);plots(d,target,count,countdaily,spatial,layer,frozen,k,mu);report(count,spatial,pairs,frozen,support_rows)
 old2=protect();assert old==old2;cfg={'protocol':'mining_conditioned_kde_v1','source':d.metadata,'production_daily_sha256':sha(DAILY),'production_raw_sha256':sha(RAW),'target_actual_as_plan':True,'forecast_type':'conditional_retrospective','spatial':{'xy_m':80,'z_m':10,'truncate':4,'recent':'D-9..D-1','background':.01,'mu':'fixed b_g','candidates':{'H_days':[90,365,'inf'],'h':[.5,1,'inf']}},'count':{'models':['T0','T1'],'penalty':.01,'optimizer':'L-BFGS-B','maxiter':500,'dtype':'float64'},'selection_sha256':frozen['selection_sha256'],'training_neural':False,'execution':'CPU float64','python':platform.python_version()};(OUT/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8');numeric={**audit,'elapsed_seconds':time.perf_counter()-t0,'D_unique_events':len({x['source_row'] for x in D}),'max_nll_decomposition_error':max(float(x['max_abs_nll_decomposition_error']) for x in spatial),'protected_files':len(old),'protected_unchanged':old==old2,'selection_frozen_before_evaluation':True,'pending_data':'目标日实绩可用性、日报真实发布时间、Z绝对基准、定位精度与监测完整性未核实'};(OUT/'numeric_audit.json').write_text(json.dumps(numeric,ensure_ascii=False,indent=2),encoding='utf8');(OUT/'protection_audit.json').write_text(json.dumps({'files':len(old),'unchanged':old==old2,'sha256':old},ensure_ascii=False,indent=2),encoding='utf8');manifest()
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--verify-only',action='store_true');g.add_argument('--finalize-only',action='store_true');a=p.parse_args()
 if a.finalize_only:q=finalize_only()
 elif a.verify_only:q=verify_only(setup())
 else:q=run()
 print(json.dumps(q,ensure_ascii=False))
if __name__=='__main__':main()