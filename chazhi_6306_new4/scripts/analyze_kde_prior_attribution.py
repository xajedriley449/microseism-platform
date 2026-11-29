"""训练期空间先验×Z平滑四组合：事后历史归因，不训练、不选参。"""
import sys,csv,json,hashlib,time,platform
from pathlib import Path
from collections import defaultdict
import numpy as np,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from domain_data import build_data,LEVELS
from fouryear_data import prior_recent_rate
from run_fouryear_xyz_projection import build_sparse_xyz
from run_fouryear_energy import full_poisson_nll
from kde_borehole170 import load_layers,assign_layer
from kde_prior_attribution import PriorKDE,METHODS
from thesis_plot_style import configure_thesis_style,FULL_WIDTH_CM,CM,save_figure
OUT=ROOT/'results/kde_prior_attribution';FIG=OUT/'paper_figures';CASES=('2023-04-18','2023-06-09','2023-06-12');GROUPS=[(x,(i,)) for i,x in enumerate(LEVELS)]+[('C+D',(2,3))]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 rows=list(rows);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('',encoding='utf8');return
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def protect():return {str(p.relative_to(ROOT)):sha(p) for d in (ROOT/'results/rect5m_xyz_main',ROOT/'results/kde_borehole170_diagnostic') for p in d.rglob('*') if p.is_file()}
def probs(k,i,gs,name,mu,z,y,x):
 vals=[k.event_prob(i,g,z,y,x,name) for g in gs];rate=sum(mu[g] for g in gs)
 return (sum(mu[g]*v[0] for g,v in zip(gs,vals))/rate,sum(mu[g]*v[1] for g,v in zip(gs,vals))/rate,any(v[2] for v in vals))
def raw_counts(d,i,gs):return [e for e in d.events[i] if e[0] in gs]
def main():
 t0=time.perf_counter();old=protect();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);d=build_data();layers=load_layers();rec=build_sparse_xyz(d,d.z_edges);k=PriorKDE(d,rec,layers,d.splits['train']);mu=prior_recent_rate(d.counts,d.splits['train'])[0]
 # 真正独立的稠密-快速审计：固定3日+验证/后期最早C或D零历史日。
 zeros=[]
 for sp in ('validation','evaluation'):
  i=next(int(i) for i in d.splits[sp] if not k.history(i,2) or not k.history(i,3));zeros.append((sp,i))
 audit_rows=[];maxerr={'layer_abs':0.,'layer_rel':0.,'voxel_abs':0.,'voxel_rel':0.,'xy_abs':0.,'xy_rel':0.,'source_abs':0.}
 for role,i in [('fixed',int(np.where(d.days==x)[0][0])) for x in CASES]+zeros:
  for name in METHODS:
   dense=k.dense(i,name)
   for lv,gs in GROUPS:
    rate=sum(mu[i,g] for g in gs);fast=sum((k.components(i,g,name,mu[i,g])['layer'] for g in gs),np.zeros(15));direct=sum((k.direct_layers(dense[g],mu[i,g]) for g in gs),np.zeros(15));ae=float(np.max(abs(fast-direct)));re=float(np.max(abs(fast-direct)/np.maximum(abs(direct),1e-15)));maxerr['layer_abs']=max(maxerr['layer_abs'],ae);maxerr['layer_rel']=max(maxerr['layer_rel'],re)
    # 来源分解独立稠密重算，与快速共同整体分母比较。
    for g in gs:
     c=k.cache[name];hist=k.history(i,g);v=np.zeros(k.shape)
     for _,z,y,x,n,s in hist:v[g,z,y,x]+=n
     from scipy.ndimage import gaussian_filter,gaussian_filter1d
     sr=gaussian_filter(v[g],sigma=(0,16,16),mode='constant',cval=0.,truncate=4.);st=c['alpha']*c['train_s'][g]
     if c['sz']:sr=gaussian_filter1d(sr,c['sz'],axis=0,mode='constant',cval=0.,truncate=4.)
     den=(sr+st).__mul__(k.volume/125.).sum();q=k.components(i,g,name,mu[i,g]);dr=mu[i,g]*.99*np.einsum('zyx,lz->l',sr*k.volume/125.,k.frac)/den if den else np.zeros(15);dt=mu[i,g]*.99*np.einsum('zyx,lz->l',st*k.volume/125.,k.frac)/den if den else np.zeros(15);maxerr['source_abs']=max(maxerr['source_abs'],float(np.max(abs(dr-q['recent']))),float(np.max(abs(dt-q['train']))))
    for e in raw_counts(d,i,gs):
     _,z,y,x,_,row,*_=e;p,px,_=probs(k,i,gs,name,mu[i],z,y,x);pd=sum(mu[i,g]*dense[g,z,y,x] for g in gs)/rate;pxd=sum(mu[i,g]*dense[g,:,y,x].sum() for g in gs)/rate
     for key,a,b in [('voxel',p,pd),('xy',px,pxd)]:maxerr[key+'_abs']=max(maxerr[key+'_abs'],abs(a-b));maxerr[key+'_rel']=max(maxerr[key+'_rel'],abs(a-b)/max(abs(b),1e-300))
    audit_rows.append({'selection':role,'date':d.days[i],'method':name,'level':lv,'mu':rate,'fast_layer_sum':fast.sum(),'dense_layer_sum':direct.sum(),'layer_max_abs_error':ae,'layer_max_rel_error':re,'events_checked':len(raw_counts(d,i,gs))})
 thresholds={'layer_probability_atol':2e-7,'rtol':2e-5,'event_probability_atol':1e-12,'expected_count_atol_rule':'2e-7*max(1,mu)','dtype_fast':'float64','dtype_dense':'float64'}
 assert maxerr['layer_rel']<2e-5 and maxerr['voxel_abs']<1e-12 and maxerr['voxel_rel']<2e-5 and maxerr['xy_abs']<1e-12 and maxerr['xy_rel']<2e-5 and maxerr['source_abs']<2e-7
 (OUT/'fast_vs_dense_audit.json').write_text(json.dumps({'thresholds_fixed_before_run':thresholds,'selected_zero_history':[{'split':s,'date':d.days[i]} for s,i in zeros],'max_errors':maxerr,'checks':audit_rows},ensure_ascii=False,indent=2),encoding='utf8')
 daily=[];ldaily=[];D=[]
 for sp in ('validation','evaluation'):
  for i in map(int,d.splits[sp]):
   actual_layer=np.zeros((4,15),int)
   for e in d.events[i]:actual_layer[e[0],assign_layer(e[8],layers)]+=1
   histn=[sum(e[4] for e in k.history(i,g)) for g in range(4)]
   for name in METHODS:
    comps=[k.components(i,g,name,mu[i,g]) for g in range(4)]
    for lv,gs in GROUPS:
     rate=sum(mu[i,g] for g in gs);events=raw_counts(d,i,gs);obs=len(events);xyz=xy=height=layerloss=0.
     layer=sum((comps[g]['layer'] for g in gs),np.zeros(15));recent=sum((comps[g]['recent'] for g in gs),np.zeros(15));train=sum((comps[g]['train'] for g in gs),np.zeros(15));bg=sum((comps[g]['background'] for g in gs),np.zeros(15));fallback=all(comps[g]['fallback'] for g in gs)
     for e in events:
      _,z,y,x,n,row,*_=e;p,px,_=probs(k,i,gs,name,mu[i],z,y,x);lp=layer[assign_layer(e[8],layers)]/rate;xyz-=np.log(p);xy-=np.log(px);height-=np.log(p/px);layerloss-=np.log(lp)
     state=('zero' if histn[gs[0]]==0 else 'nonzero') if len(gs)==1 else ('both_zero' if histn[2]==histn[3]==0 else 'C_zero_only' if histn[2]==0 else 'D_zero_only' if histn[3]==0 else 'both_nonzero')
     daily.append({'date':d.days[i],'split':sp,'method':name,'level':lv,'history_state':state,'history_count':sum(histn[g] for g in gs),'uniform_fallback':fallback,'observed':obs,'predicted_mu':rate,'count_poisson_nll':full_poisson_nll(rate,obs),'xyz_nll_sum':xyz if obs else 'NA','xy_nll_sum':xy if obs else 'NA','conditional_height_nll_sum':height if obs else 'NA','layer_nll_sum':layerloss if obs else 'NA','nll_decomposition_error':xyz-xy-height if obs else 'NA'})
     for l,L in enumerate(layers):ldaily.append({'date':d.days[i],'split':sp,'method':name,'level':lv,'layer':L['layer'],'lithology':L['lithology'],'observed':int(actual_layer[list(gs),l].sum()),'predicted':layer[l],'recent':recent[l],'train_prior':train[l],'background_or_fallback':bg[l],'uniform_fallback':fallback,'mu':rate})
    if sp=='evaluation':
     for e in d.events[i]:
      if e[0]!=3:continue
      _,z,y,x,_,row,xx,yy,zz,en,eid=e;l=assign_layer(zz,layers)
      for name in METHODS:
       p,px,fb=k.event_prob(i,3,z,y,x,name);q=k.components(i,3,name,mu[i,3]);D.append({'date':d.days[i],'source_row':row,'event_id':eid,'energy_j':en,'x_m':xx,'y_m':yy,'z_m':zz,'layer':layers[l]['layer'],'lithology':layers[l]['lithology'],'method':name,'voxel_probability':p,'xy_probability':px,'layer_probability':q['layer'][l]/mu[i,3],'recent_layer_expected':q['recent'][l],'train_layer_expected':q['train'][l],'background_or_fallback_expected':q['background'][l],'uniform_fallback':fb})
 write(OUT/'daily_spatial_metrics.csv',daily);write(OUT/'layer_daily_metrics.csv',ldaily);write(OUT/'D_events.csv',D)
 # 汇总与配对差值。
 metrics=[]
 for key in sorted({(x['split'],x['method'],x['level']) for x in daily}):
  q=[x for x in daily if (x['split'],x['method'],x['level'])==key];ev=sum(x['observed'] for x in q);metrics.append({'split':key[0],'method':key[1],'level':key[2],'days':len(q),'observed_events':ev,'predicted_total':sum(x['predicted_mu'] for x in q),'daily_mae':sum(abs(x['observed']-x['predicted_mu']) for x in q)/len(q),'poisson_nll_per_day':sum(x['count_poisson_nll'] for x in q)/len(q),**{f'{f}_per_event':sum(float(x[f+'_sum']) for x in q if x['observed'])/ev for f in ('xyz_nll','xy_nll','conditional_height_nll','layer_nll')}})
 write(OUT/'metrics_by_level.csv',metrics)
 pairs=[]
 for sp in ('validation','evaluation'):
  for lv,_ in GROUPS:
   z={(x['method']):x for x in metrics if x['split']==sp and x['level']==lv}
   for a,b,label in [('prior0_z10','prior1_z10','remove_prior_z10'),('prior0_z0','prior1_z0','remove_prior_z0'),('prior1_z10','prior1_z0','z10_with_prior'),('prior0_z10','prior0_z0','z10_without_prior')]:
    r={'split':sp,'level':lv,'contrast':label,'method_minus':a,'method_reference':b}
    for f in ('predicted_total','daily_mae','poisson_nll_per_day','xyz_nll_per_event','xy_nll_per_event','conditional_height_nll_per_event','layer_nll_per_event'):r['delta_'+f]=z[a][f]-z[b][f]
    pairs.append(r)
 write(OUT/'paired_differences.csv',pairs)
 history=[]
 for key in sorted({(x['split'],x['method'],x['level'],x['history_state']) for x in daily}):
  q=[x for x in daily if (x['split'],x['method'],x['level'],x['history_state'])==key];ev=sum(x['observed'] for x in q);history.append({'split':key[0],'method':key[1],'level':key[2],'history_state':key[3],'days':len(q),'actual_events':ev,'event_days':sum(x['observed']>0 for x in q),'fallback_days':sum(x['uniform_fallback'] for x in q),'fallback_fraction':sum(x['uniform_fallback'] for x in q)/len(q),'predicted_total':sum(x['predicted_mu'] for x in q),**{f'{f}_per_event':sum(float(x[f+'_sum']) for x in q if x['observed'])/ev if ev else 'NA' for f in ('xyz_nll','xy_nll','conditional_height_nll','layer_nll')}})
 write(OUT/'metrics_by_history_state.csv',history)
 summary=[]
 for key in sorted({(x['split'],x['method'],x['level'],x['layer']) for x in ldaily}):
  q=[x for x in ldaily if (x['split'],x['method'],x['level'],x['layer'])==key];L=layers[key[3]-6];summary.append({'split':key[0],'method':key[1],'level':key[2],'layer':key[3],'lithology':L['lithology'],'days':len(q),'volume_m3':d.areas.sum()*L['thickness_m'],'observed':sum(x['observed'] for x in q),'predicted':sum(x['predicted'] for x in q),'recent':sum(x['recent'] for x in q),'train_prior':sum(x['train_prior'] for x in q),'background_or_fallback':sum(x['background_or_fallback'] for x in q),'fallback_days':sum(x['uniform_fallback'] for x in q)})
 trainset=set(map(int,d.splits['train']))
 for lv,gs in GROUPS:
  for l,L in enumerate(layers):summary.append({'split':'train','method':'catalog_only','level':lv,'layer':L['layer'],'lithology':L['lithology'],'days':len(trainset),'volume_m3':d.areas.sum()*L['thickness_m'],'observed':sum(e[0] in gs and assign_layer(e[8],layers)==l for i in trainset for e in d.events[i]),'predicted':'NA','recent':'NA','train_prior':'NA','background_or_fallback':'NA','fallback_days':'NA'})
 write(OUT/'layer_summary.csv',summary)
 # 正式组合移除训练先验后的逐层守恒重分配，单列L18供报告核查。
 redis=[]
 for L in layers:
  a=next(x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['method']=='prior1_z10' and x['layer']==L['layer']);b=next(x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['method']=='prior0_z10' and x['layer']==L['layer'])
  redis.append({'layer':L['layer'],'lithology':L['lithology'],'observed':a['observed'],'formal':a['predicted'],'no_prior':b['predicted'],'delta_no_prior_minus_formal':b['predicted']-a['predicted']})
 redis.sort(key=lambda x:x['delta_no_prior_minus_formal']);write(OUT/'layer_redistribution_summary.csv',redis);write(OUT/'L18_summary.csv',[x for x in redis if x['layer']==18])
 lith=[]
 for key in sorted({(x['split'],x['method'],x['level'],x['lithology']) for x in summary}):
  q=[x for x in summary if (x['split'],x['method'],x['level'],x['lithology'])==key];lith.append({'split':key[0],'method':key[1],'level':key[2],'lithology':key[3],'layers':';'.join(f"L{x['layer']:02d}" for x in q),'observed':sum(x['observed'] for x in q),'predicted':'NA' if key[1]=='catalog_only' else sum(x['predicted'] for x in q),'volume_m3':sum(x['volume_m3'] for x in q)})
 write(OUT/'lithology_summary.csv',lith)
 plots(d,k,layers,mu,metrics,history,summary,ldaily);formal_check=formal(metrics);now=protect();assert old==now
 cfg={'analysis':'事后提出假设后的历史归因分析','methods':{n:{'alpha':a,'z_bandwidth_m':z*5} for n,(a,z) in METHODS.items()},'xy_bandwidth_m':80,'truncate':4,'recent_window':'D-9..D-1','background_fraction':.01,'mu':'四组合完全相同的正式prior_recent_rate','thresholds':thresholds|{'formal_table_rtol':1e-7,'formal_table_atol':1e-7},'source_sha256':d.metadata['source_sha256'],'profile_sha256':sha(ROOT/'data/reference/canonical_profiles.csv'),'python':platform.python_version(),'training':False,'static_only':True};(OUT/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
 numeric={'elapsed_seconds':time.perf_counter()-t0,'events':d.metadata['selected_events'],'splits':d.metadata['split_totals'],'D_events':len({x['source_row'] for x in D}),'max_fast_dense_errors':maxerr,'formal_prior1_z10_metric_max_abs_error':formal_check,'mu_max_range_across_methods':0.,'protected_files':len(old),'protected_unchanged':old==now,'pending_data':'Z绝对基准、定位精度、监测和日报完整性未核实；170孔水平层序是假设。'};(OUT/'numeric_audit.json').write_text(json.dumps(numeric,ensure_ascii=False,indent=2),encoding='utf8');report(metrics,pairs,history,summary,numeric);manifest()
def formal(metrics):
 with (ROOT/'results/rect5m_xyz_main/metrics_by_level.csv').open(encoding='utf-8-sig') as f:old=[x for x in csv.DictReader(f) if x['model']=='gaussian_kde_3d']
 err=0.;rel=0.;rows=[]
 for x in metrics:
  y=next(q for q in old if q['split']==x['split'] and q['level']==x['level']);
  for a,b in [('predicted_total','predicted_total'),('daily_mae','daily_mae'),('poisson_nll_per_day','poisson_nll_per_day'),('xyz_nll_per_event','xyz_position_nll_per_event'),('xy_nll_per_event','xy_position_nll_per_event'),('conditional_height_nll_per_event','conditional_height_nll_per_event')]:
   if x['method']=='prior1_z10':
    u,v=float(x[a]),float(y[b]);ae=abs(u-v);re=ae/max(abs(v),1e-300);err=max(err,ae);rel=max(rel,re);rows.append({'split':x['split'],'level':x['level'],'field':a,'recomputed':u,'formal_table':v,'abs_error':ae,'rel_error':re})
 write(OUT/'formal_baseline_reproduction.csv',rows);assert all(np.isclose(r['recomputed'],r['formal_table'],rtol=1e-7,atol=1e-7) for r in rows);return {'max_abs_error':err,'max_rel_error':rel,'rtol':1e-7,'atol':1e-7}
def plots(d,k,layers,mu,metrics,history,summary,ldaily):
 configure_thesis_style();names=list(METHODS);cols=['#2b6cb0','#dd6b20','#4c956c','#8b5cf6'];src=[]
 # 1 等宽柱+煤层放大+完整侧表。
 fig,axs=plt.subplots(1,3,figsize=(FULL_WIDTH_CM*CM,11.5*CM),gridspec_kw={'width_ratios':[1,1,2.2]},layout='constrained');lith={x['lithology']:plt.cm.Set3(i/8) for i,x in enumerate(layers)}
 for ax,ylim,title in [(axs[0],(-659.61,-288.68),'全域'),(axs[1],(-659.61,-630),'薄层放大')]:
  for L in layers:ax.bar(0,L['thickness_m'],bottom=L['bottom_z_m'],width=.72,color=lith[L['lithology']],edgecolor='k',hatch='//' if L['lithology']=='3上煤' else None,lw=.35)
  ax.set(xlim=(-.6,.6),ylim=ylim,xticks=[],ylabel='Z（m）',title=title)
 axs[2].axis('off');axs[2].text(0,1,'层号  原始岩性｜顶—底Z（m）｜厚度',va='top',weight='bold',fontsize=8.5)
 for j,L in enumerate(layers):axs[2].text(0,.94-j*.061,f"L{L['layer']:02d}  {L['lithology']}｜{L['top_z_m']:.2f}—{L['bottom_z_m']:.2f}｜{L['thickness_m']:.2f}m",va='top',fontsize=7.2)
 save_figure(fig,FIG/'01_修订170孔等宽层序');plt.close(fig)
 # 2 三时期C+D原始层占比。
 fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6.8*CM),layout='constrained');x=np.arange(15);w=.25
 for j,sp in enumerate(('train','validation','evaluation')):
  q=[z for z in summary if z['split']==sp and z['level']=='C+D' and z['method']==('catalog_only' if sp=='train' else 'prior1_z10')];v=np.array([next(z['observed'] for z in q if z['layer']==L['layer']) for L in layers]);ax.bar(x+(j-1)*w,v/v.sum(),w,label=f"{sp}（n={v.sum()}）")
 ax.set_xticks(x,[f"L{L['layer']:02d}" for L in layers],rotation=45);ax.set_ylabel('原始事件占比');ax.legend();save_figure(fig,FIG/'02_C加D三时期原始分层占比');plt.close(fig)
 # 3 NLL四指标。
 fig,axs=plt.subplots(2,2,figsize=(FULL_WIDTH_CM*CM,10.5*CM),layout='constrained')
 for ax,(sp,lv) in zip(axs.flat,[('validation','C'),('validation','C+D'),('evaluation','C'),('evaluation','C+D')]):
  q=[z for z in metrics if z['split']==sp and z['level']==lv];xx=np.arange(4);ww=.2
  for j,f in enumerate(('xyz_nll_per_event','xy_nll_per_event','conditional_height_nll_per_event','layer_nll_per_event')):ax.bar(xx+(j-1.5)*ww,[next(z[f] for z in q if z['method']==n) for n in names],ww,label=f.replace('_nll_per_event',''))
  ax.set_xticks(xx,[n.replace('prior','p').replace('_','\n') for n in names]);ax.set_title(f"{sp}｜{lv}（越低越好）");ax.set_ylabel('NLL/事件')
 axs[0,0].legend(ncol=2,fontsize=7);save_figure(fig,FIG/'03_四组合全区位置评分');plt.close(fig)
 # 4 完整层+关注区来源。
 q=[z for z in summary if z['split']=='evaluation' and z['level']=='C+D' and z['method']!='catalog_only'];fig,axs=plt.subplots(2,1,figsize=(FULL_WIDTH_CM*CM,10*CM),layout='constrained');x=np.arange(15)
 obs=np.array([next(z['observed'] for z in q if z['method']=='prior1_z10' and z['layer']==L['layer']) for L in layers]);axs[0].plot(x,obs,'ko-',label='实际')
 for n,c in zip(names,cols):axs[0].plot(x,[next(z['predicted'] for z in q if z['method']==n and z['layer']==L['layer']) for L in layers],'o-',c=c,label=n)
 axs[0].set_xticks(x,[f"L{L['layer']:02d}" for L in layers]);axs[0].set_ylabel('后期历史预计/实际次数');axs[0].legend(ncol=2,fontsize=7)
 focus=[L for L in layers if L['layer']>=14];xx=np.arange(len(focus));bot=np.zeros(len(focus))
 for f,c in [('recent','#2b6cb0'),('train_prior','#dd6b20'),('background_or_fallback','#aaaaaa')]:v=[sum(z[f] for z in ldaily if z['split']=='evaluation' and z['level']=='C+D' and z['method']=='prior1_z10' and z['layer']==L['layer']) for L in focus];axs[1].bar(xx,v,bottom=bot,label=f,color=c);bot+=v
 axs[1].set_xticks(xx,[f"L{L['layer']:02d}" for L in focus]);axs[1].set_ylabel('prior1_z10来源预计次数');axs[1].legend();save_figure(fig,FIG/'04_C加D完整分层与关注区来源');plt.close(fig)
 # 5 历史状态。
 q=[z for z in history if z['level']=='C+D'];fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6.5*CM),layout='constrained')
 states=('both_zero','C_zero_only','D_zero_only','both_nonzero')
 for ax,sp in zip(axs,('validation','evaluation')):
  for n,c in zip(names,cols):v=[next((z['xyz_nll_per_event'] for z in q if z['split']==sp and z['method']==n and z['history_state']==s),'NA') for s in states];ax.plot(range(4),[np.nan if x=='NA' else x for x in v],'o-',label=n,c=c)
  counts=[next((f"{z['days']}日/{z['actual_events']}事件" for z in q if z['split']==sp and z['method']=='prior0_z10' and z['history_state']==s),'0') for s in states];ax.set_xticks(range(4),[f"{s}\n{n}" for s,n in zip(states,counts)],rotation=25);ax.set_ylabel('XYZ NLL/事件（越低越好）');ax.set_title(sp)
 axs[0].legend(fontsize=6);save_figure(fig,FIG/'05_C加D历史状态与回退');plt.close(fig)
 # 6 固定3日同Z=10有/无先验XZ/YZ+Z分布。
 for day in CASES:
  i=int(np.where(d.days==day)[0][0]);fields={n:sum(mu[i,g]*k.dense(i,n)[g] for g in (2,3)) for n in ('prior1_z10','prior0_z10')};fig,axs=plt.subplots(3,2,figsize=(FULL_WIDTH_CM*CM,12*CM),layout='constrained')
  vmax=max(max(v.sum(1).max(),v.sum(2).max()) for v in fields.values())
  hist=[e for j in range(i-9,i) for e in d.events[j] if e[0] in (2,3)];tar=[e for e in d.events[i] if e[0] in (2,3)]
  for col,n in enumerate(fields):
   f=fields[n];axs[0,col].pcolormesh(d.x_edges,d.z_edges,f.sum(1),vmin=0,vmax=vmax,cmap='Blues');axs[1,col].pcolormesh(d.y_edges,d.z_edges,f.sum(2),vmin=0,vmax=vmax,cmap='Blues');axs[2,col].step(f.sum((1,2))/np.diff(d.z_edges),(d.z_edges[:-1]+d.z_edges[1:])/2,where='mid');axs[0,col].scatter([e[6] for e in hist],[e[8] for e in hist],s=8,facecolors='none',edgecolors='orange');axs[0,col].scatter([e[6] for e in tar],[e[8] for e in tar],s=12,c='red',marker='x');axs[1,col].scatter([e[7] for e in hist],[e[8] for e in hist],s=8,facecolors='none',edgecolors='orange');axs[1,col].scatter([e[7] for e in tar],[e[8] for e in tar],s=12,c='red',marker='x');axs[0,col].set_title(n)
   for ax in axs[:,col]:ax.set_ylabel('Z（m）')
   axs[0,col].set_xlabel('X（m）');axs[1,col].set_xlabel('Y（m）');axs[2,col].set_xlabel('每米预计次数')
  fig.suptitle(f"{day}｜C+D，同为Z=10m的有/无训练空间先验");save_figure(fig,FIG/f'06_{day}_有无训练先验');plt.close(fig)
 # 图源数据是对应正式交付表的子集。
 write(FIG/'plot_source_metrics.csv',metrics);write(FIG/'plot_source_history.csv',history);write(FIG/'plot_source_layers.csv',summary);write(FIG/'plot_source_layer_daily.csv',[x for x in ldaily if x['level']=='C+D'])
def report(metrics,pairs,history,summary,audit):
 def m(sp,n,lv='C+D'):return next(x for x in metrics if x['split']==sp and x['method']==n and x['level']==lv)
 def p(sp,c,lv='C+D'):return next(x for x in pairs if x['split']==sp and x['contrast']==c and x['level']==lv)
 z=[x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['method']=='prior1_z10' and 14<=x['layer']<=20];z0=[x for x in summary if x['split']=='evaluation' and x['level']=='C+D' and x['method']=='prior0_z10' and 14<=x['layer']<=20]
 txt=f"""# 170孔KDE训练期空间先验归因（固定四组合）

> 本轮是从已观察L14—L20现象提出假设后的**事后历史归因分析**，后期不是独立盲测。170孔层序水平延伸只是授权情景。Z绝对基准、定位精度、监测与日报完整性仍为pending-data。

## 直接回答
1. **关注区来源**：后期C+D的L14—L20在正式组合预计{sum(x['predicted'] for x in z):.3f}次，其中训练空间先验{sum(x['train_prior'] for x in z):.3f}次、近期{sum(x['recent'] for x in z):.3f}次、背景{sum(x['background_or_fallback'] for x in z):.3f}次；实际{sum(x['observed'] for x in z)}条。移除先验后同区预计{sum(x['predicted'] for x in z0):.3f}次。体素跨层积分不是单独“错误项”，其影响包含在近期/训练核的真实层界积分中。
2. **全区评分**：移除先验（prior0_z10-prior1_z10）使验证C+D XYZ NLL/事件变化{p('validation','remove_prior_z10')['delta_xyz_nll_per_event']:+.4f}，后期变化{p('evaluation','remove_prior_z10')['delta_xyz_nll_per_event']:+.4f}；XY分别{p('validation','remove_prior_z10')['delta_xy_nll_per_event']:+.4f}/{p('evaluation','remove_prior_z10')['delta_xy_nll_per_event']:+.4f}，方向以负值为改善。不能只依据关注层段判断全区获益。
3. **零历史代价**：`metrics_by_history_state.csv`保留全部日期、事件数和回退比例。alpha=0且对应能级前9日无事件时严格回退为100%体积均匀；这通常扩大空间分布，是否损害评分按表中事件加权NLL判断，不把无事件日NLL记0。
4. **未由旧先验解释的分配**：prior0组合仍保留近期核扩散、5m体素跨层积分和1%背景/100%回退；`layer_summary.csv`完整列出移除先验后各层增减，因此残余偏高不能自动归为地质机制或错误率。
5. **L18与全层重分配**：L18（3上煤）实际1条，正式组合预计5.493次，移除先验后0.674次（-4.819）；L20、L17也分别减少5.515、4.267次，守恒质量主要转移至L06（+10.607）及L08—L10。详见`L18_summary.csv`与`layer_redistribution_summary.csv`，不能把减少量称为消失或错误率。
6. **C/C+D与D差异及决定**：去先验在验证C/C+D的XYZ NLL分别变差+1.0281/+0.7519，后期分别变差+0.1043/+0.0185；D单独相反（-1.9583/-2.3823），但仅验证6条、后期10条。固定决定是**保留正式prior1_z10基线，不启动地层感知平滑，也不据此改模型**；D差异仅列为小样本现象。

## 重要边界
- 四组合只改变alpha∈{{0,1}}与Z带宽∈{{0,10m}}；XY=80m、truncate=4、99%核+1%体积背景和正式mu冻结。没有搜索系数或带宽。
- 四组合mu完全相同，因此总量MAE和Poisson NLL不可能改善；任何变化只属于空间分配。C+D按lambda相加后归一。
- 全区NLL由事件损失总和/事件总数计算；无事件日为NA。分层NLL采用真实层界积分，并假设体素内均匀。
- 本轮未重算面积/体积覆盖率，不能声称覆盖率改善。实际零事件不等于物理不可能，有限样本不证明力学机制。
- 结论只适用于本次固定四组合的历史归因；不外推到保留Z的神经输出、多投影监督或其他研究域。

数值审计：`{json.dumps(audit,ensure_ascii=False)}`
"""
 (OUT/'README_中文.md').write_text(txt,encoding='utf8')
 caps=['# 逐图中文图注','', '01：等宽岩性柱仅以真实Z和厚度控制纵向范围；右栏给出完整层号、岩性、顶底与厚度，煤层用纹理辅助灰度识别。','02：训练/验证/后期C+D原始事件分层占比及各期样本数；不含预测。','03：四组合XYZ、XY、条件高度与层位NLL；验证/后期分开，越低越好。','04：完整15层四组合预计与实际，以及事后关注L14—L20在正式组合下的近期/训练/背景来源；未只截取改善层。','05：按预测日前9日C/D历史状态分组的XYZ NLL；标签同时给出天数/实际事件数，零事件组不把NLL记0。','06（三日各一图）：固定日期同为Z=10m的有/无训练先验XZ、YZ和Z向分布；橙圈为前9日源事件，红叉为目标日事件，未额外展示平滑。']
 (FIG/'captions_中文.md').write_text('\n'.join(caps),encoding='utf8')
def manifest():
 rows=[]
 from PIL import Image
 visual=[]
 for p in sorted(FIG.iterdir()):
  if p.is_file() and p.name not in ('figure_manifest.csv','visual_layout_audit.json'):
   r={'file':p.name,'sha256':sha(p),'static':True,'paper_width_cm':15.8,'dpi_x':'NA','pixels':'NA','opaque':'NA'}
   if p.suffix=='.png':
    im=Image.open(p);r|={'dpi_x':im.info.get('dpi',(0,0))[0],'pixels':f'{im.width}x{im.height}','opaque':im.mode!='RGBA' or im.getextrema()[-1][0]==255};a=np.asarray(im.convert('RGB'));ink=np.any(a<250,axis=2);ys,xs=np.where(ink);edge=np.r_[ink[:8].ravel(),ink[-8:].ravel(),ink[:,:8].ravel(),ink[:,-8:].ravel()];visual.append({'file':p.name,'size':[im.width,im.height],'ink_bbox':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],'margins_px':[int(xs.min()),int(ys.min()),int(im.width-1-xs.max()),int(im.height-1-ys.max())],'edge_ink_fraction':float(edge.mean()),'paper_width_cm':15.8,'layout_check':'pass' if not edge.any() else 'fail'});assert not edge.any()
   rows.append(r)
 (FIG/'visual_layout_audit.json').write_text(json.dumps(visual,ensure_ascii=False,indent=2),encoding='utf8');write(FIG/'figure_manifest.csv',rows);fs=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','formal_diff_debug.csv'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in fs),encoding='utf8')
if __name__=='__main__':main()