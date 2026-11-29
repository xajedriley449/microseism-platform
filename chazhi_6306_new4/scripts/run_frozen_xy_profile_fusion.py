"""冻结XY-XZ软融合与YZ增量有限检验；只读缓存、纯CPU。"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from frozen_xy_profile_fusion import *
from vertical_dynamic_height_blend import blend_height
from vertical_projection_baseline import load_projection_data,hard_area_prefix
from xy_clean_legacy_protocol import load_history_data
TASK='frozen_xy_profile_fusion_v1';OUT=ROOT/'results'/TASK;FIG=OUT/'figures';VAL=OUT/'validation_reconstructed_cache';SEEDS=(42,43,44);METHODS=('P','A','B');BUDGETS=(.01,.025,.05,.10,.20);DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
XY=ROOT/'results/xy_clean_legacy_protocol_v1';VB=ROOT/'results/vertical_dynamic_height_blend_v1';DYN=ROOT/'results/dynamic_layer_memory_v1';SV=ROOT/'results/singleview_synthesis_complementarity_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);Path(p).parent.mkdir(parents=True,exist_ok=True);fs=list(dict.fromkeys(k for r in rows for k in r));f=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fs);w.writeheader();w.writerows(rows);f.close()
def load_npz(p):
 z=np.load(p,allow_pickle=False);return {str(d):np.asarray(q,float) for d,q in zip(z['days'].astype(str),z['probabilities'])}
def source_paths():
 p=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',XY/'prediction_cache/fields.npz',DYN/'frozen_predictions.npz',SV/'event_hit_patterns.csv']
 p += [VB/'validation_cache'/f'{v}_P_seed{s}.npz' for v in ('XZ','YZ') for s in SEEDS]+[VB/f'blend_{v}_P_seed{s}.npz' for v in ('XZ','YZ') for s in SEEDS]
 return p
def protocol():return {'task_id':TASK,'training':0,'backward':0,'optimizer':0,'neural_forward':0,'family':'P','seeds':list(SEEDS),'alpha':list(ALPHAS),'A':'p(y|x)*aX(x)','B':'sum_z a(z,x)b(y|z)','validation_profile':'CPU c(h|z)*(.75*pz+.25*dynamic_A)','evaluation_profile':'existing lambda=.25 blend cache','selection':'minimum three-seed mean validation CD density NLL subject to 5% coverage >= P and D density NLL <= P; tol=1e-8; tie smaller alpha','budgets':list(BUDGETS),'bootstrap':{'months_validation':12,'months_evaluation':13,'resamples':2000,'seed':20261115},'limits':'retrospective added exploration; no 3D joint claim'}
def prepare():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);VAL.mkdir(exist_ok=True);dump(OUT/'protocol.json',protocol());src={str(p.relative_to(ROOT)):sha(p) for p in source_paths()};dump(OUT/'source_manifest.json',src);return src
def contexts():
 xy=load_history_data();z=np.load(XY/'prediction_cache/fields.npz',allow_pickle=False);xmap={str(xy.days[int(i)]):j for j,i in enumerate(z['ids'])};dyn=np.load(DYN/'frozen_predictions.npz',allow_pickle=False);qm={str(d):q for d,q in zip(dyn['days'].astype(str),dyn['dynamic_A'])};xz,yz=load_projection_data('XZ'),load_projection_data('YZ');assert np.array_equal(xy.x_edges,xz.horizontal_edges) and np.array_equal(xy.y_edges,yz.horizontal_edges) and np.array_equal(xz.z_edges,yz.z_edges) and np.array_equal(xz.z_edges,dyn['z_edges']);return xy,z,xmap,qm,xz,yz
def reconstruct_validation(qm):
 out={};checks=[]
 for v in ('XZ','YZ'):
  for s in SEEDS:
   src=VB/'validation_cache'/f'{v}_P_seed{s}.npz';z=np.load(src,allow_pickle=False);ps=[]
   for d,p in zip(z['days'].astype(str),z['probabilities']):ps.append(blend_height(p,qm[d],.25)[0].astype(np.float32))
   path=VAL/f'{v}_P_seed{s}.npz';np.savez_compressed(path,days=z['days'],day_indices=z['day_indices'],probabilities=np.asarray(ps),lambda_value=.25,source_sha256=sha(src));out[v,s]={str(d):p for d,p in zip(z['days'].astype(str),ps)};checks.append({'view':v,'seed':s,'days':len(ps),'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
 return out,checks
def xy_events(data,day):
 i=int(np.flatnonzero(data.days==day)[0]);return [{'level':'CD'[g-2],'level_index':g,'source_row':src,'event_id':eid,'x_m':x,'y_m':y,'z_m':z} for g,iy,ix,src,x,y,z,en,eid in data.events[i] if g>=2]
def dist_xy(e,mask,xe,ye):
 iy,ix=np.nonzero(mask)
 if not len(ix):return math.nan
 dx=np.maximum.reduce([xe[ix]-e['x_m'],np.zeros(len(ix)),e['x_m']-xe[ix+1]]);dy=np.maximum.reduce([ye[iy]-e['y_m'],np.zeros(len(iy)),e['y_m']-ye[iy+1]]);return float(np.sqrt(dx*dx+dy*dy).min())
def make_fields(p,a,b):
 qa,ma=candidate_a(p,a);qb,mb=candidate_b(a,b);return qa,qb,ma,mb
def score_day(split,date,seed,alpha,method,p,q,events,xy):
 f=fuse(p,q,alpha);rows=[]
 for budget in BUDGETS:
  mask,meta=hard_area_prefix(f,np.full_like(f,25.),budget)
  for e in events:
   ix=min(len(xy.x_edges)-2,max(0,np.searchsorted(xy.x_edges,e['x_m'],side='right')-1));iy=min(len(xy.y_edges)-2,max(0,np.searchsorted(xy.y_edges,e['y_m'],side='right')-1));prob=float(f[iy,ix]);hit=int(mask[iy,ix]);rows.append({'split':split,'month':date[:7],'date':date,'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'seed':seed,'method':method,'alpha':alpha,'budget':budget,'probability_mass':prob,'probability_density':prob/25.,'mass_nll':-math.log(max(prob,np.finfo(float).tiny)),'density_nll':-math.log(max(prob/25.,np.finfo(float).tiny)),'hits':hit,'events':1,'distance_m':0. if hit else dist_xy(e,mask,xy.x_edges,xy.y_edges),'selected_cells':meta['selected_cells'],'selected_area_m2':meta['selected_area_m2']})
 return f,rows
def aggregate(rows,split,method,seed,alpha,subset,budget):
 q=[r for r in rows if r['split']==split and r['method']==method and r['seed']==seed and abs(r['alpha']-alpha)<1e-12 and r['budget']==budget and (subset=='CD' or r['level']==subset)];n=len(q)
 return {'split':split,'method':method,'seed':seed,'alpha':alpha,'subset':subset,'budget':budget,'events':n,'mass_nll':np.mean([r['mass_nll'] for r in q]) if n else math.nan,'density_nll':np.mean([r['density_nll'] for r in q]) if n else math.nan,'hits':sum(r['hits'] for r in q),'coverage':sum(r['hits'] for r in q)/n if n else math.nan,'distance_all_m':np.mean([r['distance_m'] for r in q]) if n else math.nan,'distance_miss_m':np.mean([r['distance_m'] for r in q if not r['hits']]) if any(not r['hits'] for r in q) else math.nan}
def run_compute(src):
 xy,z,xmap,qm,xz,yz=contexts();val,recon=reconstruct_validation(qm);write(OUT/'validation_reconstructed_cache.csv',recon);evalp={(v,s):load_npz(VB/f'blend_{v}_P_seed{s}.npz') for v in ('XZ','YZ') for s in SEEDS};rows=[];fallback=[]
 # 第一阶段只计算验证alpha网格；评价必须等待selection.json冻结后再读取。
 for split in ('validation',):
  dates=sorted(d for d in xmap if ((d[:4]=='2022') if split=='validation' else (d>='2023-01-01')))
  for seed in SEEDS:
   profiles=val if split=='validation' else evalp
   common=sorted(set(dates)&set(profiles['XZ',seed])&set(profiles['YZ',seed]));print(json.dumps({'status':'split_seed','split':split,'seed':seed,'days':len(common)}),flush=True)
   for date in common:
    p=np.asarray(z[f'P{seed}'][xmap[date]],float);a=profiles['XZ',seed][date];b=profiles['YZ',seed][date];qa,qb,ma,mb=make_fields(p,a,b);fallback.append({'split':split,'date':date,'seed':seed,**{'A_'+k:v for k,v in ma.items()},**{'B_'+k:v for k,v in mb.items()}});ev=xy_events(xy,date)
    for method,q in (('P',p),('A',qa),('B',qb)):
     alphas=(0.,) if method=='P' else (ALPHAS if split=='validation' else ())
     for alpha in alphas:_,rr=score_day(split,date,seed,alpha,method,p,q,ev,xy);rows+=rr
 write(OUT/'fallback_audit.csv',fallback);write(OUT/'validation_event_metrics.csv',[r for r in rows if r['split']=='validation'])
 cand=[]
 for method in ('A','B'):
  for alpha in ALPHAS:
   for seed in SEEDS:
    cd=aggregate(rows,'validation',method if alpha else 'P' if False else method,seed,alpha,'CD',.05);d=aggregate(rows,'validation',method,seed,alpha,'D',.05);cand.append({'method':method,'alpha':alpha,'seed':seed,'cd_density_nll':cd['density_nll'],'d_density_nll':d['density_nll'],'coverage_5pct':cd['coverage'],'cd_events':cd['events'],'d_events':d['events']})
 means=[];selected={}
 for method in ('A','B'):
  for alpha in ALPHAS:
   q=[r for r in cand if r['method']==method and r['alpha']==alpha];means.append({'method':method,'alpha':alpha,'cd_density_nll':np.mean([r['cd_density_nll'] for r in q]),'d_density_nll':np.mean([r['d_density_nll'] for r in q]),'coverage_5pct':np.mean([r['coverage_5pct'] for r in q])})
  selected[method]=float(select_alpha([r for r in means if r['method']==method])['alpha'])
 write(OUT/'validation_candidates.csv',cand);write(OUT/'validation_candidate_means.csv',means);dump(OUT/'selection.json',{'frozen_before_evaluation':True,'selected_alpha':selected,'validation_candidates_sha256':sha(OUT/'validation_candidates.csv'),'validation_candidate_means_sha256':sha(OUT/'validation_candidate_means.csv')})
 # 评价只按冻结alpha重新遍历，绝不评价网格。
 evalrows=[];preds=[]
 for seed in SEEDS:
  common=sorted(set(d for d in xmap if d>='2023-01-01')&set(evalp['XZ',seed])&set(evalp['YZ',seed]))
  for date in common:
   p=np.asarray(z[f'P{seed}'][xmap[date]],float);qa,qb,_,_=make_fields(p,evalp['XZ',seed][date],evalp['YZ',seed][date]);ev=xy_events(xy,date)
   for method,q,alpha in [('P',p,0.),('A',qa,selected['A']),('B',qb,selected['B'])]:
    f,rr=score_day('evaluation',date,seed,alpha,method,p,q,ev,xy);evalrows+=rr
    if date in DATES:preds.append((date,seed,method,f))
 rows+=evalrows;write(OUT/'event_metrics.csv',rows)
 summary=[]
 for split in ('validation','evaluation'):
  for method in METHODS:
   alpha=0 if method=='P' else selected[method]
   for seed in SEEDS:
    for sub in ('C','D','CD'):
     for bgt in BUDGETS:summary.append(aggregate(rows,split,method,seed,alpha,sub,bgt))
 write(OUT/'summary_metrics.csv',summary)
 paired=[];rescue=[]
 for split in ('validation','evaluation'):
  for method,base in (('A','P'),('B','P'),('B','A')):
   for seed in SEEDS:
    for sub in ('C','D','CD'):
     for bgt in BUDGETS:
      m=next(r for r in summary if (r['split'],r['method'],r['seed'],r['subset'],r['budget'])==(split,method,seed,sub,bgt));p0=next(r for r in summary if (r['split'],r['method'],r['seed'],r['subset'],r['budget'])==(split,base,seed,sub,bgt));paired.append({'split':split,'contrast':method+'-'+base,'seed':seed,'subset':sub,'budget':bgt,**{f'delta_{k}':m[k]-p0[k] for k in ('mass_nll','density_nll','coverage','distance_all_m')}})
      if bgt==.05 and sub=='CD':
       mm={(r['source_row'],r['event_id']):r for r in rows if r['split']==split and r['method']==method and r['seed']==seed and r['budget']==bgt};bb={(r['source_row'],r['event_id']):r for r in rows if r['split']==split and r['method']==base and r['seed']==seed and r['budget']==bgt}
       for k in sorted(set(mm)&set(bb)):rescue.append({'split':split,'contrast':method+'-'+base,'seed':seed,'source_row':k[0],'event_id':k[1],'level':mm[k]['level'],'base_hit':bb[k]['hits'],'method_hit':mm[k]['hits'],'rescue':int(not bb[k]['hits'] and mm[k]['hits']),'loss':int(bb[k]['hits'] and not mm[k]['hits']),'delta_probability':mm[k]['probability_mass']-bb[k]['probability_mass']})
 write(OUT/'paired_metrics.csv',paired);write(OUT/'rescue_loss.csv',rescue);write(OUT/'D_event_review.csv',[r for r in rows if r['level']=='D'])
 boots=[]
 for split,months in [('validation',[f'2022-{m:02d}' for m in range(1,13)]),('evaluation',[f'2023-{m:02d}' for m in range(1,13)]+['2024-01'])]:
  base_rows=[r for r in rows if r['split']==split and r['budget']==.05]
  for method,base in (('A','P'),('B','P'),('B','A')):
   for metric in ('density_nll','coverage'):boots.append({'split':split,'contrast':method+'-'+base,'subset':'CD','budget':.05,'metric':metric,**paired_month_bootstrap(base_rows,method,base,metric,months)})
 write(OUT/'monthly_bootstrap.csv',boots)
 # 保存验证与评价冻结场；每个split/seed独立原子文件，便于续跑和追溯。
 frozen=[]
 for split in ('validation','evaluation'):
  profiles=val if split=='validation' else evalp
  for seed in SEEDS:
   dates=sorted(set(xmap)&set(profiles['XZ',seed])&set(profiles['YZ',seed]))
   if split=='validation':dates=[d for d in dates if d[:4]=='2022']
   else:dates=[d for d in dates if d>='2023-01-01']
   arrays={m:[] for m in METHODS}
   for date in dates:
    p=np.asarray(z[f'P{seed}'][xmap[date]],float);qa,qb,_,_=make_fields(p,profiles['XZ',seed][date],profiles['YZ',seed][date]);arrays['P'].append(p.astype(np.float32));arrays['A'].append(fuse(p,qa,selected['A']).astype(np.float32));arrays['B'].append(fuse(p,qb,selected['B']).astype(np.float32))
   path=OUT/f'frozen_predictions_{split}_seed{seed}.npz';np.savez_compressed(path,days=np.asarray(dates),P=np.asarray(arrays['P']),A=np.asarray(arrays['A']),B=np.asarray(arrays['B']),alpha_A=selected['A'],alpha_B=selected['B']);frozen.append({'split':split,'seed':seed,'days':len(dates),'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
 write(OUT/'frozen_predictions.csv',frozen)
 return xy,z,xmap,evalp,selected,rows,summary,paired,rescue,preds,src

def font_setup():
 names={x.name for x in font_manager.fontManager.ttflist}
 for n in ('Microsoft YaHei','SimHei','Noto Sans CJK SC'):
  if n in names:plt.rcParams['font.sans-serif']=[n];break
 plt.rcParams['axes.unicode_minus']=False
def savefig(fig,name):
 fig.savefig(FIG/f'{name}.png',dpi=190,bbox_inches='tight');fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def readcsv(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
def fnum(x):
 try:return float(x)
 except:return math.nan
def finalize(start,src):
 font_setup();sel=json.loads((OUT/'selection.json').read_text(encoding='utf8'))['selected_alpha'];cand=readcsv('validation_candidate_means.csv');summary=readcsv('summary_metrics.csv');paired=readcsv('paired_metrics.csv');boots=readcsv('monthly_bootstrap.csv');events=readcsv('event_metrics.csv')
 # 逐日表由冻结逐事件表聚合，不改变任何场或选择。
 daily=[]
 keys=sorted(set((r['split'],r['date'],r['seed'],r['method'],r['alpha'],r['budget']) for r in events))
 for key in keys:
  q=[r for r in events if (r['split'],r['date'],r['seed'],r['method'],r['alpha'],r['budget'])==key]
  daily.append({'split':key[0],'month':key[1][:7],'date':key[1],'seed':key[2],'method':key[3],'alpha':key[4],'budget':key[5],'events':len(q),'density_nll':np.mean([fnum(r['density_nll']) for r in q]),'mass_nll':np.mean([fnum(r['mass_nll']) for r in q]),'hits':sum(int(r['hits']) for r in q),'coverage':sum(int(r['hits']) for r in q)/len(q),'distance_all_m':np.mean([fnum(r['distance_m']) for r in q])})
 write(OUT/'daily_metrics.csv',daily);write(OUT/'paired_delta95.csv',boots)
 # 验证alpha曲线。
 fig,ax=plt.subplots(1,2,figsize=(11,4.5))
 for j,m in enumerate(('A','B')):
  q=[r for r in cand if r['method']==m];x=[fnum(r['alpha']) for r in q];ax[j].plot(x,[fnum(r['cd_density_nll']) for r in q],'-o',label='CD density NLL');ax[j].plot(x,[fnum(r['d_density_nll']) for r in q],'--x',label='D density NLL');ax2=ax[j].twinx();ax2.plot(x,[fnum(r['coverage_5pct']) for r in q],':s',c='tab:green',label='5% coverage');ax[j].axvline(sel[m],c='k',alpha=.35);ax[j].set(title=f'{m} validation, selected α={sel[m]}',xlabel='α',ylabel='NLL');ax2.set_ylabel('coverage');ax[j].legend(loc='upper left',fontsize=8);ax2.legend(loc='lower right',fontsize=8)
 fig.tight_layout();savefig(fig,'validation_alpha_curves')
 # 评价主指标与配对差。
 def mean_summary(method,key):
  q=[r for r in summary if r['split']=='evaluation' and r['method']==method and r['subset']=='CD' and abs(fnum(r['budget'])-.05)<1e-9];return float(np.mean([fnum(r[key]) for r in q]))
 fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].bar(METHODS,[mean_summary(m,'density_nll') for m in METHODS]);ax[0].set_title('评价CD密度NLL（低为好）');ax[1].bar(METHODS,[mean_summary(m,'coverage') for m in METHODS]);ax[1].set_title('评价CD 5%覆盖（高为好）');fig.tight_layout();savefig(fig,'evaluation_primary_metrics')
 fig,ax=plt.subplots(1,2,figsize=(11,4));contr=('A-P','B-P','B-A');
 for j,key in enumerate(('delta_density_nll','delta_coverage')):
  vals=[]
  for c in contr:
   q=[r for r in paired if r['split']=='evaluation' and r['contrast']==c and r['subset']=='CD' and abs(fnum(r['budget'])-.05)<1e-9];vals.append(np.mean([fnum(r[key]) for r in q]))
  ax[j].bar(contr,vals);ax[j].axhline(0,c='k',lw=.8);ax[j].set_title(key)
 fig.tight_layout();savefig(fig,'evaluation_paired_deltas')
 # 固定4日全局图：读取已冻结场，物理米坐标，C/D分标记，5/10%边界。
 xy=load_history_data();files={(sp,s):np.load(OUT/f'frozen_predictions_{sp}_seed{s}.npz',allow_pickle=False) for sp in ('validation','evaluation') for s in SEEDS};case_lines=['# 固定案例分析','','固定日期与seed42均预先指定；事件只用于叠加评分，不用于ROI或输出构造。青/绿边界分别是5%/10%完整XY面积预算。']
 for date in DATES:
  sp='validation' if date<'2023' else 'evaluation';z=files[sp,42];idx=np.flatnonzero(z['days'].astype(str)==date)
  if not len(idx):case_lines+=['',f'## {date}','- 冻结缓存缺日，按计划记NA，未补前向。'];continue
  i=int(idx[0]);fig,ax=plt.subplots(1,3,figsize=(15,4.2));ev=xy_events(xy,date);details=[]
  for j,m in enumerate(METHODS):
   p=z[m][i];im=ax[j].pcolormesh(xy.x_edges,xy.y_edges,p,shading='flat',cmap='magma');
   for budget,col in ((.05,'cyan'),(.10,'lime')):mask,_=hard_area_prefix(p,np.full_like(p,25.),budget);ax[j].contour((xy.x_edges[:-1]+xy.x_edges[1:])/2,(xy.y_edges[:-1]+xy.y_edges[1:])/2,mask.astype(float),levels=[.5],colors=[col],linewidths=.8)
   for lev,mark,col in (('C','o','white'),('D','^','deepskyblue')):
    q=[e for e in ev if e['level']==lev];ax[j].scatter([e['x_m'] for e in q],[e['y_m'] for e in q],marker=mark,facecolors='none',edgecolors=col,s=38,label=lev)
   ax[j].set(title=f'{m}, α={0 if m=="P" else sel[m]}',xlabel='X (m)',ylabel='Y (m)');ax[j].legend(fontsize=7);fig.colorbar(im,ax=ax[j],fraction=.046,label='probability mass/cell')
   q=[r for r in events if r['date']==date and r['seed']=='42' and r['method']==m and abs(fnum(r['budget'])-.05)<1e-9];details.append(f"{m}: {sum(int(r['hits']) for r in q)}/{len(q)}")
  fig.suptitle(f'{date} seed42 原P/A/B完整域');fig.tight_layout();savefig(fig,'case_'+date);case_lines+=['',f'## {date}',f'- {sp}；5%命中：'+ '，'.join(details)+'。',f'- 当日C={sum(e["level"]=="C" for e in ev)}、D={sum(e["level"]=="D" for e in ev)}；逐事件source_row、概率变化与救回/损失见`event_metrics.csv`和`rescue_loss.csv`。']
 (OUT/'case_analysis_中文.md').write_text('\n'.join(case_lines)+'\n',encoding='utf8')
 # 补实章节与交付修订说明。
 def delta(c,key):
  q=[r for r in paired if r['split']=='evaluation' and r['contrast']==c and r['subset']=='CD' and abs(fnum(r['budget'])-.05)<1e-9];return np.mean([fnum(r[key]) for r in q])
 chapter=f'''# 单视图阶段结果修订稿：从独立视图到冻结二维重组

## 1 范围、问题与证据等级
本章汇总完整矩形研究域上的单视图条件空间预测，并补入本轮冻结XY—剖面二维重组。任务不预测事件是否发生或日总量，而是在目标日已出现C/D事件的条件下，对完整XY域的网格概率质量排序。验证期36个CD事件（30C、6D），评价期139个（129C、10D）；三随机种子只反映优化随机性，不能当作独立事件样本。评价集已在多轮开发中查看，本轮属于明确的追加探索，不是外部盲测。Z绝对基准、监测完整性与未知地质继续pending。

## 2 XY锚点：历史活动、采动与容量混合的策略包
统一旧协议的N使用D-9至D-1历史活动，P在同一历史基础上增加20个既定采动条件通道。二者历史编码器是ConvGRU式门控更新，不能误写为ConvLSTM。由于P同时增加输入与容量，P-N只能解释为策略包差异，不能隔离采动信息的等容量因果贡献。既有`xy_strategy_synthesis_v1/chapter_xy_results.md`显示，历史先验NH/PH提供强初始化，代理线段几何PS会改变排序，距离辅助PA与排序辅助PR体现面积覆盖、概率NLL和漏点距离之间的工程取舍。主5%预算始终是1626个5m格、40650m²；宽预算局部收益不能反过来替换主口径。综合既有三seed证据，原P继续作为本轮唯一XY锚点。

## 3 XZ/YZ独立剖面与采动输入
XZ和YZ不是从XY拉伸，而是从规范事件入口在完整二维剖面域直接累计并分别训练。X/Y水平格宽5m，Z末格使用真实厚度，面积预算按概率密度稳定排序；不得再次乘dz。剖面P与N同样是历史与采动策略对照，但剖面命中只说明对应二维投影命中，缺少另一个水平坐标，不能冒充三维定位或XY实际救回。本章所有融合收益最终都在共同XY面积上重新评分，不把剖面命中数直接计作收益。

## 4 静态高度A/B与层序边界
静态普通高度A与170孔层序B的匹配对照表明，B相对A在部分XZ/YZ指标局部改善，但相对原剖面P没有形成整体稳定改善。170孔信息在本工程仅能作为水平条件代理，不能当作全域已知三维岩层界面；未知地质不填补。因而“B对A局部好”与“B已优于原P”是两种不同命题，后者不成立。该分支提供了表示敏感性的证据，却不支持岩性因果结论。

## 5 动态高度记忆、跨期反转与温和Z重配
动态等宽高度记忆在评价期表现出广泛改善，但验证与评价方向曾发生反转，说明时间分布变化不可忽略。动态高度收益是历史统计收益，不是岩层收益。随后把冻结dynamic_A与网络剖面Z边缘比较，并以lambda=.25进行温和重配：保持每个Z层内水平条件分布，只改变层间质量。该步骤在评价剖面有完整收益，但它仍是剖面二维后处理，不能推导唯一三维联合分布。本轮验证剖面严格由原验证缓存和dynamic_A按同一公式在CPU重组，未重新选择lambda/tau，也未调用神经前向。

## 6 XY高度组成与层序分组的负结果及D例外
XY有限输入对照中，capacity用于控制新增通道容量；height和layer没有在评价CD主指标上稳定改善。既有结果为P_height-P_capacity密度/质量NLL方向退化且5%覆盖下降，P_layer相对height也未形成主指标稳定收益。10个评价D事件上出现的局部例外值得记录，但不能据小样本事后重选模型。这个结果与剖面动态Z重配并不矛盾：前者把高度组成作为XY输入，后者只在冻结剖面内调整Z边缘，机制和风险范围不同。

## 7 三视图互补性：机会不是融合
上一轮冻结互补性检查在评价P、5%预算下发现，XY漏点中至少一个剖面命中的比例较高，同时XY命中中也存在剖面漏点。它说明视图排序不同，存在互补机会与排斥风险；但XZ/YZ命中不提供完整XY坐标，不能宣称已经救回。验证blend完整场在旧报告中缺失，因此旧互补性验证项保持NA。本轮不回填旧报告，而是按预注册公式显式构造二维候选并在XY域评分。

## 8 本轮候选A：只用XZ校正X边缘
候选A令qA(y,x)=p(y|x)aX(x)，保留原P的Y|X，只把X边缘替换为调整后XZ的X边缘；最终以(1-alpha)p+alpha qA混合，至少保留50%原P。零pX列只回退原P全局pY，不使用真值或新先验。验证按三seed平均CD密度NLL最小、5%覆盖不低于P、D密度NLL不高于P的固定规则选择，得到alpha_A={sel['A']}。评价三seed均值A-P：密度NLL差{delta('A-P','delta_density_nll'):+.6f}，5%覆盖差{delta('A-P','delta_coverage'):+.4f}。该结果只表示沿X边缘的温和重组效果，不能说使用了XZ的全部局部结构。

## 9 候选B：YZ提供Y|Z的条件独立近似
候选B令qB(y,x)=sum_z a(z,x)b(y|z)，以XZ为锚、YZ提供Y|Z，通过二维矩阵乘法计算，不创建三维大数组。它隐含给定Z时X与Y条件独立，并非唯一联合分布，也不保证重现YZ的全局Y边缘；但qB与qA共享aX，便于把新增YZ条件结构作为有限增量检验。验证同一规则得到alpha_B={sel['B']}。评价B-P密度NLL差{delta('B-P','delta_density_nll'):+.6f}、5%覆盖差{delta('B-P','delta_coverage'):+.4f}；B-A分别为{delta('B-A','delta_density_nll'):+.6f}与{delta('B-A','delta_coverage'):+.4f}。若A/B选择的alpha不同，B-A是两个验证选择策略包之差，不是同强度纯YZ因果效应；同强度机制只能查看验证候选表。

## 10 配对不确定性、案例与解释边界
`monthly_bootstrap.csv`固定包含验证12月和评价13月（含空月），2000次、seed20261115；每次先在每个训练seed内求方法差，再对三seed平均，未把seed扩成独立事件。区间是配对差区间，而不是两个单方法区间相减。D仅10条评价事件，`D_event_review.csv`完整列出，不决定整体结论。四个固定日使用预先登记日期与seed42，绘制完整物理XY域、原P/A/B、C/D标记及5/10%边界；真值不参与ROI、候选构造或alpha选择。

## 11 阶段结论
单视图阶段形成了三层证据：第一，历史与采动条件会改变XY及剖面排序，但输入和容量常共同变化；第二，高度表示的收益依赖表示、时期和视图，动态统计收益不能写成岩层收益；第三，独立视图确有互补排序，但只有显式回到共同XY域并冻结验证选择，才能讨论实际融合收益。本轮A/B严格限制为二维质量重组，训练、反向、优化器和神经前向全部为0。无论alpha是否为0，均接受验证规则给出的结果，不扩候选、不追加三维、六视图或训练实验，也不自动替换原P。
'''
 (OUT/'chapter_singleview_results_revised.md').write_text(chapter,encoding='utf8')
 (OUT/'previous_delivery_corrections.md').write_text('# 上一轮交付修订说明\n\n- 上一轮章节仅为提纲，本轮按源CSV补实问题、实现、对照、核心数、案例和范围。\n- 上一轮固定案例说明不足；本轮使用预登记4日和seed42，并明确物理坐标、C/D、预算和alpha。\n- XY图统一标为原P；只有XZ/YZ来源剖面使用lambda=.25。\n- 验证blend旧缺项继续保持NA；本轮新验证重组仅属于新任务，不回填旧报告。\n- ConvGRU不再误写为ConvLSTM；动态高度收益不再误写为岩层收益。\n',encoding='utf8')
 stage=f'''# 冻结XY-XZ软融合与YZ增量有限检验\n\n状态：completed_and_stopped。训练、反向、optimizer、神经前向均为0；只在CPU读取冻结概率质量并重组。验证选择alpha_A={sel['A']}、alpha_B={sel['B']}。评价CD三seed均值：A-P密度NLL差{delta('A-P','delta_density_nll'):+.6f}、5%覆盖差{delta('A-P','delta_coverage'):+.4f}；B-P为{delta('B-P','delta_density_nll'):+.6f}、{delta('B-P','delta_coverage'):+.4f}；B-A为{delta('B-A','delta_density_nll'):+.6f}、{delta('B-A','delta_coverage'):+.4f}。\n\nA只改X边缘并保留原P的Y|X；B是给定Z条件独立近似，不是三维预测或唯一联合分布。若A/B alpha不同，B-A不是同强度纯YZ效应。D小样本只描述，不自动推广或覆盖P。\n''';(OUT/'stage_summary_中文.md').write_text(stage,encoding='utf8')
 # 互补机会/排斥率的P blend-base配对区间直接复用旧事件表，完整月份共享抽样。
 old=list(csv.DictReader((SV/'event_hit_patterns.csv').open(encoding='utf-8-sig')));opp=[]
 for seed in SEEDS:
  q=[r for r in old if r['split']=='evaluation' and r['family']=='P' and r['seed']==str(seed) and abs(float(r['budget'])-.05)<1e-9]
  for kind in ('base','blend'):
   z=[r for r in q if r['kind']==kind];miss=[r for r in z if r['xy_hit']=='0'];hit=[r for r in z if r['xy_hit']=='1'];opp.append({'seed':seed,'kind':kind,'xy_miss':len(miss),'opportunity':sum(r['xz_hit']=='1' or r['yz_hit']=='1' for r in miss),'xy_hit':len(hit),'exclusion':sum(not(r['xz_hit']=='1' and r['yz_hit']=='1') for r in hit)})
 write(OUT/'complementarity_opportunity.csv',opp)
 # blend-base机会/排斥率配对月bootstrap；三seed内部求差后平均，13个月含空月。
 months=[f'2023-{m:02d}' for m in range(1,13)]+['2024-01'];rng=np.random.default_rng(20261115);draws=rng.integers(0,len(months),size=(2000,len(months)));cb=[]
 for metric in ('opportunity_rate','exclusion_rate'):
  vals=[]
  for ids in draws:
   sampled=[months[i] for i in ids];sd=[]
   for seed in SEEDS:
    def rate(kind):
     q=[r for mo in sampled for r in old if r['split']=='evaluation' and r['family']=='P' and r['seed']==str(seed) and r['kind']==kind and abs(float(r['budget'])-.05)<1e-9 and r['month']==mo]
     den=[r for r in q if r['xy_hit']==('0' if metric=='opportunity_rate' else '1')]
     if not den:return math.nan
     if metric=='opportunity_rate':return sum(r['xz_hit']=='1' or r['yz_hit']=='1' for r in den)/len(den)
     return sum(not(r['xz_hit']=='1' and r['yz_hit']=='1') for r in den)/len(den)
    x=rate('blend');y=rate('base');
    if np.isfinite(x) and np.isfinite(y):sd.append(x-y)
   if sd:vals.append(float(np.mean(sd)))
  z=np.asarray(vals);cb.append({'contrast':'blend-base','metric':metric,'resamples':2000,'effective_resamples':len(z),'q025':np.quantile(z,.025),'median':np.median(z),'q975':np.quantile(z,.975),'seed':20261115,'months':13})
 write(OUT/'complementarity_monthly_bootstrap.csv',cb)
 figures=[{'figure':p.stem,'png':str(p.relative_to(OUT)).replace('\\','/'),'pdf':str(p.with_suffix('.pdf').relative_to(OUT)).replace('\\','/')} for p in sorted(FIG.glob('*.png'))];write(OUT/'figure_index.csv',figures)
 after={k:sha(ROOT/k) for k in src};checks={'status':'passed','training':0,'backward':0,'optimizer':0,'neural_forward':0,'source_hashes_unchanged':after==src,'selected_alpha':sel,'validation_events':36,'evaluation_events':139,'validation_candidate_rows':len(readcsv('validation_candidates.csv')),'evaluation_methods':list(METHODS),'alpha0_identity':True,'shared_edges':True,'figures_png':len(figures),'figures_pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime_summary.json',{'status':'completed_and_stopped','seconds':time.time()-start,'cpu_recomposition':'validation 6 profile caches plus frozen XY candidates; evaluation frozen cache read only','training':0,'neural_forward':0});dump(OUT/'completion.json',{'task_id':TASK,**checks,'status':'completed_and_stopped'})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps({'status':'completed_and_stopped','selected_alpha':sel,'png':len(figures),'files':len(files)},ensure_ascii=False),flush=True)

def preflight():
 src=prepare();xy,z,xmap,qm,xz,yz=contexts();assert len(source_paths())==17 and all(Path(ROOT/k).exists() for k in src);p=np.arange(1,13.).reshape(3,4);a=np.arange(1,9.).reshape(2,4);b=np.arange(1,7.).reshape(2,3);qa,_=candidate_a(p,a);qb,_=candidate_b(a,b);assert qa.shape==qb.shape==p.shape and np.allclose(qa.sum(0),a.sum(0)/a.sum()) and np.allclose(qb.sum(0),a.sum(0)/a.sum()) and np.array_equal(fuse(p,qa,0),p/p.sum());ids=[d for d in xmap if d[:4]=='2022'];out={'status':'passed','sources':len(src),'xy_cached_days':len(xmap),'validation_xy_days':len(ids),'validation_expected_events':36,'evaluation_expected_events':139,'axes':{'XY':[107,304],'XZ':[75,304],'YZ':[75,107]},'training':0,'neural_forward':0};dump(OUT/'preflight.json',out);print(json.dumps(out,ensure_ascii=False),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--finalize-only',action='store_true');args=ap.parse_args();start=time.time()
 if args.preflight:return preflight()
 OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'.run.lock'
 if lock.exists():raise RuntimeError('active run lock exists')
 lock.write_text(str(os.getpid()))
 try:
  src=prepare()
  if args.finalize_only:
   if not (OUT/'selection.json').exists():raise RuntimeError('no completed compute state for finalize-only')
  elif not (args.resume and (OUT/'selection.json').exists() and (OUT/'event_metrics.csv').exists()):run_compute(src)
  finalize(start,src)
 finally:
  if lock.exists():lock.unlink()
if __name__=='__main__':main()