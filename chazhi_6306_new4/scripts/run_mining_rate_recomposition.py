"""冻结KDE/direct_xyz三维空间概率，接入既有T0/T1总量；只读推理。"""
import os,subprocess,sys
def lock_gpu():
 text=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader,nounits'],text=True,encoding='utf8');rows=[[x.strip() for x in s.split(',')] for s in text.splitlines()];hit=[r for r in rows if 'RTX 4080 SUPER' in r[0]]
 if len(hit)!=1:raise RuntimeError(f'必须唯一找到RTX 4080 SUPER: {rows}')
 os.environ['CUDA_VISIBLE_DEVICES']=hit[0][1];return {'name':hit[0][0],'uuid':hit[0][1],'memory_total_MiB':float(hit[0][2])}
GPU=lock_gpu()

import argparse,csv,hashlib,json,time,platform
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from fouryear_data import build_data,prior_recent_rate
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from kde_borehole170 import load_layers,layer_fractions,assign_layer
from thesis_plot_style import configure_thesis_style,FULL_WIDTH_CM,CM,save_figure
from mining_rate_recomposition import *

OUT=ROOT/'results/mining_rate_recomposition';CACHE=OUT/'cache';FIG=OUT/'paper_figures';OLD=ROOT/'results/rect5m_xyz_main';RATE=ROOT/'results/mining_conditioned_kde/count_daily_predictions.csv';SEEDS=(42,43,44);CASES=('2023-04-15','2023-04-20');METHOD_CN={'KDE':'固定三维KDE','direct_xyz':'二维多投影'}
def write(path,rows):
 rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True);fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def atomic_json(path,q):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(q,ensure_ascii=False),encoding='utf8');tmp.replace(path)
def hfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def protected():
 roots=[ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',RATE,ROOT/'results/mining_conditioned_kde/count_metrics.csv',ROOT/'results/mining_conditioned_kde/target_mining_features.csv']+[OLD/f'direct_xyz_seed{s}.pt' for s in SEEDS]
 return {str(p.relative_to(ROOT)):hfile(p) for p in roots}
def setup():
 if not torch.cuda.is_available() or 'RTX 4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('神经推理禁止CPU或非目标GPU退化')
 d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);rec=xp.build_sparse_xyz(d,ze);xp.verify_sparse(d,rec,xz,yz,ze);dev=torch.device('cuda');pc=TrueProjectionCache(d,xz,yz,w,dev);vol=np.diff(ze)[:,None,None]*d.areas[None];rates=load_frozen_rates(RATE,d.days,d.splits);layers=load_layers();frac=layer_fractions(ze,layers);mean=xp.kde_train_mean(d,rec,(4,len(ze)-1,len(d.y_edges)-1,len(d.x_edges)-1));return d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean
def key(source,seed,split,d):
 cp=OLD/f'direct_xyz_seed{seed}.pt' if source=='direct_xyz' else None
 return {'source':source,'seed':seed,'split':split,'data_sha256':d.metadata['source_sha256'],'domain_sha256':hfile(ROOT/'config/domain.json'),'rates_sha256':hfile(RATE),'checkpoint_sha256':hfile(cp) if cp else 'KDE_XY80_Z10','code_sha256':hfile(ROOT/'src/mining_rate_recomposition.py')+'|'+hfile(Path(__file__))}
def grouped_events(rec,i,gs):
 q=defaultdict(int)
 for g,z,y,x,n,src in rec[i]:
  if g in gs:q[(z,y,x)]+=n
 return [(z,y,x,n) for (z,y,x),n in q.items()]
def evaluate_source(state,source,seed,split,predict):
 d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean=state;path=CACHE/f'{source}_seed{seed}_{split}.json';k=key(source,seed,split,d)
 if path.exists():
  q=json.loads(path.read_text(encoding='utf8'))
  if q.get('key')==k:print('cache_valid',source,seed,split,flush=True);return q
 daily=[];lrows=[];D=[];cases={};ids=list(map(int,d.splits[split]));t=time.perf_counter()
 def consume(i,native_mu,p):
  assert np.isfinite(p).all() and np.all(p>=0);np.testing.assert_allclose(p.sum((1,2,3)),1,atol=1e-10)
  # 覆盖率只在有事件时定义；单能级排序在T0/T1之间复用并按需创建。
  single={}
  for rate_method in ('T0','T1'):
   mu=rates[(i,rate_method)]
   for lev,gs in GROUPS:
    rate,q=mix_group(mu,p,gs);ev=grouped_events(rec,i,gs);n=sum(e[3] for e in ev)
    if n and len(gs)==1:
     if gs[0] not in single:single[gs[0]]=selections(q,vol,d.areas)
     vs,xs=single[gs[0]]
    elif n:vs,xs=selections(q,vol,d.areas)
    else:vs=xs=None
    px=q.sum(0);xyz=sum(-c*np.log(q[z,y,x]) for z,y,x,c in ev);xy=sum(-c*np.log(px[y,x]) for z,y,x,c in ev);height=xyz-xy;lm=layer_mass(q,vol,frac);lnll=0.
    for e in d.events[i]:
     if e[0] in gs:lnll-=e[4]*np.log(lm[assign_layer(e[8],layers)])
    score=sparse_voxel_score(rate,q,ev);r={'date':str(d.days[i]),'split':split,'space_method':source,'seed':seed,'rate_method':rate_method,'level':lev,'production_status':str(d.status[i]),'target_advance_group':next(x['target_advance_group'] for x in frozen_features if x['target_day']==str(d.days[i])),'observed':n,'predicted_mu':rate,'count_poisson_nll':score['count_nll'],'occurrence_brier':(1-np.exp(-rate)-(n>0))**2,'xyz_position_nll':xyz if n else 'NA','xy_position_nll':xy if n else 'NA','conditional_height_nll':height if n else 'NA','layer_position_nll':lnll if n else 'NA','voxel_poisson_nll':score['voxel_nll'],'factorial_adjustment':score['factorial_adjustment']}
    for b in BUDGETS:r[f'volume_hits_{100*b:g}pct']=sum(c for z,y,x,c in ev if vs[b][0][z,y,x]) if n else 0;r[f'xy_hits_{100*b:g}pct']=sum(c for z,y,x,c in ev if xs[b][0][y,x]) if n else 0;r[f'actual_volume_fraction_{100*b:g}pct']=vs[b][1] if n else 'NA'
    daily.append(r)
    if lev in ('C','C+D'):
     actual=np.zeros(len(layers),int)
     for e in d.events[i]:
      if e[0] in gs:actual[assign_layer(e[8],layers)]+=1
     for j,L in enumerate(layers):lrows.append({'date':str(d.days[i]),'split':split,'space_method':source,'seed':seed,'rate_method':rate_method,'level':lev,'layer':L['layer'],'lithology':L['lithology'],'observed':int(actual[j]),'predicted':rate*lm[j],'layer_probability':lm[j]})
   if split=='evaluation':
    rate,q=mix_group(mu,p,(3,))
    if any(e[0]==3 for e in d.events[i]):
     if 3 not in single:single[3]=selections(q,vol,d.areas)
     vs,xs=single[3]
    for e in d.events[i]:
     if e[0]!=3:continue
     z,y,x=e[1:4];D.append({'date':str(d.days[i]),'source_row':str(e[5]),'event_id':e[10],'x_m':e[6],'y_m':e[7],'z_m':e[8],'energy_j':e[9],'space_method':source,'seed':seed,'rate_method':rate_method,'p_cell':q[z,y,x],'lambda_cell':rate*q[z,y,x],'at_least_one_probability':-np.expm1(-rate*q[z,y,x]),'volume_hit_5pct':bool(vs[.05][0][z,y,x]),'volume_hit_10pct':bool(vs[.1][0][z,y,x])})
  if str(d.days[i]) in CASES:
   cases[str(d.days[i])]={'native_mu':native_mu.tolist(),'C':{'XY':p[2].sum(0).tolist(),'XZ':p[2].sum(1).tolist(),'YZ':p[2].sum(2).tolist()},'D':{'XY':p[3].sum(0).tolist(),'XZ':p[3].sum(1).tolist(),'YZ':p[3].sum(2).tolist()}}
 def blocks():
  if hasattr(predict,'many'):
   for j in range(0,len(ids),4):
    block=ids[j:j+4];mus,ps=predict.many(block)
    for i,m,p in zip(block,mus,ps):yield i,m,p
  else:
   for i in ids:yield i,*predict(i)
 for pos,(i,m,p) in enumerate(blocks()):
  consume(i,np.asarray(m,float),np.asarray(p,float))
  if (pos+1)%50==0:print('progress',source,seed,split,pos+1,'/',len(ids),flush=True)
 q={'key':k,'elapsed_seconds':time.perf_counter()-t,'daily':daily,'layers':lrows,'D_events':D,'cases':cases};atomic_json(path,q);return q
def read_feature_rows():
 with (ROOT/'results/mining_conditioned_kde/target_mining_features.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
frozen_features=read_feature_rows()
def preflight(state):
 d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean=state;checks={'gpu':GPU,'device':torch.cuda.get_device_name(0),'events':d.metadata['selected_events'],'rates_sha256':hfile(RATE),'weights':{}}
 for s in SEEDS:
  cp=OLD/f'direct_xyz_seed{s}.pt';m=xp.make_model(d,ze,agg,dev);load(cp,m,protocol(d,'direct_xyz',s),dev);m.eval();checks['weights'][str(s)]=hfile(cp);del m
 for day in ('2023-04-18','2023-06-09','2023-06-12'):
  i=int(np.where(d.days==day)[0][0]);p=xp.kde_probability(d,rec,i,mean,vol,10);np.testing.assert_allclose(p.sum((1,2,3)),1,atol=1e-10)
 checks['fixed_days_checked']=3;checks['frozen_rate_keys']=len(rates);return checks
def native_reference():
 rows=[]
 for sp in ('validation','evaluation'):
  for source,seed in [('gaussian_kde_3d','baseline')]+[('direct_xyz',s) for s in SEEDS]:
   q=json.loads((OLD/'evaluation_cache'/f'{source}_seed{seed}_{sp}.json').read_text(encoding='utf8'))
   for r in q['metrics']:rows.append(r)
 return rows
def finalize(state,blocks,base,times):
 d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean=state;daily=sum((q['daily'] for q in blocks),[]);lrows=sum((q['layers'] for q in blocks),[]);D=sum((q['D_events'] for q in blocks),[]);metrics=aggregate(daily,['split','space_method','seed','rate_method','level']);states=aggregate(daily,['split','space_method','seed','rate_method','level','production_status','target_advance_group'])
 layer=[]
 for k in sorted({(x['split'],x['space_method'],str(x['seed']),x['rate_method'],x['level'],x['layer']) for x in lrows}):
  q=[x for x in lrows if (x['split'],x['space_method'],str(x['seed']),x['rate_method'],x['level'],x['layer'])==k];layer.append({'split':k[0],'space_method':k[1],'seed':k[2],'rate_method':k[3],'level':k[4],'layer':k[5],'lithology':q[0]['lithology'],'observed':sum(x['observed'] for x in q),'predicted':sum(x['predicted'] for x in q),'mean_layer_probability':np.mean([x['layer_probability'] for x in q])})
 pairs=[]
 for sp in ('validation','evaluation'):
  for src,seed in [('KDE','baseline')]+[('direct_xyz',str(s)) for s in SEEDS]:
   for lev in LEVELS+('C+D',):
    z={x['rate_method']:x for x in metrics if x['split']==sp and x['space_method']==src and str(x['seed'])==seed and x['level']==lev}
    pairs.append({'split':sp,'space_method':src,'seed':seed,'level':lev,**{f'T1_minus_T0_{f}':float(z['T1'][f])-float(z['T0'][f]) for f in ('daily_mae','poisson_nll_per_day','voxel_poisson_nll_per_day','xyz_position_nll_per_event','layer_position_nll_per_event')}})
 seed=[]
 for k in sorted({(x['split'],x['rate_method'],x['level']) for x in metrics if x['space_method']=='direct_xyz'}):
  q=[x for x in metrics if x['space_method']=='direct_xyz' and (x['split'],x['rate_method'],x['level'])==k];seed.append({'split':k[0],'rate_method':k[1],'level':k[2],**{f'{f}_{a}':fun([float(x[f]) for x in q]) for f in ('daily_mae','voxel_poisson_nll_per_day','xyz_position_nll_per_event') for a,fun in [('mean',np.mean),('min',min),('max',max)]}})
 write(OUT/'daily_predictions.csv',daily);write(OUT/'metrics_by_level.csv',metrics);write(OUT/'metrics_by_mining_state.csv',states);write(OUT/'layer_summary.csv',layer);write(OUT/'D_events.csv',D);write(OUT/'paired_differences.csv',pairs);write(OUT/'seed_summary.csv',seed);write(OUT/'native_reference.csv',native_reference());make_figures(state,blocks,metrics,layer,pairs);report(metrics,pairs)
 cfg={'protocol':'mining_rate_recomposition_v1','gpu':GPU,'batch_days':4,'inference_mode':True,'amp':True,'training':False,'fitting':False,'selection':False,'source':d.metadata,'frozen_rates_sha256':hfile(RATE),'weights':{str(s):hfile(OLD/f'direct_xyz_seed{s}.pt') for s in SEEDS},'kde':{'xy_m':80,'z_m':10,'background':.01},'timings':times};(OUT/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8');now=protected();assert now==base;(OUT/'protection_audit.json').write_text(json.dumps({'unchanged':True,'before':base,'after':now},ensure_ascii=False,indent=2),encoding='utf8');audit={'daily_rows':len(daily),'metrics_rows':len(metrics),'D_rows':len(D),'D_unique_events':len({x['source_row'] for x in D}),'expected_daily_rows':29920,'expected_metrics_rows':80,'core_finite':all(np.isfinite(float(x['voxel_poisson_nll_per_day'])) for x in metrics),'no_training':True};assert len(daily)==29920 and len(metrics)==80 and audit['D_unique_events']==10;(OUT/'numeric_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8');manifest()
def make_figures(state,blocks,metrics,layer,pairs):
 d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean=state;FIG.mkdir(parents=True,exist_ok=True);configure_thesis_style();case_rows=[];case_sel=[]
 for day,kind in zip(CASES,('正进尺','零进尺')):case_sel.append({'date':day,'rule':f'后期最早合法{kind}且C+D有事件日','selected_before_combination_prediction':True})
 write(OUT/'case_selection.csv',case_sel)
 for day in CASES:
  i=int(np.where(d.days==day)[0][0]);sources=[]
  for q in blocks:
   if day in q['cases'] and (q['key']['source']=='KDE' or str(q['key']['seed'])=='42'):sources.append(q)
  for proj in ('XY','XZ','YZ'):
   fig,axs=plt.subplots(2,2,figsize=(FULL_WIDTH_CM*CM,8*CM),layout='constrained');fields=[]
   for q in sources:
    case=q['cases'][day];src=q['key']['source'];seed=q['key']['seed'];pc=np.asarray(case['C'][proj]);pd=np.asarray(case['D'][proj])
    for rm in ('T0','T1'):
     mu=rates[(i,rm)];rate=float(mu[2]+mu[3]);field=mu[2]*pc+mu[3]*pd;fields.append((src,seed,rm,rate,field))
   vmax=max(x[4].max() for x in fields);mesh=None
   for ax,(src,seed,rm,rate,f) in zip(axs.flat,fields):
    if proj=='XY':mesh=ax.pcolormesh(d.x_edges,d.y_edges,f,cmap='Blues',vmin=0,vmax=vmax);ax.set_xlabel('X（m）');ax.set_ylabel('Y（m）')
    elif proj=='XZ':mesh=ax.pcolormesh(d.x_edges,ze,f,cmap='Blues',vmin=0,vmax=vmax);ax.set_xlabel('X（m）');ax.set_ylabel('Z（m）')
    else:mesh=ax.pcolormesh(d.y_edges,ze,f,cmap='Blues',vmin=0,vmax=vmax);ax.set_xlabel('Y（m）');ax.set_ylabel('Z（m）')
    if proj!='XY':
     for L in layers:ax.axhline(L['bottom_z_m'],c='#666',lw=.25,alpha=.5)
    ev=[e for e in d.events[i] if e[0] in (2,3)];ax.scatter([e[6] if proj!='YZ' else e[7] for e in ev],[e[7] if proj=='XY' else e[8] for e in ev],c='red',s=9,marker='x');ax.set_title(f"{METHOD_CN[src]}｜{rm}\nμ={rate:.2f}，实际={len(ev)}")
    case_rows.append({'date':day,'projection':proj,'space_method':src,'seed':seed,'rate_method':rm,'mu_CplusD':rate,'field_sum':f.sum(),'field_max':f.max()})
   fig.colorbar(mesh,ax=axs,label='期望次数（次/投影网格；预测期1日）');fig.suptitle(f'{day}｜C+D {proj}投影'+('（非切片）' if proj!='XY' else ''));save_figure(fig,FIG/f'case_{day}_{proj}');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6*CM),layout='constrained')
 for ax,sp in zip(axs,('validation','evaluation')):
  q=[x for x in pairs if x['split']==sp and x['level'] in ('C','C+D')];labels=[f"{x['space_method']}\n{x['level']}" for x in q];ax.bar(np.arange(len(q))-.18,[x['T1_minus_T0_poisson_nll_per_day'] for x in q],.36,label='总量项');ax.bar(np.arange(len(q))+.18,[x['T1_minus_T0_voxel_poisson_nll_per_day']-x['T1_minus_T0_poisson_nll_per_day'] for x in q],.36,label='位置/混合与常数项');ax.set_xticks(range(len(q)),labels,fontsize=5);ax.axhline(0,c='k',lw=.5);ax.set_title('验证' if sp=='validation' else '后期')
 axs[0].legend();save_figure(fig,FIG/'joint_nll_difference_decomposition');plt.close(fig)
 q=[x for x in layer if x['split']=='evaluation' and x['level']=='C+D' and x['space_method']=='KDE'];fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6*CM),layout='constrained');ls=sorted({x['layer'] for x in q});ax.plot(ls,[next(x['observed'] for x in q if x['layer']==l and x['rate_method']=='T0') for l in ls],'ko-',label='实际');
 for rm in ('T0','T1'):ax.plot(ls,[next(x['predicted'] for x in q if x['layer']==l and x['rate_method']==rm) for l in ls],'o-',label=rm)
 ax.axvspan(14,20,color='#f6ad55',alpha=.12);ax.axvline(18,c='#c53030',ls='--',lw=.8);ax.set_xlabel('170孔水平层序L编号');ax.set_ylabel('后期C+D实际/预计次数');ax.legend();save_figure(fig,FIG/'CplusD_layer_check');plt.close(fig);write(FIG/'plot_source_cases.csv',case_rows);write(FIG/'plot_source_joint_nll.csv',pairs);write(FIG/'plot_source_layers.csv',layer);(FIG/'captions_中文.md').write_text('案例图按采动记录和事件存在性预先固定。XZ/YZ为投影而非切片，细线为170孔水平层界假设。T0/T1只替换总量；单能级空间概率不变，C+D空间变化仅来自C/D混合比例。阴影或范围不是置信区间。\n',encoding='utf8')
def report(metrics,pairs):
 def p(sp,src,seed,lev):return next(x for x in pairs if x['split']==sp and x['space_method']==src and str(x['seed'])==str(seed) and x['level']==lev)
 kd=p('evaluation','KDE','baseline','C+D');ds=[p('evaluation','direct_xyz',s,'C+D') for s in SEEDS];text=f'''# 冻结三维空间分布接入T0/T1采动总量

> 条件历史评价；目标日实际进尺代替计划，后期已被多次查看，不是独立盲测。监测完整性、定位精度、Z绝对基准、日报完整性/发布时间仍为pending-data；170孔为水平层序假设。

## 直接回答
1. 后期C+D，T1相对T0：KDE体素联合NLL/日变化{kd['T1_minus_T0_voxel_poisson_nll_per_day']:+.4f}；二维多投影三种子均值{np.mean([x['T1_minus_T0_voxel_poisson_nll_per_day'] for x in ds]):+.4f}。单能级联合NLL变化中的空间项按代数固定，不能重复宣称新增空间证据。
2. T0/T1在同一空间源上的A/B/C/D概率、位置NLL和覆盖命中完全相同；两者差异来自冻结总量。C+D会因C/D总量比例改变混合空间概率，这不是重新学会定位。
3. 与各自原生完整预测的参照保存在`native_reference.csv`；T1组合没有重新训练空间模型或调参，比较必须同时看总量项与位置项。
4. 同总量下KDE与二维多投影的差别只来自冻结空间概率；神经三个种子不是T0/T1总量收益的三次独立证据。
5. L14—L20与L18见`layer_summary.csv`及层位图。预计次数下降可能只是全区mu下降，不能冒称地质约束改善；须同时看层概率和层位NLL。

## 固定实现
- 完整长方体5m域；正式KDE XY=80m、Z=10m、99%核+1%体积背景。
- 仅强协议读取`direct_xyz_seed42/43/44.pt`，GPU锁定RTX 4080 SUPER；无训练、拟合、选参或HTML。
- 每格至少一次概率为`-expm1(-lambda)`，是泊松假设下未经新增校准的概率。
''';(OUT/'README_中文.md').write_text(text,encoding='utf8')
def manifest():
 from PIL import Image
 rows=[]
 for p in sorted(FIG.iterdir()):
  if p.name=='figure_manifest.csv':continue
  r={'file':p.name,'sha256':hfile(p),'static':True,'source_sha256':hfile(RATE),'weight_hashes':'|'.join(hfile(OLD/f'direct_xyz_seed{s}.pt') for s in SEEDS)}
  if p.suffix=='.png':im=Image.open(p);r.update({'dpi_x':im.info.get('dpi',(0,))[0],'pixels':f'{im.width}x{im.height}','opaque':im.mode!='RGBA' or im.getextrema()[-1][0]==255})
  rows.append(r)
 write(FIG/'figure_manifest.csv',rows);files=sorted(x for x in OUT.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text(''.join(f'{hfile(x)}  {x.relative_to(OUT).as_posix()}\n' for x in files),encoding='utf8')
def run(resume=False,final=False):
 OUT.mkdir(parents=True,exist_ok=True);base_path=OUT/'protected_before.json'
 if base_path.exists():base=json.loads(base_path.read_text(encoding='utf8'))
 else:base=protected();base_path.write_text(json.dumps(base,ensure_ascii=False,indent=2),encoding='utf8')
 if protected()!=base:raise RuntimeError('既有输入/权重保护哈希变化')
 if final:
  state=setup();blocks=[json.loads(p.read_text(encoding='utf8')) for p in sorted(CACHE.glob('*.json'))];finalize(state,blocks,base,{'mode':'finalize-only'});return
 state=setup();checks=preflight(state);(OUT/'preflight.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8');d,rec,ze,agg,dev,pc,vol,rates,layers,frac,mean=state;blocks=[];t0=time.perf_counter();base_mu=prior_recent_rate(d.counts,d.splits['train'])[0]
 kpred=lambda i:(base_mu[i],xp.kde_probability(d,rec,i,mean,vol,10))
 for sp in ('validation','evaluation'):blocks.append(evaluate_source(state,'KDE','baseline',sp,kpred))
 for seed in SEEDS:
  m=xp.make_model(d,ze,agg,dev);load(OLD/f'direct_xyz_seed{seed}.pt',m,protocol(d,'direct_xyz',seed),dev);m.eval();pred=xp.neural_predictor(m,pc,rec,dev)
  for sp in ('validation','evaluation'):blocks.append(evaluate_source(state,'direct_xyz',seed,sp,pred))
  del pred,m;torch.cuda.empty_cache()
 finalize(state,blocks,base,{'total_seconds':time.perf_counter()-t0,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20})
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--preflight',action='store_true');g.add_argument('--resume',action='store_true');g.add_argument('--finalize-only',action='store_true');a=p.parse_args()
 if a.preflight:
  OUT.mkdir(parents=True,exist_ok=True);q=preflight(setup());print(json.dumps(q,ensure_ascii=False));return
 run(a.resume,a.finalize_only)
if __name__=='__main__':main()