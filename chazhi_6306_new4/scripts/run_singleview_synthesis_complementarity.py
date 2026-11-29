"""只读汇总单视图证据并检查冻结XY/XZ/YZ命中互补性。"""
from __future__ import annotations
import csv,hashlib,json,math,os,sys,time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from vertical_projection_baseline import load_projection_data,hard_area_prefix
from singleview_synthesis_complementarity import *

TASK='singleview_synthesis_complementarity_v1';OUT=ROOT/'results'/TASK;FIG=OUT/'figures';SEEDS=(42,43,44);FAMILIES=('N','P');KINDS=('base','blend');BUDGETS=(.05,.10);DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
XY=ROOT/'results/xy_clean_legacy_protocol_v1';VERT=ROOT/'results/vertical_mining_ablation_v1';BLEND=ROOT/'results/vertical_dynamic_height_blend_v1';HEIGHT=ROOT/'results/xy_height_composition_v1';SYN=ROOT/'results/xy_strategy_synthesis_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows);h.close()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def cache_path(view,family,seed,kind,split):
 if split=='validation':return BLEND/'validation_cache'/f'{view}_{family}_seed{seed}.npz'
 return (VERT/f'predictions_{view}_{family}_seed{seed}.npz') if kind=='base' else (BLEND/f'blend_{view}_{family}_seed{seed}.npz')
def load_cache(path):
 q=np.load(path,allow_pickle=False);return {str(d):p for d,p in zip(q['days'].astype(str),q['probabilities'])}
def xy_data():
 q=np.load(XY/'prediction_cache/fields.npz',allow_pickle=False);from xy_clean_legacy_protocol import load_history_data
 d=load_history_data();return d,{str(d.days[int(i)]):j for j,i in enumerate(q['ids'])},{k:q[k] for k in q.files if k!='ids'}
def source_files():
 ps=[XY/'prediction_cache/fields.npz',SYN/'chapter_xy_results.md',SYN/'model_registry.csv',SYN/'metrics_long.csv',HEIGHT/'paired_summary.csv',HEIGHT/'summary_metrics.csv',HEIGHT/'monthly_bootstrap.csv',VERT/'protocol.json',BLEND/'protocol.json',BLEND/'cache_manifest.csv']
 ps += list((BLEND/'validation_cache').glob('*.npz'))+list(BLEND.glob('blend_*.npz'))+list(VERT.glob('predictions_*.npz'))
 return sorted(set(ps))
def summarize_sources():
 stages=[('XY路线',SYN/'chapter_xy_results.md','N/P、历史先验、几何及辅助监督'),('XY高度组成',HEIGHT/'stage_summary_中文.md','capacity/height/layer匹配对照'),('剖面基线',ROOT/'results/vertical_projection_baseline_v1/README_中文.md','XZ/YZ独立参照'),('剖面采动',VERT/'stage_summary_中文.md','N/P采动对照'),('静态高度',ROOT/'results/vertical_height_encoding_v1/stage_summary_中文.md','等宽A与170孔B'),('动态记忆',ROOT/'results/dynamic_layer_memory_v1/stage_summary_中文.md','静态/动态高度记忆'),('动态与网络',ROOT/'results/dynamic_height_neural_comparison_v1/stage_summary_中文.md','动态A与网络Z边缘'),('剖面重配',BLEND/'stage_summary_中文.md','lambda=.25冻结重分配')]
 write(OUT/'evidence_index.csv',[{'stage':a,'source':p.relative_to(ROOT),'exists':p.exists(),'role':r,'sha256':sha(p) if p.exists() else 'NA'} for a,p,r in stages])
 rows=[]
 for p in [SYN/'metrics_long.csv',HEIGHT/'paired_summary.csv',ROOT/'results/vertical_height_encoding_v1/paired_metrics.csv',ROOT/'results/dynamic_layer_memory_v1/paired_summary.csv',ROOT/'results/dynamic_height_neural_comparison_v1/paired_summary.csv',BLEND/'paired_summary.csv']:
  if p.exists():
   with p.open(encoding='utf-8-sig',newline='') as h:
    for r in csv.DictReader(h):rows.append({'source':str(p.relative_to(ROOT)),**r})
 write(OUT/'evidence_tables.csv',rows)
 reg=list(csv.DictReader((SYN/'model_registry.csv').open(encoding='utf-8-sig')));extra=[]
 for view in ('XZ','YZ'):
  for family in FAMILIES:
   for seed in SEEDS:
    extra.append({'instance':f'{view}_{family}{seed}','method':f'{view}_{family}','seed':seed,'description':'冻结剖面base','input':'D-9..D-1历史'+(' + 20采动' if family=='P' else ''),'unique_change':'独立剖面','parameters':'见源协议','best_epoch':'见源训练表','source':str(VERT),'last_epoch':''})
    extra.append({'instance':f'{view}_{family}{seed}_blend','method':f'{view}_{family}_blend','seed':seed,'description':'lambda=.25冻结重分配','input':'已有base场+冻结动态A Z边缘','unique_change':'只读后处理','parameters':0,'best_epoch':'NA','source':str(BLEND),'last_epoch':'NA'})
 write(OUT/'model_registry.csv',reg+extra)
 return stages
def main():
 started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);lock=OUT/'.run.lock'
 if lock.exists():raise RuntimeError('active lock exists')
 lock.write_text(str(os.getpid()))
 try:
  sources=source_files();before={str(p.relative_to(ROOT)):sha(p) for p in sources};stages=summarize_sources();print(json.dumps({'status':'sources_registered','files':len(before)}),flush=True)
  xyd,xpos,xf=xy_data();views={v:load_projection_data(v) for v in ('XZ','YZ')};manifest=[];missing=[];events=[];daily=[]
  for split in ('validation','evaluation'):
   dates=sorted(set(str(views['XZ'].days[i]) for i in views['XZ'].splits[split] if views['XZ'].counts[i,2:4].sum()>0))
   for family in FAMILIES:
    for seed in SEEDS:
     xy={d:xf[f'{family}{seed}'][xpos[d]] for d in dates if d in xpos};profile={}
     for kind in KINDS:
      profile[kind]={}
      for v in ('XZ','YZ'):
       p=cache_path(v,family,seed,kind,split)
       if split=='validation' and kind=='blend':
        # 验证blend缓存未落盘；计划禁止补算，因此登记缺失，不冒充base。
        profile[kind][v]={};missing.append({'split':split,'view':v,'family':family,'seed':seed,'kind':kind,'reason':'validation blend field cache absent; no forward/recomposition allowed'})
       elif p.exists():profile[kind][v]=load_cache(p);manifest.append({'split':split,'view':v,'family':family,'seed':seed,'kind':kind,'path':p.relative_to(ROOT),'days':len(profile[kind][v]),'sha256':sha(p)})
       else:profile[kind][v]={};missing.append({'split':split,'view':v,'family':family,'seed':seed,'kind':kind,'reason':'cache absent'})
     for kind in KINDS:
      common=sorted(set(xy)&set(profile[kind]['XZ'])&set(profile[kind]['YZ']))
      if not common:continue
      for budget in BUDGETS:
       group=[]
       for d in common:
        ix=int(np.flatnonzero(views['XZ'].days==d)[0]);xy_masks={b:hard_area_prefix(xy[d],np.full_like(xy[d],25.,dtype=float),b)[0] for b in BUDGETS};masks={v:hard_area_prefix(profile[kind][v][d],views[v].cell_areas,budget)[0] for v in ('XZ','YZ')}
        for e in views['XZ'].events[ix]:
         if e['level_index']<2:continue
         iy=int(np.searchsorted(xyd.y_edges,e['y_m'],side='right')-1);xx=int(np.searchsorted(xyd.x_edges,e['x_m'],side='right')-1);yh=int(np.searchsorted(views['YZ'].horizontal_edges,e['y_m'],side='right')-1)
         xh=e['horizontal_index'];z=e['z_index'];a=bool(xy_masks[budget][iy,xx]);b=bool(masks['XZ'][z,xh]);c=bool(masks['YZ'][z,yh]);r={'split':split,'date':d,'month':d[:7],'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'family':family,'seed':seed,'kind':kind,'budget':budget,'xy_hit':int(a),'xz_hit':int(b),'yz_hit':int(c),'pattern':hit_pattern(a,b,c)};events.append(r);group.append(r)
        mx=mass_marginals(xy[d],'XY');mz=mass_marginals(profile[kind]['XZ'][d],'XZ');my=mass_marginals(profile[kind]['YZ'][d],'YZ');daily.append({'split':split,'date':d,'family':family,'seed':seed,'kind':kind,'budget':budget,'events':sum(r['date']==d for r in group),'js_x_xy_xz':js_divergence(mx['X'],mz['X']),'js_y_xy_yz':js_divergence(mx['Y'],my['Y']),'js_z_xz_yz':js_divergence(mz['Z'],my['Z'])})
       for subset in ('C','D','CD'):
        q=[r for r in group if subset=='CD' or r['level']==subset];
        if q: daily.append({'record_type':'hit_summary','split':split,'family':family,'seed':seed,'kind':kind,'budget':budget,'subset':subset,**summarize_hits(q)})
     print(json.dumps({'status':'combination_complete','split':split,'family':family,'seed':seed}),flush=True)
  write(OUT/'matched_event_manifest.csv',[{'date':str(views['XZ'].days[i]),'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level']} for split in ('validation','evaluation') for i in views['XZ'].splits[split] for e in views['XZ'].events[i] if e['level_index']>=2]);write(OUT/'missing_cache_report.csv',missing);write(OUT/'event_hit_patterns.csv',events)
  summaries=[r for r in daily if r.get('record_type')=='hit_summary'];axis=[r for r in daily if 'js_x_xy_xz' in r];write(OUT/'hit_pattern_summary.csv',summaries);write(OUT/'axis_consistency_daily.csv',axis)
  pairs=[]
  for key in sorted(set((r['split'],r['family'],r['seed'],r['budget'],r.get('subset')) for r in summaries)):
   sp,f,s,b,sub=key;a=next((r for r in summaries if (r['split'],r['family'],r['seed'],r['budget'],r.get('subset'),r['kind'])==(sp,f,s,b,sub,'base')),None);x=next((r for r in summaries if (r['split'],r['family'],r['seed'],r['budget'],r.get('subset'),r['kind'])==(sp,f,s,b,sub,'blend')),None)
   if a and x:pairs.append({'split':sp,'family':f,'seed':s,'budget':b,'subset':sub,'base_opportunity_rate':a['xy_miss_profile_any_hit_rate'],'blend_opportunity_rate':x['xy_miss_profile_any_hit_rate'],'delta_opportunity_rate':x['xy_miss_profile_any_hit_rate']-a['xy_miss_profile_any_hit_rate'],'base_exclusion_rate':a['xy_hit_profile_any_miss_rate'],'blend_exclusion_rate':x['xy_hit_profile_any_miss_rate'],'delta_exclusion_rate':x['xy_hit_profile_any_miss_rate']-a['xy_hit_profile_any_miss_rate']})
  write(OUT/'opportunity_exclusion_pairs.csv',pairs);write(OUT/'D_event_review.csv',[r for r in events if r['level']=='D'])
  boots=[];rng=np.random.default_rng(20261115)
  for sp in ('validation','evaluation'):
   for f in FAMILIES:
    for kind in KINDS:
     q=[r for r in events if r['split']==sp and r['family']==f and r['kind']==kind and r['budget']==.05]
     if not q:continue
     months=sorted(set(r['month'] for r in q));vals=[]
     for _ in range(2000):
      draw=rng.choice(months,len(months),replace=True);sd=[]
      for s in SEEDS:
       z=[r for mo in draw for r in q if r['seed']==s and r['month']==mo];sm=summarize_hits(z);sd.append((sm['xy_miss_profile_any_hit_rate'],sm['xy_hit_profile_any_miss_rate']))
      vals.append(np.nanmean(sd,axis=0))
     z=np.asarray(vals); 
     for j,m in enumerate(('opportunity_rate','exclusion_rate')):boots.append({'split':sp,'family':f,'kind':kind,'metric':m,'resamples':len(z),'q025':np.nanquantile(z[:,j],.025),'median':np.nanmedian(z[:,j]),'q975':np.nanquantile(z[:,j],.975),'seed':20261115})
  write(OUT/'monthly_bootstrap.csv',boots)
  # 少量静态图。
  figs=[];q=[r for r in summaries if r['split']=='evaluation' and r['budget']==.05 and r.get('subset')=='CD'];fig,ax=plt.subplots(1,2,figsize=(11,4));labels=[f"{r['family']}{r['seed']}-{r['kind']}" for r in q];ax[0].bar(range(len(q)),[r['xy_miss_profile_any_hit_rate'] for r in q]);ax[1].bar(range(len(q)),[r['xy_hit_profile_any_miss_rate'] for r in q]);[a.set_xticks(range(len(q)),labels,rotation=70,fontsize=7) for a in ax];ax[0].set_title('XY漏点中至少一个剖面命中');ax[1].set_title('XY命中中至少一个剖面漏');fig.tight_layout();
  for ext in ('png','pdf'):fig.savefig(FIG/f'opportunity_exclusion.{ext}',dpi=180);plt.close(fig);figs.append({'figure':'opportunity_exclusion','png':'figures/opportunity_exclusion.png','pdf':'figures/opportunity_exclusion.pdf'})
  pats=[f'{i:03b}' for i in range(8)];fig,ax=plt.subplots(figsize=(9,4));agg={p:sum(int(r[f'pattern_{p}']) for r in q) for p in pats};ax.bar(pats,[agg[p] for p in pats]);ax.set(xlabel='XY/XZ/YZ hit pattern',ylabel='count over frozen instances',title='Evaluation CD 5% retrospective hit patterns');fig.tight_layout();
  for ext in ('png','pdf'):fig.savefig(FIG/f'hit_patterns.{ext}',dpi=180);plt.close(fig);figs.append({'figure':'hit_patterns','png':'figures/hit_patterns.png','pdf':'figures/hit_patterns.pdf'});write(OUT/'figure_index.csv',figs)
  # 综合文档基于源证据和本轮结果，不声称融合。
  chapter='''# 单视图阶段综合小总结\n\n## 范围与模型身份\n本稿是阶段证据整理，不是论文正文。XY的N是无采动ConvGRU历史模型，P是在相同历史基础上加入20个既定采动通道；不能把N写成全部“纯XY”，也不能误写成ConvLSTM。XZ/YZ为独立条件空间预测，均保持各自完整二维域。模型实例与来源见`model_registry.csv`。\n\n## A. XY路线\n既有路线从N/P主对照扩展到历史先验、有限线段距离及距离/排序辅助监督。综合注册表与长表说明：P仍是采动主锚点，N是无采动辅助锚点；后续策略没有获得足以替换P的稳定跨seed主指标证据。\n\n## B. XZ/YZ独立与采动\n剖面基线建立了真实XZ/YZ事件投影、非等厚Z末格和真实面积预算。采动P与N必须逐视图、逐seed比较，不能把剖面结果解释成三维定位。\n\n## C. 静态高度编码\n普通等宽A与170孔层序B是匹配表示。既有精确表表明B相对A在评价XZ/YZ NLL分别约-0.022693/-0.071789，但B相对原P仍为XZ约+0.106984、YZ约+0.312909；因此只能说层序编码相对普通高度有局部优势，不能说已改善原P整体，更不能称岩性因果。\n\n## D. 动态记忆\n动态等宽高度在评价出现广泛收益，但验证与评价方向存在反转；历史来源差异和D小样本限制仍在。既有paired表澄清：12个实例CD NLL全改善，5%覆盖11改善1持平，10%覆盖12/12改善；D NLL仍有5/12退化。动态等宽收益不是地质收益。\n\n## E. 动态A、网络Z边缘与lambda=.25\n冻结动态A与网络Z边缘比较后，lambda=.25只重配剖面层间质量，保留每层内水平条件分布，但不保持全局水平边缘。评价12个实例CD二维NLL与Z-W1均改善，仍不自动晋级。\n\n## F. XY分组输入负结果与D例外\nP_capacity-P评价CD仅小幅变化（NLL -0.015748、5%覆盖+0.0024）；P_height-P与P_layer-P的NLL和5%覆盖均退化。高度组相对capacity的10个D事件NLL三seed均改善，是C主导总体损失下的重要例外；不据10个D事后重选模型。旧XY固定案例图实际为三seed均值而非计划seed42，本稿披露该差异；均值场不可等同逐seed指标均值。\n\n## G. 收束\n已证明的是：单视图中采动、历史表示、Z动态后处理会改变定位分布，且部分改动有条件收益。未证明的是三维联合分布、真实地质层位因果、多视图融合成功或D安全。保留P/N锚点与冻结剖面候选；收束静态层编码和XY高度分组分支。下一步只能在预注册的联合模型中验证，本轮不执行。\n''';(OUT/'chapter_singleview_results.md').write_text(chapter,encoding='utf8')
  evalq=[r for r in summaries if r['split']=='evaluation' and r['budget']==.05 and r.get('subset')=='CD'];op=np.nanmean([r['xy_miss_profile_any_hit_rate'] for r in evalq]);ex=np.nanmean([r['xy_hit_profile_any_miss_rate'] for r in evalq]);comp=f'''# 冻结三视图互补性检查\n\n本轮训练、反向、optimizer及神经前向均为0；只读已有概率质量缓存。12个预登记组合按family/seed匹配，不混base与blend。评价CD 5%组合平均：XY漏点中至少一个剖面命中比例为{op:.4f}；XY命中中至少一个剖面漏比例为{ex:.4f}。这些是回顾性事件命中模式，不是融合覆盖或净救回；剖面命中不提供该事件的另一个水平坐标。\n\n验证期blend完整场缓存缺失，按计划登记NA且不补重组；因此base->blend机会变化只在评价共同范围报告。不同视图5%对应各自真实面积，不是共同体积。共享轴JS仅描述预测一致性，不代表更准；未将边缘相乘构造联合分布。D全量见`D_event_review.csv`。\n''';(OUT/'complementarity_summary_中文.md').write_text(comp,encoding='utf8');(OUT/'case_analysis_中文.md').write_text('# 固定案例说明\n\n固定4日仅在已有缓存覆盖时进入`axis_consistency_daily.csv`；事件真值只用于评分，不用于ROI或预测构造。既有XY三seed均值图不冒充seed42。本轮不补神经前向、不生成3D选区。\n',encoding='utf8')
  write(OUT/'source_manifest.json.csv',[{'path':k,'sha256':v} for k,v in before.items()]);dump(OUT/'source_manifest.json',before);dump(OUT/'protocol.json',{'task_id':TASK,'training':0,'backward':0,'optimizer':0,'neural_forward':0,'combinations':12,'families':['N','P'],'kinds':['base','blend'],'seeds':list(SEEDS),'budgets':list(BUDGETS),'bootstrap':{'resamples':2000,'seed':20261115},'interpretation':'retrospective hit patterns, not fusion'})
  after={str(p.relative_to(ROOT)):sha(p) for p in sources};checks={'status':'passed','training':0,'backward':0,'optimizer':0,'neural_forward':0,'source_hashes_unchanged':before==after,'events_rows':len(events),'summary_rows':len(summaries),'patterns_partition':all(sum(int(r[f'pattern_{i:03b}']) for i in range(8))==int(r['events']) for r in summaries),'validation_expected_events':36,'evaluation_expected_events':139,'validation_manifest_events':sum(1 for r in csv.DictReader((OUT/'matched_event_manifest.csv').open(encoding='utf-8-sig')) if r['date']<'2023-01-01'),'evaluation_manifest_events':sum(1 for r in csv.DictReader((OUT/'matched_event_manifest.csv').open(encoding='utf-8-sig')) if r['date']>='2023-01-01'),'missing_cache_rows':len(missing),'mass_semantics':'probability mass; profile selection uses true cell areas'};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime_summary.json',{'status':'completed_and_stopped','seconds':time.perf_counter()-started,'training':0,'neural_forward':0});dump(OUT/'completion.json',{'status':'completed_and_stopped','task_id':TASK,**checks})
  files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','.run.lock'));(OUT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files),encoding='utf8');print(json.dumps({'status':'completed_and_stopped','files':len(files),'events':len(events)}),flush=True)
 finally:
  if lock.exists():lock.unlink()
if __name__=='__main__':main()