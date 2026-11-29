"""补齐xy_cross_stripe_fix_v2三方全期表及六日静态对照；只读checkpoint，不训练。"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from xy_local_gated_spatial_head import make_model
from xy_independent_spatial_head import make_model as make_v1
from face_roi_evaluation import load_face_rows,dminus1_face
from thesis_model_200day_atlas import roi_slices

OUT=ROOT/'results/xy_cross_stripe_fix_v2';FIG=OUT/'figures';CP=OUT/'checkpoints/best.pt';BASE=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt';V1=ROOT/'results/xy_cross_stripe_fix_v1/checkpoints/best.pt'
V1OUT=ROOT/'results/xy_cross_stripe_fix_v1'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def read_rows(p):
 with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def merge_v1_rows(v2_path,v1_name,levels=None):
 """保留v2基线/候选并只读追加v1候选，避免重新做全期推理。"""
 rows=read_rows(v2_path)
 old=[r for r in read_rows(V1OUT/v1_name) if r.get('model')=='independent_xy']
 for r in old:r['model']='independent_xy_v1'
 rows=[r for r in rows if r.get('model')!='independent_xy_v1']+old
 if levels is not None:rows=[r for r in rows if r.get('level') in levels]
 write(v2_path,rows);return rows
def mark(ax,events,levels,xe,ye,roi=None):
 for e in events:
  if e[0] not in levels:continue
  x=(xe[e[3]]+xe[e[3]+1])/2;y=(ye[e[2]]+ye[e[2]+1])/2
  if roi:
   y0,y1,x0,x1=roi
   if not(x0<=e[3]<x1 and y0<=e[2]<y1):continue
  ax.scatter(x,y,s=34,marker='x',c='cyan' if e[0]==2 else 'lime',linewidths=1.2)
def image(ax,a,extent,title,vmax,events,levels,xe,ye,roi=None):
 ax.imshow(a,origin='lower',extent=extent,aspect='equal',interpolation='nearest',cmap='magma',vmin=0,vmax=vmax);mark(ax,events,levels,xe,ye,roi);ax.set_title(title)
def save(fig,stem,index,kind,date):
 fig.savefig(FIG/f'{stem}.png',dpi=190);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);index.append({'date':date,'kind':kind,'png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf'})
def main():
 t=time.perf_counter();assert torch.cuda.is_available();base_before=sha(BASE);candidate_before=sha(CP);v1_before=sha(V1)
 d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);dev=torch.device('cuda');cache=TrueProjectionCache(d,xz,yz,w,dev)
 base=xp.make_model(d,ze,agg,dev);load(BASE,base,protocol(d,'direct_xyz',42),dev)
 q=torch.load(CP,map_location=dev,weights_only=False);assert q.get('complete');cand=make_model(d,ze,agg,dev);cand.load_state_dict(q['state_dict'])
 q1=torch.load(V1,map_location=dev,weights_only=False);assert q1.get('complete');v1=make_v1(d,ze,agg,dev);v1.load_state_dict(q1['state_dict']);base.eval();v1.eval();cand.eval()
 preds={'baseline':xp.neural_predictor(base,cache,None,dev),'independent_xy_v1':xp.neural_predictor(v1,cache,None,dev),'local_gated_xy_v2':xp.neural_predictor(cand,cache,None,dev)};faces=load_face_rows();index=[];roi_rows=[];texture=[];proj_error=0.
 for date in DATES:
  i=int(np.where(d.days==date)[0][0]);events=d.events[i];roi=roi_slices(d.x_edges,d.y_edges,dminus1_face(date,faces));roi_rows.append({'date':date,'roi':str(roi),'valid':roi is not None})
  values={}
  for name,pred in preds.items():
   mu,p=pred(i);values[name]={'mu':mu,'p':p}
   proj_error=max(proj_error,float(np.max(np.abs(p.sum((1,2,3))-1))))
  # 全域+固定R80局部；C/D/CD逐行，模型同色标。
  fig,axs=plt.subplots(3,6,figsize=(23,11),layout='constrained')
  for rr,(L,levels) in enumerate((('C',(2,)),('D',(3,)),('C+D',(2,3)))):
   fs={n:sum(v['mu'][g]*v['p'][g].sum(0) for g in levels) for n,v in values.items()};vmax=max(a.max() for a in fs.values())
   for cc,n in enumerate(preds):
    prob=fs[n]/max(fs[n].sum(),1e-300);pv=prob[d.areas>0];texture.append({'date':date,'model':n,'level':L,'spatial_entropy':float(-(pv*np.log(np.maximum(pv,1e-300))).sum()),'peak_to_mean':float(pv.max()/pv.mean())})
    image(axs[rr,cc],fs[n],(d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]),f'{L} {n} global',vmax,events,levels,d.x_edges,d.y_edges)
    if roi:
     y0,y1,x0,x1=roi;a=fs[n][y0:y1,x0:x1];extent=(d.x_edges[x0],d.x_edges[x1],d.y_edges[y0],d.y_edges[y1]);image(axs[rr,cc+3],a,extent,f'{L} {n} R80',vmax,events,levels,d.x_edges,d.y_edges,roi)
    else:axs[rr,cc+3].axis('off');axs[rr,cc+3].set_title('R80 unavailable')
  fig.suptitle(f'{date}: three models; shared scale by level; nearest; C=cyan,D=lime');save(fig,f'{date}_XY_global_local_levels',index,'XY_global_local_C_D_CD_three_models',date)
  # XZ/YZ检查：按模型同投影色标，附事件位置。
  fig,axs=plt.subplots(2,3,figsize=(18,8),layout='constrained');fields={n:v['mu'][2]*v['p'][2]+v['mu'][3]*v['p'][3] for n,v in values.items()};xzv={n:a.sum(1) for n,a in fields.items()};yzv={n:a.sum(2) for n,a in fields.items()}
  for col,n in enumerate(preds):
   vm=max(a.max() for a in xzv.values());axs[0,col].imshow(xzv[n],origin='lower',extent=(d.x_edges[0],d.x_edges[-1],ze[0],ze[-1]),aspect='auto',interpolation='nearest',cmap='magma',vmin=0,vmax=vm);axs[0,col].set_title(f'{n} C+D XZ')
   vm=max(a.max() for a in yzv.values());axs[1,col].imshow(yzv[n],origin='lower',extent=(d.y_edges[0],d.y_edges[-1],ze[0],ze[-1]),aspect='auto',interpolation='nearest',cmap='magma',vmin=0,vmax=vm);axs[1,col].set_title(f'{n} C+D YZ')
   for e in events:
    if e[0] in (2,3):
     color='cyan' if e[0]==2 else 'lime';zz=(ze[e[1]]+ze[e[1]+1])/2;xx=(d.x_edges[e[3]]+d.x_edges[e[3]+1])/2;yy=(d.y_edges[e[2]]+d.y_edges[e[2]+1])/2;axs[0,col].scatter(xx,zz,c=color,marker='x');axs[1,col].scatter(yy,zz,c=color,marker='x')
  fig.suptitle(f'{date}: C+D XZ/YZ check; nearest; shared scale by projection');save(fig,f'{date}_XZ_YZ',index,'XZ_YZ_CD',date)
 write(OUT/'figure_index.csv',index);write(OUT/'frozen_dates_and_roi.csv',roi_rows);write(OUT/'texture_metrics.csv',texture)
 # v1已有完整全期缓存，只读并入三方表；基线行仍以本任务现有表为准。
 metrics=merge_v1_rows(OUT/'metrics_by_period.csv','metrics_by_period.csv',{'C','D','C+D'})
 daily=merge_v1_rows(OUT/'daily_evaluation.csv','daily_evaluation.csv',{'C','D','C+D'})
 fixed=merge_v1_rows(OUT/'fixed_baseline_mu_attribution.csv','fixed_baseline_mu_attribution.csv')
 checks=json.loads((OUT/'numeric_checks.json').read_text(encoding='utf8'));checks.update({'baseline_sha_unchanged':sha(BASE)==base_before,'candidate_checkpoint_sha_unchanged':sha(CP)==candidate_before,'v1_checkpoint_sha_unchanged':sha(V1)==v1_before,'projection_probability_mass_max_abs':proj_error,'frozen_dates':6,'global_local_level_pages':6,'xz_yz_pages':6,'static_png_pdf_pairs':12,'comparison_models':sorted(set(r['model'] for r in metrics)),'metrics_by_period_rows':len(metrics),'daily_evaluation_rows':len(daily),'fixed_mu_rows':len(fixed),'training_runs_total':1,'training_runs_this_finalize':0,'old_diagnostic_rerun':False});dump(OUT/'numeric_checks.json',checks)
 runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf8'));runtime.update({'finalize_seconds':time.perf_counter()-t,'finalize_gpu':torch.cuda.get_device_name(0),'finalize_training_runs':0,'status':'completed_and_stopped'});dump(OUT/'runtime.json',runtime)
 completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'));completion.update(checks);completion.update(runtime);completion['candidate_auto_selected']=False;dump(OUT/'completion.json',completion)
 lk={(r['split'],r['model'],r['level']):r for r in metrics}
 ent={};peak={}
 for r in texture:
  ent.setdefault(r['model'],[]).append(float(r['spatial_entropy']));peak.setdefault(r['model'],[]).append(float(r['peak_to_mean']))
 names=(('baseline','原基线'),('independent_xy_v1','v1独立XY'),('local_gated_xy','v2局部门控'))
 lines=['# XY条纹修复v2：局部门控融合单候选对照','',f"状态：`completed_and_stopped`。仅`local_gated_xy` seed42从头训练一次，验证期选中epoch {q['selected_epoch']}；正式基线和v1均只读复用，未追加种子、轮次或结构。",'',
 '## 直接结论','',
 '- **规则条纹是否减轻**：六日三方同色标、nearest静态图用于直接审阅；v2未呈现原基线的强规则十字结构，但广播张量仍存在并经局部门控调制，不能声称数学保证无条纹。行列方差只作描述，不作为选模依据。',
 f"- **热点局部反差是否恢复**：六日C+D空间熵均值原基线/v1/v2=`{np.mean(ent['baseline']):.3f}/{np.mean(ent['independent_xy_v1']):.3f}/{np.mean(ent['local_gated_xy_v2']):.3f}`，峰均比=`{np.mean(peak['baseline']):.2f}/{np.mean(peak['independent_xy_v1']):.2f}/{np.mean(peak['local_gated_xy_v2']):.2f}`。相对v1，v2恢复局部反差；这些描述量不能单独代表准确率。",
 '- **覆盖与NLL权衡**：完整表同时报告C/D/C+D的XY、XYZ、条件高度、覆盖与总量误差，不以单项有利指标概括。v2的C+D位置指标优于基线和v1，总量MAE略差；D仅验证6条、历史评价10条，部分D指标反向。',
 '- **模型处置**：候选不自动替换论文主模型；历史评价已被查看，只是探索性回顾结果，不是盲测。','',
 '## 结构','',
 '- 门控3×3卷积由fxy生成gx/gy，局部调制对齐后的XZ/YZ广播；36→8→4两层3×3卷积形成仅供XY空间头的残差。原融合总量头和XZ/YZ条件高度头不变。',
 '- 门控零初始化使初始门值0.5，残差末层零初始化使初始空间残差为0。这是联合候选，不能把结果单独归因于门控或卷积。',
 f"- 参数{checks['parameter_count']}；{runtime['gpu']}训练{runtime['training_seconds']:.2f}秒，峰值显存{runtime['peak_gpu_MiB']:.2f} MiB。",'',
 '## 全期三方结果','',
 '|时期|模型|能级|事件数|XY NLL|XYZ NLL|条件高度NLL|5%/10%/20% XY覆盖|日总量MAE|','|---|---|---|---:|---:|---:|---:|---|---:|']
 for sp in ('validation','evaluation'):
  for key,label in names:
   for level in ('C','D','C+D'):
    z=lk[(sp,key,level)];lines.append(f"|{sp}|{label}|{level}|{z['observed_events']}|{float(z['xy_position_nll_per_event']):.4f}|{float(z['xyz_position_nll_per_event']):.4f}|{float(z['conditional_height_nll_per_event']):.4f}|{float(z['xy_coverage_5pct']):.3f}/{float(z['xy_coverage_10pct']):.3f}/{float(z['xy_coverage_20pct']):.3f}|{float(z['daily_mae']):.4f}|")
 lines+=['','## 交付与边界','',
 '- `metrics_by_period.csv`、`daily_evaluation.csv`与`fixed_baseline_mu_attribution.csv`均含三组模型；v1行来自其冻结完整缓存，不重训、不重做全期推理。',
 '- 六日三方C/D/C+D全域与同一R80局部页、XZ/YZ页见`figure_index.csv`；空间熵/峰均比见`texture_metrics.csv`。全部nearest显示，无绘图平滑。',
 '- validation C/D=30/6，历史评价C/D=129/10；工作面只作R80工程参照，不作硬掩膜。研究域、5m网格、能级和分期未改变。',
 '- Z绝对基准、监测完整性与未知地质仍pending；本次不追加seed、结构搜索或任何自动后续实验。']
 (OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(runtime,ensure_ascii=False))
if __name__=='__main__':main()