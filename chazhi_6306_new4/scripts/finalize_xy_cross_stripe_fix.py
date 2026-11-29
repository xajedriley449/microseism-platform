"""补齐xy_cross_stripe_fix_v1六日局部/分级/垂向静态对照；只读完整checkpoint，不训练。"""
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
from xy_independent_spatial_head import make_model
from face_roi_evaluation import load_face_rows,dminus1_face
from thesis_model_200day_atlas import roi_slices

OUT=ROOT/'results/xy_cross_stripe_fix_v1';FIG=OUT/'figures';CP=OUT/'checkpoints/best.pt';BASE=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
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
 t=time.perf_counter();assert torch.cuda.is_available();base_before=sha(BASE);candidate_before=sha(CP)
 d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);dev=torch.device('cuda');cache=TrueProjectionCache(d,xz,yz,w,dev)
 base=xp.make_model(d,ze,agg,dev);load(BASE,base,protocol(d,'direct_xyz',42),dev)
 q=torch.load(CP,map_location=dev,weights_only=False);assert q.get('complete');cand=make_model(d,ze,agg,dev);cand.load_state_dict(q['state_dict']);base.eval();cand.eval()
 preds={'baseline':xp.neural_predictor(base,cache,None,dev),'independent_xy':xp.neural_predictor(cand,cache,None,dev)};faces=load_face_rows();index=[];roi_rows=[];proj_error=0.
 for date in DATES:
  i=int(np.where(d.days==date)[0][0]);events=d.events[i];roi=roi_slices(d.x_edges,d.y_edges,dminus1_face(date,faces));roi_rows.append({'date':date,'roi':str(roi),'valid':roi is not None})
  values={}
  for name,pred in preds.items():
   mu,p=pred(i);values[name]={'mu':mu,'p':p}
   proj_error=max(proj_error,float(np.max(np.abs(p.sum((1,2,3))-1))))
  # 全域+固定R80局部；C/D/CD逐行，模型同色标。
  fig,axs=plt.subplots(3,4,figsize=(16,11),layout='constrained')
  for rr,(L,levels) in enumerate((('C',(2,)),('D',(3,)),('C+D',(2,3)))):
   fs={n:sum(v['mu'][g]*v['p'][g].sum(0) for g in levels) for n,v in values.items()};vmax=max(a.max() for a in fs.values())
   for cc,n in enumerate(('baseline','independent_xy')):
    image(axs[rr,cc],fs[n],(d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]),f'{L} {n} global',vmax,events,levels,d.x_edges,d.y_edges)
    if roi:
     y0,y1,x0,x1=roi;a=fs[n][y0:y1,x0:x1];extent=(d.x_edges[x0],d.x_edges[x1],d.y_edges[y0],d.y_edges[y1]);image(axs[rr,cc+2],a,extent,f'{L} {n} R80',vmax,events,levels,d.x_edges,d.y_edges,roi)
    else:axs[rr,cc+2].axis('off');axs[rr,cc+2].set_title('R80 unavailable')
  fig.suptitle(f'{date}: baseline vs independent XY; shared scale by level; nearest; C=cyan,D=lime');save(fig,f'{date}_XY_global_local_levels',index,'XY_global_local_C_D_CD',date)
  # XZ/YZ检查：按模型同投影色标，附事件位置。
  fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained');fields={n:v['mu'][2]*v['p'][2]+v['mu'][3]*v['p'][3] for n,v in values.items()};xzv={n:a.sum(1) for n,a in fields.items()};yzv={n:a.sum(2) for n,a in fields.items()}
  for col,n in enumerate(('baseline','independent_xy')):
   vm=max(a.max() for a in xzv.values());axs[0,col].imshow(xzv[n],origin='lower',extent=(d.x_edges[0],d.x_edges[-1],ze[0],ze[-1]),aspect='auto',interpolation='nearest',cmap='magma',vmin=0,vmax=vm);axs[0,col].set_title(f'{n} C+D XZ')
   vm=max(a.max() for a in yzv.values());axs[1,col].imshow(yzv[n],origin='lower',extent=(d.y_edges[0],d.y_edges[-1],ze[0],ze[-1]),aspect='auto',interpolation='nearest',cmap='magma',vmin=0,vmax=vm);axs[1,col].set_title(f'{n} C+D YZ')
   for e in events:
    if e[0] in (2,3):
     color='cyan' if e[0]==2 else 'lime';zz=(ze[e[1]]+ze[e[1]+1])/2;xx=(d.x_edges[e[3]]+d.x_edges[e[3]+1])/2;yy=(d.y_edges[e[2]]+d.y_edges[e[2]+1])/2;axs[0,col].scatter(xx,zz,c=color,marker='x');axs[1,col].scatter(yy,zz,c=color,marker='x')
  fig.suptitle(f'{date}: C+D XZ/YZ check; nearest; shared scale by projection');save(fig,f'{date}_XZ_YZ',index,'XZ_YZ_CD',date)
 write(OUT/'figure_index.csv',index);write(OUT/'frozen_dates_and_roi.csv',roi_rows)
 checks=json.loads((OUT/'numeric_checks.json').read_text(encoding='utf8'));checks.update({'baseline_sha_unchanged':sha(BASE)==base_before,'candidate_checkpoint_sha_unchanged':sha(CP)==candidate_before,'projection_probability_mass_max_abs':proj_error,'frozen_dates':6,'global_local_level_pages':6,'xz_yz_pages':6,'static_png_pdf_pairs':12,'training_runs_total':1,'training_runs_this_finalize':0,'old_diagnostic_rerun':False});dump(OUT/'numeric_checks.json',checks)
 runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf8'));runtime.update({'finalize_seconds':time.perf_counter()-t,'finalize_gpu':torch.cuda.get_device_name(0),'finalize_training_runs':0,'status':'completed_and_stopped'});dump(OUT/'runtime.json',runtime)
 completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'));completion.update(checks);completion.update(runtime);completion['candidate_auto_selected']=False;dump(OUT/'completion.json',completion)
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(runtime,ensure_ascii=False))
if __name__=='__main__':main()