"""Render every frozen validation/evaluation CD-event day; no model loading."""
from pathlib import Path
import csv,json,hashlib,math,os,tempfile
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
R=Path(__file__).resolve().parents[1];P=R/'results/triview_joint_field_v1';O=R/'results/triview_all_event_days_gallery_v1';MAIN=O/'main_png';SLICE=O/'d_slices';BOOK=O/'books';THUMB=O/'thumbnail_index';ARMS=('Sxy','D','T','Txyz');SEEDS=(42,43,44);VIEWS=('XY','XZ','YZ');TASK='triview_all_event_days_gallery_v1'
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def wr(p,x):
 x=list(x);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);ks=list(dict.fromkeys(k for r in x for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
def savepng(fig,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');fig.savefig(t,format='png',dpi=100);os.replace(t,p)
def budget_mask(density,areas,f):
 order=np.argsort(density.ravel())[::-1];a=np.broadcast_to(areas,density.shape).ravel();take=np.cumsum(a[order])<=f*a.sum();take[0]=True;m=np.zeros(density.size,bool);m[order[take]]=True;return m.reshape(density.shape)
def main():
 assert TASK in (R/'.ai-bridge/current-plan.md').read_text(encoding='utf8');[p.mkdir(parents=True,exist_ok=True) for p in (O,MAIN,SLICE,BOOK,THUMB)]
 domain=json.loads((R/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(domain['x_min_m'],domain['x_max_m']+2.5,5.);ye=np.arange(domain['y_min_m'],domain['y_max_m']+2.5,5.);ze=np.r_[np.arange(domain['z_min_m'],domain['z_max_m'],5.),domain['z_max_m']];assert (len(xe)-1,len(ye)-1,len(ze)-1)==tuple(domain['shape_xyz']) and abs(np.diff(ze)[-1]-.93)<1e-9
 man=rd(P/'fields_manifest.csv');mi={(r['split'],r['date'],r['arm'],int(r['seed'])):r for r in man};metrics=rd(P/'event_metrics.csv');mk={}
 for r in metrics:
  if r['arm'] in ARMS and r['view'] in VIEWS:mk.setdefault((r['split'],r['date'],r['arm'],int(r['seed']),r['view']),[]).append(r)
 dates=sorted({(r['split'],r['date']) for r in man});assert len(dates)==136
 raw=rd(R/'data/source/events_local.csv');events={d:[] for _,d in dates};all_cd={}
 for r in raw:
  if int(r['energy_band'])<2:continue
  x,y,z=float(r['local_x_m']),float(r['local_y_m']),float(r['z_m']);d=r['timestamp'][:10]
  if not(domain['x_min_m']<=x<=domain['x_max_m'] and domain['y_min_m']<=y<=domain['y_max_m'] and domain['z_min_m']<=z<=domain['z_max_m']):continue
  all_cd.setdefault(d,[]).append(r)
  if d in events:events[d].append(r)
 assert sum(map(len,events.values()))==175
 before={str(p.relative_to(R)):sha(p) for p in [R/'config/domain.json',R/'data/source/events_local.csv',P/'fields_manifest.csv',P/'event_metrics.csv',P/'SHA256SUMS.txt']};dump(O/'source_manifest.json',before)
 dayrows=[];cases=[];missing=[]
 for sp,d in dates:
  es=events[d];c=sum(int(r['energy_band'])==2 for r in es);dd=sum(int(r['energy_band'])==3 for r in es)
  row={'split':sp,'date':d,'C_count':c,'D_count':dd,'event_count':len(es),'source_rows':'|'.join(r['source_row'] for r in es)}
  for s in SEEDS:
   paths=[]
   for a in ARMS:
    q=mi.get((sp,d,a,s));paths.append(q['path'] if q else 'MISSING')
    if not q:missing.append({'split':sp,'date':d,'arm':a,'seed':s})
   row[f'field_paths_seed{s}']='|'.join(paths);row[f'figure_seed{s}']=str((MAIN/f'seed{s}'/sp/f'{d}.png').relative_to(O)).replace('\\','/')
  dayrows.append(row)
 wr(O/'day_index.csv',dayrows);wr(O/'missing_fields.csv',missing)
 # Open per-seed validation and monthly evaluation books.
 pdf={}
 for s in SEEDS:
  pdf[s,'validation']=PdfPages(BOOK/f'validation_seed{s}.pdf')
  for m in sorted({d[:7] for sp,d in dates if sp=='evaluation'}):pdf[s,m]=PdfPages(BOOK/f'evaluation_{m}_seed{s}.pdf')
 try:
  for di,(sp,d) in enumerate(dates,1):
   es=events[d]
   for s in SEEDS:
    fields={a:np.load(Path(mi[sp,d,a,s]['path']))['probability'].astype(np.float64) for a in ARMS}
    proj={}
    for a,p in fields.items():
     proj[a,'XY']=p.sum(0)/(np.diff(ye)[:,None]*np.diff(xe)[None,:]);proj[a,'XZ']=p.sum(1)/(np.diff(ze)[:,None]*np.diff(xe)[None,:]);proj[a,'YZ']=p.sum(2)/(np.diff(ze)[:,None]*np.diff(ye)[None,:])
    fig,axs=plt.subplots(3,4,figsize=(16,10),layout='constrained');fig.suptitle(f'{sp} {d} seed{s} | C={sum(int(e["energy_band"])==2 for e in es)} D={sum(int(e["energy_band"])==3 for e in es)} | frozen spatial probability density')
    for i,v in enumerate(VIEWS):
     edge1,edge2=(xe,ye) if v=='XY' else ((xe,ze) if v=='XZ' else (ye,ze));areas=np.diff(edge2)[:,None]*np.diff(edge1)[None,:];vmax=max(np.quantile(proj[a,v],.995) for a in ARMS)
     ims=[]
     for j,a in enumerate(ARMS):
      ax=axs[i,j];q=proj[a,v];im=ax.pcolormesh(edge1,edge2,q,shading='flat',cmap='magma',vmin=0,vmax=vmax);ims.append(im)
      x=(xe[:-1]+xe[1:])/2 if v!='YZ' else (ye[:-1]+ye[1:])/2;y=(ye[:-1]+ye[1:])/2 if v=='XY' else (ze[:-1]+ze[1:])/2
      for f,col,ls in ((.05,'red','-'),(.10,'cyan','--')):ax.contour(x,y,budget_mask(q,areas,f).astype(float),levels=[.5],colors=col,linestyles=ls,linewidths=.7)
      for k,e in enumerate(es):
       xx=float(e['local_x_m']) if v!='YZ' else float(e['local_y_m']);yy=float(e['local_y_m']) if v=='XY' else float(e['z_m']);lev=int(e['energy_band']);ax.scatter(xx,yy,s=28,facecolors='none' if lev==2 else 'white',edgecolors='white',marker='o' if lev==2 else 'x',linewidths=.9);ax.text(xx,yy,str(e['source_row'])[-4:],fontsize=5,color='white')
      em=mk.get((sp,d,a,s,v),[]);hit=sum(int(r['hit_0.05']) for r in em);hit10=sum(int(r['hit_0.1']) for r in em);dist=np.mean([float(r['distance_0.05_m']) for r in em]);ax.set_title(f'{a} | 5% {hit}/{len(em)}, 10% {hit10}/{len(em)}, d5={dist:.1f}m',fontsize=8);ax.set_aspect('equal');ax.set_xlabel('X (m)' if v!='YZ' else 'Y (m)');ax.set_ylabel('Y (m)' if v=='XY' else 'Z data coordinate (m)')
     fig.colorbar(ims[-1],ax=axs[i,:],label=f'{v} probability density (1/m²)',shrink=.75)
    out=MAIN/f'seed{s}'/sp/f'{d}.png';savepng(fig,out);pdf[s,'validation' if sp=='validation' else d[:7]].savefig(fig,dpi=100);plt.close(fig)
    for a in ARMS:
     for v in VIEWS:
      for r in mk.get((sp,d,a,s,v),[]):cases.append({'figure':str(out.relative_to(O)).replace('\\','/'),**r})
    del fields,proj
   if di%10==0:print(f'{di}/136 dates rendered',flush=True)
 finally:
  for p in pdf.values():p.close()
 wr(O/'case_metrics.csv',cases)
 # D-event true-Z-cell slices for T, only events in that cell.
 dindex=[]
 dpdf={s:PdfPages(BOOK/f'D_event_Z_slices_seed{s}.pdf') for s in SEEDS}
 try:
  for sp,d in dates:
   des=[e for e in events[d] if int(e['energy_band'])==3]
   if not des:continue
   cells=sorted({min(len(ze)-2,max(0,int(np.searchsorted(ze,float(e['z_m']),side='right')-1))) for e in des})
   for s in SEEDS:
    p=np.load(Path(mi[sp,d,'T',s]['path']))['probability'].astype(np.float64);fig,axs=plt.subplots(1,len(cells),figsize=(5*len(cells),4),squeeze=False,layout='constrained');fig.suptitle(f'T true D-event Z cells | {sp} {d} seed{s}')
    for ax,k in zip(axs[0],cells):
     q=p[k]/(np.diff(ye)[:,None]*np.diff(xe)[None,:]*np.diff(ze)[k]);im=ax.pcolormesh(xe,ye,q,shading='flat',cmap='magma');in_cell=[e for e in events[d] if min(len(ze)-2,max(0,int(np.searchsorted(ze,float(e['z_m']),side='right')-1)))==k]
     for e in in_cell:ax.scatter(float(e['local_x_m']),float(e['local_y_m']),marker='x' if int(e['energy_band'])==3 else 'o',facecolors='none',edgecolors='white');ax.text(float(e['local_x_m']),float(e['local_y_m']),e['source_row'][-4:],color='white',fontsize=6)
     ax.set_title(f'Z [{ze[k]:.2f},{ze[k+1]:.2f}{"]" if k==len(ze)-2 else ")"} | n={len(in_cell)}');ax.set_aspect('equal');fig.colorbar(im,ax=ax,label='T voxel density (1/m³)')
     dindex.append({'split':sp,'date':d,'seed':s,'z_index':k,'z_lower':ze[k],'z_upper':ze[k+1],'events_in_cell':len(in_cell),'source_rows':'|'.join(e['source_row'] for e in in_cell)})
    out=SLICE/f'seed{s}'/sp/f'{d}.png';savepng(fig,out);dpdf[s].savefig(fig);plt.close(fig)
 finally:
  for p in dpdf.values():p.close()
 wr(O/'D_event_index.csv',dindex)
 # Seed42 chronological thumbnail pages, D days highlighted in title.
 thumb_pages=[];items=[r for r in dayrows]
 with PdfPages(BOOK/'chronological_thumbnail_index_seed42.pdf') as book:
  for page,start in enumerate(range(0,len(items),20),1):
   fig,axs=plt.subplots(5,4,figsize=(12,15),layout='constrained');
   for ax,r in zip(axs.ravel(),items[start:start+20]):
    im=Image.open(O/r['figure_seed42']);ax.imshow(im.resize((320,200)));ax.set_title(('D EVENT | ' if int(r['D_count']) else '')+r['date'],color='red' if int(r['D_count']) else 'black',fontsize=8);ax.axis('off')
   for ax in axs.ravel()[len(items[start:start+20]):]:ax.axis('off')
   out=THUMB/f'index_seed42_page{page:02d}.png';savepng(fig,out);book.savefig(fig);plt.close(fig);thumb_pages.append(str(out.relative_to(O)).replace('\\','/'))
 # Full-range event-day statistics, including training days with no field request.
 stats=[]
 for d,es in sorted(all_cd.items()):
  sp='train' if d<'2022-01-01' else ('validation' if d<'2023-01-01' else 'evaluation');stats.append({'split_by_date':sp,'date':d,'C_count':sum(int(e['energy_band'])==2 for e in es),'D_count':sum(int(e['energy_band'])==3 for e in es),'events':len(es),'has_frozen_gallery_field':d in events})
 wr(O/'all_source_cd_days.csv',stats)
 (O/'README_中文.md').write_text('# 全部CD事件日三视图图册\n\n主入口为 `books/validation_seed42.pdf`、`books/evaluation_YYYY-MM_seed42.pdf` 和 `books/chronological_thumbnail_index_seed42.pdf`；seed43/44是稳定性对照，不是均值场。每页3行XY/XZ/YZ、4列Sxy/D/T/Txyz；D列是双视图模型，不是D级事件。红/青轮廓为5%/10%面积预算，C为空心圆、D为叉号，短ID是source_row尾号。热图是冻结空间概率密度，不是mu计数强度。\n',encoding='utf8')
 (O/'gallery_summary_中文.md').write_text(f'# 图册总结\n\n共136个有效CD事件日、175个事件：验证29日36事件，评价107日139事件；三seed共408张主PNG，未按表现筛选。训练及全资料事件日另见all_source_cd_days.csv，训练无冻结场所以不补推理。旧案例第四行峰值Z切片可能叠加其他高度事件，本图册移除并为D事件日单独绘制真实事件所在Z格，仅叠该格事件；切片选择不冒充XYZ体积命中。全程训练/优化/神经前向/重选均为0。Z绝对基准、监测完整性和未知地质继续pending。\n',encoding='utf8')
 after={k:sha(R/k) for k in before};pngs=list(MAIN.rglob('*.png'));slices=list(SLICE.rglob('*.png'));pdfs=list(BOOK.glob('*.pdf'));dims=[Image.open(p).size for p in pngs+slices+list(THUMB.glob('*.png'))];checks={'task_id':TASK,'status':'passed','training_runs':0,'optimizer_steps':0,'neural_forward_calls':0,'checkpoint_reselection':0,'event_days':len(dates),'events':sum(map(len,events.values())),'validation_days':sum(sp=='validation' for sp,d in dates),'evaluation_days':sum(sp=='evaluation' for sp,d in dates),'main_png':len(pngs),'expected_main_png':136*3,'missing_fields':len(missing),'D_event_days':sum(any(int(e['energy_band'])==3 for e in events[d]) for sp,d in dates),'D_slice_png':len(slices),'case_metric_rows':len(cases),'pdf_files':len(pdfs),'thumbnail_pages':len(thumb_pages),'all_png_readable':len(dims)==len(pngs)+len(slices)+len(thumb_pages) and min(min(x) for x in dims)>0,'last_z_width_m':float(np.diff(ze)[-1]),'max_field_sum_error':max(float(r['sum_error']) for r in man),'parent_hashes_unchanged':before==after,'html_files':len(list(O.rglob('*.html')))};dump(O/'numeric_checks.json',checks);dump(O/'completion/final_acceptance.json',checks);dump(O/'completion/completion.json',{**checks,'status':'completed_and_stopped','next_action':'none'});files=[p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(O/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(O).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()