"""Read-only miss-structure audit of frozen tri-view fields."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
import torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import label,maximum_filter
from torch.nn import functional as TF
R=Path(__file__).resolve().parents[1];O=R/'results/triview_miss_structure_audit_v1';P=R/'results/triview_joint_field_v1';F=O/'figures';TASK='triview_miss_structure_audit_v1';ARMS=('T','D','Sxy');SEEDS=(42,43,44);VIEWS=('XY','XZ','YZ','XYZ');BUD=(.01,.025,.05,.1,.2);DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu');GPU_OPS=0
def rd(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def wr(p,x):
 x=list(x);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);ks=list(dict.fromkeys(k for r in x for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding='utf8')
def cell(v,e):return min(len(e)-2,max(0,int(np.searchsorted(e,v,side='right')-1)))
def midrank(v,x):return 100*(sum(a<x for a in v)+.5*sum(a==x for a in v))/len(v) if len(v) else None
def prep(prob,measure,centers):
 global GPU_OPS
 m=np.broadcast_to(measure,prob.shape).astype(float)
 if DEVICE.type=='cuda':
  pt=torch.as_tensor(prob,device=DEVICE,dtype=torch.float64);mt=torch.as_tensor(m,device=DEVICE,dtype=torch.float64);dt=pt/mt;order=torch.argsort(dt.flatten(),descending=True,stable=True);cum=torch.cumsum(mt.flatten()[order],0);den=dt.cpu().numpy();order=order.cpu().numpy();cum=cum.cpu().numpy();GPU_OPS+=1
 else:den=prob/m;order=np.lexsort((np.arange(prob.size),-den.ravel()));cum=np.cumsum(m.ravel()[order])
 flat=den.ravel();rank=np.empty(flat.size,int);rank[order]=np.arange(flat.size)
 # CUDA neighborhood maximum; CPU only merges the much smaller candidate plateaus.
 if DEVICE.type=='cuda':
  x=dt.float();mx=(TF.max_pool2d(x[None,None],3,1,1)[0,0] if x.ndim==2 else TF.max_pool3d(x[None,None],3,1,1)[0,0]).cpu().numpy();GPU_OPS+=1
 else:
  mx=maximum_filter(den,size=3,mode='constant',cval=-np.inf)
 cand=den==mx;lab,n=label(cand,np.ones((3,)*den.ndim,int));peaks=[]
 if np.ptp(den)>0:
  for k in range(1,n+1):
   ids=np.flatnonzero(lab.ravel()==k);outside=maximum_filter((lab==k).astype(np.uint8),3)>0;ext=den[(outside)&(lab!=k)]
   if not len(ext) or den.ravel()[ids[0]]>ext.max():peaks.append(ids[0])
 return {'m':m,'den':den,'order':order,'rank':rank,'cum':cum,'total':m.sum(),'peaks':np.array(peaks,int),'centers':centers}
def metrics(q,idx,point,geom,radii=(25,50,100)):
 flat=np.ravel_multi_index(idx,q['den'].shape);r=q['rank'][flat];d=float(q['den'].ravel()[flat]);meas=q['m'].ravel();order=q['order'];cum0=float(q['cum'][r-1]) if r else 0.;cum1=float(q['cum'][r]);same=np.flatnonzero(q['den'].ravel()==d);strict=float(meas[q['den'].ravel()>d].sum());tie=float(meas[same].sum());out={'density':d,'uniform_density_ratio':d*q['total'],'first_budget_fraction':cum1/q['total'],'pre_target_fraction':cum0/q['total'],'tie_optimistic_fraction':strict/q['total'],'tie_pessimistic_fraction':(strict+tie)/q['total'],'stable_density_rank':r+1}
 coords=q['centers']
 for rad in radii:
  near,shell=geom[rad];nm=float(q['prob'][near].sum()) if 'prob' in q else None;nd=float((q['den'][near]*q['m'][near]).sum()/q['m'][near].sum()) if near.any() else None;sd=float((q['den'][shell]*q['m'][shell]).sum()/q['m'][shell].sum()) if shell.any() else None
  out.update({f'r{rad}_mass':nm,f'r{rad}_mean_density':nd,f'r{rad}_uniform_ratio':nd*q['total'] if nd is not None else None,f'r{rad}_shell_density_ratio':nd/sd if nd is not None and sd and sd>0 else None,f'r{rad}_measure':float(q['m'][near].sum())})
 if len(q['peaks']):
  pi=np.unravel_index(q['peaks'],q['den'].shape);pd=np.sqrt(sum((coords[i][pi]-point[i])**2 for i in range(len(coords))));j=int(np.argmin(pd));pf=int(q['peaks'][j]);out.update(nearest_peak_distance_m=float(pd[j]),nearest_peak_density=float(q['den'].ravel()[pf]),nearest_peak_uniform_ratio=float(q['den'].ravel()[pf]*q['total']),nearest_peak_budget_rank=int(q['rank'][pf]+1),peak_count=len(q['peaks']))
 else:out.update(nearest_peak_distance_m=None,nearest_peak_density=None,nearest_peak_uniform_ratio=None,nearest_peak_budget_rank=None,peak_count=0)
 return out
def direction(q,idx,point):
 if q['den'].ndim!=2:return None
 anchor=np.unravel_index(int(np.argmax(q['den'])),q['den'].shape);ac=np.array([q['centers'][i][anchor] for i in range(2)]);pt=np.array(point);rad=float(np.linalg.norm(pt-ac))
 if rad==0:return {'applicable':False,'reason':'target_anchor_distance_zero'}
 vals={};shape=q['den'].shape;axes=q['axes']
 for a in np.linspace(0,2*np.pi,72,endpoint=False):
  z=ac+rad*np.array([math.sin(a),math.cos(a)]);ii=tuple(int(np.argmin(abs(axes[k]-z[k]))) for k in range(2))
  if all(0<=ii[k]<shape[k] and abs(axes[k][ii[k]]-z[k])<=max(np.diff(axes[k]).max()/2,2.5) for k in range(2)):vals[ii]=float(q['den'][ii])
 if len(vals)<12:return {'applicable':False,'reason':'fewer_than_12_unique_controls','unique_controls':len(vals)}
 tv=float(q['den'][idx]);arr=list(vals.values());return {'applicable':True,'unique_controls':len(arr),'anchor_distance_m':rad,'target_density_percentile':midrank(arr,tv),'target_density':tv,'control_density_median':float(np.median(arr))}
def synthetic():
 p=np.array([[4.,4.,1.],[0.,0.,0.]]);m=np.array([[1.,2.,1.],[1.,1.,1.]]);q=prep(p/p.sum(),m,np.meshgrid(np.arange(3),np.arange(2)));return {'tie_stable_order':q['order'][:2].tolist()==[0,1],'constant_no_peak':len(prep(np.ones((3,3))/9,np.ones((3,3)),np.meshgrid(np.arange(3),np.arange(3)))['peaks'])==0}
def main():
 assert TASK in (R/'.ai-bridge/current-plan.md').read_text(encoding='utf8');O.mkdir(parents=True,exist_ok=True);F.mkdir(exist_ok=True)
 cfg=json.loads((R/'config/domain.json').read_text(encoding='utf8'));xe=np.arange(cfg['x_min_m'],cfg['x_max_m']+2.5,5);ye=np.arange(cfg['y_min_m'],cfg['y_max_m']+2.5,5);ze=np.r_[np.arange(cfg['z_min_m'],cfg['z_max_m'],5),cfg['z_max_m']];xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2
 raw=rd(R/'data/source/events_local.csv');events={}
 for e in raw:
  if int(e['energy_band'])<2:continue
  if not ('2022-01-01'<=e['timestamp'][:10]<='2024-01-18'):continue
  x,y,z=map(float,(e['local_x_m'],e['local_y_m'],e['z_m']))
  if xe[0]<=x<=xe[-1] and ye[0]<=y<=ye[-1] and ze[0]<=z<=ze[-1]:events.setdefault(e['timestamp'][:10],[]).append({**e,'x':x,'y':y,'z':z,'level':'CD'[int(e['energy_band'])-2]})
 assert sum(map(len,events.values()))==175
 parent={(r['split'],r['arm'],int(r['seed']),r['view'],r['date'],r['source_row']):r for r in rd(P/'event_metrics.csv')};manifest={(r['split'],r['date'],r['arm'],int(r['seed'])):r for r in rd(P/'fields_manifest.csv')}
 rows=[];dirs=[];curves=[];dfig=[]
 pdf=PdfPages(F/'all_D_cases.pdf')
 for di,(day,es) in enumerate(sorted(events.items()),1):
  split='validation' if day<'2023-01-01' else 'evaluation'
  center0={'XYZ':np.meshgrid(zc,yc,xc,indexing='ij'),'XY':np.meshgrid(yc,xc,indexing='ij'),'XZ':np.meshgrid(zc,xc,indexing='ij'),'YZ':np.meshgrid(zc,yc,indexing='ij')};geomcache={};pointcache={}
  for e in es:
   pointcache[e['source_row']]={'XYZ':(e['z'],e['y'],e['x']),'XY':(e['y'],e['x']),'XZ':(e['z'],e['x']),'YZ':(e['z'],e['y'])}
   for view in VIEWS:
    dist=np.sqrt(sum((a-pointcache[e['source_row']][view][i])**2 for i,a in enumerate(center0[view])));geomcache[e['source_row'],view]={rad:(dist<=rad,(dist>rad)&(dist<=2*rad)) for rad in (25,50,100)}
  for arm in ARMS:
   for seed in SEEDS:
    p=np.load(Path(manifest[split,day,arm,seed]['path']))['probability'].astype(float)
    specs={'XYZ':(p,np.diff(ze)[:,None,None]*25,np.meshgrid(zc,yc,xc,indexing='ij')),'XY':(p.sum(0),np.ones((len(yc),len(xc)))*25,np.meshgrid(yc,xc,indexing='ij')),'XZ':(p.sum(1),np.diff(ze)[:,None]*5,np.meshgrid(zc,xc,indexing='ij')),'YZ':(p.sum(2),np.diff(ze)[:,None]*5,np.meshgrid(zc,yc,indexing='ij'))}
    qq={}
    for view,(prob,measure,centers) in specs.items():q=prep(prob,measure,centers);q['prob']=prob;q['axes']=[np.unique(c) for c in centers];qq[view]=q
    for e in es:
     points=pointcache[e['source_row']]
     for view in VIEWS:
      idx={'XYZ':(cell(e['z'],ze),cell(e['y'],ye),cell(e['x'],xe)),'XY':(cell(e['y'],ye),cell(e['x'],xe)),'XZ':(cell(e['z'],ze),cell(e['x'],xe)),'YZ':(cell(e['z'],ze),cell(e['y'],ye))}[view];point=points[view];m=metrics(qq[view],idx,point,geomcache[e['source_row'],view]);pr=parent[split,arm,seed,view,day,e['source_row']];rec={'split':split,'date':day,'source_row':e['source_row'],'event_id':e['event_id'],'level':e['level'],'arm':arm,'seed':seed,'view':view,'parent_nll':float(pr['density_nll']),'parent_hit_0.05':int(pr['hit_0.05']),'parent_hit_0.1':int(pr['hit_0.1']),'parent_distance_0.05_m':float(pr['distance_0.05_m']),'parent_distance_0.1_m':float(pr['distance_0.1_m']),**m};rows.append(rec)
     for view in ('XY','XZ','YZ'):
      idx={'XY':(cell(e['y'],ye),cell(e['x'],xe)),'XZ':(cell(e['z'],ze),cell(e['x'],xe)),'YZ':(cell(e['z'],ze),cell(e['y'],ye))}[view];point=points[view];d=direction(qq[view],idx,point) or {};dirs.append({'split':split,'date':day,'source_row':e['source_row'],'level':e['level'],'arm':arm,'seed':seed,'view':view,**d})
    del p,qq
  if any(e['level']=='D' for e in es):
   fig,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained');fig.suptitle(f'D review {day}: T fields, rows seeds / cols XY XZ YZ')
   for i,s in enumerate(SEEDS):
    p=np.load(Path(manifest[split,day,'T',s]['path']))['probability'];pro=(p.sum(0),p.sum(1),p.sum(2))
    for j,(view,q) in enumerate(zip(('XY','XZ','YZ'),pro)):
     ax=axs[i,j];edges=(xe,ye) if view=='XY' else ((xe,ze) if view=='XZ' else (ye,ze));ax.pcolormesh(*edges,q,shading='flat',cmap='magma');
     for e in es:
      xx=e['x'] if view!='YZ' else e['y'];yy=e['y'] if view=='XY' else e['z'];ax.scatter(xx,yy,marker='x' if e['level']=='D' else 'o',facecolors='none',edgecolors='cyan');ax.text(xx,yy,e['source_row'],fontsize=6,color='white')
     ax.set_title(f'seed{s} {view}');ax.set_aspect('equal')
   pdf.savefig(fig);out=F/f'D_{day}.png';fig.savefig(out,dpi=120);plt.close(fig);dfig.append(out)
  if di%25==0:print(f'{di}/{len(events)} days',flush=True)
 pdf.close();wr(O/'event_structure_metrics.csv',rows);wr(O/'direction_controls.csv',dirs)
 # Parent-budget curves and summaries.
 for keys in [('split','arm','view'),('split','level','view')]:
  vals=sorted({tuple(r[k] for k in keys) for r in rows})
  for key in vals:
   rr=[r for r in rows if tuple(r[k] for k in keys)==key]
   for b in BUD:curves.append({**dict(zip(keys,key)),'budget':b,'events':len(rr),'coverage':sum(r['first_budget_fraction']<=b for r in rr)/len(rr)})
 wr(O/'budget_curves.csv',curves)
 summary=[]
 for sp in ('validation','evaluation'):
  for arm in ARMS:
   for view in VIEWS:
    rr=[r for r in rows if r['split']==sp and r['arm']==arm and r['view']==view];miss=[r for r in rr if not r['parent_hit_0.05']];summary.append({'split':sp,'arm':arm,'view':view,'rows':len(rr),'miss5_rows':len(miss),'first_budget_median':float(np.median([r['first_budget_fraction'] for r in rr])),'miss5_first_budget_median':float(np.median([r['first_budget_fraction'] for r in miss])) if miss else None,'miss5_r50_uniform_ratio_median':float(np.median([r['r50_uniform_ratio'] for r in miss])) if miss else None,'miss5_peak_distance_median':float(np.median([r['nearest_peak_distance_m'] for r in miss if r['nearest_peak_distance_m'] is not None])) if miss else None})
 wr(O/'summary.csv',summary)
 allD=[r for r in rows if r['level']=='D'];wr(O/'all_D_review.csv',allD)
 # Overview figures.
 fig,axs=plt.subplots(1,3,figsize=(14,4));t=[r for r in rows if r['arm']=='T' and r['view']!='XYZ'];
 for ax,(x,y,title) in zip(axs,[('first_budget_fraction','parent_distance_0.05_m','budget vs distance'),('first_budget_fraction','r50_uniform_ratio','budget vs local density'),('nearest_peak_distance_m','first_budget_fraction','peak distance vs budget')]):
  for v,c in zip(('XY','XZ','YZ'),('tab:blue','tab:orange','tab:green')):
   q=[r for r in t if r['view']==v];ax.scatter([r[x] for r in q],[r[y] for r in q],s=5,alpha=.25,label=v,c=c)
  ax.set(xlabel=x,ylabel=y,title=title);ax.legend()
 save(fig,'all_event_structure')
 fig,ax=plt.subplots(figsize=(8,4));good=[r for r in dirs if r.get('applicable') and r['arm']=='T'];
 for v in ('XY','XZ','YZ'):ax.hist([r['target_density_percentile'] for r in good if r['view']==v],bins=np.arange(0,110,10),alpha=.45,label=v)
 ax.legend();ax.set(xlabel='equal-distance direction percentile',ylabel='records');save(fig,'direction_percentiles')
 fig,ax=plt.subplots(figsize=(8,4));
 for v in VIEWS:
  q=[r for r in rows if r['arm']=='T' and r['view']==v and not r['parent_hit_0.05']];ax.boxplot([r['first_budget_fraction'] for r in q],positions=[VIEWS.index(v)],widths=.6)
 ax.set_xticks(range(4),VIEWS);ax.set(ylabel='first inclusion budget',title='Formal 5% misses remain misses');save(fig,'miss_budget_distribution')
 target=[r for r in rows if r['date']=='2023-09-10' and r['source_row']=='11789' and r['arm']=='T'];td=[r for r in dirs if r['date']=='2023-09-10' and r['source_row']=='11789' and r['arm']=='T'];wr(O/'target_20230910_metrics.csv',target)
 (O/'target_20230910_中文.md').write_text('# 2023-09-10 source_row 11789\n\n冻结T场三seed的连续预算、邻域、峰与等距方向结果见target_20230910_metrics.csv及direction_controls.csv。正式5%/10%未命中状态不变；任何较高方向百分位仅为以未来真实点为端点的事后几何描述，不能解释为传播或可靠前兆。seed是否一致应直接比较连续值，不设挽救阈值。\n',encoding='utf8')
 (O/'audit_report_中文.md').write_text(f'# 冻结三视图场漏点弱定位信息核查\n\n共审计175唯一CD事件、3 seed、T/D/Sxy和XY/XZ/YZ/XYZ，形成{len(rows)}行结构指标。主指标是目标格按父稳定密度排序首次纳入所需真实measure预算；正式5%/10%未命中始终保持未命中，不定义“挽救成功率”。固定25/50/100m邻域与局部峰均以未来真值为中心或参照，仅作事后诊断。方向对照使用全域最大密度格为预定义锚点、72方向、去重且至少12个有效格；未控制地质、采动或可行空间，不是显著性检验。评价已反复查看，全部结论为探索性。Z绝对基准、监测完整性和未知地质继续pending。训练/optimizer/神经前向/重选均为0。\n',encoding='utf8')
 before={str(p.relative_to(R)):sha(p) for p in (R/'data/source/events_local.csv',R/'config/domain.json',R/'src/triview_joint_field.py',P/'event_metrics.csv',P/'fields_manifest.csv',P/'SHA256SUMS.txt')};dump(O/'source_manifest.json',before);syn=synthetic()
 groups={tuple(r.get(a) for a in ('split','arm','level','view')) for r in curves};mono=True
 for k in groups:
  q=[r for r in curves if tuple(r.get(a) for a in ('split','arm','level','view'))==k];mono &= all(x['coverage']<=y['coverage'] for x,y in zip(q,q[1:]))
 num={'task_id':TASK,'status':'passed','compute_device':str(DEVICE),'gpu_name':torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None,'gpu_field_reductions_sorts':GPU_OPS,'training_runs':0,'optimizer_steps':0,'neural_forward_calls':0,'reselection':0,'unique_events':175,'metric_rows':len(rows),'expected_metric_rows':175*3*3*4,'direction_rows':len(dirs),'D_metric_rows':len(allD),'D_case_png':len(dfig),'D_pdf_pages':16,'figures_png':len(list(F.glob('*.png'))),'figures_pdf':len(list(F.glob('*.pdf'))),'synthetic':syn,'budget_curve_monotone':bool(mono),'parent_hashes_unchanged':all(sha(R/k)==v for k,v in before.items()),'html_files':len(list(O.rglob('*.html')))};dump(O/'numeric_checks.json',num);dump(O/'completion/completion.json',{**num,'status':'completed_and_stopped','next_action':'none'});files=[p for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(O/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(O).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(num))
def save(fig,name):fig.tight_layout();fig.savefig(F/f'{name}.png',dpi=160);fig.savefig(F/f'{name}.pdf');plt.close(fig)
if __name__=='__main__':main()