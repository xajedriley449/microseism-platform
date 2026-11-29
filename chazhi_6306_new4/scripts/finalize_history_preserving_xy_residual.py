"""XY历史残差实验只读收尾：保护既有权重，重建冻结缓存，修复评价与静态图。"""
from __future__ import annotations
import argparse,ast,csv,hashlib,json,math,os,sys,time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from run_fouryear_kde_input import gaussian_count
import run_fouryear_xyz_projection as xp
from xy_local_gated_spatial_head import make_model as make_v2
from history_preserving_xy_residual import HistoryPreservingXYResidual,conditional_height_logp,mix_level_probabilities,weighted_mean,tie_fraction_selections
from cd_location_history_diagnostic import history_indices,tie_fraction_selection,tie_rank_interval

OUT=ROOT/'results/history_preserving_xy_residual_v1';CACHE=OUT/'cache';FIG=OUT/'figures';CP=OUT/'checkpoints';BEST=CP/'best.pt';LAST=CP/'last.pt';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18');XYB=(.005,.01,.025,.05,.1,.2);XYZB=(.05,.1,.2);FIXED=(1e5,5e5,1e6)
EXPECTED_V2='0fe4b33c95801febe9c1979d01b3117ebb78c097635bcc49bf857aea6df80645';EXPECTED_SOURCE='5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108'
PROTECTED=('checkpoints/best.pt','checkpoints/last.pt','training_history.csv','protocol.json','cache_manifest.json','microbatch_benchmark.csv')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def atomic_torch(x,p):
 t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def history_xy(data,i,g):
 ids,_=history_indices(i);c=data.counts[ids][:,g].sum(0,dtype=np.int32)[None];q=gaussian_count(np.repeat(c,4,0),data.areas)[0]
 return (q/q.sum() if q.sum() else data.areas/data.areas.sum()).astype(np.float32),int(c.sum())
def binding(protocol):
 src=Path(__file__).read_bytes()+Path(ROOT/'src/history_preserving_xy_residual.py').read_bytes()
 return hashlib.sha256((sha(V2)+sha(BEST)+protocol['protocol_sha256']).encode()+src).hexdigest()
def build_chunk(data,proj,v2,ids,dev,bind):
 xy,xz,yz,_,hist_count,base=xp.sequences(proj,ids)
 captured={}
 hooks=[v2.xy.register_forward_hook(lambda m,a,o:captured.__setitem__('fxy',o)),v2.xz.register_forward_hook(lambda m,a,o:captured.__setitem__('fx',o)),v2.yz.register_forward_hook(lambda m,a,o:captured.__setitem__('fy',o))]
 with torch.inference_mode(),torch.cuda.amp.autocast(True):
  mu,lxy,lrz=v2(xy,xz,yz,hist_count,base)
  fxy=captured['fxy'];fx=captured['fx'];fy=captured['fy'];B,_,Y,X=fxy.shape
  ax=torch.einsum('kz,bczx->bckx',v2.agg.to(fx.dtype),fx).reshape(B,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
  ay=torch.einsum('kz,bczy->bcky',v2.agg.to(fy.dtype),fy).reshape(B,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
  gx=torch.sigmoid(v2.gate_x(fxy.float()));gy=torch.sigmoid(v2.gate_y(fxy.float()));u=torch.cat((fxy.float(),gx*ax.float(),gy*ay.float()),1)
  fused=(fxy+torch.nn.functional.silu(v2.fuse(torch.cat((fxy,ax,ay),1))))*v2.valid[None,None];valid=v2.valid[None,None];mean=fused.sum((-2,-1))/valid.sum((-2,-1));maximum=fused.masked_fill(~valid,-torch.inf).amax((-2,-1))
  with torch.cuda.amp.autocast(enabled=False):
   mu_check=torch.exp(torch.log(base.float())+v2.total_out(torch.nn.functional.silu(v2.total_hidden(torch.cat((mean.float(),maximum.float(),hist_count.float()),1)))))
   bx=torch.nn.functional.conv2d(fx.float(),v2.height_x.weight.float(),v2.height_x.bias.float());cy=torch.nn.functional.conv2d(fy.float(),v2.height_y.weight.float(),v2.height_y.bias.float())
   height_error=max(float((conditional_height_logp(bx[j,g+2],cy[j,g+2],v2.log_thickness)-lrz[j,g+2]).abs().max()) for j in range(B) for g in range(2));mu_error=float((mu_check-mu).abs().max())
 for hook in hooks:hook.remove()
 h=np.stack([[history_xy(data,int(i),g)[0] for g in (2,3)] for i in ids])
 return {'binding':bind,'ids':np.asarray(ids),'u':u.half().cpu(),'history_logp':torch.from_numpy(np.log(np.maximum(h,1e-30))),'mu':mu.cpu(),'v2_logp':lxy[:,2:4].cpu(),'bx':bx[:,2:4].cpu(),'cy':cy[:,2:4].cpu(),'height_reconstruction_max_abs':height_error,'mu_reconstruction_max_abs':mu_error,'no_dense_xyz_cache':True}
def ensure_cache(data,proj,v2,ids,dev,bind,chunk=32):
 CACHE.mkdir(parents=True,exist_ok=True);files=[];built=0;start=time.perf_counter()
 for n,lo in enumerate(range(0,len(ids),chunk)):
  part=np.asarray(ids[lo:lo+chunk]);p=CACHE/f'finalize_{n:03d}.pt';ok=False
  if p.exists():
   try:q=torch.load(p,map_location='cpu',weights_only=False);ok=q.get('binding')==bind and np.array_equal(q.get('ids'),part)
   except Exception:ok=False
  if not ok:atomic_torch(build_chunk(data,proj,v2,part,dev,bind),p);built+=1
  files.append(p)
 return files,built,time.perf_counter()-start
def maps(prob,measure,budgets):return tie_fraction_selections(prob,measure,budgets)
def event_value(ev,a):return float(a[ev[1],ev[2],ev[3]] if a.ndim==3 else a[ev[2],ev[3]])
def plot_image(ax,a,extent,title,vmax,events,levels,xe,ye,ze=None,projection='XY',roi=None):
 ax.imshow(a,origin='lower',extent=extent,aspect='auto' if projection!='XY' else 'equal',interpolation='nearest',cmap='magma',vmin=0,vmax=vmax);ax.set_title(title)
 for e in events:
  if e[0] not in levels:continue
  x=(xe[e[3]]+xe[e[3]+1])/2;y=(ye[e[2]]+ye[e[2]+1])/2;z=(ze[e[1]]+ze[e[1]+1])/2 if ze is not None else None
  if roi and not(roi[2]<=e[3]<roi[3] and roi[0]<=e[2]<roi[1]):continue
  q=(x,y) if projection=='XY' else (x,z) if projection=='XZ' else (y,z);ax.scatter(*q,c='cyan' if e[0]==2 else 'lime',marker='x',s=28)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--finalize-only',action='store_true',required=True);parser.add_argument('--rebuild-cache',action='store_true');args=parser.parse_args()
 if not args.finalize_only:raise RuntimeError('only --finalize-only is permitted')
 for p in (OUT,CACHE,FIG):p.mkdir(parents=True,exist_ok=True)
 protected_before={k:sha(OUT/k) for k in PROTECTED};t0=time.perf_counter()
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX 4080 SUPER CUDA required')
 if sha(V2)!=EXPECTED_V2:raise RuntimeError('v2 SHA mismatch')
 best=torch.load(BEST,map_location='cpu',weights_only=False);last=torch.load(LAST,map_location='cpu',weights_only=False)
 if best['selected_epoch']!=21 or last['best_epoch']!=21:raise RuntimeError('protected epoch selection mismatch')
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf8'));assert best['protocol']['protocol_sha256']==protocol['protocol_sha256']
 dev=torch.device('cuda');data=build_data();assert data.metadata['source_sha256']==EXPECTED_SOURCE
 xz,yz,ze,_,w,_,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);proj=TrueProjectionCache(data,xz,yz,w,dev)
 v2=make_v2(data,ze,agg,dev);v2.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);v2.eval().requires_grad_(False)
 head=HistoryPreservingXYResidual().to(dev);head.load_state_dict(best['state_dict']);head.eval().requires_grad_(False)
 case_ids=np.array([int(np.where(data.days==d)[0][0]) for d in DATES]);ids=np.unique(np.r_[data.splits['validation'],data.splits['evaluation'],case_ids]);ids=ids[ids>=9];bind=binding(protocol)
 if args.rebuild_cache:
  for p in CACHE.glob('finalize_*.pt'):p.unlink()
 files,built,cache_seconds=ensure_cache(data,proj,v2,ids,dev,bind);area=data.areas.astype(float);vol=np.diff(ze)[:,None,None]*area[None];valid=torch.as_tensor(area>0,device=dev)
 events=[];daily=[];case={};max_mu=0.;max_h=0.;validation_selection_num=0.;validation_selection_den=0.;peak=0.;eval_start=time.perf_counter()
 for fp in files:
  q=torch.load(fp,map_location='cpu',weights_only=False);uu=q['u'].to(dev);hh=q['history_logp'].to(dev)
  with torch.inference_mode(),torch.cuda.amp.autocast(True):cand=head(uu,hh,valid)[0].exp().cpu()
  peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
  for j,i in enumerate(map(int,q['ids'])):
   split='validation' if i in set(data.splits['validation']) else 'evaluation' if i in set(data.splits['evaluation']) else 'case';date=str(data.days[i]);mu=q['mu'][j].numpy();ps={'history':q['history_logp'][j].exp().numpy(),'v2':q['v2_logp'][j].exp().numpy(),'candidate':cand[j].numpy()};hz=[]
   for g in range(2):
    lp=conditional_height_logp(q['bx'][j,g],q['cy'][j,g],v2.log_thickness.cpu());hz.append(lp.exp().numpy())
    max_h=max(max_h,float(q['height_reconstruction_max_abs']))
   max_mu=max(max_mu,float(q['mu_reconstruction_max_abs']))
   target=[e for e in rec[i] if e[0] in (2,3)]
   if split in ('validation','evaluation'):
    for name,P in ps.items():
     fields={};fields3={}
     for label,g in (('C',0),('D',1)):
      fields[label]=P[g];fields3[label]=hz[g]*P[g][None]
     fields['C+D']=mix_level_probabilities(mu[2],P[0],mu[3],P[1]);fields3['C+D']=mix_level_probabilities(mu[2],fields3['C'],mu[3],fields3['D'])
     for label,gs in (('C',(2,)),('D',(3,)),('C+D',(2,3))):
      evs=[e for e in target if e[0] in gs];px=fields[label];p3=fields3[label]
      daily.append({'split':split,'date':date,'model':name,'level':label,'true_events':sum(e[4] for e in evs),'mu':float(mu[list(gs)].sum()),'xy_nll_sum':sum(-math.log(max(event_value(e,px),1e-300))*e[4] for e in evs),'xyz_nll_sum':sum(-math.log(max(event_value(e,p3),1e-300))*e[4] for e in evs)})
      if not evs:continue
      xm=maps(px,area,XYB);zm=maps(p3,vol,XYZB+tuple(b/vol.sum() for b in FIXED))
      for e in evs:
       row={'split':split,'date':date,'source_rows':e[5],'level':LEVELS[e[0]],'evaluation_level':label,'weight':e[4],'model':name,'xy_probability':event_value(e,px),'xyz_probability':event_value(e,p3),'xy_nll':-math.log(max(event_value(e,px),1e-300)),'xyz_nll':-math.log(max(event_value(e,p3),1e-300))};row['height_nll']=row['xyz_nll']-row['xy_nll'];lo,hi=tie_rank_interval(px,area,(e[2],e[3]));row.update(xy_rank_low=lo,xy_rank_high=hi)
       for b,m in xm.items():row[f'xy_hit_{100*b:g}pct']=event_value(e,m)
       for b,m in zm.items():row[f'xyz_hit_{100*b:g}pct' if b in XYZB else f'xyz_hit_{int(round(b*vol.sum()))}m3']=event_value(e,m)
       events.append(row)
       if split=='validation' and label in ('C','D') and name=='candidate':validation_selection_num+=row['xy_nll']*e[4];validation_selection_den+=e[4]
   if date in DATES:case[date]={'i':i,'mu':mu,'ps':ps,'hz':hz}
 metrics=[]
 for split in ('validation','evaluation'):
  for name in ('history','v2','candidate'):
   for label in ('C','D','C+D'):
    z=[r for r in events if r['split']==split and r['model']==name and r['evaluation_level']==label];days=[r for r in daily if r['split']==split and r['model']==name and r['level']==label];n=sum(r['weight'] for r in z)
    row={'split':split,'model':name,'level':label,'events':n,'xy_nll':weighted_mean(z,'xy_nll'),'xyz_nll':weighted_mean(z,'xyz_nll'),'height_nll':weighted_mean(z,'height_nll'),'daily_total_mae':float(np.mean([abs(r['true_events']-r['mu']) for r in days]))}
    for b in XYB:row[f'xy_coverage_{100*b:g}pct']=weighted_mean(z,f'xy_hit_{100*b:g}pct')
    for b in XYZB:row[f'xyz_coverage_{100*b:g}pct']=weighted_mean(z,f'xyz_hit_{100*b:g}pct')
    for b in FIXED:row[f'xyz_coverage_{int(b)}m3']=weighted_mean(z,f'xyz_hit_{int(b)}m3')
    metrics.append(row)
 assert {(r['split'],r['level']):r['events'] for r in metrics if r['model']=='candidate'}[('validation','C')]==30
 assert {(r['split'],r['level']):r['events'] for r in metrics if r['model']=='candidate'}[('validation','D')]==6
 assert {(r['split'],r['level']):r['events'] for r in metrics if r['model']=='candidate'}[('evaluation','C')]==129
 assert {(r['split'],r['level']):r['events'] for r in metrics if r['model']=='candidate'}[('evaluation','D')]==10
 write(OUT/'metrics_by_period.csv',metrics);write(OUT/'daily_metrics.csv',daily);write(OUT/'event_diagnostics.csv',events)
 strat=[]
 own=[r for r in events if r['evaluation_level']==r['level']]
 for split in ('validation','evaluation'):
  base=[r for r in own if r['split']==split and r['model']=='history'];groups={ (r['date'],r['source_rows'],r['level']):('<=5%' if r['xy_rank_high']<=.05 else '5-10%' if r['xy_rank_high']<=.1 else '>10%') for r in base}
  for group in ('<=5%','5-10%','>10%'):
   for label in ('C','D','C+D'):
    rows=[]
    for r in events:
     if r['split']==split and r['model']=='candidate' and r['evaluation_level']==label and groups.get((r['date'],r['source_rows'],r['level']))==group:rows.append(r)
    if rows:
     keys={(r['date'],r['source_rows'],r['level']) for r in rows};hist_rows=[r for r in events if r['split']==split and r['model']=='history' and r['evaluation_level']==label and (r['date'],r['source_rows'],r['level']) in keys];v2_rows=[r for r in events if r['split']==split and r['model']=='v2' and r['evaluation_level']==label and (r['date'],r['source_rows'],r['level']) in keys]
     strat.append({'split':split,'history_rank_group':group,'level':label,'events':sum(r['weight'] for r in rows),'candidate_xy_nll':weighted_mean(rows,'xy_nll'),'candidate_minus_history_xy_nll':weighted_mean(rows,'xy_nll')-weighted_mean(hist_rows,'xy_nll'),'candidate_minus_v2_xy_nll':weighted_mean(rows,'xy_nll')-weighted_mean(v2_rows,'xy_nll'),'candidate_5pct_coverage':weighted_mean(rows,'xy_hit_5pct'),'history_5pct_coverage':weighted_mean(hist_rows,'xy_hit_5pct'),'v2_5pct_coverage':weighted_mean(v2_rows,'xy_hit_5pct')})
 write(OUT/'stratified_summary.csv',strat)
 rng=np.random.default_rng(42);interval=[]
 for split in ('validation','evaluation'):
  calendar=[str(data.days[i]) for i in data.splits[split]];months=sorted(set(d[:7] for d in calendar))
  for other in ('history','v2'):
   lookup=defaultdict(lambda:[0.,0.])
   for r in events:
    if r['split']==split and r['evaluation_level']=='C+D' and r['model'] in ('candidate',other):lookup[(r['date'],r['source_rows'],r['level'],r['model'])]=[r['xy_nll']*r['weight'],r['weight']]
   def gain(sample):
    a=b=na=nb=0.
    for m in sample:
     for k,v in lookup.items():
      if k[0].startswith(m):
       if k[3]=='candidate':a+=v[0];na+=v[1]
       else:b+=v[0];nb+=v[1]
    return None if na==0 or nb==0 else a/na-b/nb
   vals=[];zero=0
   for _ in range(1000):
    v=gain(rng.choice(months,len(months),replace=True));zero+=v is None
    if v is not None:vals.append(v)
   point=gain(months);interval.append({'split':split,'contrast':'candidate_minus_'+other,'point':point,'month_block_bootstrap_low':np.quantile(vals,.025),'month_block_bootstrap_high':np.quantile(vals,.975),'valid_replicates':len(vals),'zero_event_replicates':zero})
 write(OUT/'paired_gain_intervals.csv',interval);evaluation_seconds=time.perf_counter()-eval_start
 # 六个冻结日期：真实米制坐标、真实事件、top边界、历史点；XY全域/ROI及XZ/YZ。
 rois={r['date']:ast.literal_eval(r['roi']) for r in csv.DictReader((ROOT/'results/xy_cross_stripe_fix_v2/frozen_dates_and_roi.csv').open(encoding='utf-8-sig'))};figrows=[];plot_start=time.perf_counter()
 for level,g in (('C',0),('D',1),('C+D',None)):
  vmax=max((case[d]['mu'][2]*case[d]['ps'][n][0]+case[d]['mu'][3]*case[d]['ps'][n][1]).max() if g is None else (case[d]['mu'][g+2]*case[d]['ps'][n][g]).max() for d in DATES for n in ('history','v2','candidate'))
  for d in DATES:
   c=case[d];i=c['i'];levels=(2,3) if g is None else (g+2,);ev=rec[i];roi=rois[d];hist_events=[e for k in range(i-9,i) for e in rec[k] if e[0] in (0,1,2,3)]
   fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained');im=None
   for col,n in enumerate(('history','v2','candidate')):
    p=mix_level_probabilities(c['mu'][2],c['ps'][n][0],c['mu'][3],c['ps'][n][1]) if g is None else c['ps'][n][g];field=(c['mu'][2]+c['mu'][3])*p if g is None else c['mu'][g+2]*p
    im=ax[0,col].imshow(field,origin='lower',extent=(data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]),aspect='equal',interpolation='nearest',cmap='magma',vmin=0,vmax=vmax);ax[0,col].set_title(n+' full')
    for b,ls in ((.01,'-'),(.025,'--'),(.05,':'),(.1,'-.')):ax[0,col].contour((data.x_edges[:-1]+data.x_edges[1:])/2,(data.y_edges[:-1]+data.y_edges[1:])/2,tie_fraction_selection(p,area,b),levels=[.5],colors='white',linestyles=ls,linewidths=.6)
    plot_image(ax[0,col],field,(data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]),n+' full',vmax,ev,levels,data.x_edges,data.y_edges)
    for e in hist_events:
     x=(data.x_edges[e[3]]+data.x_edges[e[3]+1])/2;y=(data.y_edges[e[2]]+data.y_edges[e[2]+1])/2;ax[0,col].scatter(x,y,s=5,c='white' if e[0]<2 else 'deepskyblue',alpha=.25)
    y0,y1,x0,x1=roi;crop=field[y0:y1,x0:x1];plot_image(ax[1,col],crop,(data.x_edges[x0],data.x_edges[x1],data.y_edges[y0],data.y_edges[y1]),n+' frozen R80',vmax,ev,levels,data.x_edges,data.y_edges,roi=roi)
   fig.colorbar(im,ax=ax,label='expected count / XY cell');fig.suptitle(f'{d} {level}; top 1/2.5/5/10% boundaries; history points + future C/D');stem=f'{d}_{level}_XY';fig.savefig(FIG/f'{stem}.png',dpi=180);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);figrows.append({'date':d,'level':level,'projection':'XY','png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf','shared_vmax':vmax})
 for d in DATES:
  c=case[d];i=c['i'];ev=rec[i];fig,ax=plt.subplots(2,3,figsize=(16,8),layout='constrained');fields={}
  for n in ('history','v2','candidate'):
   p3=mix_level_probabilities(c['mu'][2],c['hz'][0]*c['ps'][n][0][None],c['mu'][3],c['hz'][1]*c['ps'][n][1][None]);fields[n]=(c['mu'][2]+c['mu'][3])*p3
  vx=max(a.sum(1).max() for a in fields.values());vy=max(a.sum(2).max() for a in fields.values())
  for col,n in enumerate(fields):plot_image(ax[0,col],fields[n].sum(1),(data.x_edges[0],data.x_edges[-1],ze[0],ze[-1]),n+' C+D XZ',vx,ev,(2,3),data.x_edges,data.y_edges,ze,'XZ');plot_image(ax[1,col],fields[n].sum(2),(data.y_edges[0],data.y_edges[-1],ze[0],ze[-1]),n+' C+D YZ',vy,ev,(2,3),data.x_edges,data.y_edges,ze,'YZ')
  stem=f'{d}_CD_XZ_YZ';fig.savefig(FIG/f'{stem}.png',dpi=180);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);figrows.append({'date':d,'level':'C+D','projection':'XZ/YZ','png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf'})
 write(OUT/'figure_index.csv',figrows);plot_seconds=time.perf_counter()-plot_start
 selected_score=validation_selection_num/validation_selection_den;logged=float([r for r in best['history'] if r['epoch']==21][0]['validation_xy_nll_per_event'])
 protected_after={k:sha(OUT/k) for k in PROTECTED};cache_bytes=sum(p.stat().st_size for p in files);checks={'selected_epoch':21,'best_checkpoint_metadata_verified':True,'last_best_epoch':last['best_epoch'],'protected_sha_before':protected_before,'protected_sha_after':protected_after,'protected_unchanged':protected_before==protected_after,'training_runs_this_finalize':0,'optimizer_steps_this_finalize':0,'backward_calls_this_finalize':0,'cache_binding':bind,'cache_chunks':len(files),'cache_chunks_rebuilt':built,'cache_bytes':cache_bytes,'no_dense_xyz_cache':True,'height_axis_order':'Z,Y,X; softmax dim0','conditional_height_reconstruction_max_abs':max_h,'mu_reconstruction_max_abs':max_mu,'registered_same_level_selection_score_recomputed':selected_score,'registered_same_level_selection_score_logged':logged,'selection_score_abs_error':abs(selected_score-logged),'cd_semantics':'pCD=(muC*pC+muD*pD)/(muC+muD)','event_counts':{'validation_C':30,'validation_D':6,'evaluation_C':129,'evaluation_D':10},'daily_rows':len(daily),'event_metric_rows':len(events),'figures':len(figrows),'source_sha_unchanged':sha(ROOT/'data/source/events_local.csv')==EXPECTED_SOURCE,'v2_sha_unchanged':sha(V2)==EXPECTED_V2};dump(OUT/'numeric_checks.json',checks)
 runtime={'status':'completed_and_stopped','mode':'finalize_only','gpu':torch.cuda.get_device_name(0),'cache_seconds':cache_seconds,'evaluation_seconds':evaluation_seconds,'plot_seconds':plot_seconds,'total_finalize_seconds':time.perf_counter()-t0,'peak_allocated_MiB':peak,'cache_chunks_rebuilt':built,'training_runtime':'not recoverable from ended process beyond existing artifacts; not inferred from microbatch benchmark','training_runs_this_finalize':0};dump(OUT/'runtime.json',runtime)
 lk={(r['split'],r['model'],r['level']):r for r in metrics};lines=['# XY历史热点保留与受约束残差：评价修复与收尾','',f"状态：`completed_and_stopped`。既有训练共29轮后早停，best为epoch **21**；本收尾训练新增0、optimizer step 0。best/last及训练日志SHA保持不变。",'', '## 修复口径','', '- 高度按`bx[Z,X][:,None,:] + cy[Z,Y][:,:,None] + log(thickness)[Z,None,None]`构造，并沿Z归一；不再使用越界四维切片。','- C+D按`(muC*pC+muD*pD)/(muC+muD)`先合并场，再在所有C+D事件计算NLL和覆盖；不再平均C/D自身指标。epoch21不因修复后指标重选。','- 表内均值按原始事件计数加权；validation C/D=30/6、evaluation C/D=129/10。总量表保留全部365/383日，空日空间指标不填0。','', '## 核心结果','', '|时期|方法|C+D XY NLL|C+D XYZ NLL|5% XY覆盖|10% XY覆盖|日总量MAE|','|---|---|---:|---:|---:|---:|---:|']
 for sp in ('validation','evaluation'):
  for n in ('history','v2','candidate'):
   r=lk[(sp,n,'C+D')];lines.append(f"|{sp}|{n}|{r['xy_nll']:.4f}|{r['xyz_nll']:.4f}|{r['xy_coverage_5pct']:.3f}|{r['xy_coverage_10pct']:.3f}|{r['daily_total_mae']:.4f}|")
 lines+=['','## 解释边界','', '- 历史参照的XYZ是“历史XY×冻结v2逐能级条件高度”的混合参照；总量mu与高度头均未训练。合并C+D条件高度会随C/D的XY混合权重改变。','- `stratified_summary.csv`区分历史热点<=5%、边缘5–10%、热点外>10%；该分层使用未来事件，仅作事后归因。D样本仅6/10，不能作稳定胜负结论。','- 后期evaluation是已查看历史回顾，不是盲测。Z绝对基准、监测完整性、未知地质继续pending。','- 六日静态PNG/PDF使用真实米制extent、真实C/D点、历史点、top面积边界、固定R80及XZ/YZ；nearest显示、无平滑。','- 已结束训练进程的正式总时长/GPU利用率未可靠落盘，未用microbatch预检吞吐伪造。完成后停止，不追加训练、种子、结构或高度实验。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 dump(OUT/'source_manifest.json',{'source_sha256':EXPECTED_SOURCE,'v2_sha256':EXPECTED_V2,'best_sha256':protected_before['checkpoints/best.pt'],'last_sha256':protected_before['checkpoints/last.pt'],'cache_binding':bind,'protected_artifacts_unchanged':protected_before==protected_after});dump(OUT/'completion.json',{'status':'completed_and_stopped',**checks,'runtime':runtime})
 files_out=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files_out))+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','selected_epoch':21,'cache_chunks_rebuilt':built},ensure_ascii=False))
if __name__=='__main__':main()