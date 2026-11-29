"""独立只读入口：冻结纯XY结果空间验收；不训练、不调用旧runner main。"""
import csv,json,sys,time,calendar
from datetime import date,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from xy_plan_conditioned import PlanXY
from xy_plan_spatial_review import *
from cd_xy_translation_check import fixed_budget
from cd_xy_direct_ranker import rectangle_distance
from run_xy_plan_conditioned import setup,days
from run_cd_xy_translation_check import b0_fields,read,write,dump

OLD=ROOT/'results/xy_plan_conditioned_v1';OUT=ROOT/'results/xy_plan_spatial_review_v1';FIG=OUT/'figures';CACHE=OUT/'prediction_cache';REF=ROOT/'data/reference';BUD=(.01,.025,.05,.1,.2);FIX=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def protected_files(): return sorted(p for p in [ROOT/'data/source/events_local.csv',*OLD.rglob('*')] if p.is_file())
def months_between(a,b):
 out=[];y,m=a.year,a.month
 while (y,m)<=(b.year,b.month):out.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return out
def predict_lp(data,frames,conds,ids):
 path=CACHE/'fields.npz'
 if path.exists():
  q=np.load(path);return {int(i):{n:q[n][j] for n in ('L','P')} for j,i in enumerate(q['ids'])},0
 models={}
 for g in ('L','P'):
  m=PlanXY().cuda();m.load_state_dict(torch.load(OLD/f'checkpoints/{g}_best.pt',map_location='cuda',weights_only=False)['state_dict']);m.eval();models[g]=m
 out={};fw=0
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   z=ids[a:a+16];x=torch.as_tensor(np.stack([frames[i-9:i] for i in z]),device='cuda')
   for g,m in models.items():
    c=torch.as_tensor(conds[g][z],device='cuda')
    with torch.autocast('cuda',dtype=torch.float16):p=m(x,c,torch.zeros_like(x[:,0,0])) .exp().float().cpu().numpy()
    for j,i in enumerate(z):out.setdefault(i,{})[g]=p[j]
   fw+=len(z)*2
 np.savez_compressed(path,ids=np.array(ids),L=np.stack([out[i]['L'] for i in ids]),P=np.stack([out[i]['P'] for i in ids]));return out,fw
def cached_b0(ids):
 path=CACHE/'b0_fields.npz'
 if path.exists():
  q=np.load(path);return {int(i):q['B0'][j] for j,i in enumerate(q['ids'])},0
 all_fields,fw=b0_fields();out={i:all_fields[i] for i in ids};np.savez_compressed(path,ids=np.array(ids),B0=np.stack([out[i] for i in ids]));return out,fw
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True);before={str(p.relative_to(ROOT)):sha256(p) for p in protected_files()};t=time.perf_counter();data,frames,conds,mean,std,mm,traces=setup();ids=sorted(set(days(data,'validation')+days(data,'evaluation')+[int(np.where(data.days==x)[0][0]) for x in FIX]));fields,fw=predict_lp(data,frames,conds,ids);b0,bfw=cached_b0(ids);area=data.areas/data.areas.sum()
 for i in ids:
  fields[i]['B0']=b0[i];cd=data.counts[i-9:i,2:4].sum((0,1));k=gaussian_filter(cd.astype(float),16,mode='constant',truncate=4.);fields[i]['H_CD']=.99*k/k.sum()+.01*area if k.sum() else area.copy()
 # 原整数平滑审计
 audit=[]
 for sp in ('train','validation','evaluation'):
  for g,sl in [('AB',slice(0,2)),('CD',slice(2,4))]:
   qs=[]
   for i in data.splits[sp]:
    _,_,q=integer_smoothing_audit(data.counts[int(i),sl].sum(0));qs.append(q)
   audit.append({'split':sp,'group':g,'days':len(qs),**{k:np.mean([x[k] for x in qs]) if k not in ('input_dtype','implemented_dtype') else qs[0][k] for k in qs[0]}})
 write(OUT/'input_smoothing_audit.csv',audit)
 diffs=[{'item':'history smoothing dtype','planned':'float mass-preserving','implemented':'integer gaussian_filter output','finding':'sub-unit smoothed values truncate; frozen input reproduced unchanged'},{'item':'normalization weighting','planned':'training-day frames','implemented':'overlapping history frame indices','finding':'repeated frames receive repeated weight'},{'item':'production opinion','planned':'fixed normal/stop map','implemented':'valid non-normal encoded stop','finding':'audit only; frozen input unchanged'},{'item':'benchmark','planned':'3 warmup + 5 timed','implemented':'4 loops with only final interval timed','finding':'old benchmark not reinterpreted'},{'item':'evaluate-only','planned':'read-only','implemented':'runs optimizer benchmark and rewrites common_initial','finding':'prohibited; independent entry used'},{'item':'last checkpoint','planned':'full resumable RNG and current best state','implemented':'no complete RNG; best/bad saved before epoch update','finding':'record only; no resume or retraining'}];write(OUT/'implemented_protocol_differences.csv',diffs)
 old=read(OLD/'event_diagnostics.csv');oldmap={(r['source_row'],r['method']):r for r in old};rows=[];geos=[];max_nll=0;hit_changes=0
 for sp in ('validation','evaluation'):
  for i in days(data,sp):
   sels={m:{b:fixed_budget(p,b) for b in BUD} for m,p in fields[i].items()}
   for m,p in fields[i].items():
    for conn in (4,8):geos.append({'split':sp,'date':data.days[i],'method':m,**region_geometry(sels[m][.05][0],p,conn)})
   for ev in data.events[i]:
    g,z,y,x,n,sr,cx,cy,cz,e,eid=ev
    if g<2:continue
    for m,p in fields[i].items():
     r={'split':sp,'month':str(data.days[i])[:7],'date':data.days[i],'source_row':str(sr),'level':'ABCD'[g],'method':m,'probability':float(p[y,x]),'xy_nll':float(-np.log(max(p[y,x],1e-300)))};r.update(rank_area(p,y,x))
     for b in BUD:
      sel,lo,hi,cut=sels[m][b];tag=str(b).replace('.','p');r['hit_'+tag]=int(sel[y,x]);r['hit_lower_'+tag]=int(lo[y,x]);r['hit_upper_'+tag]=int(hi[y,x]);r['actual_area_'+tag]=int(sel.sum()*25);r['distance_'+tag]=rectangle_distance(cx,cy,sel,data.x_edges,data.y_edges)
     if (str(sr),m) in oldmap:
      o=oldmap[(str(sr),m)];max_nll=max(max_nll,abs(r['xy_nll']-float(o['xy_nll'])));hit_changes+=r['hit_0p05']!=int(o['hit_0p05'])
     rows.append(r)
 write(OUT/'event_rank_diagnostics.csv',rows);write(OUT/'region_geometry.csv',geos)
 metrics=[]
 for sp in ('validation','evaluation'):
  for lev in ('CD','C','D'):
   for m in ('L','P','B0','H_CD'):
    z=[r for r in rows if r['split']==sp and r['method']==m and (lev=='CD' or r['level']==lev)]
    for b in BUD:
     tag=str(b).replace('.','p');ds=np.array([r['distance_'+tag] for r in z]);metrics.append({'split':sp,'level':lev,'method':m,'budget':b,'events':len(z),'coverage':np.mean([r['hit_'+tag] for r in z]),'coverage_lower':np.mean([r['hit_lower_'+tag] for r in z]),'coverage_upper':np.mean([r['hit_upper_'+tag] for r in z]),'actual_area_m2':z[0]['actual_area_'+tag],'xy_nll':np.mean([r['xy_nll'] for r in z]),'distance_mean_m':ds.mean(),'distance_p90_m':np.percentile(ds,90),'miss_distance_mean_m':ds[np.array([r['hit_'+tag]==0 for r in z])].mean() if any(r['hit_'+tag]==0 for r in z) else 'NA'})
 write(OUT/'budget_metrics.csv',metrics)
 changes=[]
 for sp in ('validation','evaluation'):
  for ref in ('L','B0'):
   for sr in sorted({r['source_row'] for r in rows if r['split']==sp}):
    a=next(r for r in rows if r['source_row']==sr and r['method']=='P');b=next(r for r in rows if r['source_row']==sr and r['method']==ref);changes.append({'split':sp,'source_row':sr,'level':a['level'],'comparison':'P-'+ref,'nll_difference':a['xy_nll']-b['xy_nll'],'pattern_5pct':str(a['hit_0p05'])+str(b['hit_0p05']),'distance_difference_m':a['distance_0p05']-b['distance_0p05']})
 write(OUT/'paired_event_changes.csv',changes)
 manifests=[];intervals=[];sample_hash=[]
 ranges={'validation':(date(2022,1,1),date(2022,12,31)),'evaluation':(date(2023,1,1),date(2024,1,18))}
 for sp,(a,b) in ranges.items():
  months=months_between(a,b);z=[r for r in rows if r['split']==sp]
  for m in months:manifests.append({'split':sp,'month':m,'calendar_start':max(a,date.fromisoformat(m+'-01')),'calendar_end':min(b,date(int(m[:4]),int(m[5:]),calendar.monthrange(int(m[:4]),int(m[5:]))[1])),'events':len({r['source_row'] for r in z if r['month']==m})})
  q,h=full_month_bootstrap(z,months,[('P','L'),('P','B0'),('P','H_CD')],['xy_nll','hit_0p05','distance_0p05','distance_p90_source_0p05'],1000,42);intervals +=[{'split':sp,**x} for x in q];sample_hash.append(sp+':'+h)
 write(OUT/'month_manifest.csv',manifests);write(OUT/'paired_intervals_corrected.csv',intervals)
 # 四固定日真实空间图
 findex=[];face={r['source_day']:r for r in read(REF/'mining_positions_calibrated.csv')}
 for ds in FIX:
  i=int(np.where(data.days==ds)[0][0]);hist=np.argwhere(data.counts[i-9:i].sum((0,1))>0);x0,x1,y0,y1=0,len(data.x_edges)-2,0,len(data.y_edges)-2
  if len(hist):y0=max(0,hist[:,0].min()-16);y1=min(data.areas.shape[0]-1,hist[:,0].max()+16);x0=max(0,hist[:,1].min()-16);x1=min(data.areas.shape[1]-1,hist[:,1].max()+16)
  fig,ax=plt.subplots(2,4,figsize=(16,8),layout='constrained');vmax=max(p.max() for p in fields[i].values());ev=[e for e in data.events[i] if e[0]>=2]
  for j,m in enumerate(('L','P','B0','H_CD')):
   p=fields[i][m]
   for row,(xx0,xx1,yy0,yy1,title) in enumerate([(0,p.shape[1]-1,0,p.shape[0]-1,'global'),(x0,x1,y0,y1,'history-defined local')]):
    a=ax[row,j];a.imshow(p[yy0:yy1+1,xx0:xx1+1],origin='lower',extent=[data.x_edges[xx0],data.x_edges[xx1+1],data.y_edges[yy0],data.y_edges[yy1+1]],vmin=0,vmax=vmax,interpolation='nearest',aspect='equal')
    for g,z,y,x,n,sr,cx,cy,cz,e,eid in ev:a.scatter(cx,cy,c='cyan' if g==2 else 'lime',marker='x',s=35)
    hs=np.argwhere(data.counts[i-9:i].sum((0,1))>0)
    if len(hs):a.scatter((data.x_edges[hs[:,1]]+data.x_edges[hs[:,1]+1])/2,(data.y_edges[hs[:,0]]+data.y_edges[hs[:,0]+1])/2,c='gray',s=3,alpha=.25)
    for b,c in ((.01,'white'),(.05,'orange'),(.1,'red')):a.contour(fixed_budget(p,b)[0].astype(float),levels=[.5],colors=c,linewidths=.5,origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]])
    a.set_xlim(data.x_edges[xx0],data.x_edges[xx1+1]);a.set_ylim(data.y_edges[yy0],data.y_edges[yy1+1]);a.set_title(f'{m} {title}')
  fn=f'spatial_{ds}.png';fig.suptitle(f'{ds} normalized probability; cyan=C lime=D gray=history; white/orange/red=1/5/10%');fig.colorbar(ax[0,0].images[0],ax=ax,label='probability per 5m cell');fig.savefig(FIG/fn,dpi=160);fig.savefig(FIG/fn.replace('.png','.pdf'));plt.close(fig);findex.append({'kind':'fixed_spatial','date':ds,'png':'figures/'+fn,'pdf':'figures/'+fn.replace('.png','.pdf')})
 # 分期覆盖、距离、月度、几何、训练曲线、稀疏标签
 fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for sp,ls in [('validation','-'),('evaluation','--')]:
  for m in ('L','P','B0','H_CD'):
   q=[r for r in metrics if r['split']==sp and r['level']=='CD' and r['method']==m];ax[0,0].plot([100*float(r['budget']) for r in q],[r['coverage'] for r in q],ls,label=sp+' '+m)
 for m in ('L','P','B0','H_CD'):
  z=[r['distance_0p05'] for r in rows if r['method']==m];z=np.sort(z);ax[0,1].plot(z,np.arange(1,len(z)+1)/len(z),label=m)
 for m in ('L','P','B0','H_CD'):
  q=[r for r in geos if r['method']==m and r['connectivity']==4];ax[0,2].boxplot([r['components'] for r in q],positions=[('L','P','B0','H_CD').index(m)],widths=.6)
 for g in ('L','P'):
  h=read(OLD/f'{g}_training_history.csv');ax[1,0].plot([int(r['epoch']) for r in h],[float(r['val_nll']) for r in h],label=g)
 for sp in ('validation','evaluation'):
  q=[r for r in manifests if r['split']==sp];ax[1,1].plot([r['month'] for r in q],[r['events'] for r in q],marker='o',label=sp)
 i=int(np.where(data.days=='2023-06-09')[0][0]);lab=data.counts[i,2:4].sum(0);ax[1,2].imshow(lab/lab.sum() if lab.sum() else lab,origin='lower',interpolation='nearest');ax[1,2].set_title('2023-06-09 sparse n/N target (not smoothed)')
 for a in ax.ravel():a.legend() if a.lines else None;a.tick_params(axis='x',labelrotation=45)
 fig.savefig(FIG/'summary_diagnostics.png',dpi=160);fig.savefig(FIG/'summary_diagnostics.pdf');plt.close(fig);findex.append({'kind':'summary','date':'all','png':'figures/summary_diagnostics.png','pdf':'figures/summary_diagnostics.pdf'});write(OUT/'figure_index.csv',findex)
 after={str(p.relative_to(ROOT)):sha256(p) for p in protected_files()};checks={'status':'completed_and_stopped','training_runs':0,'optimizer_steps':0,'backward_calls':0,'frozen_LP_forward_samples':fw,'B0_head_forward_samples':bfw,'cache_hit':fw==0 and bfw==0,'old_event_nll_max_abs_error':max_nll,'old_5pct_hit_changes':hit_changes,'old_files_unchanged':before==after,'events':175,'event_rows':len(rows),'month_counts':{'validation':12,'evaluation':13},'bootstrap_sample_index_hash':sample_hash};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0),'peak_MiB':torch.cuda.max_memory_allocated()/2**20});dump(OUT/'cache_manifest.json',{'ids':ids,'L_epoch':31,'P_epoch':34,'fields':'prediction_cache/fields.npz','B0_fields':'prediction_cache/b0_fields.npz','frozen_inputs':'exact implemented integer smoothing and saved protocol normalization'});dump(OUT/'protected_manifest_before.json',before)
 (OUT/'README_中文.md').write_text('# 纯XY冻结空间验收\n\n独立只读入口；训练、optimizer、backward均为0。冻结L/P严格复现原整数平滑输入，不以float参考替换。实际云图见`figures/spatial_*.png`，覆盖/距离/月度/几何/训练与稀疏标签见`figures/summary_diagnostics.png`。旧runner未调用。整数Gaussian输出截断造成计划所称质量守恒未实现；本轮只审计不重训。纠正区间使用validation 12月与evaluation 13月完整日历。纯XY仍可出现狭带或碎裂，不能凭去Z预设消失。后期是回顾评价，不作部署声明。状态completed_and_stopped。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False),flush=True)
if __name__=='__main__':main()