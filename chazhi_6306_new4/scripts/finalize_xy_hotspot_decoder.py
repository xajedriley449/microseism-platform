"""只读收尾：冻结grid/hotspot评价；禁止训练与optimizer。"""
import csv,json,sys,time,calendar,hashlib
from datetime import date
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from xy_hotspot_decoder import GridXY,HotspotXY
from xy_plan_spatial_review import region_geometry,rank_area,full_month_bootstrap,sha256
from cd_xy_translation_check import fixed_budget
from cd_xy_direct_ranker import rectangle_distance
from run_xy_hotspot_decoder import setup,valid_days,batch,GPU
from run_cd_xy_translation_check import read,write,dump
OUT=ROOT/'results/xy_hotspot_decoder_v1';CK=OUT/'checkpoints';FIG=OUT/'figures';CACHE=OUT/'prediction_cache';OLD=ROOT/'results/xy_plan_spatial_review_v1';BUD=(.01,.025,.05,.1,.2);FIX=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def protected():return sorted([p for p in CK.rglob('*') if p.is_file()]+[ROOT/'data/source/events_local.csv'])
def infer(d,frames,cond,ids):
 p=CACHE/'new_fields.npz'
 if p.exists():q=np.load(p);return {int(i):{'grid':q['grid'][j],'hotspot':q['hotspot'][j]} for j,i in enumerate(q['ids'])},0
 ms={'grid':GridXY(),'hotspot':HotspotXY((d.x_edges[:-1]+d.x_edges[1:])/2,(d.y_edges[:-1]+d.y_edges[1:])/2)}
 for n,m in ms.items():m.load_state_dict(torch.load(CK/f'{n}_best.pt',map_location='cuda',weights_only=False)['state_dict']);m.cuda().eval()
 out={};la=torch.zeros(d.areas.shape,device='cuda');fw=0
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   z=ids[a:a+16];x,c,y=batch(d,frames,cond,z,'cuda')
   for n,m in ms.items():
    with torch.autocast('cuda',dtype=torch.float16):v=m(x,c,la).exp().cpu().numpy()
    for j,i in enumerate(z):out.setdefault(i,{})[n]=v[j]
   fw+=2*len(z)
 np.savez_compressed(p,ids=ids,grid=np.stack([out[i]['grid'] for i in ids]),hotspot=np.stack([out[i]['hotspot'] for i in ids]));return out,fw
def months(a,b):
 z=[];y,m=a.year,a.month
 while (y,m)<=(b.year,b.month):z.append(f'{y:04d}-{m:02d}');m+=1;y+=(m-1)//12;m=(m-1)%12+1
 return z
def main():
 t=time.perf_counter();FIG.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True);before={str(p.relative_to(ROOT)):sha256(p) for p in protected()};d,frames,cond,trace,mm=setup();GPU.update(frames=torch.as_tensor(frames,device='cuda'),cond=torch.as_tensor(cond,device='cuda'),target=torch.as_tensor(d.counts[:,2:4].sum(1),device='cuda',dtype=torch.float32));ids=sorted(set(valid_days(d,'validation')+valid_days(d,'evaluation')+[int(np.where(d.days==x)[0][0]) for x in FIX]));fields,fw=infer(d,frames,cond,ids)
 old=np.load(OLD/'prediction_cache/fields.npz');om={int(i):j for j,i in enumerate(old['ids'])};bq=np.load(OLD/'prediction_cache/b0_fields.npz');bm={int(i):j for j,i in enumerate(bq['ids'])};area=d.areas/d.areas.sum()
 for i in ids:
  fields[i]['oldP']=old['P'][om[i]];fields[i]['B0']=bq['B0'][bm[i]];h=d.counts[i-9:i,2:4].sum((0,1));k=gaussian_filter(h.astype(float),16,mode='constant',truncate=4.);fields[i]['H_CD']=.99*k/k.sum()+.01*area if k.sum() else area.copy()
 rows=[];geo=[]
 for sp in ('validation','evaluation'):
  for i in valid_days(d,sp):
   sels={n:{b:fixed_budget(p,b) for b in BUD} for n,p in fields[i].items()}
   for n,p in fields[i].items():
    for conn in (4,8):geo.append({'split':sp,'date':d.days[i],'method':n,**region_geometry(sels[n][.05][0],p,conn)})
   for e in d.events[i]:
    g,z,y,x,n,sr,cx,cy,cz,en,eid=e
    if g<2:continue
    for m,p in fields[i].items():
     r={'split':sp,'month':str(d.days[i])[:7],'date':d.days[i],'source_row':str(sr),'level':'ABCD'[g],'method':m,'probability':float(p[y,x]),'xy_nll':float(-np.log(max(p[y,x],1e-300)))};r.update(rank_area(p,y,x))
     for b in BUD:
      sel,lo,hi,cut=sels[m][b];tag=str(b).replace('.','p');r['hit_'+tag]=int(sel[y,x]);r['hit_lower_'+tag]=int(lo[y,x]);r['hit_upper_'+tag]=int(hi[y,x]);r['actual_area_'+tag]=int(sel.sum()*25);r['distance_'+tag]=rectangle_distance(cx,cy,sel,d.x_edges,d.y_edges)
     rows.append(r)
 write(OUT/'event_diagnostics.csv',rows);write(OUT/'region_geometry.csv',geo)
 metrics=[]
 for sp in ('validation','evaluation'):
  for lev in ('CD','C','D'):
   for m in ('grid','hotspot','oldP','B0','H_CD'):
    z=[r for r in rows if r['split']==sp and r['method']==m and (lev=='CD' or r['level']==lev)]
    for b in BUD:
     q=str(b).replace('.','p');ds=np.array([r['distance_'+q] for r in z]);metrics.append({'split':sp,'level':lev,'method':m,'budget':b,'events':len(z),'nll':np.mean([r['xy_nll'] for r in z]),'coverage':np.mean([r['hit_'+q] for r in z]),'coverage_lower':np.mean([r['hit_lower_'+q] for r in z]),'coverage_upper':np.mean([r['hit_upper_'+q] for r in z]),'distance_mean_m':ds.mean(),'distance_median_m':np.median(ds),'distance_p90_m':np.percentile(ds,90),'miss_distance_mean_m':ds[np.array([not r['hit_'+q] for r in z])].mean() if any(not r['hit_'+q] for r in z) else 'NA','actual_area_m2':z[0]['actual_area_'+q]})
 write(OUT/'budget_metrics.csv',metrics)
 paired=[]
 for sp in ('validation','evaluation'):
  for ref in ('grid','oldP','B0','H_CD'):
   for sr in sorted({r['source_row'] for r in rows if r['split']==sp}):
    a=next(r for r in rows if r['source_row']==sr and r['method']=='hotspot');b=next(r for r in rows if r['source_row']==sr and r['method']==ref);paired.append({'split':sp,'source_row':sr,'level':a['level'],'comparison':'hotspot-'+ref,'nll_difference':a['xy_nll']-b['xy_nll'],'hit_pattern_5pct':str(a['hit_0p05'])+str(b['hit_0p05']),'distance_difference_m':a['distance_0p05']-b['distance_0p05']})
 write(OUT/'paired_event_changes.csv',paired)
 intervals=[];mh=[]
 for sp,a,b in [('validation',date(2022,1,1),date(2022,12,31)),('evaluation',date(2023,1,1),date(2024,1,18))]:
  ms=months(a,b);q,h=full_month_bootstrap([r for r in rows if r['split']==sp],ms,[('hotspot','grid'),('hotspot','oldP'),('hotspot','B0'),('hotspot','H_CD')],['xy_nll','hit_0p05','distance_0p05','distance_p90_source_0p05'],1000,42,index_method='grid');intervals +=[{'split':sp,**x} for x in q];mh.append(sp+':'+h)
 write(OUT/'paired_intervals.csv',intervals)
 # 四个预注册日期：全域和共同历史窗口，四个主要对照。
 findex=[]
 for ds in FIX:
  i=int(np.where(d.days==ds)[0][0]);hist=np.argwhere(d.counts[i-9:i].sum((0,1))>0);x0,x1,y0,y1=0,d.areas.shape[1]-1,0,d.areas.shape[0]-1
  if len(hist):y0=max(0,hist[:,0].min()-16);y1=min(d.areas.shape[0]-1,hist[:,0].max()+16);x0=max(0,hist[:,1].min()-16);x1=min(d.areas.shape[1]-1,hist[:,1].max()+16)
  fig,ax=plt.subplots(2,4,figsize=(16,8),layout='constrained');v=max(fields[i][m].max() for m in ('grid','hotspot','oldP','B0'));ev=[e for e in d.events[i] if e[0]>=2]
  for j,m in enumerate(('grid','hotspot','oldP','B0')):
   p=fields[i][m]
   for rr,(xa,xb,ya,yb,ttl) in enumerate([(0,p.shape[1]-1,0,p.shape[0]-1,'global'),(x0,x1,y0,y1,'history ROI')]):
    a=ax[rr,j];a.imshow(p,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]],vmin=0,vmax=v,interpolation='nearest',aspect='equal');
    for e in ev:a.scatter(e[6],e[7],c='cyan' if e[0]==2 else 'lime',marker='x',s=30)
    for b,c in ((.01,'white'),(.05,'orange'),(.1,'red')):a.contour(fixed_budget(p,b)[0],levels=[.5],colors=c,linewidths=.5,origin='lower',extent=[d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1]])
    a.set_xlim(d.x_edges[xa],d.x_edges[xb+1]);a.set_ylim(d.y_edges[ya],d.y_edges[yb+1]);a.set_title(m+' '+ttl)
  fn=f'spatial_{ds}';fig.suptitle(ds+' normalized XY; C cyan, D lime; 1/5/10% boundaries');fig.colorbar(ax[0,0].images[0],ax=ax,label='probability / 5m cell');fig.savefig(FIG/(fn+'.png'),dpi=160);fig.savefig(FIG/(fn+'.pdf'));plt.close(fig);findex.append({'kind':'spatial','date':ds,'png':'figures/'+fn+'.png','pdf':'figures/'+fn+'.pdf'})
 # 训练、覆盖、距离、碎裂与热点机制。
 fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for n in ('grid','hotspot'):
  h=read(OUT/f'{n}_training_history.csv');ax[0,0].plot([int(r['epoch']) for r in h],[float(r['val_nll']) for r in h],label=n)
 for m in ('grid','hotspot','oldP','B0','H_CD'):
  q=[r for r in metrics if r['split']=='evaluation' and r['level']=='CD' and r['method']==m];ax[0,1].plot([100*float(r['budget']) for r in q],[r['coverage'] for r in q],label=m);z=np.sort([r['distance_0p05'] for r in rows if r['method']==m]);ax[0,2].plot(z,np.arange(1,len(z)+1)/len(z),label=m)
 q=[r for r in geo if r['connectivity']==4];ax[1,0].boxplot([[r['components'] for r in q if r['method']==m] for m in ('grid','hotspot','oldP','B0','H_CD')],labels=('grid','hot','oldP','B0','H'))
 best=torch.load(CK/'hotspot_best.pt',map_location='cpu',weights_only=False);ax[1,1].text(.05,.8,'K=8 Gaussian mixture\ncenters sigmoid full domain\nsigma 5..200m\nrotation finite\n+ uniform background',transform=ax[1,1].transAxes);ax[1,1].axis('off')
 i=int(np.where(d.days=='2023-06-09')[0][0]);lab=d.counts[i,2:4].sum(0);ax[1,2].imshow(lab/lab.sum() if lab.sum() else lab,origin='lower',interpolation='nearest');ax[1,2].set_title('raw sparse n/N label')
 for a in ax.ravel():a.legend() if a.lines else None
 fig.savefig(FIG/'summary.png',dpi=160);fig.savefig(FIG/'summary.pdf');plt.close(fig);findex.append({'kind':'summary','date':'all','png':'figures/summary.png','pdf':'figures/summary.pdf'});write(OUT/'figure_index.csv',findex)
 # 最大改善/恶化各3 source_row，作为事后案例索引。
 dif=sorted([r for r in paired if r['comparison']=='hotspot-grid'],key=lambda r:float(r['nll_difference']));write(OUT/'posthoc_case_index.csv',[{'rank_type':'improved','rank':j+1,**r} for j,r in enumerate(dif[:3])]+[{'rank_type':'worsened','rank':j+1,**r} for j,r in enumerate(dif[-3:][::-1])])
 after={str(p.relative_to(ROOT)):sha256(p) for p in protected()};tc=json.loads((OUT/'training_complete.json').read_text());checks={'status':'completed_and_stopped','formal_training_runs':2,'finalize_training_runs':0,'optimizer_steps':tc['steps'],'grid_best_epoch':torch.load(CK/'grid_best.pt',map_location='cpu',weights_only=False)['epoch'],'hotspot_best_epoch':torch.load(CK/'hotspot_best.pt',map_location='cpu',weights_only=False)['epoch'],'finalize_new_forward_samples':fw,'events':175,'event_rows':len(rows),'methods':5,'protected_unchanged':before==after,'bootstrap_hash':mh,'promotion_default':False};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'finalize_seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0)});dump(OUT/'cache_manifest.json',{'new':'prediction_cache/new_fields.npz','oldP':'xy_plan_spatial_review_v1/prediction_cache/fields.npz','B0':'xy_plan_spatial_review_v1/prediction_cache/b0_fields.npz','ids':ids});(OUT/'README_中文.md').write_text('# P框架纯XY逐格与八热点匹配训练\n\n严格两次seed42正式训练；grid和固定K=8 hotspot共享逐张量相同随机公共encoder初始。热点头参数更多且含池化，不能称纯平滑因果消融。监督为原始CD位置NLL，无高斯标签、无Z、无工作面硬掩膜。目标日实际采动作计划代理，属于事后反馈，日级记录不保证日初可得；后期仅回顾评价。完整固定面积、逐事件、配对区间和实际空间图见CSV及figures。漂亮或少碎片不等于预测成功；无工程容差，不声称足够准；推广默认false。完成后停止，未搜索K、结构、seed或损失。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha256(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()