"""只读冻结T三种子场，为验证/评价全部C+D事件日各生成一张三视图PNG。"""
from pathlib import Path
import csv,json,sys,time
import numpy as np
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];N4=R.parent/'chazhi_6306_new4';sys.path.insert(0,str(R/'src'))
from spatial_metric_repair import domain_axes,measures,stable_budget_mask
OUT=R/'results/new6_spatial_aligned_final_v1/all_cd_event_days_triview_png'
def rows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def main():
 xe,ye,ze=domain_axes(R/'config/domain.json');ms=measures(xe,ye,ze)
 events={}
 for e in rows(R/'results/new6_spatial_aligned_final_v1/canonical_event_keys.csv'):
  events.setdefault((e['split'],e['date']),[]).append(e)
 manifest=rows(R/'imported_results/triview_joint_field_v1/fields_manifest.csv');fields={}
 for r in manifest:
  if r['arm']=='T':fields.setdefault((r['split'],r['date']),[]).append(r)
 report=[];t0=time.time();total=len(events)
 for n,((split,date),ev) in enumerate(sorted(events.items()),1):
  rr=fields[(split,date)];assert len(rr)==3
  p=sum(np.load(N4/Path(r['path'].replace('\\','/')))['probability'].astype('f8') for r in rr)/3;p/=p.sum()
  views=[('XY',p.sum(0),ms['XY'],(xe[0],xe[-1],ye[0],ye[-1]),'X / m','Y / m',lambda e:(float(e['x_m']),float(e['y_m']))),('XZ',p.sum(1),ms['XZ'],(xe[0],xe[-1],ze[0],ze[-1]),'X / m','Z / m',lambda e:(float(e['x_m']),float(e['z_m']))),('YZ',p.sum(2),ms['YZ'],(ye[0],ye[-1],ze[0],ze[-1]),'Y / m','Z / m',lambda e:(float(e['y_m']),float(e['z_m'])))]
  fig,axs=plt.subplots(1,3,figsize=(15,4.7))
  for ax,(v,q,m,extent,xlab,ylab,point) in zip(axs,views):
   im=ax.imshow(q,origin='lower',extent=extent,aspect='auto',cmap='viridis');mask=stable_budget_mask(q,m,.05);ax.contour(mask.astype(float),[.5],colors='white',linewidths=.9,origin='lower',extent=extent)
   seen=set()
   for e in ev:
    band='C' if int(e['energy_band'])==2 else 'D';x,y=point(e);ax.scatter(x,y,c='red' if band=='C' else 'magenta',marker='o' if band=='C' else 'x',s=48,label=band if band not in seen else None);seen.add(band)
   ax.set(title=f'{v} | 5% budget',xlabel=xlab,ylabel=ylab);ax.legend(loc='best',fontsize=8);fig.colorbar(im,ax=ax,label='Probability mass / cell')
  fig.suptitle(f'Frozen T ensemble | {split} | {date} | true C+D={len(ev)}');fig.tight_layout();d=OUT/split;d.mkdir(parents=True,exist_ok=True);fn=d/f'T_ensemble_{date}_triview.png';fig.savefig(fn,dpi=220);plt.close(fig)
  report.append({'split':split,'date':date,'events':len(ev),'C':sum(int(e['energy_band'])==2 for e in ev),'D':sum(int(e['energy_band'])>=3 for e in ev),'png':str(fn.relative_to(R)).replace('\\','/'),'bytes':fn.stat().st_size})
  if n%10==0:print(f'{n}/{total} images, elapsed={time.time()-t0:.1f}s',flush=True)
 with open(OUT/'manifest.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
 counts={s:sum(r['split']==s for r in report) for s in ('validation','evaluation')};(OUT/'completion.json').write_text(json.dumps({'task':'all_cd_event_days_triview_png','counts':counts,'total':len(report),'events':sum(r['events'] for r in report),'models_trained':0,'next_action':'none'},ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(counts)
if __name__=='__main__':main()