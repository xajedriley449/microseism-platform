from pathlib import Path
import csv,json,sys
import numpy as np
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];N4=R.parent/'chazhi_6306_new4';sys.path.insert(0,str(R/'src'))
from spatial_metric_repair import domain_axes,measures,stable_budget_mask
D='2023-06-05';O=R/'results/new6_spatial_aligned_final_v1/figures_2023-06-05';O.mkdir(parents=True,exist_ok=True)
def main():
 xe,ye,ze=domain_axes(R/'config/domain.json');ms=measures(xe,ye,ze);p=sum(np.load(N4/f'results/triview_joint_field_v1/fields/T/seed{s}/evaluation/{D}.npz')['probability'].astype('f8') for s in (42,43,44))/3;p/=p.sum()
 ev=[]
 with open(R/'data/source/events_local.csv',encoding='utf-8-sig',newline='') as f:
  for e in csv.DictReader(f):
   if e['timestamp'][:10]==D and int(e['energy_band'])>=2:ev.append(e)
 views=[('XY',p.sum(0),ms['XY'],(xe[0],xe[-1],ye[0],ye[-1]),'X / m','Y / m',lambda e:(float(e['local_x_m']),float(e['local_y_m']))),('XZ',p.sum(1),ms['XZ'],(xe[0],xe[-1],ze[0],ze[-1]),'X / m','Z / m',lambda e:(float(e['local_x_m']),float(e['z_m']))),('YZ',p.sum(2),ms['YZ'],(ye[0],ye[-1],ze[0],ze[-1]),'Y / m','Z / m',lambda e:(float(e['local_y_m']),float(e['z_m'])))]
 for mode in ('full','local'):
  fig,axs=plt.subplots(1,3,figsize=(15,4.8));ims=[]
  for ax,(v,q,m,extent,xlab,ylab,point) in zip(axs,views):
   im=ax.imshow(q,origin='lower',extent=extent,aspect='auto',cmap='viridis');ims.append(im);mask=stable_budget_mask(q,m,.05);ax.contour(mask.astype(float),[.5],colors='white',linewidths=1,origin='lower',extent=extent)
   for e in ev:
    x,y=point(e);ax.scatter(x,y,c='red',marker='o' if int(e['energy_band'])==2 else 'x',s=48,label='C' if int(e['energy_band'])==2 else 'D')
   if mode=='local' and ev:
    pts=np.array([point(e) for e in ev]);padx=max(40,np.ptp(pts[:,0])*.8);pady=max(25,np.ptp(pts[:,1])*.8);ax.set_xlim(pts[:,0].min()-padx,pts[:,0].max()+padx);ax.set_ylim(pts[:,1].min()-pady,pts[:,1].max()+pady)
   ax.set(title=f'{v} | 5% budget',xlabel=xlab,ylabel=ylab);fig.colorbar(im,ax=ax,label='Probability mass / cell')
  fig.suptitle(f'Frozen T three-seed ensemble | {D} | {mode} domain | true C/D={len(ev)}');fig.tight_layout();fig.savefig(O/f'T_ensemble_{D}_{mode}.png',dpi=300);fig.savefig(O/f'T_ensemble_{D}_{mode}.pdf');plt.close(fig)
 (O/'manifest.json').write_text(json.dumps({'date':D,'seeds':[42,43,44],'true_cd_events':len(ev),'probability_sum':float(p.sum()),'outputs':8,'training':0,'next_action':'none'},indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()