from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent; FIG=OUT/'figures'; FIG.mkdir(parents=True,exist_ok=True)
CASE=ROOT/'results/new6_count_field_integration_v1/cases'; MET=ROOT/'results/new6_count_field_reporting_correction_v1/case_metrics.csv'
EVENTS=ROOT/'data/source/events_local.csv'; OLD=Path(r'E:/bye/code/chazhi_6306_new4'); OLDCASE=OLD/'results/local_triplane_besttrained_case_v1/case_fields.npz'; LAYERS=OLD/'results/kde_borehole170_diagnostic/layers_170.csv'
TIMES=Path(r'C:/Windows/Fonts/times.ttf'); HEI=Path(r'C:/Windows/Fonts/simhei.ttf')
for p in (TIMES,HEI): font_manager.fontManager.addfont(str(p))
EN=font_manager.FontProperties(fname=str(TIMES)); CN=font_manager.FontProperties(fname=str(HEI)); plt.rcParams['axes.unicode_minus']=False
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p): return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
ev=rows(EVENTS); cm=rows(MET); dates=('2023-06-09','2023-04-17'); checks={'fonts':{'latin':str(TIMES),'latin_resolved':EN.get_name(),'chinese':str(HEI),'chinese_resolved':CN.get_name()},'cases':{}}
loaded={d:np.load(CASE/f'HMxT_seed42_{d}.npz',allow_pickle=False) for d in dates}
vmax={}
for view in ('XY','XZ','YZ'):
 vals=[]
 for d,z in loaded.items():
  a=z['expected_count']; vals.append({'XY':a.sum(0),'XZ':a.sum(1),'YZ':a.sum(2)}[view])
 vmax[view]=float(max(x.max() for x in vals))
for d,z in loaded.items():
 lam=z['expected_count']; true=z['true_voxel_counts']; xe,ye,ze=(z[k] for k in ('x_edges','y_edges','z_edges')); day=[r for r in ev if r['timestamp'][:10]==d and r['energy_band'] in ('2','3') and r['in_study_domain']=='True']
 fig,axs=plt.subplots(1,3,figsize=(12.8,2.4),layout='constrained')
 specs=[('XY',lam.sum(0),xe,ye,'local_x_m','local_y_m','X / m','Y / m'),('XZ',lam.sum(1),xe,ze,'local_x_m','z_m','X / m','Z / m'),('YZ',lam.sum(2),ye,ze,'local_y_m','z_m','Y / m','Z / m')]
 sums={}
 for ax,(view,a,ue,ve,uk,vk,xl,yl) in zip(axs,specs):
  m=ax.pcolormesh(ue,ve,a,shading='flat',cmap='magma',vmin=0,vmax=vmax[view],rasterized=True); sums[view]=float(a.sum())
  for band,marker in [('2','o'),('3','x')]:
   q=[r for r in day if r['energy_band']==band]; ax.scatter([float(r[uk]) for r in q],[float(r[vk]) for r in q],s=48,marker=marker,facecolors='none' if marker=='o' else 'white',edgecolors='cyan' if marker=='o' else None,c='white' if marker=='x' else None,linewidths=1.8,label=('C' if band=='2' else 'D'))
  ax.set_xlabel(xl,fontproperties=EN,fontsize=10); ax.set_ylabel(yl,fontproperties=EN,fontsize=10); ax.set_title(view,fontproperties=EN,fontsize=11); ax.tick_params(labelsize=8); [t.set_fontproperties(EN) for t in ax.get_xticklabels()+ax.get_yticklabels()]
  cb=fig.colorbar(m,ax=ax,pad=.015,aspect=20); cb.set_label('期望次数 / 次',fontproperties=CN,fontsize=9); [t.set_fontproperties(EN) for t in cb.ax.get_yticklabels()]
  if day: ax.legend(prop=EN,fontsize=8,loc='upper right',framealpha=.85)
 fig.savefig(FIG/f'P14_case_{d}_HMxT_seed42.png',dpi=250,facecolor='white'); fig.savefig(FIG/f'P14_case_{d}_HMxT_seed42.pdf',facecolor='white'); plt.close(fig)
 mr=next(r for r in cm if r['date']==d and r['method']=='HM×T' and r['seed']=='42'); checks['cases'][d]={'source_npz':str(CASE/f'HMxT_seed42_{d}.npz'),'source_sha256':sha(CASE/f'HMxT_seed42_{d}.npz'),'mu_csv':float(mr['mu']),'lambda_sum':float(lam.sum()),'projection_sums':sums,'true_count_csv':int(mr['true_count']),'true_grid_sum':int(true.sum()),'event_keys_csv':mr['event_keys'].split(';'),'event_keys_source':[r['source_row']+':'+r['event_id'] for r in day],'xyz_5pct_hit':f"{mr['spatial_hit_0.05_count']}/{mr['spatial_events_checked']}",'vmax':vmax}
# P07: old direct_xyz A_original only; fixed 20 m bands from the reproducible frozen cache.
z=np.load(OLDCASE,allow_pickle=False); lam=z['lambda_A_original']; xe,ye,ze=(z[k] for k in ('x_edges','y_edges','z_edges')); yband=(ye[:-1]<115)&(ye[1:]>95); xband=(xe[:-1]<1020)&(xe[1:]>1000); xz=lam[:,yband,:].sum(1); yz=lam[:,:,xband].sum(2); day=[r for r in ev if r['timestamp'][:10]=='2023-06-09' and r['energy_band'] in ('2','3') and r['in_study_domain']=='True']; layers=rows(LAYERS)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.82),layout='constrained')
for ax,a,ue,uk,title,band in [(axs[0],xz,xe,'local_x_m','XZ：Y=95–115 m窄带','local_y_m'),(axs[1],yz,ye,'local_y_m','YZ：X=1000–1020 m窄带','local_x_m')]:
 m=ax.pcolormesh(ue,ze,a,shading='flat',cmap='magma',vmin=0,vmax=max(xz.max(),yz.max()),rasterized=True)
 q=[r for r in day if (95<=float(r[band])<=115 if band=='local_y_m' else 1000<=float(r[band])<=1020)]
 for r in q: ax.scatter(float(r[uk]),float(r['z_m']),marker='o' if r['energy_band']=='2' else 'x',s=50,facecolors='none',edgecolors='cyan',linewidths=1.8)
 for L in layers:
  zz=float(L['bottom_z_m']); ax.axhline(zz,color='white',lw=.45,alpha=.65)
 ax.set_title(title,fontproperties=CN,fontsize=10); ax.set_xlabel(('X / m' if uk=='local_x_m' else 'Y / m'),fontproperties=EN,fontsize=9); ax.set_ylabel('Z / m',fontproperties=EN,fontsize=9); ax.tick_params(labelsize=8); [t.set_fontproperties(EN) for t in ax.get_xticklabels()+ax.get_yticklabels()]
cb=fig.colorbar(m,ax=axs,pad=.015,aspect=25); cb.set_label('期望次数 / 次',fontproperties=CN,fontsize=9); [t.set_fontproperties(EN) for t in cb.ax.get_yticklabels()]
fig.savefig(FIG/'P07_legacy_vertical_diagnostic_2023-06-09.png',dpi=300,facecolor='white'); fig.savefig(FIG/'P07_legacy_vertical_diagnostic_2023-06-09.pdf',facecolor='white'); plt.close(fig)
checks['P07']={'model':'论文第二版direct_xyz / A_original','definition':'XZ integrates Y=95..115 m overlap cells; YZ integrates X=1000..1020 m overlap cells','source_npz':str(OLDCASE),'source_sha256':sha(OLDCASE),'lambda_sum_full':float(lam.sum()),'xz_band_sum':float(xz.sum()),'yz_band_sum':float(yz.sum()),'layer_note':'170号孔水平层界参考，不是真实三维地层'}
(OUT/'numeric_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
print('rendered',len(list(FIG.glob('*.png'))),len(list(FIG.glob('*.pdf'))))