"""只重绘既定12张静态图；不跑全期诊断、不训练。"""
from __future__ import annotations
import csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from xy_local_gated_spatial_head import make_model
from cd_location_history_diagnostic import history_indices
from run_cd_location_history_diagnostic import DATES,V2,OUT,FIG,hist_xy,load_candidate,write

def main():
 data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');cache=TrueProjectionCache(data,xz,yz,w,dev)
 model=load_candidate(V2,make_model,data,ze,agg,dev);pred=xp.neural_predictor(model,cache,xp.build_sparse_xyz(data,ze),dev)
 roi={r['date']:eval(r['roi']) for r in csv.DictReader((ROOT/'results/xy_cross_stripe_fix_v2/frozen_dates_and_roi.csv').open(encoding='utf-8-sig'))};idx=[]
 for day in DATES:
  i=int(np.where(data.days==day)[0][0]);ids,_=history_indices(i);he=[e for j in ids for e in data.events[j]];mu,p=pred(i)
  for lev,g in (('C',2),('D',3)):
   hp,_=hist_xy(data,i,(g,));vf=p[g].sum(0);fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
   for col,(title,f) in enumerate((('Historical same-level 80 m reference',hp),('Frozen v2 model',vf))):
    for row,sl in enumerate((None,roi[day])):
     a=ax[row,col];im=a.imshow(f if sl is None else f[sl[0]:sl[1],sl[2]:sl[3]],origin='lower',cmap='magma',interpolation='nearest');a.set_title(title+(' | full domain' if sl is None else ' | frozen R80'));fig.colorbar(im,ax=a);x0=0 if sl is None else sl[2];y0=0 if sl is None else sl[0]
     for e in he:
      if e[0] in (0,1):a.scatter(e[3]-x0,e[2]-y0,s=8,c='0.7',marker='.')
      elif e[0] in (2,3):a.scatter(e[3]-x0,e[2]-y0,s=18,facecolors='none',edgecolors='cyan',marker='o' if e[0]==2 else 's')
     for e in data.events[i]:
      if e[0]==g:a.scatter(e[3]-x0,e[2]-y0,s=50,c='lime',marker='x')
   fn=f'{day}_{lev}_history_vs_v2.png';fig.suptitle(f'{day} {lev}: history D-9:D-1; target events = green x');fig.savefig(FIG/fn,dpi=170);plt.close(fig);idx.append({'date':day,'level':lev,'file':'figures/'+fn,'selection':'six dates frozen before this diagnostic'})
 write(OUT/'figure_index.csv',idx)
if __name__=='__main__':main()