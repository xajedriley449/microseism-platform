"""Deterministic tiny dataset: numerical/integration validation only, never thesis evidence."""
import numpy as np
import pandas as pd
from .data import Stage, LOWER


def make_stage(name='SYN',seed=9):
    rng=np.random.default_rng(seed);n=58;nz,ny,nx=3,3,4
    dates=pd.date_range('2021-01-01',periods=n).strftime('%Y-%m-%d').to_numpy()
    area=np.ones((ny,nx))*100.;area[0,0]=0;area[1,0]=30
    volume=np.broadcast_to(area*10,(nz,ny,nx)).copy();events=[]
    for d in range(n):
        for j in range(3):
            if j==2 and d%5:continue
            z=int(rng.integers(nz));y=int(rng.integers(ny));x=int(rng.integers(1,nx))
            energy=LOWER[j]*(1+rng.uniform(.1,3))
            events.append(dict(event_id=f'{name}_{d}_{j}',date=dates[d],day_index=d,band=j,
                x_index=x,y_index=y,z_index=z,x=x*10+5,y=y*10+5,z=z*10+5,energy_J=energy))
    e=pd.DataFrame(events)
    views={'xy':np.zeros((n,3,ny,nx),np.float32),'xz':np.zeros((n,3,nz,nx),np.float32),
           'yz':np.zeros((n,3,nz,ny),np.float32),'aux':np.zeros((n,7,ny,nx),np.float32)}
    for r in e.itertuples():
        for key,a,b in [('xy',r.y_index,r.x_index),('xz',r.z_index,r.x_index),('yz',r.z_index,r.y_index)]:
            views[key][r.day_index,0,a,b]+=1
            views[key][r.day_index,2 if r.band==2 else 1,a,b]+=np.log1p(r.energy_J)/10
    views['aux'][:,2]=1;views['aux'][:,3]=1;views['aux'][:,6]=1
    return Stage(name,dates,views,e,np.arange(10,32),np.arange(42,58),np.arange(10,n,2),
        volume,area,np.arange(nx+1)*10,np.arange(ny+1)*10,np.arange(nz+1)*10,
        {'synthetic':True,'warning':'NOT REAL MINE DATA'})
