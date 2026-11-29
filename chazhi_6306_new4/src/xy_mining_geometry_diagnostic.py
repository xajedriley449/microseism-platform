"""采动代理几何的纯CPU距离与固定分箱函数。"""
from __future__ import annotations
import numpy as np

DX_EDGES=np.array([-np.inf,-200,-100,-50,-20,0,20,50,100,200,np.inf])
DIST_EDGES=np.array([0,20,50,100,200,np.inf])

def proxy_distances(x,y,u,vmin,vmax):
    x=np.asarray(x,float);y=np.asarray(y,float);dx=x-u
    side=np.maximum(np.maximum(vmin-y,0),y-vmax)
    return dx,np.abs(dx),np.hypot(dx,side),side>0

def bins(values,edges):
    return np.searchsorted(edges,np.asarray(values),side='right')-1

def labels(edges):
    def f(v):return '-inf' if np.isneginf(v) else 'inf' if np.isposinf(v) else f'{v:g}'
    return [f'[{f(a)},{f(b)})' for a,b in zip(edges[:-1],edges[1:])]

def weighted_mass(field,which,n):
    return np.bincount(np.asarray(which).ravel(),weights=np.asarray(field).ravel(),minlength=n)[:n]