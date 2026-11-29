"""Causal 60-day height-memory features for the frozen count-head protocol."""
from __future__ import annotations
import math
import numpy as np

GROUPS=('H','HM','HMA','HMB')

def assign_intervals(z, intervals):
    z=np.asarray(z,float);out=np.full(z.shape,-1,int)
    for j,L in enumerate(intervals):
        hit=(z>=float(L['bottom_z_m'])-1e-10)&(z<=float(L['top_z_m'])+1e-10)
        out[(out<0)&hit]=j
    if np.any(out<0):raise ValueError('z outside interval coverage')
    return out

def causal_memory(daily_counts,thickness,tau=60.):
    """Return pre-update state strength M and smoothed allocation q."""
    x=np.asarray(daily_counts,float);th=np.asarray(thickness,float);prior=th/th.sum();state=np.zeros(x.shape[1]);M=[];Q=[];a=math.exp(-1/tau)
    for today in x:
        m=state.sum();M.append(m);Q.append(.99*(state/m if m>0 else prior)+.01*prior)
        state=a*state+(1-a)*today
    return np.asarray(M),np.asarray(Q)

def standardize_train(x,train_mask):
    x=np.asarray(x,np.float64);mean=x[train_mask].mean(0);std=x[train_mask].std(0);zero=std==0;std[zero]=1
    return ((x-mean)/std).astype(np.float32),mean,std,np.flatnonzero(zero)

def assemble(group,H,memory,qA,qB):
    """Use predeclared slots 0=M, 1:16=q; H remains exactly in slots 96:134."""
    X=np.zeros((len(H),134),np.float32);X[:,96:]=H
    if group!='H':X[:,0]=memory
    if group=='HMA':X[:,1:16]=qA
    if group=='HMB':X[:,1:16]=qB
    return X