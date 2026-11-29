"""冻结高度头的局部C+D混合、参照分布和融合损伤诊断。"""
from __future__ import annotations
import numpy as np

def normalize(p):
 p=np.asarray(p,float);s=p.sum();return p/s if s>0 else np.full(len(p),1/len(p))
def local_cd_mix(mu,pxy,z_by_level,y,x):
 w=np.asarray([mu[g+2]*pxy[g,y,x] for g in range(2)],float)
 if w.sum()==0:w[:]=1
 return normalize(w[0]*normalize(z_by_level[0])+w[1]*normalize(z_by_level[1])),w/w.sum()
def volume_uniform(dz):return normalize(dz)
def train_prior(counts,dz,background=.01):
 q=normalize(counts) if np.sum(counts)>0 else volume_uniform(dz);return normalize((1-background)*q+background*volume_uniform(dz))
def density_peak_distance(prob,edges,true_z,tol=1e-12):
 p=normalize(prob);d=p/np.diff(edges);m=d.max();ids=np.flatnonzero(np.isclose(d,m,rtol=tol,atol=tol));centers=(edges[:-1]+edges[1:])/2
 return {'peak_nonidentifiable':len(ids)>1,'peak_count':len(ids),'signed_error':float(centers[ids[np.argmin(abs(centers[ids]-true_z))]]-true_z),'absolute_error':float(np.min(abs(centers[ids]-true_z)))}
def interval_mass(prob,edges,z,r):
 overlap=np.maximum(0,np.minimum(edges[1:],z+r)-np.maximum(edges[:-1],z-r));return float(np.sum(normalize(prob)*overlap/np.diff(edges)))