"""冻结全Z候选的峰、质量与旁路干预诊断。"""
import numpy as np
def fixed_density_peak(q,edges,rtol=1e-7,atol=1e-12):
 d=np.asarray(q)/np.diff(edges);mx=d.max();ix=np.flatnonzero(np.isclose(d,mx,rtol=rtol,atol=atol));k=int(ix[0]);cent=(edges[:-1]+edges[1:])/2
 return k,float(cent[k]),len(ix),ix
def interval_mass(q,edges,z,r):
 q=np.asarray(q,float);lo=np.maximum(edges[:-1],z-r);hi=np.minimum(edges[1:],z+r);return float(np.sum(q*np.maximum(hi-lo,0)/np.diff(edges)))
def group(lerr,gerr):
 return 'G新增严重错高' if lerr<=50<gerr else ('G救回' if gerr<=50<lerr else ('均严重错高' if lerr>50 and gerr>50 else '均不严重'))