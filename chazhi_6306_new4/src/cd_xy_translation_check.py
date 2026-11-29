"""固定面积预算与滞后工作面平移参照的只读原语。"""
import numpy as np
def fixed_budget(prob,fraction,tol=1e-12):
 p=np.asarray(prob,float);n=p.size;k=int(np.floor(fraction*n));density=p.ravel()/25.;idx=np.arange(n);order=np.lexsort((idx,-density));sel=np.zeros(n,bool);sel[order[:k]]=1
 if k:
  cut=density[order[k-1]];higher=density>cut;tied=np.isclose(density,cut,rtol=tol,atol=tol);lo=higher.reshape(p.shape);hi=(higher|tied).reshape(p.shape)
 else:lo=hi=sel.reshape(p.shape)
 return sel.reshape(p.shape),lo,hi,cut
def shift_x_linear(kernel,shift_cells):
 a=np.asarray(kernel,float);out=np.zeros_like(a);n=a.shape[1];base=int(np.floor(shift_cells));f=shift_cells-base
 for x in range(n):
  for dx,w in ((base,1-f),(base+1,f)):
   j=x+dx
   if 0<=j<n:out[:,j]+=a[:,x]*w
 return out
def shifted_probability(day_kernels,shifts,area_fraction):
 M=sum(float(k.sum()) for k in day_kernels)
 if M<=0:return np.asarray(area_fraction,float).copy(),0.
 q=sum((shift_x_linear(k,s) for k,s in zip(day_kernels,shifts)),np.zeros_like(day_kernels[0],float));mi=float(q.sum());lost=max(0.,M-mi);p=.99*(q/M+(lost/M)*area_fraction)+.01*area_fraction
 return p,lost/M