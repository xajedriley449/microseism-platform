from __future__ import annotations
import numpy as np, torch
from torch import nn

def poisson(mu,y):
 mu=np.maximum(np.asarray(mu,float),1e-9); y=np.asarray(y,float)
 return mu-y*np.log(mu)+np.vectorize(np.math.lgamma)(y+1)
def metrics(mu,y):
 a=poisson(mu,y); e=np.asarray(mu)-y
 return dict(nll=float(a.mean()),mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),mean_mu=float(np.mean(mu)),mean_truth=float(np.mean(y)))
def causal_features(y,H,memory):
 y=np.asarray(y,float); out=[]
 for i in range(len(y)):
  q=[]
  for w in (1,3,9,30,60): q += [y[max(0,i-w):i].sum()/w]
  prev=np.where(y[:i]>0)[0]; q += [min(60,i-prev[-1]) if len(prev) else 60, float(y[max(0,i-9):i].sum()==0)]
  out.append(q)
 x=np.c_[H,np.asarray(memory).reshape(-1),np.asarray(out)]
 return x.astype('f4')
class Residual(nn.Module):
 def __init__(self,d): super().__init__();self.h=nn.Sequential(nn.Linear(d,32),nn.SiLU());self.o=nn.Linear(32,1);nn.init.zeros_(self.o.weight);nn.init.zeros_(self.o.bias)
 def forward(self,x,base): return base*torch.exp(np.log(4.)*torch.tanh(self.o(self.h(x)).squeeze(1)))
class Split(nn.Module):
 def __init__(self,d,q0,m0):
  super().__init__();self.h=nn.Sequential(nn.Linear(d,32),nn.SiLU());self.q=nn.Linear(32,1);self.m=nn.Linear(32,1);nn.init.zeros_(self.q.weight);nn.init.zeros_(self.m.weight);self.q.bias.data.fill_(float(np.log(q0/(1-q0))));self.m.bias.data.fill_(float(np.log(np.expm1(max(m0-1,1e-4)))))
 def forward(self,x):
  h=self.h(x);q=torch.sigmoid(self.q(h).squeeze(1));m=1+torch.nn.functional.softplus(self.m(h).squeeze(1));return q*m,q,m
def choose_epoch(hist,base):
 feasible=[r for r in hist if r['nll']<=base['nll'] and r['mae']<=base['mae']*1.02 and r['rmse']<=base['rmse']*1.02]
 if feasible:return min(feasible,key=lambda r:(r['nll'],r['mae'],r['rmse'],r['epoch']))
 return min(hist,key=lambda r:(max(r[k]/base[k]-1 for k in ('nll','mae','rmse')),r['nll'],r['epoch']))