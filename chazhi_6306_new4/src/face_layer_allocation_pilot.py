"""R80三层组概率再分配纯函数；不改变组内相对密度。"""
from __future__ import annotations
import numpy as np, torch
from torch import nn

GROUPS=(("L18","L19","L20"),("L08","L09","L10"))

class AllocationHead(nn.Module):
 def __init__(self,nin=223):
  super().__init__();self.net=nn.Sequential(nn.Linear(nin,16),nn.SiLU(),nn.Linear(16,6));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return 2*torch.tanh(self.net(x)).reshape(-1,2,3)

def z_group_fractions(z_edges,layers):
 """返回[3,Z]体积交叠比例；G3为互斥补集，含非等宽末格。"""
 z0,z1=np.asarray(z_edges[:-1],float),np.asarray(z_edges[1:],float);dz=z1-z0;out=np.zeros((3,len(dz)),float)
 for k,names in enumerate(GROUPS):
  for name in names:
   r=layers[name];out[k]+=np.maximum(0,np.minimum(z1,r[0])-np.maximum(z0,r[1]))/dz
 out[2]=1-out[:2].sum(0)
 if np.min(out)<-1e-12 or not np.allclose(out.sum(0),1,rtol=0,atol=1e-12):raise ValueError("层组不互斥或不穷尽")
 return np.clip(out,0,1)

def new_weights(w,residual):
 """softmax(log(w)+r)，零质量组保持严格为零；不加任意epsilon。"""
 w=torch.as_tensor(w);active=w>0
 if not torch.all(active.any(-1)):raise ValueError("全部组质量为零")
 logits=torch.where(active,torch.log(torch.where(active,w,torch.ones_like(w)))+residual,torch.full_like(w,-torch.inf))
 return torch.softmax(logits,-1)

def redistribute(q,frac,residual):
 """q[Z,Y,X]为R80条件体素概率；frac[3,Z]。"""
 q=torch.as_tensor(q);f=torch.as_tensor(frac,dtype=q.dtype,device=q.device)[:,:,None,None]
 w=(q[None]*f).sum((-3,-2,-1));wn=new_weights(w,residual)
 if torch.any((w<=0)&(wn>0)):raise ZeroDivisionError("零质量组不能获分配")
 safe=torch.where(w>0,w,torch.ones_like(w));scale=torch.where(w>0,wn/safe,torch.zeros_like(w));qn=(q[None]*f*scale[:,None,None,None]).sum(0)
 return qn,w,wn

def event_probability(base_q,event_frac,w,wn):
 f=torch.as_tensor(event_frac,dtype=base_q.dtype,device=base_q.device);safe=torch.where(w>0,w,torch.ones_like(w));scale=torch.where(w>0,wn/safe,torch.zeros_like(w));return base_q*(f*scale).sum(-1)
