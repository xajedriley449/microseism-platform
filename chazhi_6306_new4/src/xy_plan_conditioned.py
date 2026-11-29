"""目标日计划条件纯XY ConvGRU。"""
import torch
from torch import nn
from torch.nn import functional as F
class PlanXY(nn.Module):
 def __init__(self):
  super().__init__();self.stem=nn.Conv2d(4,8,3,padding=1);self.gates=nn.Conv2d(16,16,3,padding=1);self.candidate=nn.Conv2d(16,8,3,padding=1);self.dec1=nn.Conv2d(28,16,3,padding=1);self.out=nn.Conv2d(16,1,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
 def forward(self,x,cond,log_area):
  h=torch.zeros((len(x),8,*x.shape[-2:]),device=x.device,dtype=x.dtype)
  for t in range(9):
   f=F.silu(self.stem(x[:,t]));r,z=self.gates(torch.cat([f,h],1)).chunk(2,1);r,z=r.sigmoid(),z.sigmoid();n=torch.tanh(self.candidate(torch.cat([f,r*h],1)));h=(1-z)*h+z*n
  score=self.out(F.silu(self.dec1(torch.cat([h,cond],1)))).squeeze(1).float()+log_area
  return F.log_softmax(score.flatten(1),1).reshape_as(score)
def count_nll(logp,target):
 n=target.sum();return -(target.float()*logp).sum()/n.clamp_min(1),n
def parameter_count(m):return sum(p.numel() for p in m.parameters())