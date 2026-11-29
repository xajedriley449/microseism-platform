"""P框架纯XY的逐格与固定八热点解码器。"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CommonEncoder(nn.Module):
 def __init__(self):
  super().__init__();self.stem=nn.Conv2d(2,8,3,padding=1);self.gates=nn.Conv2d(16,16,3,padding=1);self.candidate=nn.Conv2d(16,8,3,padding=1);self.fusion=nn.Conv2d(28,16,3,padding=1)
 def forward(self,x,cond):
  h=torch.zeros((len(x),8,*x.shape[-2:]),device=x.device,dtype=x.dtype)
  for t in range(9):
   f=F.silu(self.stem(x[:,t]));r,z=self.gates(torch.cat([f,h],1)).chunk(2,1);r,z=r.sigmoid(),z.sigmoid();n=torch.tanh(self.candidate(torch.cat([f,r*h],1)));h=(1-z)*h+z*n
  return F.silu(self.fusion(torch.cat([h,cond],1)))

class GridXY(nn.Module):
 def __init__(self,common=None):
  super().__init__();self.common=common or CommonEncoder();self.head=nn.Conv2d(16,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x,cond,log_area):
  s=self.head(self.common(x,cond)).squeeze(1).float()+log_area
  return F.log_softmax(s.flatten(1),1).reshape_as(s)

def _logit(x): return math.log(x/(1-x))
class HotspotXY(nn.Module):
 K=8
 def __init__(self,x_centers,y_centers,common=None):
  super().__init__();self.common=common or CommonEncoder();self.pool=nn.AdaptiveAvgPool2d((4,8));self.head=nn.Linear(16*4*8,49)
  nn.init.normal_(self.head.weight,0,.001);nn.init.zeros_(self.head.bias)
  b=[]
  for yy in (.25,.75):
   for xx in (.125,.375,.625,.875):b += [_logit(xx),_logit(yy),_logit((60-5)/195),_logit((40-5)/195),0.,0.]
  with torch.no_grad():self.head.bias[1:]=torch.tensor(b)
  self.register_buffer('xc',torch.as_tensor(x_centers,dtype=torch.float32));self.register_buffer('yc',torch.as_tensor(y_centers,dtype=torch.float32))
 def parameters_decoded(self,x,cond):
  q=self.head(self.pool(self.common(x,cond)).flatten(1)).float();a=q[:,1:].reshape(-1,8,6);w=torch.cat([q[:,:1],a[:,:,5]],1).softmax(1)
  xmin,xmax=self.xc[0],self.xc[-1];ymin,ymax=self.yc[0],self.yc[-1]
  cx=xmin+(xmax-xmin)*a[:,:,0].sigmoid();cy=ymin+(ymax-ymin)*a[:,:,1].sigmoid();s1=5+195*a[:,:,2].sigmoid();s2=5+195*a[:,:,3].sigmoid();th=math.pi/2*a[:,:,4].tanh()
  return w,cx,cy,s1,s2,th,a[:,:,5]
 def forward(self,x,cond,log_area):
  w,cx,cy,s1,s2,th,_=self.parameters_decoded(x,cond);Y,X=torch.meshgrid(self.yc,self.xc,indexing='ij');X=X[None,None];Y=Y[None,None];dx=X-cx[:,:,None,None];dy=Y-cy[:,:,None,None];ct=th.cos()[:,:,None,None];st=th.sin()[:,:,None,None];u=ct*dx+st*dy;v=-st*dx+ct*dy
  lg=-.5*((u/s1[:,:,None,None])**2+(v/s2[:,:,None,None])**2)-torch.log(2*torch.pi*s1*s2)[:,:,None,None]+log_area
  lg=lg-lg.flatten(2).logsumexp(2)[:,:,None,None];bg=log_area-log_area.flatten().logsumexp(0);pi0=.01+.99*w[:,0];pik=.99*w[:,1:]
  parts=[pi0.log()[:,None,None]+bg]
  parts.extend([(pik[:,k].log()[:,None,None]+lg[:,k]) for k in range(8)])
  return torch.stack(parts,1).logsumexp(1)

def count_nll(logp,target):
 n=target.sum();return -(target.float()*logp).sum()/n.clamp_min(1),n
def parameter_count(m):return sum(p.numel() for p in m.parameters())