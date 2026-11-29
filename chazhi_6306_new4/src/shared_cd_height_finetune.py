"""共享C+D条件高度：可训练XZ/YZ Branch与单输出逐体素解码器。"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class SharedCDDecoder(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(12,16);self.fc2=nn.Linear(16,1);nn.init.zeros_(self.fc2.weight);nn.init.zeros_(self.fc2.bias)
 def forward(self,h):return self.fc2(F.silu(self.fc1(h))).squeeze(-1)

def event_logq(decoder,fxy,fxz,fyz,event_b,event_y,event_x,log_dz):
 """每事件真实XY柱的[Z,12]特征及共享高度logq。"""
 a=fxy[event_b,:,event_y,event_x][:,None,:].expand(-1,fxz.shape[2],-1)
 b=fxz[event_b,:,:,event_x].transpose(1,2)
 c=fyz[event_b,:,:,event_y].transpose(1,2)
 with torch.cuda.amp.autocast(enabled=False):return F.log_softmax(decoder(torch.cat((a,b,c),2).float())+log_dz.float()[None],dim=1)

def weighted_event_nll(logq,z,weight):
 return -(logq.gather(1,z[:,None]).squeeze(1)*weight).sum()/weight.sum()

def full_height_logq(decoder,fxy,fxz,fyz,log_dz,y0):
 """单个日期、单个Y行 -> [Z,X]。"""
 Z,X=fxz.shape[1:];a=fxy[:,y0,:].T[:,None,:].expand(-1,Z,-1);b=fxz.permute(2,1,0);c=fyz[:,:,y0].T[None].expand(X,-1,-1)
 with torch.cuda.amp.autocast(enabled=False):return F.log_softmax(decoder(torch.cat((a,b,c),2).float())+log_dz.float()[None],dim=1).T