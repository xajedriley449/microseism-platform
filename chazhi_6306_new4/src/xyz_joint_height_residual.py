"""冻结三平面特征上的有界XYZ联合条件高度残差。"""
from __future__ import annotations
import math,torch
from torch import nn
from torch.nn import functional as F
LOG4=math.log(4.)
class XYZJointHeightResidual(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(12,16);self.fc2=nn.Linear(16,2);nn.init.zeros_(self.fc2.weight);nn.init.zeros_(self.fc2.bias)
 def forward(self,h):return LOG4*torch.tanh(self.fc2(F.silu(self.fc1(h))))
def corrected_level_logq(head,h,base_logits):
 """h=[N,Z,12], base=[N,2,Z] -> [N,2,Z]."""
 with torch.cuda.amp.autocast(enabled=False):return F.log_softmax(base_logits.float()+head(h.float()).float().transpose(1,2),dim=2)
def cd_logprob(logq,local_weights,z_index):
 at_z=logq.gather(2,z_index[:,None,None].expand(-1,logq.shape[1],1)).squeeze(2)
 p=torch.sum(local_weights*torch.exp(at_z),dim=1);return torch.log(p.clamp_min(1e-30))