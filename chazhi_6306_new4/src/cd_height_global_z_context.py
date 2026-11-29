"""共享全Z轴混合器与显式解冻factory辅助。"""
from __future__ import annotations
import copy,torch
from torch import nn
from shared_cd_height_finetune import SharedCDDecoder
class ZMixer(nn.Module):
 def __init__(self,z=75,h=16):
  super().__init__();self.w1=nn.Linear(z,h);self.w2=nn.Linear(h,z);nn.init.zeros_(self.w2.weight);nn.init.zeros_(self.w2.bias)
 def forward(self,f):
  # [B,C,Z,H] -> each channel/horizontal column receives the whole Z vector.
  v=f.permute(0,3,1,2);return f+self.w2(torch.nn.functional.silu(self.w1(v))).permute(0,2,3,1)
def make_trainable(parent,initial,global_z=False):
 xz=copy.deepcopy(parent.xz).train().requires_grad_(True);yz=copy.deepcopy(parent.yz).train().requires_grad_(True);de=SharedCDDecoder().to(next(parent.parameters()).device).train().requires_grad_(True);xz.load_state_dict(initial['xz']);yz.load_state_dict(initial['yz']);de.load_state_dict(initial['decoder']);mix=ZMixer().to(next(parent.parameters()).device).train().requires_grad_(True) if global_z else None
 assert not any(id(p) in {id(q) for q in parent.parameters()} for m in (xz,yz,de) for p in m.parameters())
 return xz,yz,de,mix
def apply_mix(mix,fx,fy):return (fx,fy) if mix is None else (mix(fx),mix(fy))