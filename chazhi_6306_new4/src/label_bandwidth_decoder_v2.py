"""可切换直接计数头与空间上下文的XYZ解码器；模块本身不训练。"""
from __future__ import annotations
import math,torch
from torch import nn
from torch.nn import functional as F
from run_fouryear_xyz_projection import StructuredXYZModel

def _coord(a):
 a=torch.as_tensor(a,dtype=torch.float32);lo,hi=a.min(),a.max()
 return torch.zeros_like(a) if hi==lo else 2*(a-lo)/(hi-lo)-1

class LabelBandwidthDecoderV2(StructuredXYZModel):
 def __init__(self,area,xvalid,yvalid,zvalid,agg,zthick,xcent,ycent,zcent,train_level_means,count_mode="direct",spatial_context="on",seed=42):
  super().__init__(area,xvalid,yvalid,zvalid,agg,zthick)
  if count_mode not in ("legacy","direct") or spatial_context not in ("off","on"):raise ValueError("invalid decoder switch")
  self.count_mode=count_mode;self.spatial_context=spatial_context;self.direct_count=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,4));self.context=nn.Sequential(nn.Linear(46,16),nn.SiLU());self.xy_res=nn.Sequential(nn.Conv2d(22,16,1),nn.SiLU(),nn.Conv2d(16,4,1));self.xz_res=nn.Sequential(nn.Conv2d(22,16,1),nn.SiLU(),nn.Conv2d(16,4,1));self.yz_res=nn.Sequential(nn.Conv2d(22,16,1),nn.SiLU(),nn.Conv2d(16,4,1))
  nn.init.zeros_(self.direct_count[-1].weight);m=torch.as_tensor(train_level_means,dtype=torch.float32).clamp_min(1e-8);self.direct_count[-1].bias.data.copy_(torch.log(torch.expm1(m)))
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed)
   for q in (self.xy_res,self.xz_res,self.yz_res):nn.init.normal_(q[-1].weight,0,.01);nn.init.zeros_(q[-1].bias)
  x,y,z=_coord(xcent),_coord(ycent),_coord(zcent);Y,X,Z=len(y),len(x),len(z)
  self.register_buffer("coord_xy",torch.stack(torch.meshgrid(y,x,indexing="ij")[::-1]),persistent=False);self.register_buffer("coord_xz",torch.stack(torch.meshgrid(z,x,indexing="ij")[::-1]),persistent=False);self.register_buffer("coord_yz",torch.stack(torch.meshgrid(z,y,indexing="ij")[::-1]),persistent=False)
  self.train_level_means=[float(v) for v in train_level_means]
 def _features(self,xy,xz,yz):
  fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);b,_,Y,X=fxy.shape;ax=torch.einsum("kz,bczx->bckx",self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum("kz,bczy->bcky",self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None];return f,fxz,fyz
 @staticmethod
 def _pool(f,valid=None):
  if valid is None:return torch.cat((f.mean((-2,-1)),f.amax((-2,-1))),1)
  v=valid[None,None];return torch.cat((f.sum((-2,-1))/v.sum(),f.masked_fill(~v,-torch.inf).amax((-2,-1))),1)
 def forward(self,xy,xz,yz,hist,base,mining):
  f,fxz,fyz=self._features(xy,xz,yz);b,_,Y,X=f.shape;v=self.valid[None,None];pooled=self._pool(f,self.valid)
  if self.count_mode=="legacy":delta=self.total_out(F.silu(self.total_hidden(torch.cat((pooled,hist.float()),1))));mu=torch.exp(torch.log(base.float())+delta)
  else:eta=self.direct_count(torch.cat((pooled,hist.float(),torch.log(base.float().clamp_min(1e-8))),1));mu=F.softplus(eta)+1e-8
  xylog=F.conv2d(f.float(),self.spatial.weight.float(),self.spatial.bias.float());bx=F.conv2d(fxz.float(),self.height_x.weight.float(),self.height_x.bias.float());cy=F.conv2d(fyz.float(),self.height_y.weight.float(),self.height_y.bias.float())
  if self.spatial_context=="on":
   mining=mining.float();mine=torch.cat((mining[:,:5]*mining[:,5:],mining[:,5:]),1);g=self.context(torch.cat((self._pool(f,self.valid),self._pool(fxz),self._pool(fyz),hist.float(),mine),1))
   def add(local,coord,head):return head(torch.cat((local.float(),coord[None].expand(len(local),-1,-1,-1),g[:,:,None,None].expand(-1,-1,local.shape[-2],local.shape[-1])),1))
   xylog=xylog+add(f,self.coord_xy,self.xy_res);bx=bx+add(fxz,self.coord_xz,self.xz_res);cy=cy+add(fyz,self.coord_yz,self.yz_res)
  lxy=F.log_softmax((xylog+self.log_area[None,None]).masked_fill(~v,-torch.inf).flatten(2),2).reshape(b,4,Y,X);hz=bx[:,:,:,None,:]+cy[:,:,:,:,None]+self.log_thickness[None,None,:,None,None];lrz=F.log_softmax(hz,dim=2);return mu,lxy,lrz

 def load_legacy_state(self,state):
  own=self.state_dict();extra={k for k in own if k.startswith(("direct_count.","context.","xy_res.","xz_res.","yz_res."))};unexpected=set(state)-set(own);missing=(set(own)-set(state))-extra
  if unexpected or missing:raise RuntimeError(f"legacy state mismatch missing={sorted(missing)} unexpected={sorted(unexpected)}")
  return self.load_state_dict(state,strict=False)

def parameter_counts(model):
 total=sum(p.numel() for p in model.parameters());disabled=(sum(p.numel() for p in model.direct_count.parameters()) if model.count_mode=="legacy" else sum(p.numel() for p in (model.total_hidden.parameters()))+sum(p.numel() for p in model.total_out.parameters()))+(sum(p.numel() for q in (model.context,model.xy_res,model.xz_res,model.yz_res) for p in q.parameters()) if model.spatial_context=="off" else 0);return {"total":total,"active":total-disabled}