"""等参数单尺度/多尺度三平面局部分支；轴与输入协议沿用既有实际实现。"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from face_local_decoder_fusion_pilot import *  # 复用几何、历史、融合纯函数

def masked_pool(x, mask):
    """2x2 stride2有效格平均；奇数边自动ceil，空块清零。"""
    num=F.avg_pool2d(x*mask[:,None],2,2,ceil_mode=True,count_include_pad=False)
    den=F.avg_pool2d(mask[:,None],2,2,ceil_mode=True,count_include_pad=False)
    out=num/den.clamp_min(1e-12)
    m=(den>0).to(x.dtype)
    return out*m,m[:,0]

class EqualParameterPlane(nn.Module):
    def __init__(self, multiscale=False, channels=29):
        super().__init__();self.multiscale=bool(multiscale)
        def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())
        self.e0=block(channels,8);self.e1=block(8,16);self.e2=block(16,32)
        self.d1=block(48,16);self.d0=block(24,8)
    def scale(self,x,m):return masked_pool(x,m) if self.multiscale else (x,m)
    def forward(self,history,mask):
        b,t,g,h,w=history.shape;x=torch.cat((history.reshape(b,t*g,h,w).float(),mask[:,None].float()),1)
        s0=self.e0(x)*mask[:,None];x,m1=self.scale(s0,mask);s1=self.e1(x)*m1[:,None]
        x,m2=self.scale(s1,m1);x=self.e2(x)*m2[:,None]
        x=F.interpolate(x,size=s1.shape[-2:],mode='bilinear',align_corners=False) if x.shape[-2:]!=s1.shape[-2:] else x
        x=self.d1(torch.cat((x,s1),1))*m1[:,None]
        x=F.interpolate(x,size=s0.shape[-2:],mode='bilinear',align_corners=False) if x.shape[-2:]!=s0.shape[-2:] else x
        return self.d0(torch.cat((x,s0),1))*mask[:,None]

class LocalUNetDecoder(nn.Module):
    def __init__(self,multiscale=False):
        super().__init__();self.multiscale=bool(multiscale)
        self.xy=EqualParameterPlane(multiscale);self.xz=EqualParameterPlane(multiscale);self.yz=EqualParameterPlane(multiscale)
        self.decoder=nn.Sequential(nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
    @property
    def parameter_count(self):return sum(p.numel() for p in self.parameters())
    def encode(self,xy,xz,yz,mxy,mxz,myz):return self.xy(xy,mxy),self.xz(xz,mxz),self.yz(yz,myz)
    def residual(self,enc,coords,logqa,masks,z_chunk=15):
        fxy,fxz,fyz=enc;mxy,mxz,myz=masks;b,_,z,w=fxz.shape;h=fxy.shape[-2];out=[]
        for z0 in range(0,z,z_chunk):
            z1=min(z,z0+z_chunk);zz=z1-z0
            a=fxy[:,:,None].expand(-1,-1,zz,-1,-1);bx=fxz[:,:,z0:z1,None,:].expand(-1,-1,-1,h,-1);cy=fyz[:,:,z0:z1,:,None].expand(-1,-1,-1,-1,w)
            mm=torch.stack((mxy[:,None].expand(-1,zz,-1,-1),mxz[:,z0:z1,None,:].expand(-1,-1,h,-1),myz[:,z0:z1,:,None].expand(-1,-1,-1,w)),-1)
            bg=torch.nan_to_num(logqa[:,:,z0:z1],neginf=0.,posinf=0.)
            q=torch.cat((a,bx,cy,coords[:,:,z0:z1],bg,mm.permute(0,4,1,2,3)),1)
            out.append(self.decoder(q.permute(0,2,3,4,1).float()).permute(0,4,1,2,3))
        return torch.cat(out,2)
    def forward(self,xy,xz,yz,mxy,mxz,myz,coords,logqa,z_chunk=15):
        r=self.residual(self.encode(xy,xz,yz,mxy,mxz,myz),coords,logqa,(mxy,mxz,myz),z_chunk)
        score=(logqa.float()+r).masked_fill(~(mxy[:,None,None]>0),-torch.inf)
        return score-torch.logsumexp(score.flatten(2),2)[:,:,None,None,None],r

def make_pair(initial=None):
    s=LocalUNetDecoder(False);m=LocalUNetDecoder(True)
    if initial is None:initial={k:v.detach().clone() for k,v in s.state_dict().items()}
    s.load_state_dict(initial);m.load_state_dict(initial)
    return s,m,initial