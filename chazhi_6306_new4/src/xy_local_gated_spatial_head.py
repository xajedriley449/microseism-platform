"""direct_xyz的v2隔离候选：局部门控XZ/YZ广播后，仅服务XY空间头。"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from run_fouryear_xyz_projection import StructuredXYZModel


class LocalGatedXYModel(StructuredXYZModel):
    def __init__(self, area, xvalid, yvalid, zvalid, agg, zthick):
        super().__init__(area,xvalid,yvalid,zvalid,agg,zthick)
        self.gate_x=nn.Conv2d(4,16,3,padding=1)
        self.gate_y=nn.Conv2d(4,16,3,padding=1)
        self.local1=nn.Conv2d(36,8,3,padding=1)
        self.local2=nn.Conv2d(8,4,3,padding=1)
        nn.init.zeros_(self.gate_x.weight);nn.init.zeros_(self.gate_x.bias)
        nn.init.zeros_(self.gate_y.weight);nn.init.zeros_(self.gate_y.bias)
        nn.init.zeros_(self.local2.weight);nn.init.zeros_(self.local2.bias)

    def spatial_features(self,fxy,ax,ay):
        gx=torch.sigmoid(self.gate_x(fxy.float()))
        gy=torch.sigmoid(self.gate_y(fxy.float()))
        u=torch.cat((fxy.float(),gx*ax.float(),gy*ay.float()),1)
        r=self.local2(F.silu(self.local1(u)))
        return (fxy.float()+r)*self.valid[None,None],gx,gy,r

    def forward(self,xy,xz,yz,hist,base):
        fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);b,_,Y,X=fxy.shape
        ax=torch.einsum('kz,bczx->bckx',self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
        ay=torch.einsum('kz,bczy->bcky',self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
        # 原融合只供总量头；局部门控融合只供XY空间头。
        f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None]
        fs,_,_,_=self.spatial_features(fxy,ax,ay);v=self.valid[None,None]
        mean=f.sum((-2,-1))/v.sum((-2,-1));maximum=f.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):
            delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))))
            mu=torch.exp(torch.log(base.float())+delta)
            logits=F.conv2d(fs,self.spatial.weight.float(),self.spatial.bias.float())+self.log_area[None,None]
            lxy=F.log_softmax(logits.masked_fill(~v,-torch.inf).flatten(2),2).reshape(b,4,Y,X)
            bx=F.conv2d(fxz.float(),self.height_x.weight.float(),self.height_x.bias.float())
            cy=F.conv2d(fyz.float(),self.height_y.weight.float(),self.height_y.bias.float())
            lrz=F.log_softmax(bx[:,:,:,None,:]+cy[:,:,:,:,None]+self.log_thickness[None,None,:,None,None],dim=2)
        return mu,lxy,lrz


def make_model(data,ze,agg,device):
    return LocalGatedXYModel(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,
                             torch.as_tensor(ze[1:]-ze[:-1]).numpy()>0,agg,ze[1:]-ze[:-1]).to(device)