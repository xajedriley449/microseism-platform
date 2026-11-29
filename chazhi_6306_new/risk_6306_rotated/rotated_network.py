"""Same trainable six-view network; exclude outside-domain cells from loss and day pooling."""
import torch
from torch import nn
from network import SixViewNet,binary_entropy


class RotatedNet(SixViewNet):
    def __init__(self,cell_prevalence,day_prevalence,cell_area_m2):
        super().__init__(cell_prevalence,day_prevalence)
        a=torch.as_tensor(cell_area_m2,dtype=torch.float32)
        self.register_buffer('pool_area',a/a.sum())
        self.register_buffer('active_mask',a>0)

    def forward(self,x):
        xy=self.spatial['xy'](x['xy']);xz=self.spatial['xz'](x['xz']);yz=self.spatial['yz'](x['yz'])
        _,_,ny,nx=xy.shape
        fx=xz.mean(2).unsqueeze(2).expand(-1,-1,ny,-1);fy=yz.mean(2).unsqueeze(3).expand(-1,-1,-1,nx)
        common_z=torch.einsum('bczx,bczy->bcyx',xz,yz)/xz.shape[2]
        tx=self.temporal['tx'](x['tx']).unsqueeze(2).expand(-1,-1,ny,-1)
        ty=self.temporal['ty'](x['ty']).unsqueeze(3).expand(-1,-1,-1,nx)
        tz=self.temporal['tz'](x['tz']).mean(2)[:,:,None,None].expand(-1,-1,ny,nx)
        h=self.fusion(torch.cat([xy,fx,fy,common_z,tx,ty,tz],1))
        pooled=(h*self.pool_area[None,None]).sum((2,3))
        return self.cell_head(h),self.day_head(pooled).squeeze(1)


def masked_loss(cell,day,target,active,entropies):
    cl=nn.functional.binary_cross_entropy_with_logits(cell[:,0][:,active],target[:,0][:,active])
    dl=nn.functional.binary_cross_entropy_with_logits(day,target.flatten(1).any(1).float())
    return .5*(cl/entropies[0]+dl/entropies[1]),cl,dl
