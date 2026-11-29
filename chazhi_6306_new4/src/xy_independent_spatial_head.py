"""direct_xyz的隔离候选：XY空间头只读fxy，总量/条件高度保持原路径。"""
from __future__ import annotations
import torch
from torch.nn import functional as F
from run_fouryear_xyz_projection import StructuredXYZModel


class IndependentXYSpatialModel(StructuredXYZModel):
    """参数和初始化顺序不变；仅改变lxy的数据流。"""
    def spatial_from_fxy(self, fxy):
        v = self.valid[None, None]
        logits = F.conv2d(fxy.float(), self.spatial.weight.float(), self.spatial.bias.float())
        logits = (logits + self.log_area[None, None]).masked_fill(~v, -torch.inf)
        return F.log_softmax(logits.flatten(2), 2).reshape_as(fxy)

    def forward(self, xy, xz, yz, hist, base):
        fxy = self.xy(xy); fxz = self.xz(xz); fyz = self.yz(yz)
        b, _, Y, X = fxy.shape
        ax = torch.einsum("kz,bczx->bckx", self.agg.to(fxz.dtype), fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1)
        ay = torch.einsum("kz,bczy->bcky", self.agg.to(fyz.dtype), fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X)
        fused = (fxy + F.silu(self.fuse(torch.cat((fxy, ax, ay), 1)))) * self.valid[None,None]
        v = self.valid[None,None]
        mean = fused.sum((-2,-1)) / v.sum((-2,-1))
        maximum = fused.masked_fill(~v, -torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):
            delta = self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(), maximum.float(), hist.float()), 1))))
            mu = torch.exp(torch.log(base.float()) + delta)
            lxy = self.spatial_from_fxy(fxy)
            bx = F.conv2d(fxz.float(), self.height_x.weight.float(), self.height_x.bias.float())
            cy = F.conv2d(fyz.float(), self.height_y.weight.float(), self.height_y.bias.float())
            hz = bx[:,:,:,None,:] + cy[:,:,:,:,None] + self.log_thickness[None,None,:,None,None]
            lrz = F.log_softmax(hz, dim=2)
        return mu, lxy, lrz


def make_model(data, ze, agg, device):
    return IndependentXYSpatialModel(data.areas, data.areas.sum(0)>0, data.areas.sum(1)>0,
                                     torch.as_tensor(ze[1:]-ze[:-1]).numpy()>0,
                                     agg, ze[1:]-ze[:-1]).to(device)