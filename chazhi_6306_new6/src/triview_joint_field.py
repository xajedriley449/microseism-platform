"""无高斯三视图共同三维条件场的纯模型、损失与几何组件。"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


ARMS = ("Sxy", "Sxz", "Syz", "D", "T", "Txyz")
ACTIVE = {
    "Sxy": (True, False, False), "Sxz": (False, True, False),
    "Syz": (False, False, True), "D": (True, True, False),
    "T": (True, True, True), "Txyz": (True, True, True),
}


@dataclass(frozen=True)
class GridGeometry:
    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray

    @property
    def dx(self): return np.diff(self.x_edges).astype(np.float32)
    @property
    def dy(self): return np.diff(self.y_edges).astype(np.float32)
    @property
    def dz(self): return np.diff(self.z_edges).astype(np.float32)
    @property
    def shape(self): return (len(self.dz), len(self.dy), len(self.dx))
    @property
    def volume(self): return self.dz[:, None, None] * self.dy[None, :, None] * self.dx[None, None, :]


class JointFieldDecoder(nn.Module):
    """三个对应平面各16->8；共享逐体素MLP 43->32->16->1。"""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm = arm
        self.projections = nn.ModuleList([nn.Conv2d(16, 8, 1) for _ in range(3)])
        self.mlp = nn.Sequential(nn.Linear(43, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    @property
    def active(self): return ACTIVE[self.arm]

    def project(self, features):
        out = []
        for enabled, module, value in zip(self.active, self.projections, features):
            if enabled:
                if value is None: raise ValueError("active view missing")
                out.append(module(value))
            else:
                out.append(None)
        return tuple(out)

    def score_chunk(self, projected, geology_z, xyz, z0, z1):
        """返回[B,z,y,x]；禁用平面的8维槽严格为零且不访问输入。"""
        pxy, pxz, pyz = projected
        ref = next(q for q in projected if q is not None)
        b, _, ny, nx = (ref.shape if ref is pxy else (ref.shape[0], ref.shape[1], xyz.shape[1], xyz.shape[2]))
        nz = z1-z0
        zero = lambda: ref.new_zeros((b, nz, ny, nx, 8))
        a = pxy.permute(0, 2, 3, 1)[:, None].expand(-1, nz, -1, -1, -1) if pxy is not None else zero()
        c = pxz[:, :, z0:z1].permute(0, 2, 3, 1)[:, :, None].expand(-1, -1, ny, -1, -1) if pxz is not None else zero()
        d = pyz[:, :, z0:z1].permute(0, 2, 3, 1)[:, :, :, None].expand(-1, -1, -1, nx, -1) if pyz is not None else zero()
        g = geology_z[:, z0:z1].T[None, :, None, None].expand(b, -1, ny, nx, -1).to(ref)
        coord = xyz[z0:z1][None].expand(b, -1, -1, -1, -1).to(ref)
        return self.mlp(torch.cat((a, c, d, g, coord), -1)).squeeze(-1).float()

    def scores(self, features, geology_z, xyz, chunk=5, use_checkpoint=True):
        projected = self.project(features); nz = xyz.shape[0]; parts = []
        tensors = tuple(q for q in projected if q is not None)
        pattern = tuple(q is not None for q in projected)
        for z0 in range(0, nz, chunk):
            z1 = min(nz, z0+chunk)
            def part(*args, _z0=z0, _z1=z1, _pattern=pattern):
                it=iter(args); p=tuple(next(it) if on else None for on in _pattern)
                return self.score_chunk(p, geology_z, xyz, _z0, _z1)
            parts.append(checkpoint(part, *tensors, use_reentrant=False) if use_checkpoint and self.training else part(*tensors))
        return torch.cat(parts, 1)

    def log_mass(self, features, geology_z, xyz, log_volume, chunk=5, use_checkpoint=True):
        raw = self.scores(features, geology_z, xyz, chunk, use_checkpoint)
        mass = raw + log_volume[None].to(raw)
        return mass - torch.logsumexp(mass.flatten(1), 1)[:, None, None, None]

    def nominal_parameters(self): return sum(p.numel() for p in self.parameters())
    def active_parameters(self):
        modules = [self.mlp] + [m for on, m in zip(self.active, self.projections) if on]
        return sum(p.numel() for m in modules for p in m.parameters())


def normalized_coordinates(geometry: GridGeometry):
    def axis(edges):
        c=(edges[:-1]+edges[1:])/2
        return (2*(c-edges[0])/(edges[-1]-edges[0])-1).astype(np.float32)
    x,y,z=map(axis,(geometry.x_edges,geometry.y_edges,geometry.z_edges))
    zz,yy,xx=np.meshgrid(z,y,x,indexing="ij")
    return np.stack((xx,yy,zz),-1).astype(np.float32)


def event_loss_terms(log_mass, events, geometry: GridGeometry, xyz_only=False):
    """同批事件共同分母的XYZ与投影密度NLL numerator。events=[b,z,y,x,w]。"""
    if not len(events): return log_mass.sum()*0, {k: 0. for k in ("events", "xyz", "xy", "xz", "yz")}
    e=events.long(); b,z,y,x=e[:,:4].T; w=events[:,4].to(log_mass)
    dx=torch.as_tensor(geometry.dx,device=log_mass.device);dy=torch.as_tensor(geometry.dy,device=log_mass.device);dz=torch.as_tensor(geometry.dz,device=log_mass.device)
    lxyz=log_mass[b,z,y,x]-dx[x].log()-dy[y].log()-dz[z].log()
    nxyz=-(w*lxyz).sum(); nums={"xyz":nxyz}
    if not xyz_only:
        lxy=torch.logsumexp(log_mass,1);lxz=torch.logsumexp(log_mass,2);lyz=torch.logsumexp(log_mass,3)
        nums.update(xy=-(w*(lxy[b,y,x]-dx[x].log()-dy[y].log())).sum(), xz=-(w*(lxz[b,z,x]-dx[x].log()-dz[z].log())).sum(), yz=-(w*(lyz[b,z,y]-dy[y].log()-dz[z].log())).sum())
        total=nums["xyz"]+(nums["xy"]+nums["xz"]+nums["yz"])/3
    else: total=nxyz
    stats={"events":float(w.sum()),**{k:float(v.detach()) for k,v in nums.items()}}
    return total,stats


def shared_initial_decoders(seed: int):
    with torch.random.fork_rng():
        torch.manual_seed(seed); base=JointFieldDecoder("T")
    state=copy.deepcopy(base.state_dict());out={}
    for arm in ARMS:
        m=JointFieldDecoder(arm);m.load_state_dict(state);out[arm]=m
    return out


def exact_point_to_boxes(point, mask, geometry: GridGeometry):
    iz,iy,ix=np.nonzero(mask)
    if not len(ix): return float("nan")
    x,y,z=point
    def gap(v,lo,hi): return np.maximum.reduce((lo-v,np.zeros(len(lo)),v-hi))
    return float(np.sqrt(gap(x,geometry.x_edges[ix],geometry.x_edges[ix+1])**2+gap(y,geometry.y_edges[iy],geometry.y_edges[iy+1])**2+gap(z,geometry.z_edges[iz],geometry.z_edges[iz+1])**2).min())


def density_budget_mask(probability, measure, fraction):
    """按密度、再按扁平索引稳定排序；完整格前缀不越过真实measure预算。"""
    return density_budget_masks(probability, measure, (fraction,))[fraction]


def density_budget_masks(probability, measure, fractions):
    """单次稳定密度排序派生多个真实面积/体积预算掩膜。"""
    p=np.asarray(probability,np.float64);m=np.broadcast_to(np.asarray(measure,np.float64),p.shape)
    flat_m=m.ravel();order=np.lexsort((np.arange(p.size),-(p/m).ravel()));cum=np.cumsum(flat_m[order]);total=float(m.sum());out={}
    for fraction in fractions:
        target=total*float(fraction);n=int(np.searchsorted(cum,target,side="right"));mask=np.zeros(p.size,bool);mask[order[:n]]=True
        out[fraction]=(mask.reshape(p.shape),{"target_measure":target,"selected_measure":float(flat_m[order[:n]].sum()),"selected_cells":n})
    return out