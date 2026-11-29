"""冻结XY/XZ特征上的独立双头与单次双向交换残差。"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

LOG2 = math.log(2.0)


class AxisExchange(nn.Module):
    """沿共同X对齐，query逐目标格保留，沿源积分轴做完整softmax。"""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Conv2d(16, 8, 1)
        self.key = nn.Conv2d(17, 8, 1)
        self.value = nn.Conv2d(16, 8, 1)

    def forward(self, target, source, source_coord, source_width, chunk=16):
        b, _, nt, nx = target.shape
        if source.shape[:2] != (b, 16) or source.shape[-1] != nx or source.shape[-2] != len(source_coord):
            raise ValueError("source/common-X shape mismatch")
        ns = source.shape[-2]
        coord = source_coord.to(source).reshape(1, 1, ns, 1).expand(b, 1, ns, nx)
        q = self.query(target).permute(0, 3, 2, 1)  # B,X,T,C
        k = self.key(torch.cat((source, coord), 1)).permute(0, 3, 2, 1)  # B,X,S,C
        v = self.value(source).permute(0, 3, 2, 1)
        bias = source_width.to(q).log().reshape(1, 1, 1, ns)
        pieces = []
        for start in range(0, nt, chunk):
            qq = q[:, :, start:start+chunk]
            score = torch.einsum("bxtc,bxsc->bxts", qq, k) * (8.0 ** -0.5) + bias
            pieces.append(torch.einsum("bxts,bxsc->bxtc", score.softmax(-1), v))
        return torch.cat(pieces, 2).permute(0, 3, 2, 1)


class ViewResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(24, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, own, context, base_logp):
        raw = self.out(F.silu(self.conv(torch.cat((own, context), 1)))).squeeze(1).float()
        delta = LOG2 * torch.tanh(raw)
        return F.log_softmax((base_logp.float() + delta).flatten(1), 1).reshape_as(base_logp)


class XYXZBidirectional(nn.Module):
    """I禁用跨视图context；B从冻结原特征平行、单次交换。"""

    def __init__(self, arm: str, chunk: int = 16) -> None:
        super().__init__()
        if arm not in {"I", "B"}: raise ValueError(arm)
        self.arm, self.chunk = arm, int(chunk)
        self.xy_from_xz = AxisExchange()
        self.xz_from_xy = AxisExchange()
        self.xy_head = ViewResidual()
        self.xz_head = ViewResidual()

    def forward(self, fxy, fxz, xy_logp, xz_logp, y_coord, z_coord, dy, dz):
        if self.arm == "B":
            cxy = self.xy_from_xz(fxy, fxz, z_coord, dz, self.chunk)
            cxz = self.xz_from_xy(fxz, fxy, y_coord, dy, self.chunk)
        else:
            cxy = fxy.new_zeros((len(fxy), 8, *fxy.shape[-2:]))
            cxz = fxz.new_zeros((len(fxz), 8, *fxz.shape[-2:]))
        return self.xy_head(fxy, cxy, xy_logp), self.xz_head(fxz, cxz, xz_logp)

    def active_parameters(self) -> int:
        modules = (self.xy_head, self.xz_head) if self.arm == "I" else (self.xy_head, self.xz_head, self.xy_from_xz, self.xz_from_xy)
        return sum(p.numel() for module in modules for p in module.parameters())


def shared_initial_models(seed: int, chunk: int = 16):
    torch.manual_seed(seed)
    base = XYXZBidirectional("B", chunk)
    independent = XYXZBidirectional("I", chunk); independent.load_state_dict(copy.deepcopy(base.state_dict()))
    return {"I": independent, "B": base}