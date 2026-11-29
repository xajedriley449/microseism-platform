"""冻结XY/XZ特征上的局部适配表征与单次平行跨视图交换。"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

LOG2 = math.log(2.0)


class LocalAdapter(nn.Module):
    """固定缩放1的16通道局部残差适配器。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(16, 16, 3, padding=1)

    def forward(self, frozen_feature: torch.Tensor) -> torch.Tensor:
        return frozen_feature + F.silu(self.conv(frozen_feature))


class AxisExchange(nn.Module):
    """沿共同X匹配；对完整源积分轴做带实际格宽的softmax。"""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Conv2d(16, 8, 1)
        self.key = nn.Conv2d(17, 8, 1)
        self.value = nn.Conv2d(16, 8, 1)

    def forward(self, target, source, source_coord, source_width, chunk=16):
        b, _, nt, nx = target.shape
        if source.shape[:2] != (b, 16) or source.shape[-2] != len(source_coord) or source.shape[-1] != nx:
            raise ValueError("source/common-X shape mismatch")
        ns = source.shape[-2]
        coord = source_coord.to(source).reshape(1, 1, ns, 1).expand(b, 1, ns, nx)
        q = self.query(target).permute(0, 3, 2, 1)
        k = self.key(torch.cat((source, coord), 1)).permute(0, 3, 2, 1)
        v = self.value(source).permute(0, 3, 2, 1)
        bias = source_width.to(q).log().reshape(1, 1, 1, ns)
        pieces = []
        for start in range(0, nt, int(chunk)):
            qq = q[:, :, start:start + int(chunk)]
            score = torch.einsum("bxtc,bxsc->bxts", qq, k) * (8.0 ** -0.5) + bias
            pieces.append(torch.einsum("bxts,bxsc->bxtc", score.softmax(-1), v))
        return torch.cat(pieces, 2).permute(0, 3, 2, 1)


class ViewResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(24, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, own, context, base_logp):
        raw = self.out(F.silu(self.conv(torch.cat((own, context), 1)))).squeeze(1).float()
        delta = LOG2 * torch.tanh(raw)
        normalized = F.log_softmax((base_logp.float() + delta).flatten(1), 1).reshape_as(base_logp)
        # P缓存已经归一；epoch0逐位回到P，但保留首步head梯度。
        if not torch.count_nonzero(raw.detach()):
            normalized = normalized + (base_logp.float() - normalized).detach()
        return normalized


class XYXZAdapterFusion(nn.Module):
    """I独立、U仅XZ→XY、B双向；全部组实例化相同模块与参数。"""

    def __init__(self, arm: str, chunk: int = 16) -> None:
        super().__init__()
        if arm not in {"I", "U", "B"}:
            raise ValueError(arm)
        self.arm, self.chunk = arm, int(chunk)
        self.axy = LocalAdapter()
        self.axz = LocalAdapter()
        self.xy_from_xz = AxisExchange()
        self.xz_from_xy = AxisExchange()
        self.xy_head = ViewResidual()
        self.xz_head = ViewResidual()

    def forward(self, fxy, fxz, xy_logp, xz_logp, y_coord, z_coord, dy, dz):
        hxy, hxz = self.axy(fxy), self.axz(fxz)
        zxy = hxy.new_zeros((len(hxy), 8, *hxy.shape[-2:]))
        zxz = hxz.new_zeros((len(hxz), 8, *hxz.shape[-2:]))
        cxy = self.xy_from_xz(hxy, hxz, z_coord, dz, self.chunk) if self.arm in {"U", "B"} else zxy
        cxz = self.xz_from_xy(hxz, hxy, y_coord, dy, self.chunk) if self.arm == "B" else zxz
        return self.xy_head(hxy, cxy, xy_logp), self.xz_head(hxz, cxz, xz_logp)

    def active_parameters(self) -> int:
        modules = [self.axy, self.axz, self.xy_head, self.xz_head]
        if self.arm in {"U", "B"}:
            modules.append(self.xy_from_xz)
        if self.arm == "B":
            modules.append(self.xz_from_xy)
        return sum(p.numel() for module in modules for p in module.parameters())


def shared_initial_models(seed: int, chunk: int = 16):
    """同seed三组逐张量相同；禁用分支不删模块。"""
    torch.manual_seed(seed)
    base = XYXZAdapterFusion("B", chunk)
    state = copy.deepcopy(base.state_dict())
    models = {arm: XYXZAdapterFusion(arm, chunk) for arm in ("I", "U", "B")}
    for model in models.values():
        model.load_state_dict(state)
    return models