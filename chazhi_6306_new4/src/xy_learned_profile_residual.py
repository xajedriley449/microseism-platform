"""冻结XY/XZ/YZ隐藏特征上的有界XY概率残差头。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


LOG2 = math.log(2.0)


class SharedAxisAttention(nn.Module):
    """每个XY query仅沿对应剖面的完整Z轴注意力。"""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Conv2d(16, 8, 1)
        self.key = nn.Conv2d(17, 8, 1)
        self.value = nn.Conv2d(16, 8, 1)

    def forward(
        self,
        fxy: torch.Tensor,
        profile: torch.Tensor,
        z_coord: torch.Tensor,
        dz: torch.Tensor,
        axis: str,
        chunk: int,
    ) -> torch.Tensor:
        b, _, y, x = fxy.shape
        if profile.shape[:2] != (b, 16) or profile.shape[2] != len(z_coord):
            raise ValueError("profile/Z shape mismatch")
        z = len(z_coord)
        coord = z_coord.reshape(1, 1, z, 1).expand(b, 1, z, profile.shape[-1]).to(profile)
        k = self.key(torch.cat((profile, coord), 1))
        v = self.value(profile)
        q = self.query(fxy)
        bias = dz.to(q).log().reshape(1, 1, z)
        scale = 8.0 ** -0.5
        out = torch.empty((b, 8, y, x), device=q.device, dtype=q.dtype)
        if axis == "x":
            if profile.shape[-1] != x:
                raise ValueError("XZ X axis mismatch")
            for y0 in range(0, y, chunk):
                qq = q[:, :, y0:y0+chunk, :].permute(0, 2, 3, 1)       # B,Q,X,C
                kk = k.permute(0, 3, 2, 1)                              # B,X,Z,C
                vv = v.permute(0, 3, 2, 1)
                score = torch.einsum("bqxc,bxzc->bqxz", qq, kk) * scale + bias[:, None]
                ctx = torch.einsum("bqxz,bxzc->bqxc", score.softmax(-1), vv)
                out[:, :, y0:y0+chunk, :] = ctx.permute(0, 3, 1, 2)
        elif axis == "y":
            if profile.shape[-1] != y:
                raise ValueError("YZ Y axis mismatch")
            for x0 in range(0, x, chunk):
                qq = q[:, :, :, x0:x0+chunk].permute(0, 2, 3, 1)        # B,Y,Q,C
                kk = k.permute(0, 3, 2, 1)                              # B,Y,Z,C
                vv = v.permute(0, 3, 2, 1)
                score = torch.einsum("byqc,byzc->byqz", qq, kk) * scale + bias[:, None]
                ctx = torch.einsum("byqz,byzc->byqc", score.softmax(-1), vv)
                out[:, :, :, x0:x0+chunk] = ctx.permute(0, 3, 1, 2)
        else:
            raise ValueError(axis)
        return out


class LearnedProfileResidual(nn.Module):
    """R0/RX/RXY同接口；禁用上下文固定为零。"""

    def __init__(self, arm: str, query_chunk: int = 16) -> None:
        super().__init__()
        if arm not in {"R0", "RX", "RXY"}:
            raise ValueError(arm)
        self.arm, self.query_chunk = arm, int(query_chunk)
        self.xz = SharedAxisAttention()
        self.yz = SharedAxisAttention()
        self.conv = nn.Conv2d(32, 16, 3, padding=1)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, fxy, fxz, fyz, base_logp, z_coord, dz):
        zero = fxy.new_zeros((len(fxy), 8, *fxy.shape[-2:]))
        cx = self.xz(fxy, fxz, z_coord, dz, "x", self.query_chunk) if self.arm in {"RX", "RXY"} else zero
        cy = self.yz(fxy, fyz, z_coord, dz, "y", self.query_chunk) if self.arm == "RXY" else zero
        raw = self.out(F.silu(self.conv(torch.cat((fxy, cx, cy), 1)))).squeeze(1).float()
        delta = LOG2 * torch.tanh(raw)
        normalized = F.log_softmax((base_logp.float() + delta).flatten(1), 1).reshape_as(base_logp)
        # base_logp已经归一。零初始化时用直通值修正确保逐位等于P，同时保留
        # normalized对首个优化步骤的梯度，避免直接return base切断训练。
        if not torch.count_nonzero(raw.detach()):
            normalized = normalized + (base_logp.float() - normalized).detach()
        return normalized


def clone_shared_initial_state(seed: int, chunk: int = 16):
    """三臂逐张量共享同一初始化，仅arm标签不同。"""
    torch.manual_seed(seed)
    base = LearnedProfileResidual("RXY", chunk)
    state = base.state_dict()
    models = {arm: LearnedProfileResidual(arm, chunk) for arm in ("R0", "RX", "RXY")}
    for model in models.values():
        model.load_state_dict(state)
    return models
