"""R80 原始历史局部编码—解码与守恒融合。

张量轴契约：历史投影分别为 [B,T,level,Y,X]、[B,T,level,Z,X]、
[B,T,level,Z,Y]；局部概率场为 [B,2(C/D),Z,Y,X]。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

R80 = (170.0, 245.0, 0.0, 165.0)
RANGES = {"R80": R80, "R90": (300.0, 365.0, 0.0, 220.0),
          "R95": (425.0, 415.0, 0.0, 245.0)}
LEVELS = (2, 3)


def protocol_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), default=str).encode()).hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for key, value in state.items():
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class LocalGeometry:
    valid: bool
    y0: int = 0
    y1: int = 0
    x0: int = 0
    x1: int = 0
    height: int = 0
    width: int = 0
    face_u_m: float = 0.0
    v_min_m: float = 0.0
    v_max_m: float = 1.0
    source_day: str = ""
    invalid_reason: str = ""


def geometry_from_roi(face, roi):
    if not face["valid"] or roi is None:
        return LocalGeometry(False, source_day=face.get("position_source_day", ""),
                             invalid_reason=face.get("invalid_reason", "invalid_roi"))
    yy, xx = np.where(roi["xy_mask"])
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    return LocalGeometry(True, y0, y1, x0, x1, y1-y0, x1-x0,
                         float(face["face_u_m"]), float(face["v_min_m"]),
                         float(face["v_max_m"]), face["position_source_day"], "")


def local_events(data, day_index, geom, levels=LEVELS):
    if not geom.valid:
        return []
    return [e for e in data.events[int(day_index)]
            if e[0] in levels and geom.y0 <= e[2] < geom.y1
            and geom.x0 <= e[3] < geom.x1]


def rolling_raw_projections(data):
    """原始体素计数的三日累计历史投影；无高斯、无插值。"""
    days, _, y_size, x_size = data.counts.shape
    z_size = len(data.z_edges)-1
    daily_xz = np.zeros((days, 4, z_size, x_size), np.int16)
    daily_yz = np.zeros((days, 4, z_size, y_size), np.int16)
    for i, events in enumerate(data.events):
        for g, z, y, x, n, *_ in events:
            daily_xz[i, g, z, x] += n
            daily_yz[i, g, z, y] += n
    xy = np.zeros_like(data.counts, dtype=np.float16)
    xz = np.zeros((days, 4, z_size, x_size), np.float16)
    yz = np.zeros((days, 4, z_size, y_size), np.float16)
    for i in range(2, days):
        xy[i] = np.log1p(data.counts[i-2:i+1].sum(0, dtype=np.int32)).astype(np.float32)
        xz[i] = np.log1p(daily_xz[i-2:i+1].sum(0, dtype=np.int32)).astype(np.float32)
        yz[i] = np.log1p(daily_yz[i-2:i+1].sum(0, dtype=np.int32)).astype(np.float32)
    return xy, xz, yz


def history_indices(day_index):
    """七帧三日累计，联合覆盖 D-9 至 D-1，不含目标日。"""
    i = int(day_index)
    if i < 9:
        raise ValueError("目标日前历史不足9日")
    return np.arange(i-7, i, dtype=np.int64)


def crop_pad_history(xy, xz, yz, day_index, geom, max_h, max_w):
    """在目标日同一个D-1工作面参考下裁切；padding 由独立mask标识。"""
    if not geom.valid:
        raise ValueError("无效工作面日不能构造局部输入")
    ids = history_indices(day_index)
    out_xy = np.zeros((7, 4, max_h, max_w), np.float32)
    out_xz = np.zeros((7, 4, xz.shape[2], max_w), np.float32)
    out_yz = np.zeros((7, 4, yz.shape[2], max_h), np.float32)
    out_xy[:, :, :geom.height, :geom.width] = xy[ids, :, geom.y0:geom.y1, geom.x0:geom.x1]
    out_xz[:, :, :, :geom.width] = xz[ids, :, :, geom.x0:geom.x1]
    out_yz[:, :, :, :geom.height] = yz[ids, :, :, geom.y0:geom.y1]
    mxy = np.zeros((max_h, max_w), np.float32); mxy[:geom.height, :geom.width] = 1
    mxz = np.zeros((xz.shape[2], max_w), np.float32); mxz[:, :geom.width] = 1
    myz = np.zeros((yz.shape[2], max_h), np.float32); myz[:, :geom.height] = 1
    return out_xy, out_xz, out_yz, mxy, mxz, myz


def coordinate_channels(data, geom, max_h, max_w):
    """返回真实 dx/eta/z 的归一坐标 [3,Z,H,W]。"""
    xc = (data.x_edges[:-1] + data.x_edges[1:]) / 2
    yc = (data.y_edges[:-1] + data.y_edges[1:]) / 2
    zc = (data.z_edges[:-1] + data.z_edges[1:]) / 2
    dx = np.zeros(max_w, np.float32)
    eta = np.zeros(max_h, np.float32)
    dx[:geom.width] = ((xc[geom.x0:geom.x1] - geom.face_u_m) / 415.0).astype(np.float32)
    width = max(geom.v_max_m - geom.v_min_m, 1e-6)
    eta[:geom.height] = ((yc[geom.y0:geom.y1] - geom.v_min_m) / width).astype(np.float32)
    zn = ((zc - data.z_edges[0]) / (data.z_edges[-1]-data.z_edges[0]) * 2 - 1).astype(np.float32)
    z, h, w = len(zc), max_h, max_w
    return np.stack((np.broadcast_to(dx[None, None, :], (z, h, w)),
                     np.broadcast_to(eta[None, :, None], (z, h, w)),
                     np.broadcast_to(zn[:, None, None], (z, h, w))), 0).copy()


class PlaneEncoder(nn.Module):
    def __init__(self, channels=29):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, 8, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(8, 8, 3, padding=1), nn.SiLU())

    def forward(self, history, mask):
        # [B,7,4,H,W] -> 28 raw channels + one valid-mask channel.
        b, t, g, h, w = history.shape
        x = torch.cat((history.reshape(b, t*g, h, w).float(), mask[:, None].float()), 1)
        return self.net(x) * mask[:, None]


class FaceLocalDecoder(nn.Module):
    """固定轻量三平面编码器和逐体素联合解码器（总参数远低于20万）。"""
    def __init__(self):
        super().__init__()
        self.xy = PlaneEncoder(); self.xz = PlaneEncoder(); self.yz = PlaneEncoder()
        self.decoder = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.decoder[-1].weight); nn.init.zeros_(self.decoder[-1].bias)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def encode(self, xy, xz, yz, mxy, mxz, myz):
        return self.xy(xy, mxy), self.xz(xz, mxz), self.yz(yz, myz)

    def residual(self, encoded, coords, log_q_a, masks, z_chunk=15):
        """输出 [B,2,Z,H,W]；chunk 只控制显存，不作块内归一。"""
        fxy, fxz, fyz = encoded
        mxy, mxz, myz = masks
        b, _, z_size, width = fxz.shape; height = fxy.shape[-2]
        out = []
        for z0 in range(0, z_size, z_chunk):
            z1 = min(z0+z_chunk, z_size); zz = z1-z0
            a = fxy[:, :, None].expand(-1, -1, zz, -1, -1)
            bx = fxz[:, :, z0:z1, None, :].expand(-1, -1, -1, height, -1)
            cy = fyz[:, :, z0:z1, :, None].expand(-1, -1, -1, -1, width)
            mm = torch.stack((mxy[:, None].expand(-1, zz, -1, -1),
                              mxz[:, z0:z1, None, :].expand(-1, -1, height, -1),
                              myz[:, z0:z1, :, None].expand(-1, -1, -1, width)), -1)
            background = torch.nan_to_num(log_q_a[:, :, z0:z1], neginf=0.0, posinf=0.0)
            q = torch.cat((a, bx, cy, coords[:, :, z0:z1], background,
                           mm.permute(0, 4, 1, 2, 3)), 1)
            r = self.decoder(q.permute(0, 2, 3, 4, 1).float()).permute(0, 4, 1, 2, 3)
            out.append(r)
        return torch.cat(out, 2)

    def forward(self, xy, xz, yz, mxy, mxz, myz, coords, log_q_a, z_chunk=15):
        encoded = self.encode(xy, xz, yz, mxy, mxz, myz)
        residual = self.residual(encoded, coords, log_q_a, (mxy, mxz, myz), z_chunk)
        valid = (mxy[:, None, None] > 0)
        score = (log_q_a.float() + residual).masked_fill(~valid, -torch.inf)
        log_q_l = score - torch.logsumexp(score.flatten(2), 2)[:, :, None, None, None]
        return log_q_l, residual


def conditional_log_mass(log_p_a, valid_mask):
    """A 在R内的条件概率质量；输入 [B,2,Z,H,W]。"""
    mask = valid_mask[:, None, None].bool()
    score = log_p_a.float().masked_fill(~mask, -torch.inf)
    return score - torch.logsumexp(score.flatten(2), 2)[:, :, None, None, None]


def fuse_local(p_a, q_l, xy_mask, alpha):
    """固定R质量的守恒融合。alpha=1为F1，0.5为Fhalf，0为A。"""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha必须在[0,1]")
    p_a = p_a.float(); q_l = q_l.float(); mask = xy_mask[:, None, None].bool()
    m = (p_a * mask).sum((2, 3, 4), keepdim=True)
    q_a = torch.where(mask, p_a / m.clamp_min(1e-30), torch.zeros_like(p_a))
    local = m * ((1-alpha)*q_a + alpha*q_l.exp())
    return torch.where(mask, local, p_a), m


def local_event_nll(log_q, event_lists, geometries):
    """逐日C/D事件总NLL；无局部事件日为0，不改变能级权重。"""
    rows = []
    for b, (events, geom) in enumerate(zip(event_lists, geometries)):
        loss = log_q.new_zeros((), dtype=torch.float32)
        for e in events:
            loss = loss - float(e[4]) * log_q[b, e[0]-2, e[1], e[2]-geom.y0, e[3]-geom.x0]
        rows.append(loss)
    return torch.stack(rows)
