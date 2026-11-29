"""XZ/YZ 独立条件空间预测参照与非等面积剖面评价纯组件。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
START, END = date(2020, 2, 14), date(2024, 1, 18)
LEVELS = "ABCD"
VIEWS = ("XZ", "YZ")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha256(state):
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def energy_level(value):
    return 0 if value < 1e3 else 1 if value < 1e4 else 2 if value < 1e5 else 3


def domain_edges(config=DOMAIN):
    cfg = json.loads(Path(config).read_text(encoding="utf8"))
    xe = np.arange(cfg["x_min_m"], cfg["x_max_m"] + 2.5, 5.0)
    ye = np.arange(cfg["y_min_m"], cfg["y_max_m"] + 2.5, 5.0)
    ze = np.r_[np.arange(cfg["z_min_m"], cfg["z_max_m"], 5.0), cfg["z_max_m"]]
    if (len(xe)-1, len(ye)-1, len(ze)-1) != tuple(cfg["shape_xyz"]):
        raise AssertionError("domain.json shape与实际边界不一致")
    return cfg, xe, ye, ze


def cell_index(value, edges):
    return min(len(edges)-2, max(0, int(np.searchsorted(edges, value, side="right")-1)))


@dataclass
class ProjectionData:
    view: str
    days: np.ndarray
    counts: np.ndarray             # [day, level, z, horizontal]
    events: list                   # 每日原始事件字典，保留source_row/event_id/连续坐标
    horizontal_edges: np.ndarray
    z_edges: np.ndarray
    source_hash: str
    domain_hash: str

    @property
    def cell_areas(self):
        return np.diff(self.z_edges)[:, None] * np.diff(self.horizontal_edges)[None, :]

    @property
    def splits(self):
        return {
            "train": np.flatnonzero(self.days <= "2021-12-31"),
            "validation": np.flatnonzero((self.days >= "2022-01-01") & (self.days <= "2022-12-31")),
            "evaluation": np.flatnonzero(self.days >= "2023-01-01"),
        }


def load_projection_data(view, source=SOURCE, domain=DOMAIN):
    """从唯一规范事件入口直接累计真实XZ或YZ，不由XY图拉伸。"""
    view = view.upper()
    if view not in VIEWS:
        raise ValueError(view)
    _, xe, ye, ze = domain_edges(domain)
    he = xe if view == "XZ" else ye
    days = np.array([(START + timedelta(days=i)).isoformat() for i in range((END-START).days+1)])
    day_index = {d: i for i, d in enumerate(days)}
    counts = np.zeros((len(days), 4, len(ze)-1, len(he)-1), dtype=np.int16)
    events = [[] for _ in days]
    totals = np.zeros(4, dtype=np.int64)
    with Path(source).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            x, y, z = float(row["local_x_m"]), float(row["local_y_m"]), float(row["z_m"])
            if not (xe[0] <= x <= xe[-1] and ye[0] <= y <= ye[-1] and ze[0] <= z <= ze[-1]):
                continue
            i = day_index[row["timestamp"][:10]]
            g = energy_level(float(row["energy_j"]))
            iz = cell_index(z, ze)
            horizontal = x if view == "XZ" else y
            ih = cell_index(horizontal, he)
            counts[i, g, iz, ih] += 1
            totals[g] += 1
            events[i].append({
                "level_index": g, "level": LEVELS[g], "z_index": iz,
                "horizontal_index": ih, "source_row": str(row["source_row"]),
                "event_id": row["event_id"], "x_m": x, "y_m": y, "z_m": z,
                "horizontal_m": horizontal, "energy_j": float(row["energy_j"]),
            })
    if tuple(totals) != (6553, 6088, 637, 54):
        raise AssertionError(f"ABCD不符: {tuple(totals)}")
    return ProjectionData(view, days, counts, events, he, ze, sha256(source), sha256(domain))


def valid_days(data, split):
    return [int(i) for i in data.splits[split] if i >= 9 and data.counts[i, 2:4].sum(dtype=np.int64) > 0]


def event_keys(data, split):
    return [(str(data.days[i]), e["source_row"], e["event_id"]) for i in valid_days(data, split) for e in data.events[i] if e["level_index"] >= 2]


def history_frames(data):
    """D-9..D-1所索引的逐日原始AB/CD计数；仅训练期拟合逐视图标准化。"""
    raw = np.stack([
        np.log1p(data.counts[:, :2].sum(1, dtype=np.int64)),
        np.log1p(data.counts[:, 2:4].sum(1, dtype=np.int64)),
    ], axis=1).astype(np.float32)
    train = raw[data.splits["train"]]
    mean = train.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    if np.any(std <= 0):
        raise AssertionError("训练期标准差非正")
    normalized = ((raw-mean[None, :, None, None])/std[None, :, None, None]).astype(np.float16)
    return normalized, mean, std


def project_mining_conditions(xy_conditions, view, z_count):
    """XY采动图沿消去轴等长度平均后沿Z广播。"""
    q = np.asarray(xy_conditions)
    if q.ndim != 4 or q.shape[1] != 20:
        raise ValueError("expected [day,20,y,x]")
    if view == "XZ":
        reduced = q.astype(np.float32).mean(axis=2)
    elif view == "YZ":
        reduced = q.astype(np.float32).mean(axis=3)
    else:
        raise ValueError(view)
    return np.broadcast_to(reduced[:, :, None, :], (len(q), 20, z_count, reduced.shape[-1])).astype(np.float16).copy()


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(2, 8, 3, padding=1)
        self.gates = nn.Conv2d(16, 16, 3, padding=1)
        self.candidate = nn.Conv2d(16, 8, 3, padding=1)

    def forward(self, sequence):
        hidden = torch.zeros((len(sequence), 8, *sequence.shape[-2:]), device=sequence.device, dtype=sequence.dtype)
        for t in range(9):
            feature = F.silu(self.stem(sequence[:, t]))
            reset, update = self.gates(torch.cat([feature, hidden], 1)).chunk(2, 1)
            reset, update = reset.sigmoid(), update.sigmoid()
            candidate = torch.tanh(self.candidate(torch.cat([feature, reset*hidden], 1)))
            hidden = (1-update)*hidden + update*candidate
        return hidden


class VerticalProjectionModel(nn.Module):
    """P式投影适配参照；不是原XY P，也不含地质通道。"""
    def __init__(self):
        super().__init__()
        self.history = History()
        self.fusion = nn.Conv2d(28, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, sequence, mining, log_cell_area):
        hidden = self.history(sequence)
        logits = self.head(F.silu(self.fusion(torch.cat([hidden, mining], 1)))).squeeze(1).float()
        score = logits + log_cell_area
        return F.log_softmax(score.flatten(1), dim=1).reshape_as(score)


def history_reference(data, levels):
    """固定D-9..D-1、80m水平/10m垂向核、99%历史+1%物理面积背景。"""
    levels = tuple(levels)
    area = data.cell_areas.astype(np.float64)
    background = area/area.sum()
    out = np.empty((len(data.days), *area.shape), dtype=np.float32)
    for i in range(len(data.days)):
        raw = data.counts[max(0, i-9):i, levels].sum(axis=(0, 1), dtype=np.int64)
        density = gaussian_filter(raw.astype(np.float64), sigma=(2, 16), mode="constant", cval=0, truncate=4)
        mass = density*(area/25.0)
        probability = .99*mass/mass.sum()+.01*background if mass.sum() > 0 else background
        out[i] = probability.astype(np.float32)
    return out


def hard_area_prefix(probability, areas, fraction):
    """按密度稳定排序；下格越预算即停止，不跳格。"""
    p = np.asarray(probability, dtype=np.float64)
    a = np.asarray(areas, dtype=np.float64)
    density = (p/a).ravel()
    order = np.lexsort((np.arange(p.size, dtype=np.int64), -density))
    target = float(a.sum()*fraction)
    cumulative = np.cumsum(a.ravel()[order])
    count = int(np.searchsorted(cumulative, target, side="right"))
    selected = order[:count]
    mask = np.zeros(p.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(p.shape), {
        "target_area_m2": target,
        "selected_area_m2": float(a.ravel()[selected].sum()),
        "selected_cells": int(count),
        "area_error_m2": float(a.ravel()[selected].sum()-target),
    }


def point_to_selected_rectangles(horizontal, z, mask, horizontal_edges, z_edges):
    iz, ih = np.nonzero(mask)
    if not len(iz):
        return math.nan
    dx = np.maximum.reduce([horizontal_edges[ih]-horizontal, np.zeros(len(ih)), horizontal-horizontal_edges[ih+1]])
    dz = np.maximum.reduce([z_edges[iz]-z, np.zeros(len(iz)), z-z_edges[iz+1]])
    return float(np.sqrt(dx*dx+dz*dz).min())


def wasserstein_histogram(probability, truth_counts, z_edges):
    """沿真实米制Z边界计算一维W1；输入均为格概率质量。"""
    p = np.asarray(probability, dtype=np.float64)
    q = np.asarray(truth_counts, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        return math.nan
    p, q = p/p.sum(), q/q.sum()
    return float(np.sum(np.abs(np.cumsum(p)[:-1]-np.cumsum(q)[:-1])*np.diff(z_edges)[:-1]))


def z_marginal_metrics(probability, target, z_edges):
    pz = np.asarray(probability, dtype=np.float64).sum(axis=1)
    tz = np.asarray(target, dtype=np.float64).sum(axis=1)
    n = tz.sum()
    if n <= 0:
        return {"z_nll": math.nan, "z_density_nll": math.nan, "z_w1_m": math.nan}
    pz = pz/pz.sum()
    density = pz/np.diff(z_edges)
    return {
        "z_nll": float(-(tz*np.log(np.maximum(pz, np.finfo(float).tiny))).sum()/n),
        "z_density_nll": float(-(tz*np.log(np.maximum(density, np.finfo(float).tiny))).sum()/n),
        "z_w1_m": wasserstein_histogram(pz, tz, z_edges),
    }


def geology_unknown_interface(z_edges, horizontal_edges, n_layers=15):
    """来源未达到三维层界门槛时的显式unknown接口，不填补任何层。"""
    shape = (n_layers+1, len(z_edges)-1, len(horizontal_edges)-1)
    fractions = np.zeros(shape, dtype=np.float32)
    fractions[-1] = 1.0
    return fractions
