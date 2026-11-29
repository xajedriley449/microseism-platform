"""统一旧协议的纯XY N/P模型、独立历史入口与可选采动条件。"""
from __future__ import annotations

import csv, hashlib, json, random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
OLD_PROTOCOL = ROOT / "results/xy_plan_conditioned_v1/protocol.json"
START, END = date(2020, 2, 14), date(2024, 1, 18)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class XYData:
    days: np.ndarray
    counts: np.ndarray
    events: list
    x_edges: np.ndarray
    y_edges: np.ndarray
    source_hash: str
    domain_hash: str
    @property
    def areas(self): return np.full(self.counts.shape[-2:], 25, np.float32)
    @property
    def splits(self):
        d = self.days
        return {"train": np.flatnonzero(d <= "2021-12-31"),
                "validation": np.flatnonzero((d >= "2022-01-01") & (d <= "2022-12-31")),
                "evaluation": np.flatnonzero(d >= "2023-01-01")}


def load_history_data(source=SOURCE, domain=DOMAIN):
    """只读规范事件和域；不检查、不读取任何采动/生产文件。"""
    cfg = json.loads(Path(domain).read_text(encoding="utf8"))
    xe = np.arange(cfg["x_min_m"], cfg["x_max_m"] + 2.5, 5.)
    ye = np.arange(cfg["y_min_m"], cfg["y_max_m"] + 2.5, 5.)
    ze = np.r_[np.arange(cfg["z_min_m"], cfg["z_max_m"], 5.), cfg["z_max_m"]]
    days = np.array([(START + timedelta(days=i)).isoformat() for i in range((END - START).days + 1)])
    di = {d: i for i, d in enumerate(days)}
    counts = np.zeros((len(days), 4, len(ye)-1, len(xe)-1), np.int16)
    events = [[] for _ in days]
    with Path(source).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            x, y, z, en = map(float, (r["local_x_m"], r["local_y_m"], r["z_m"], r["energy_j"]))
            if not (xe[0] <= x <= xe[-1] and ye[0] <= y <= ye[-1] and ze[0] <= z <= ze[-1]): continue
            day = r["timestamp"][:10]; i = di[day]
            ix = min(len(xe)-2, int(np.searchsorted(xe, x, side="right")-1))
            iy = min(len(ye)-2, int(np.searchsorted(ye, y, side="right")-1))
            g = 0 if en < 1e3 else 1 if en < 1e4 else 2 if en < 1e5 else 3
            counts[i, g, iy, ix] += 1
            events[i].append((g, iy, ix, str(r["source_row"]), x, y, z, en, r["event_id"]))
    totals = tuple(map(int, counts.sum((0, 2, 3), dtype=np.int64)))
    if totals != (6553, 6088, 637, 54): raise AssertionError(f"ABCD不符: {totals}")
    return XYData(days, counts, events, xe, ye, sha(source), sha(domain))


def history_frames(data):
    p = json.loads(OLD_PROTOCOL.read_text(encoding="utf8"))["normalization"]
    mean, std = np.array(p["mean"][:2], np.float32), np.array(p["std"][:2], np.float32)
    raw = np.stack([np.log1p(data.counts[:, :2].sum(1)), np.log1p(data.counts[:, 2:4].sum(1))], 1).astype(np.float32)
    return ((raw - mean[None, :, None, None]) / std[None, :, None, None]).astype(np.float16), mean, std


def build_mining_conditions(data):
    """P专用；按旧runner的精确20通道顺序构建。"""
    from mining_features import build
    mf, trace, meta = build(data.days, data.splits["train"])
    def rows(path):
        with Path(path).open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
    prod = {r["source_day"]: r for r in rows(ROOT/"data/reference/production_daily.csv")}
    face = {r["source_day"]: r for r in rows(ROOT/"data/reference/mining_positions_calibrated.csv")}
    q = float(meta["q95_train_advance_m"]); yc=(data.y_edges[:-1]+data.y_edges[1:])/2; xc=(data.x_edges[:-1]+data.x_edges[1:])/2
    Y, X = np.meshgrid(yc, xc, indexing="ij"); out=[]; audit=[]
    for i, day in enumerate(data.days):
        fr, pr = face.get(str(day)), prod.get(str(day)); ok=bool(fr and fr["chainage_status"]=="reported_valid" and fr.get("interpolated","0") not in ("1","true"))
        if ok:
            u=float(fr["face_u_m"]); mid=(float(fr["v_min_m"])+float(fr["v_max_m"]))/2
            z=[(X-u)/80, abs(X-u)/80, (Y-mid)/80, abs(Y-mid)/80, np.ones_like(X)]
        else: z=[np.zeros_like(X)]*5
        av=bool(pr and pr["advance_valid"]=="1"); a=float(pr["advance_m"]) if av else 0
        z += [np.full_like(X,np.log1p(max(a,0))/np.log1p(max(1,q)) if av else 0),np.full_like(X,av)]
        ov=bool(pr and pr["opinion_valid"]=="1"); op=pr["production_opinion"] if ov else ""
        z += [np.full_like(X,ov and op=="正常生产"),np.full_like(X,ov and op!="正常生产"),np.full_like(X,ov)]
        z += [np.full_like(X,v) for v in mf[i]]; out.append(np.stack(z).astype(np.float16))
        audit.append({**trace[i],"geometry_valid":int(ok),"target_advance_valid":int(av),"target_opinion_valid":int(ov)})
    return np.stack(out), audit, meta


class History(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Conv2d(2,8,3,padding=1); self.gates=nn.Conv2d(16,16,3,padding=1); self.candidate=nn.Conv2d(16,8,3,padding=1)
    def forward(self,x):
        h=torch.zeros((len(x),8,*x.shape[-2:]),device=x.device,dtype=x.dtype)
        for t in range(9):
            f=F.silu(self.stem(x[:,t])); r,z=self.gates(torch.cat([f,h],1)).chunk(2,1); r,z=r.sigmoid(),z.sigmoid(); n=torch.tanh(self.candidate(torch.cat([f,r*h],1))); h=(1-z)*h+z*n
        return h


class XYModel(nn.Module):
    def __init__(self, mining=False):
        super().__init__(); self.mining=mining; self.history=History(); self.fusion=nn.Conv2d(28 if mining else 8,16,3,padding=1); self.head=nn.Conv2d(16,1,1)
    def forward(self,x,log_area,mining=None):
        h=self.history(x); h=torch.cat([h,mining],1) if self.mining else h
        s=self.head(F.silu(self.fusion(h))).squeeze(1).float()+log_area
        return F.log_softmax(s.flatten(1),1).reshape_as(s)


def state_from_old_grid(grid_state, mining):
    out={}
    for k,v in grid_state.items():
        if k.startswith("common.stem."): out["history.stem."+k.split("common.stem.",1)[1]]=v
        elif k.startswith("common.gates."): out["history.gates."+k.split("common.gates.",1)[1]]=v
        elif k.startswith("common.candidate."): out["history.candidate."+k.split("common.candidate.",1)[1]]=v
        elif k=="common.fusion.weight": out["fusion.weight"]=v if mining else v[:,:8].clone()
        elif k=="common.fusion.bias": out["fusion.bias"]=v
        elif k.startswith("head."): out[k]=v
    return out


def initial_pair(seed, old_initial):
    if seed == 42: p_state=state_from_old_grid(old_initial["grid"],True)
    else:
        torch.manual_seed(seed); common=History(); fusion=nn.Conv2d(28,16,3,padding=1)
        p=XYModel(True); p.history.load_state_dict(common.state_dict()); p.fusion.load_state_dict(fusion.state_dict()); nn.init.zeros_(p.head.weight); nn.init.zeros_(p.head.bias); p_state=p.state_dict()
    p=XYModel(True); p.load_state_dict(p_state)
    n=XYModel(False); ns={k:v for k,v in p.state_dict().items() if not k.startswith("fusion.")}; ns["fusion.weight"]=p.fusion.weight[:,:8].clone(); ns["fusion.bias"]=p.fusion.bias.clone(); n.load_state_dict(ns)
    return n,p


def valid_days(data, split): return [int(i) for i in data.splits[split] if i>=9 and data.counts[i,2:4].sum()>0]
def rng_state(): return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(q): random.setstate(q["python"]); np.random.set_state(q["numpy"]); torch.set_rng_state(q["torch"]); torch.cuda.set_rng_state_all(q["cuda"])