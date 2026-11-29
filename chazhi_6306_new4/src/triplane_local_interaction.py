"""triplane_local_interaction_v1 的同参数加性/乘性局部三平面残差。"""
from __future__ import annotations

import copy, hashlib, math, random, time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label as connected_label
from torch import nn
from torch.nn import functional as F

from input_target_factorial import state_hash
from run_fouryear_energy import seed_all
from run_fouryear_xyz_projection import StructuredXYZModel, sequences

RANK = 4
KINDS = ("additive_residual", "multiplicative_residual")


class TriPlaneLocalInteraction(StructuredXYZModel):
    """旧5092参数模型加256参数；A/B仅残差组合式不同。"""

    def __init__(self, area, xvalid, yvalid, zvalid, agg, zthick, kind):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(area, xvalid, yvalid, zvalid, agg, zthick)
        self.kind = kind
        self.proj_xy = nn.Conv2d(4, 4 * RANK, 1, bias=True)
        self.proj_xz = nn.Conv2d(4, 4 * RANK, 1, bias=True)
        self.proj_yz = nn.Conv2d(4, 4 * RANK, 1, bias=True)
        self.residual_weight = nn.Parameter(torch.zeros(4, RANK))

    def _residual(self, fxy, fxz, fyz):
        b, _, Y, X = fxy.shape
        Z = fxz.shape[-2]
        # 外层forward的FP32归一区中autocast已关闭；显式FP32避免缓存half与bias类型冲突。
        a = (.5 * torch.tanh(F.conv2d(fxy.float(), self.proj_xy.weight.float(), self.proj_xy.bias.float()))).reshape(b, 4, RANK, Y, X)
        bx = (.5 * torch.tanh(F.conv2d(fxz.float(), self.proj_xz.weight.float(), self.proj_xz.bias.float()))).reshape(b, 4, RANK, Z, X)
        cy = (.5 * torch.tanh(F.conv2d(fyz.float(), self.proj_yz.weight.float(), self.proj_yz.bias.float()))).reshape(b, 4, RANK, Z, Y)
        # 先沿rank精确收缩，只生成一个无rank的XYZ结果；不构造[B,4,K,Z,Y,X]。
        w = self.residual_weight.float()
        if self.kind == KINDS[0]:
            ra = torch.einsum("gk,bgkyx->bgyx", w, a)
            rb = torch.einsum("gk,bgkzx->bgzx", w, bx)
            rc = torch.einsum("gk,bgkzy->bgzy", w, cy)
            return ra[:, :, None] + rb[:, :, :, None, :] + rc[:, :, :, :, None]
        out = torch.einsum("gk,bgkyx,bgkzx,bgkzy->bgzyx", w, 1+a, 1+bx, 1+cy)
        return out - w.sum(1)[None, :, None, None, None]

    def forward(self, xy, xz, yz, hist, base):
        fxy = self.xy(xy); fxz = self.xz(xz); fyz = self.yz(yz)
        b, _, Y, X = fxy.shape
        ax = torch.einsum("kz,bczx->bckx", self.agg.to(fxz.dtype), fxz).reshape(b, 16, X)[:, :, None, :].expand(-1, -1, Y, -1)
        ay = torch.einsum("kz,bczy->bcky", self.agg.to(fyz.dtype), fyz).reshape(b, 16, Y)[:, :, :, None].expand(-1, -1, -1, X)
        f = (fxy + F.silu(self.fuse(torch.cat((fxy, ax, ay), 1)))) * self.valid[None, None]
        v = self.valid[None, None]
        mean = f.sum((-2, -1)) / v.sum((-2, -1))
        maximum = f.masked_fill(~v, -torch.inf).amax((-2, -1))
        with torch.cuda.amp.autocast(enabled=False):
            delta = self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(), maximum.float(), hist.float()), 1))))
            mu = torch.exp(torch.log(base.float()) + delta)
            lxy0 = F.log_softmax((F.conv2d(f.float(), self.spatial.weight.float(), self.spatial.bias.float()) + self.log_area[None, None]).masked_fill(~v, -torch.inf).flatten(2), 2).reshape(b, 4, Y, X)
            hx = F.conv2d(fxz.float(), self.height_x.weight.float(), self.height_x.bias.float())
            hy = F.conv2d(fyz.float(), self.height_y.weight.float(), self.height_y.bias.float())
            lrz0 = F.log_softmax(hx[:, :, :, None, :] + hy[:, :, :, :, None] + self.log_thickness[None, None, :, None, None], dim=2)
            h = lrz0 + self._residual(fxy, fxz, fyz)
            u = torch.logsumexp(h, dim=2)
            lxy = F.log_softmax((lxy0 + u).flatten(2), dim=2).reshape_as(lxy0)
            lrz = h - u[:, :, None]
        return mu, lxy, lrz


def make_model(data, ze, agg, device, kind):
    return TriPlaneLocalInteraction(data.areas, data.areas.sum(0) > 0,
                                    data.areas.sum(1) > 0, np.diff(ze) > 0,
                                    agg, np.diff(ze), kind).to(device)


def initialize_pair(data, ze, agg, device, seed):
    """同seed A/B逐项相同；基础部分保持父初态，新增层由同一后续RNG初始化。"""
    states = {}
    for kind in KINDS:
        seed_all(seed)
        m = make_model(data, ze, agg, device, kind)
        states[kind] = copy.deepcopy(m.state_dict())
    for key in states[KINDS[0]]:
        if not torch.equal(states[KINDS[0]][key], states[KINDS[1]][key]):
            raise AssertionError(f"A/B初态不一致: {key}")
    base = {k: v for k, v in states[KINDS[0]].items()
            if not k.startswith("proj_") and k != "residual_weight"}
    return states, state_hash(base), state_hash(states[KINDS[0]])


def validation_terms(model, cache, supervision, ids, micro):
    model.eval(); count = np.zeros(4); position = np.zeros(4); days = 0
    with torch.inference_mode():
        for s in range(0, len(ids), micro):
            ii = ids[s:s + micro]; x, a, z, y, h, r = sequences(cache, ii)
            with torch.cuda.amp.autocast(True):
                mu, lxy, lrz = model(x, a, z, h, r)
                c, p, _ = supervision.loss(mu, lxy, lrz, ii, "R")
            count += c.sum(0).double().cpu().numpy(); position += p.sum(0).double().cpu().numpy(); days += len(ii)
    return count / days, position / days


def train_model(data, ze, agg, cache, supervision, kind, seed, micro, path,
                initial_state, base_hash, full_hash, heartbeat=None):
    """父任务同义训练；每epoch原子last，完成best可安全复用。"""
    path = Path(path); last = Path(str(path) + ".last.pt")
    spec = {"task_id": "triplane_local_interaction_v1", "kind": kind, "seed": seed,
            "input": "I_80_0", "target": "R", "max_epochs": 50, "patience": 8,
            "microbatch": micro, "source": data.metadata["source_sha256"],
            "base_initial_hash": base_hash, "full_initial_hash": full_hash}
    model = make_model(data, ze, agg, cache.device, kind); model.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scaler = torch.cuda.amp.GradScaler(True)
    start = stale = updates = skips = 0; best = float("inf"); best_epoch = 0
    best_state = copy.deepcopy(model.state_dict()); history = []
    if last.exists():
        q = torch.load(last, map_location=cache.device, weights_only=False)
        if q["spec"] != spec: raise RuntimeError(f"last协议错配: {last}")
        model.load_state_dict(q["model"]); optimizer.load_state_dict(q["optimizer"]); scaler.load_state_dict(q["scaler"])
        start=q["epoch"]; stale=q["stale"]; updates=q["updates"]; skips=q["skips"]
        best=q["best"]; best_epoch=q["best_epoch"]; best_state=q["best_state"]; history=q["history"]
        random.setstate(q["rng_python"]); np.random.set_state(q["rng_numpy"]); torch.set_rng_state(q["rng_cpu"].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in q["rng_cuda"]])
    train_ids = np.asarray([i for i in data.splits["train"] if i >= 9]); val = data.splits["validation"]
    began = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(start + 1, 51):
        et = time.perf_counter(); model.train(); seen = 0
        order = train_ids[np.random.default_rng(seed + epoch).permutation(len(train_ids))]
        level_count = np.zeros(4); level_pos = np.zeros(4)
        for q0 in range(0, len(order), 32):
            chunk = order[q0:q0 + 32]; optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(chunk), micro):
                ids = chunk[j:j + micro]; x, a, z, y, h, r = sequences(cache, ids)
                with torch.cuda.amp.autocast(True):
                    mu, lxy, lrz = model(x, a, z, h, r)
                    c, p, _ = supervision.loss(mu, lxy, lrz, ids, "R")
                    loss = (c + p).sum() / len(chunk)
                scaler.scale(loss).backward(); seen += len(ids)
                level_count += c.detach().sum(0).double().cpu().numpy(); level_pos += p.detach().sum(0).double().cpu().numpy()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            old = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            skipped = scaler.get_scale() < old; skips += int(skipped); updates += int(not skipped)
        vc, vp = validation_terms(model, cache, supervision, val, micro); score = float((vc + vp).sum())
        sec = time.perf_counter() - et
        history.append({"epoch": epoch, "train_count_by_level": (level_count/seen).tolist(),
                        "train_position_by_level": (level_pos/seen).tolist(),
                        "validation_count_by_level": vc.tolist(), "validation_position_by_level": vp.tolist(),
                        "validation_common_joint": score, "epoch_seconds": sec,
                        "samples_per_second": seen/sec, "updates": updates, "amp_skips": skips})
        if score < best - 1e-7:
            best=score; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict()); stale=0
        elif epoch >= 20: stale += 1
        payload={"spec":spec,"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                 "scaler":scaler.state_dict(),"stale":stale,"best":best,"best_epoch":best_epoch,
                 "best_state":best_state,"history":history,"updates":updates,"skips":skips,
                 "rng_python":random.getstate(),"rng_numpy":np.random.get_state(),
                 "rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state_all()}
        tmp=Path(str(last)+".tmp"); torch.save(payload,tmp); tmp.replace(last)
        if heartbeat: heartbeat(kind,seed,epoch,updates,sec,best,stale)
        if epoch >= 20 and stale >= 8: break
    model.load_state_dict(best_state)
    done={"complete":True,"spec":spec,"state_dict":model.state_dict(),"best_epoch":best_epoch,
          "last_epoch":history[-1]["epoch"],"best_validation_common_joint":best,"history":history,
          "updates":updates,"skips":skips,"elapsed_seconds":time.perf_counter()-began,
          "peak_gpu_MiB":torch.cuda.max_memory_allocated()/2**20}
    tmp=Path(str(path)+".tmp"); torch.save(done,tmp); tmp.replace(path)
    return model, done


def fast_peaks(lam, volume, xc, yc, zc, maxk=5, nms=20.):
    """与旧26连通平顶定义等价，component代表向量化提取。"""
    density = lam.float() / volume
    if bool(torch.all(density == density.flatten()[0])): return []
    pooled = F.max_pool3d(density[None, None], 3, 1, 1)[0, 0]
    labels, n = connected_label(((density == pooled) & (density > 0)).cpu().numpy(),
                                structure=np.ones((3,3,3), np.uint8))
    if n == 0: return []
    flatlab=labels.ravel(); idx=np.arange(flatlab.size,dtype=np.int64)
    reps=np.full(n+1,flatlab.size,np.int64); np.minimum.at(reps,flatlab,idx)
    sizes=np.bincount(flatlab,minlength=n+1); reps=reps[1:]; sizes=sizes[1:]
    vals=density.flatten()[torch.as_tensor(reps,device=density.device)].detach().cpu().numpy()
    order=np.lexsort((reps,-vals)); reps=reps[order]; sizes=sizes[order]; vals=vals[order]
    q=torch.as_tensor(reps,device=density.device); iz=q//(density.shape[1]*density.shape[2]); rem=q%(density.shape[1]*density.shape[2]); iy=rem//density.shape[2]; ix=rem%density.shape[2]
    xyz=torch.stack((xc[ix],yc[iy],zc[iz]),1); keep=torch.ones(len(reps),dtype=torch.bool,device=density.device); out=[]
    for _ in range(maxk):
        avail=torch.nonzero(keep).flatten()
        if not len(avail): break
        j=int(avail[0]); p=xyz[j]; flat=int(reps[j]); u=np.unravel_index(flat,density.shape)
        out.append({"index":tuple(map(int,u)),"xyz":p.cpu().tolist(),"density":float(vals[j]),"plateau_voxels":int(sizes[j])})
        keep &= torch.sum((xyz-p)**2,1) >= nms**2; keep[j]=False
    return out
