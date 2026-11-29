"""原始计数监督下的二维输入与KDE水平带宽选择；仅使用2022验证期。"""
from __future__ import annotations

import csv, gc, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from checkpoint_io import load as load_old_checkpoint, protocol as old_protocol
from fouryear_data import LEVELS, build_data, count_history_features, prior_recent_rate, rolling_three_day_log_frames
from label_bandwidth_stage_b import match_points, peaks
from run_fouryear_energy import full_poisson_nll
from run_fouryear_kde_input import gaussian_count
from run_fouryear_kde_threeview import TrueProjectionCache, sha256
from run_fouryear_threeview import BUDGETS, build_projections, rolling_views
from run_fouryear_xyz_projection import (
    NAMES, area_selection, batch_events, build_sparse_xyz, dense_prob, make_model,
    probability_groups, sequences, train_one, volume_selection,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/input_bandwidth_selection_v1"
OLD = ROOT / "results/rect5m_xyz_main"
INPUTS = (("raw", None), ("gaussian", 5), ("gaussian", 10), ("gaussian", 20), ("gaussian", 40), ("gaussian", 80))
KDE_BANDS = (0, 5, 10, 20, 40, 80)
SEEDS = (42, 43, 44)
EVALUATION_VERSION = "streaming_v1"
TOLERANCES = {"xyz_nll_nat_per_event": .10, "daily_mae_factor": 1.05,
              "coverage_absolute": .02, "ball20_min_delta": 0.0}


def atomic_json(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8"); tmp.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows: return
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def input_name(mode, sigma): return "raw" if mode == "raw" else f"gaussian_{int(sigma)}m"


def xy_features_band(data, mode, sigma_xy_m):
    raw = rolling_three_day_log_frames(data.counts).astype(np.float32)
    if mode == "raw": extra = raw.copy()
    else:
        if sigma_xy_m is None or sigma_xy_m <= 0: raise ValueError("正带宽输入必须给出sigma_input_xy_m")
        extra = np.zeros_like(raw)
        for j in range(2, len(data.days)):
            c = data.counts[j-2:j+1].sum(0, dtype=np.int32)
            extra[j] = np.log1p(gaussian_count(c, data.areas, sigma_xy_m / 5.)).astype(np.float32)
    return np.concatenate((raw, extra), axis=1).astype(np.float16)


class BandwidthCache(TrueProjectionCache):
    """缓存键由输入模式和带宽决定；XZ/YZ、标签、总量特征保持旧实现。"""
    def __init__(self, data, xz, yz, w, device, mode, sigma_xy_m):
        t = time.perf_counter(); xy = xy_features_band(data, mode, sigma_xy_m)
        _, a, b = rolling_views(data, xz, yz, w, False)
        dt = torch.float16 if device.type == "cuda" else torch.float32
        self.xy = torch.from_numpy(xy).to(device=device, dtype=dt)
        self.xz = torch.from_numpy(a).to(device=device, dtype=dt)
        self.yz = torch.from_numpy(b).to(device=device, dtype=dt)
        self.target = torch.from_numpy(data.counts).to(device)
        hist = count_history_features(data.counts); base, _ = prior_recent_rate(data.counts, data.splits["train"])
        self.hist = torch.from_numpy(np.log1p(hist).astype(np.float32)).to(device)
        self.base = torch.from_numpy(base.astype(np.float32)).to(device)
        self.device = device; self.seconds = time.perf_counter() - t
        self.input_mode = mode; self.sigma_input_xy_m = sigma_xy_m


def selection_protocol(data, mode, sigma, seed):
    cfg = json.loads((ROOT / "config/domain.json").read_text(encoding="utf8"))
    spec = {"task_id": "new4_original_count_bandwidth_plan_v1", "code_version": "input_bandwidth_selection_v1",
            "domain_id": data.metadata["domain_id"], "source_sha256": data.metadata["source_sha256"],
            "selected_source_rows_sha256": hashlib.sha256("\n".join(data.source_rows).encode()).hexdigest(),
            "grid_sha256": hashlib.sha256(np.r_[data.x_edges, data.y_edges, data.z_edges].tobytes()).hexdigest(),
            "splits": cfg["splits"], "history": cfg["history"], "energy_edges_j": cfg["energy_edges_j"],
            "model": "direct_xyz", "supervision": "raw_four_level_voxel_counts_and_raw_event_xyz_poisson",
            "input_mode": "raw_duplicate" if mode == "raw" else "gaussian_count",
            "sigma_input_xy_m": None if mode == "raw" else float(sigma), "positive_band_background_area_probability": None if mode == "raw" else .01,
            "training": {"max_epochs": 50, "patience": 8, "optimizer": "Adam", "lr": .001,
                         "effective_batch": 32, "microbatch": 4, "clip": 5, "amp": True}, "seed": int(seed)}
    spec["protocol_sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return spec


def save_checkpoint(path, model, payload, spec):
    tmp = Path(str(path) + ".tmp")
    torch.save({"state_dict": model.state_dict(), "protocol": spec, "complete": True, **payload}, tmp); tmp.replace(path)


def load_checkpoint(path, model, spec, device):
    q = torch.load(path, map_location=device, weights_only=False)
    if not q.get("complete") or q.get("protocol") != spec: raise RuntimeError(f"带宽检查点协议不匹配: {path}")
    model.load_state_dict(q["state_dict"]); return q


def ball_union_mask(data, ze, events, radius):
    zc = (ze[:-1] + ze[1:]) / 2; yc = (data.y_edges[:-1] + data.y_edges[1:]) / 2; xc = (data.x_edges[:-1] + data.x_edges[1:]) / 2
    out = np.zeros((len(zc), len(yc), len(xc)), bool)
    for e in events:
        out |= ((zc[:, None, None]-e[8])**2 + (yc[None, :, None]-e[7])**2 + (xc[None, None, :]-e[6])**2 <= radius**2)
    return out


def evaluate_predictions(data, records, ze, volume, predictions, candidate, seed, case_ids=(), expected_ids=None):
    """单遍消费逐日预测；只累计标量、短表及固定案例XY投影。"""
    levels = [("A", (0,)), ("B", (1,)), ("C", (2,)), ("D", (3,)), ("C+D", (2, 3))]
    acc = {name: {"days": 0, "events": 0, "mae": 0., "count": 0., "xyz": 0., "xy": 0., "z": 0.,
                  "ball10w": 0., "ball20w": 0., "ballw": 0., "tp": 0, "fp": 0, "fn": 0, "dist": [],
                  **{f"v{b}": 0 for b in BUDGETS}} for name, _ in levels}
    ztruth = {name: np.zeros(len(ze)-1) for name, _ in levels}; zpred = {name: np.zeros(len(ze)-1) for name, _ in levels}
    daily = []; cases = {}; seen = []; expected = list(map(int, data.splits["validation"] if expected_ids is None else expected_ids)); case_ids = set(map(int, case_ids)); started = time.perf_counter()
    for pos, item in enumerate(predictions):
        i, mu, p3 = item; i = int(i); seen.append(i)
        if pos >= len(expected) or i != expected[pos]: raise RuntimeError(f"流式验证日期缺失、重复或乱序: position={pos}, got={i}, expected={expected[pos] if pos<len(expected) else 'END'}")
        if p3.shape != (4, len(ze)-1, len(data.y_edges)-1, len(data.x_edges)-1): raise RuntimeError(f"逐日概率形状错误: {p3.shape}")
        if not np.isfinite(mu).all() or not np.isfinite(p3).all() or np.any(p3 < 0): raise RuntimeError(f"逐日预测非法: {i}")
        np.testing.assert_allclose(p3.sum((1, 2, 3)), 1, rtol=0, atol=1e-10)
        day_groups = probability_groups(mu, p3)
        for gi, (name, levs) in enumerate(levels):
            rate, p = day_groups[gi]; ev = [e for e in data.events[i] if e[0] in levs]; n = sum(int(e[4]) for e in ev)
            a = acc[name]; a["days"] += 1; a["events"] += n; a["mae"] += abs(rate-n); a["count"] += full_poisson_nll(rate, n)
            xyz = xy = zn = 0.
            if n:
                pxy = p.sum(0); rz = np.divide(p, pxy[None], out=np.zeros_like(p), where=pxy[None] > 0)
                xyz = sum(-e[4]*np.log(max(p[e[1], e[2], e[3]], 1e-300)) for e in ev)
                xy = sum(-e[4]*np.log(max(pxy[e[2], e[3]], 1e-300)) for e in ev)
                zn = sum(-e[4]*np.log(max(rz[e[1], e[2], e[3]], 1e-300)) for e in ev)
                vs = volume_selection(p, volume)
                for b in BUDGETS: a[f"v{b}"] += sum(e[4] for e in ev if vs[b][0][e[1], e[2], e[3]])
                for r, key in ((10, "ball10w"), (20, "ball20w")): a[key] += n * float(p[ball_union_mask(data, ze, ev, r)].sum())
                a["ballw"] += n
                for e in ev: ztruth[name][e[1]] += e[4]
                zpred[name] += n*p.sum((1, 2))
                del pxy, rz, vs
            a["xyz"] += xyz; a["xy"] += xy; a["z"] += zn
            daily.append({"candidate": candidate, "seed": seed, "date": str(data.days[i]), "level": name,
                          "observed": n, "predicted_mu": rate, "xyz_nll": xyz if n else "NA"})
        evcd = [e for e in data.events[i] if e[0] in (2, 3)]; rate, pcd = day_groups[4]
        if i in case_ids:
            cases[str(data.days[i])] = {"xy": (rate*pcd).sum(0).astype(np.float64, copy=True), "mu_cd": float(rate), "index": i}
        pred = peaks(rate*pcd, data.x_edges, data.y_edges, ze); matches = match_points(evcd, pred, 10.)
        a = acc["C+D"]; a["tp"] += len(matches); a["fp"] += len(pred)-len(matches); a["fn"] += len(evcd)-len(matches); a["dist"] += [x[2] for x in matches]
        del p3, pcd, pred, matches, day_groups
        if (pos+1) % 50 == 0 or pos+1 == len(expected): print("stream_progress", candidate, seed, pos+1, "of", len(expected), "seconds", time.perf_counter()-started, flush=True)
    if seen != expected: raise RuntimeError(f"流式验证未覆盖完整日期: got={len(seen)}, expected={len(expected)}")
    rows = []
    for name, _ in levels:
        a = acc[name]; n = a["events"]; t = ztruth[name]; q = zpred[name]
        layer_l1 = float(np.abs(t/t.sum()-q/q.sum()).sum()) if t.sum() and q.sum() else "NA"
        row = {"candidate": candidate, "seed": seed, "level": name, "validation_days": a["days"], "observed_events": n,
               "daily_mae": a["mae"]/a["days"], "count_poisson_nll_per_day": a["count"]/a["days"],
               "xyz_nll_per_event": a["xyz"]/n if n else "NA", "xy_nll_per_event": a["xy"]/n if n else "NA",
               "z_given_xy_nll_per_event": a["z"]/n if n else "NA", "ball10_probability_mass": a["ball10w"]/a["ballw"] if a["ballw"] else "NA",
               "ball20_probability_mass": a["ball20w"]/a["ballw"] if a["ballw"] else "NA", "z_bin_mass_l1": layer_l1}
        for b in BUDGETS: row[f"volume_coverage_{100*b:g}pct"] = a[f"v{b}"]/n if n else "NA"
        if name == "C+D": row.update({"peak_tp": a["tp"], "peak_fp": a["fp"], "peak_fn": a["fn"],
                                        "peak_f1": 2*a["tp"]/max(1, 2*a["tp"]+a["fp"]+a["fn"]),
                                        "matched_distance_median_m": float(np.median(a["dist"])) if a["dist"] else "NA"})
        else: row.update({"peak_tp": "NA", "peak_fp": "NA", "peak_fn": "NA", "peak_f1": "NA", "matched_distance_median_m": "NA"})
        rows.append(row)
    return rows, daily, cases


def predict_model(model, cache, data, ids=None):
    """逐日生成器；yield恢复后不再持有上一日完整三维概率。"""
    use = list(map(int, data.splits["validation"] if ids is None else ids)); model.eval()
    with torch.inference_mode():
        for i in use:
            x, a, z, y, h, r = sequences(cache, [i])
            with torch.cuda.amp.autocast(enabled=cache.device.type == "cuda"): mu, lxy, lrz = model(x, a, z, h, r)
            mu, p = dense_prob(mu, lxy, lrz); m = mu[0].cpu().numpy().astype(np.float64, copy=True); q = p[0].cpu().numpy()
            del x, a, z, y, h, r, mu, lxy, lrz, p
            yield i, m, q
            del m, q


def kde_constants(data, records, volume):
    train_mean = np.zeros((4, len(data.z_edges)-1, len(data.y_edges)-1, len(data.x_edges)-1), np.float64)
    for i in map(int, data.splits["train"]):
        for g, z, y, x, n, _ in records[i]: train_mean[g, z, y, x] += n
    train_mean /= len(data.splits["train"]); vp = volume/volume.sum(); base, _ = prior_recent_rate(data.counts, data.splits["train"])
    return train_mean, vp, base


def kde_predictions(data, records, volume, sigma_xy_m, sigma_z_m=10, constants=None, ids=None):
    """KDE逐日生成器；近期9日先聚合，每日消费后释放全部三维临时量。"""
    train_mean, vp, base = kde_constants(data, records, volume) if constants is None else constants
    use = list(map(int, data.splits["validation"] if ids is None else ids))
    for i in use:
        v = train_mean.copy()
        for j in range(max(0, i-9), i):
            for g, z, y, x, n, _ in records[j]: v[g, z, y, x] += n
        # 先聚合近期事件再卷积；0m只关闭XY，Z卷积固定10m。
        s = gaussian_filter(v, sigma=(0, sigma_z_m/5., sigma_xy_m/5., sigma_xy_m/5.), mode="constant", cval=0., truncate=4.)
        del v; mass = s*(volume[None]/125.); del s; p = np.empty_like(mass)
        for g in range(4):
            q = mass[g]/mass[g].sum() if mass[g].sum() else vp
            p[g] = .99*q + .01*vp; p[g] /= p[g].sum()
        del mass
        yield i, base[i].astype(np.float64, copy=True), p
        del p


def evaluation_key(data, checkpoint_sha256, training_protocol_sha256, candidate, seed, case_ids, implementation_sha256):
    return {"evaluation_version": EVALUATION_VERSION, "checkpoint_sha256": checkpoint_sha256,
            "training_protocol_sha256": training_protocol_sha256, "candidate": candidate, "seed": seed,
            "source_sha256": data.metadata["source_sha256"], "validation_dates_sha256": hashlib.sha256("\n".join(str(data.days[i]) for i in data.splits["validation"]).encode()).hexdigest(),
            "metric_definition": "count+nll_xyz_xy_z+volume_budgets+ball_union_10_20+fixed_peaks+z_grid_mass_v1",
            "case_indices": list(map(int, case_ids)), "implementation_sha256": implementation_sha256}


def save_cases(path, cases):
    path = Path(path); tmp = Path(str(path)+".tmp.npz"); arrays={}
    meta=[]
    for j,(day,q) in enumerate(cases.items()): arrays[f"xy_{j}"]=q["xy"];meta.append({"date":day,"mu_cd":q["mu_cd"],"index":q["index"],"array":f"xy_{j}"})
    arrays["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False));np.savez_compressed(tmp, **arrays);tmp.replace(path)


def load_cases(path):
    with np.load(path, allow_pickle=False) as q:
        meta=json.loads(str(q["metadata_json"]));return {r["date"]:{"xy":q[r["array"]].copy(),"mu_cd":r["mu_cd"],"index":r["index"]} for r in meta}


def candidate_pass(row, ref):
    # 1e-12仅吸收十进制阈值的二进制浮点表示误差，不改变预定工程容差。
    eps = 1e-12
    checks = {"xyz_nll": float(row["xyz_nll_per_event"]) <= float(ref["xyz_nll_per_event"])+TOLERANCES["xyz_nll_nat_per_event"]+eps,
              "daily_mae": float(row["daily_mae"]) <= (eps if float(ref["daily_mae"]) == 0 else float(ref["daily_mae"])*TOLERANCES["daily_mae_factor"]+eps),
              "coverage_5pct": float(row["volume_coverage_5pct"])+eps >= float(ref["volume_coverage_5pct"])-TOLERANCES["coverage_absolute"],
              "coverage_10pct": float(row["volume_coverage_10pct"])+eps >= float(ref["volume_coverage_10pct"])-TOLERANCES["coverage_absolute"],
              "ball20": float(row["ball20_probability_mass"])+eps >= float(ref["ball20_probability_mass"])}
    return all(checks.values()), checks


def kde_candidate_pass(row, ref):
    """KDE按计划仅采用空间规则1/3/4；总量固定，不参与带宽选择。"""
    _, checks = candidate_pass(row, ref)
    checks.pop("daily_mae")
    return all(checks.values()), checks


def mean_rows(rows):
    out=[]
    for cand in dict.fromkeys(r["candidate"] for r in rows):
        for lev in (*LEVELS, "C+D"):
            z=[r for r in rows if r["candidate"]==cand and r["level"]==lev]; q={"candidate":cand,"level":lev,"seeds":",".join(map(str,[r["seed"] for r in z]))}
            for k in z[0]:
                if k in ("candidate","seed","level") or isinstance(z[0][k],str): continue
                q[k+"_mean"]=float(np.mean([float(r[k]) for r in z]));q[k+"_min"]=float(np.min([float(r[k]) for r in z]));q[k+"_max"]=float(np.max([float(r[k]) for r in z]))
            out.append(q)
    return out
