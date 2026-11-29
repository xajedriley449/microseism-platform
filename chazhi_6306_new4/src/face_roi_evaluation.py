"""face_roi_evaluation_v1 的纯评价工具。

本模块不训练模型；工作面只定义评价索引和一个训练期拟合的简单空间参照。
"""
from __future__ import annotations

import csv, hashlib, json, math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = (100, 200, 300)
GLOBAL_BUDGETS = (.001, .0025, .005, .01, .025, .05, .10)
ROI_BUDGETS = (.01, .025, .05, .10)
FIXED_BUDGETS = (100_000., 500_000., 1_000_000.)
LEVELS = {"C": (2,), "D": (3,), "C+D": (2, 3)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = Path(path); tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, restval="NA")
        w.writeheader()
        if rows: w.writerows(rows)
    tmp.replace(path)


def atomic_json(path, value):
    path = Path(path); tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf8")
    tmp.replace(path)


def volume_grid(data):
    return np.broadcast_to(np.diff(data.z_edges)[:, None, None] *
                           np.diff(data.y_edges)[None, :, None] *
                           np.diff(data.x_edges)[None, None, :],
                           (len(data.z_edges)-1, len(data.y_edges)-1,
                            len(data.x_edges)-1)).copy()


def load_face_rows(path=ROOT/"data/reference/mining_positions_calibrated.csv"):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {r["source_day"]: r for r in csv.DictReader(f)}


def dminus1_face(target_day, rows):
    d = date.fromisoformat(str(target_day)) - timedelta(days=1)
    source_day = d.isoformat(); r = rows.get(source_day)
    if r is None:
        return {"valid": False, "position_source_day": source_day,
                "invalid_reason": "missing_D_minus_1_row"}
    if r.get("chainage_status") != "reported_valid":
        return {"valid": False, "position_source_day": source_day,
                "invalid_reason": "D_minus_1_not_reported_valid",
                "chainage_status": r.get("chainage_status", "")}
    try:
        u, lo, hi = map(float, (r["face_u_m"], r["v_min_m"], r["v_max_m"]))
    except (ValueError, KeyError):
        return {"valid": False, "position_source_day": source_day,
                "invalid_reason": "D_minus_1_geometry_non_numeric"}
    if not np.isfinite([u, lo, hi]).all() or hi <= lo:
        return {"valid": False, "position_source_day": source_day,
                "invalid_reason": "D_minus_1_geometry_invalid"}
    return {"valid": True, "position_source_day": source_day,
            "face_u_m": u, "v_min_m": lo, "v_max_m": hi,
            "chainage_status": r["chainage_status"],
            "position_kind": r.get("position_kind", ""),
            "survey_verified": r.get("survey_verified", ""),
            "available_at": r.get("available_at", "")}


def _axis_cells(edges, lo, hi):
    """连续闭区间与完整体素相交；返回吸附后的完整体素索引。"""
    edges = np.asarray(edges)
    lo = max(float(edges[0]), float(lo)); hi = min(float(edges[-1]), float(hi))
    if hi < lo: return np.zeros(len(edges)-1, bool)
    return (edges[:-1] <= hi) & (edges[1:] >= lo)


def roi_geometry(data, face, half_width):
    if not face["valid"]: return None
    design = (face["face_u_m"]-half_width, face["face_u_m"]+half_width,
              face["v_min_m"]-50., face["v_max_m"]+50.)
    xm = _axis_cells(data.x_edges, design[0], design[1])
    ym = _axis_cells(data.y_edges, design[2], design[3])
    mask = ym[:, None] & xm[None, :]
    xi, yi = np.flatnonzero(xm), np.flatnonzero(ym)
    return {"half_width_m": half_width, "xy_mask": mask,
            "design_x_min": design[0], "design_x_max": design[1],
            "design_y_min": design[2], "design_y_max": design[3],
            "voxel_x_min": float(data.x_edges[xi[0]]),
            "voxel_x_max": float(data.x_edges[xi[-1]+1]),
            "voxel_y_min": float(data.y_edges[yi[0]]),
            "voxel_y_max": float(data.y_edges[yi[-1]+1]),
            "clipped": bool(design[0] < data.x_edges[0] or
                            design[1] > data.x_edges[-1] or
                            design[2] < data.y_edges[0] or
                            design[3] > data.y_edges[-1])}


def event_inside(event, roi):
    return bool(roi["xy_mask"][event[2], event[3]])


def fit_face_reference(data, face_rows):
    dx, eta, samples = [], [], []
    missing = 0
    for i in map(int, data.splits["train"]):
        evs = [e for e in data.events[i] if e[0] in (2, 3)]
        if not evs: continue
        face = dminus1_face(data.days[i], face_rows)
        if not face["valid"]:
            missing += len(evs); continue
        width = face["v_max_m"] - face["v_min_m"]
        for e in evs:
            dx.append(e[6]-face["face_u_m"])
            eta.append((e[7]-face["v_min_m"])/width)
            samples.append({"date": str(data.days[i]), "source_row": e[5],
                            "dx_m": dx[-1], "eta": eta[-1],
                            "position_source_day": face["position_source_day"]})
    if len(dx) < 2:
        return {"constructible": False, "fitted_events": len(dx),
                "missing_position_events": missing}, samples
    return {"constructible": True, "fitted_events": len(dx),
            "missing_position_events": missing, "mean_dx_m": float(np.mean(dx)),
            "sd_dx_m": float(max(np.std(dx), 5.)),
            "mean_eta": float(np.mean(eta)),
            "sd_eta": float(max(np.std(eta), .02)),
            "ddof": 0, "sd_floors": {"dx_m": 5., "eta": .02}}, samples


def _axis_probability(edges, center, sd):
    a = np.diff(ndtr((np.asarray(edges, np.float64)-center)/sd))
    return a/a.sum()


def face_reference_probability(data, face, params):
    px = _axis_probability(data.x_edges, face["face_u_m"]+params["mean_dx_m"],
                           params["sd_dx_m"])
    width = face["v_max_m"]-face["v_min_m"]
    py = _axis_probability(data.y_edges,
                           face["v_min_m"]+width*params["mean_eta"],
                           width*params["sd_eta"])
    pz = np.diff(data.z_edges)/np.diff(data.z_edges).sum()
    p = pz[:, None, None]*py[None, :, None]*px[None, None, :]
    return p/p.sum()


def combine_levels(mu, p4, levels):
    levels = tuple(levels); rate = float(np.asarray(mu)[list(levels)].sum())
    if rate > 0:
        p = sum(float(mu[g])*np.asarray(p4[g], np.float64) for g in levels)/rate
    else:
        p = sum(np.asarray(p4[g], np.float64) for g in levels)/len(levels)
    p /= p.sum()
    return rate, p


def tie_fraction_selection(prob, volume, budget_m3, eligible=None):
    """返回各体素纳入比例；相等密度边界组按体积同比例纳入。"""
    p = np.asarray(prob, np.float64).ravel(); v = np.asarray(volume, np.float64).ravel()
    ok = v > 0
    if eligible is not None: ok &= np.asarray(eligible, bool).ravel()
    ids = np.flatnonzero(ok); total = float(v[ids].sum())
    if budget_m3 < -1e-9 or budget_m3 > total+1e-9: return None
    budget_m3 = min(max(float(budget_m3), 0.), total)
    density = p[ids]/v[ids]
    order = np.argsort(-density, kind="stable"); ids = ids[order]; density = density[order]
    out = np.zeros_like(p)
    if budget_m3 == 0 or not len(ids): return out.reshape(prob.shape)
    cum = np.cumsum(v[ids]); k = min(int(np.searchsorted(cum, budget_m3, side="left")), len(ids)-1)
    boundary = density[k]
    before = density > boundary; tied = density == boundary
    out[ids[before]] = 1.
    remain = budget_m3-float(v[ids[before]].sum())
    out[ids[tied]] = min(max(remain/float(v[ids[tied]].sum()), 0.), 1.)
    return out.reshape(prob.shape)


def coverage(events, fractions):
    return float(sum(e[4]*fractions[e[1], e[2], e[3]] for e in events))


def poisson_nll(mu, n):
    if mu == 0: return 0. if n == 0 else math.inf
    return float(mu-n*math.log(mu)+math.lgamma(n+1))


def evaluate_distribution(method, seed, day, level, rate, prob, events, volume,
                          rois, position_valid=True):
    """评价一个日×能级分布，返回日级次数/位置行及预算贡献行。"""
    prob = np.asarray(prob, np.float64); prob /= prob.sum()
    n_all = float(sum(e[4] for e in events)); rows = []; budgets = []
    pos_full = -sum(e[4]*math.log(max(float(prob[e[1],e[2],e[3]]), 1e-300)) for e in events)
    base = {"method": method, "seed": seed, "date": str(day), "level": level,
            "N_all": n_all, "mu_all": rate, "full_count_poisson_nll": poisson_nll(rate,n_all),
            "full_position_nll_sum": pos_full if n_all else "NA"}
    rows.append({**base, "window": "full", "N_in": n_all, "N_out": 0,
                 "mu_in": rate, "mu_out": 0., "p_R": 1.})
    if n_all:
        for q in GLOBAL_BUDGETS:
            frac = tie_fraction_selection(prob, volume, q*volume.sum())
            budgets.append({"method":method,"seed":seed,"date":str(day),"level":level,
                            "scope":"full","window":"full","budget_kind":"fraction",
                            "budget":q,"budget_m3":q*volume.sum(),"N_denominator":n_all,
                            "expected_hits":coverage(events,frac)})
    for w, roi in rois.items():
        mask3 = np.broadcast_to(roi["xy_mask"][None], prob.shape)
        inside = [e for e in events if event_inside(e, roi)]; outside = [e for e in events if not event_inside(e,roi)]
        n_in = float(sum(e[4] for e in inside)); n_out = float(sum(e[4] for e in outside))
        p_r = float(prob[mask3].sum()); mu_in = rate*p_r; mu_out = rate-mu_in
        cond = prob/p_r if p_r > 0 else np.zeros_like(prob)
        cond_nll = (-sum(e[4]*math.log(max(float(cond[e[1],e[2],e[3]]),1e-300)) for e in inside)
                    if n_in and p_r > 0 else (math.inf if n_in else "NA"))
        uniform = volume/float(volume[mask3].sum())
        info = (sum(e[4]*math.log(max(float(cond[e[1],e[2],e[3]]),1e-300)/
                                   float(uniform[e[1],e[2],e[3]])) for e in inside)
                if n_in and p_r > 0 else (float("-inf") if n_in else "NA"))
        rows.append({**base,"window":f"W{w}","N_in":n_in,"N_out":n_out,
                     "mu_in":mu_in,"mu_out":mu_out,"p_R":p_r,
                     "roi_count_poisson_nll":poisson_nll(mu_in,n_in),
                     "outside_count_poisson_nll":poisson_nll(mu_out,n_out),
                     "conditional_position_nll_sum":cond_nll,
                     "information_gain_sum":info,
                     "decomposition_error": (abs(pos_full + n_in*math.log(max(p_r,1e-300)) - cond_nll)
                                               if n_all==n_in and n_in and np.isfinite(cond_nll) else "NA")})
        if n_in:
            eligible = mask3
            vr = float(volume[mask3].sum())
            for q in ROI_BUDGETS:
                frac=tie_fraction_selection(prob,volume,q*vr,eligible)
                budgets.append({"method":method,"seed":seed,"date":str(day),"level":level,
                                "scope":"roi","window":f"W{w}","budget_kind":"fraction",
                                "budget":q,"budget_m3":q*vr,"N_denominator":n_in,
                                "N_all_denominator":n_all,"expected_hits":coverage(inside,frac),
                                "expected_hits_over_N_all":coverage(inside,frac)})
            for b in FIXED_BUDGETS:
                frac=tie_fraction_selection(prob,volume,b,eligible)
                budgets.append({"method":method,"seed":seed,"date":str(day),"level":level,
                                "scope":"roi","window":f"W{w}","budget_kind":"fixed_m3",
                                "budget":b,"budget_m3":b,"N_denominator":n_in,
                                "N_all_denominator":n_all,"expected_hits":coverage(inside,frac) if frac is not None else "NA",
                                "expected_hits_over_N_all":coverage(inside,frac) if frac is not None else "NA",
                                "valid_budget":frac is not None,
                                "invalid_reason":"NA" if frac is not None else "budget_exceeds_ROI"})
    return rows, budgets