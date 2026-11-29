# 自适应估计全局统一的最佳 radius_scale（无手调阈值，基于覆盖-碰撞权衡）
from __future__ import annotations

import os
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from utils2 import load_csv, normalize_df_minmax


def _to_idx01(a: np.ndarray, grid: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return np.clip((a * (grid - 1)).astype(np.int32), 0, grid - 1)


def _kdtree(points: np.ndarray):
    try:
        from scipy.spatial import cKDTree as KDTree  # type: ignore
        return KDTree(points.astype(np.float32))
    except Exception:
        return None


def _nn_median_px(tree, points: np.ndarray) -> Optional[float]:
    if tree is None or len(points) < 2:
        return None
    dists, _ = tree.query(points.astype(np.float32), k=2, workers=-1)
    nn = dists[:, 1]
    return float(np.median(nn)) if nn.size else None


def _radius_search_pairs(tree, points: np.ndarray, r_max: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回邻接对 (i,j, dist_ij)，仅 i<j，距离<=r_max
    """
    if tree is None:
        # 退化：小样本暴力
        n = len(points)
        if n == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        dists = []
        I = []
        J = []
        for i in range(n):
            di = np.sqrt(((points[i+1:] - points[i])**2).sum(axis=1))
            mask = di <= r_max
            js = np.where(mask)[0] + (i + 1)
            I.append(np.full(js.size, i, dtype=np.int32))
            J.append(js.astype(np.int32))
            dists.append(di[mask].astype(np.float32))
        if not dists:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        return np.concatenate(I), np.concatenate(J), np.concatenate(dists)
    # KDTree 半径查询
    neigh = tree.query_ball_point(points.astype(np.float32), r=r_max, workers=-1)
    I_list: List[int] = []
    J_list: List[int] = []
    D_list: List[float] = []
    for i, js in enumerate(neigh):
        for j in js:
            if j <= i:
                continue
            I_list.append(i)
            J_list.append(j)
            D_list.append(float(np.linalg.norm(points[i] - points[j])))
    if not I_list:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.asarray(I_list, dtype=np.int32), np.asarray(J_list, dtype=np.int32), np.asarray(D_list, dtype=np.float32)


def _build_plane_points(df_norm: pd.DataFrame, axis: str, grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回：points[N,2](u=t像素, v=axis像素), e_norm[N]
    """
    u = _to_idx01(pd.to_numeric(df_norm["t_norm"], errors="coerce").to_numpy(), grid)
    v = _to_idx01(pd.to_numeric(df_norm[axis], errors="coerce").to_numpy(), grid)
    e = pd.to_numeric(df_norm["e"], errors="coerce").to_numpy().astype(np.float32)
    pts = np.stack([u, v], axis=1).astype(np.float32)
    return pts, e


def estimate_global_radius_scale_adaptive(
    src_xyzet: str,
    src_all: str,
    grid: int = 256,
) -> Tuple[float, Dict]:
    # 读取与预处理
    df = load_csv(src_xyzet)
    if "e" in df.columns:
        df["e"] = pd.to_numeric(df["e"], errors="coerce").clip(lower=0.0)
        df["e"] = np.log10(1.0 + df["e"])
    cols = [c for c in ["x", "y", "z", "e"] if c in df.columns]
    df_norm, _ = normalize_df_minmax(df, cols)

    df2 = load_csv(src_all, encoding="gb2312")
    df2["日期"] = df2["日期"].astype(str).str.strip()
    df2["时间"] = df2["时间"].astype(str).str.strip()
    dt = pd.to_datetime(df2["日期"] + " " + df2["时间"], errors="coerce")
    mask = ~dt.isna()
    df_norm = df_norm.loc[mask].reset_index(drop=True)
    dt = dt.loc[mask].reset_index(drop=True)
    df_norm["_date"] = dt.dt.strftime("%Y-%m-%d")

    # t 按日归一化
    t_num = pd.to_numeric(df["t"], errors="coerce").loc[mask].reset_index(drop=True)
    def _norm_group(s: pd.Series) -> pd.Series:
        vmin = float(np.nanmin(s)); vmax = float(np.nanmax(s))
        den = vmax - vmin
        if not np.isfinite(den) or den <= 0:
            return pd.Series(np.zeros_like(s, dtype=np.float32), index=s.index)
        return ((s - vmin) / den).astype(np.float32)
    df_norm["t_norm"] = pd.to_numeric(t_num, errors="coerce")
    df_norm["t_norm"] = df_norm.groupby("_date")["t_norm"].transform(_norm_group)

    # 三平面数据
    planes = {}
    for ax in ("x", "y", "z"):
        if ax in df_norm.columns:
            P, E = _build_plane_points(df_norm, ax, grid)
            planes[ax] = {"P": P, "E": E, "tree": _kdtree(P)}
    if not planes:
        raise ValueError("缺少 x/y/z 列，无法估计半径")

    # 能量参考（固定分位，不暴露超参）
    e_all = np.concatenate([v["E"] for v in planes.values()])
    e_pos = e_all[e_all > 0]
    e_ref = float(np.quantile(e_pos, 0.75)) if e_pos.size else 0.5
    e_ref = max(e_ref, 1e-3)

    # 以 NN 中位数给出中心像素半径 r_center_px
    nn_meds = []
    for v in planes.values():
        med = _nn_median_px(v["tree"], v["P"])
        if med and np.isfinite(med) and med > 0:
            nn_meds.append(med)
    if nn_meds:
        nn_med_global = float(np.median(nn_meds))
        r_center = 0.45 * nn_med_global
    else:
        nn_med_global = None
        # 密度回退：平均每点面积 -> 等效半径
        N = max(len(df_norm), 1)
        target_area = 0.35 * (grid * grid) / N
        r_center = float(np.sqrt(max(target_area, 1.0) / np.pi))

    # 数据驱动的像素半径下限：避免过小（至少覆盖到最近邻的~35%）
    r_floor = max(2.0, 0.35 * nn_med_global) if nn_med_global else 2.0
    s_floor = float(r_floor / (e_ref * grid))

    # 候选搜索区间（数据驱动）
    r_min = max(r_floor, 0.6 * r_center)
    r_max = min(grid * 0.25, 1.6 * r_center)
    if r_max <= r_min:
        r_max = r_min + 1.0
    # 对应的 scale 区间
    s_min = float(r_min / (e_ref * grid))
    s_max = float(r_max / (e_ref * grid))
    # 确保不低于数据驱动下限
    s_min = max(s_min, s_floor)
    s_grid = np.linspace(s_min, s_max, 25, dtype=np.float32)

    # 预计算：每平面内邻接对(在最大半径下)
    r_search_max = float(s_max * grid)  # 对 ei<=1，最大半径不超过 s_max*grid
    for v in planes.values():
        I, J, D = _radius_search_pairs(v["tree"], v["P"], r_search_max)
        v["pairs"] = (I, J, D)

    # 目标：J(s)=coverage(s)-collision(s)
    def eval_J(s: float) -> Tuple[float, Dict]:
        cov_num = 0.0
        cov_den = 0.0
        col_num = 0.0
        col_den = 0.0
        for v in planes.values():
            P, E = v["P"], v["E"]
            I, J, D = v["pairs"]
            n = len(P)
            if n == 0:
                continue
            # coverage：小能量点被更大能量点覆盖（权重=1-e）
            w_j = (1.0 - E).clip(0.0, 1.0)
            cov_den += float(w_j.sum())

            if I.size:
                Ei = E[I]; Ej = E[J]
                # 仅考虑 Ei>Ej 的方向（更大覆盖更小）
                mask_dir = Ei > Ej
                if mask_dir.any():
                    I2 = I[mask_dir]; J2 = J[mask_dir]; D2 = D[mask_dir]; Ei2 = Ei[mask_dir]; Ej2 = Ej[mask_dir]
                    # 对每个 j，是否存在任一 i 使 D <= r_i
                    r_i = s * grid * Ei2
                    covered_pair = D2 <= r_i
                    if covered_pair.any():
                        # 聚合到每个 j 是否被覆盖
                        jj = J2[covered_pair]
                        if jj.size:
                            covered_j = np.zeros(n, dtype=np.int32)
                            np.add.at(covered_j, jj, 1)
                            covered_j = (covered_j > 0).astype(np.float32)
                            cov_num += float((covered_j * w_j).sum())

            # collision：中高能量点之间相交（权重=min(ei,ej)）
            if I.size:
                Ei = E[I]; Ej = E[J]
                w_pair = np.minimum(Ei, Ej)  # 权重
                col_den += float(w_pair.sum()) + 1e-8
                r_pair = s * grid * np.maximum(Ei, Ej)
                collide = D <= r_pair
                if collide.any():
                    col_num += float(w_pair[collide].sum())
        # 归一化
        cov = (cov_num / cov_den) if cov_den > 0 else 0.0
        col = (col_num / col_den) if col_den > 0 else 0.0
        J = cov - col
        return J, {"coverage": cov, "collision": col}

    best = None
    best_metrics = {}
    for s in s_grid:
        Jv, mets = eval_J(float(s))
        if (best is None) or (Jv > best[0]) or (np.isclose(Jv, best[0]) and abs(s - (r_center / (e_ref * grid))) < abs(best[1] - (r_center / (e_ref * grid)))):
            best = (Jv, float(s))
            best_metrics = mets

    # 结果不低于数据下限
    radius_scale = float(best[1]) if best else float(r_center / (e_ref * grid))
    if radius_scale < s_floor:
        radius_scale = s_floor
        best_metrics["clamped_low"] = True
    r_pix_ref = radius_scale * e_ref * grid

    diag = {
        "grid": grid,
        "e_ref_q75": e_ref,
        "nn_med_px": (nn_med_global if nn_med_global is not None else None),
        "r_center_px": r_center,
        "r_floor_px": r_floor,
        "s_floor": s_floor,
        "search_s_min": float(s_min),
        "search_s_max": float(s_max),
        "best_J": float(best[0]) if best else None,
        "coverage": float(best_metrics.get("coverage", 0.0)),
        "collision": float(best_metrics.get("collision", 0.0)),
        "clamped_low": bool(best_metrics.get("clamped_low", False)),
        "r_pix_at_e_ref": float(r_pix_ref),
        "num_points": int(len(df_norm)),
        "per_plane_counts": {ax: int(len(v["P"])) for ax, v in planes.items()},
    }
    return radius_scale, diag


def main():
    src_xyzet = r"e:\workspace\python3\chazhi2\data\7303_xyzet_rotated.csv"
    src_all   = r"e:\workspace\python3\chazhi2\data\7303_all.csv"
    daily_dir = r"e:\workspace\python3\chazhi2\daily"
    os.makedirs(os.path.join(daily_dir, "info"), exist_ok=True)

    radius_scale, diag = estimate_global_radius_scale_adaptive(
        src_xyzet=src_xyzet,
        src_all=src_all,
        grid=256,
    )

    print(f"global radius_scale = {radius_scale:.6f}  (r_pix@q75 ≈ {diag['r_pix_at_e_ref']:.2f}px)")
    print("diagnostics:", {k: diag[k] for k in ["coverage", "collision", "best_J", "r_center_px"]})

    # out_json = os.path.join(daily_dir, "info", "radius_scale_adaptive.json")
    # with open(out_json, "w", encoding="utf-8") as f:
    #     json.dump({"radius_scale": radius_scale, **diag}, f, ensure_ascii=False, indent=2)
    # print(f"已写出: {out_json}")


if __name__ == "__main__":
    main()