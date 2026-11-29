# 提取 daily/tx,ty,tz 每日图中的事件峰值，合并为 xyzte，并与原始数据对比
import json
import os
import re
from typing import List, Tuple, Dict, Optional

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")
matplotlib.rcParams['font.family'] = 'SimHei'  # 或其他支持中文的字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号'-'显示为方块的问题

# 可选 CUDA
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cpx_nd
    from cupyx.scipy import signal as cpx_signal
    HAS_CUDA = True
except Exception:
    HAS_CUDA = False

try:
    from scipy import signal as sp_signal
    from scipy import ndimage as sp_nd
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

def _as_xp(arr, use_cuda: bool):
    if use_cuda and HAS_CUDA:
        return cp.asarray(arr)
    return np.asarray(arr)

def _to_np(arr):
    return arr.get() if hasattr(arr, "get") else np.asarray(arr)

def _disk_kernel(radius: int, xp):
    r = int(max(1, radius))
    s = 2 * r + 1
    y, x = xp.ogrid[-r:r+1, -r:r+1]
    mask = (x*x + y*y) <= (r*r)
    k = mask.astype(xp.float32)
    k_sum = k.sum()
    if k_sum > 0:
        k = k / k_sum
    return k

def _conv2_norm(img01, k, use_cuda: bool):
    # 正规化相关：conv(img,k)/conv(ones,k)，自动处理边缘
    xp = cp if (use_cuda and HAS_CUDA) else np
    if use_cuda and HAS_CUDA:
        conv = cpx_signal.fftconvolve
    else:
        if HAS_SCIPY:
            conv = sp_signal.fftconvolve
        else:
            # 退化：空间域卷积
            conv = lambda a,b,mode: sp_nd.convolve(a, b, mode="constant", cval=0.0) if HAS_SCIPY else _conv2_naive(a, b, mode)

    img = _as_xp(img01, use_cuda).astype(xp.float32)
    ones = xp.ones_like(img, dtype=xp.float32)
    num = conv(img, k, mode="same")
    den = conv(ones, k, mode="same")
    den = xp.maximum(den, xp.finfo(xp.float32).eps)
    resp = num / den
    return resp

def _conv2_naive(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    """
    Naive 2D convolution implementation for fallback when scipy is unavailable.
    """
    pad_y, pad_x = b.shape[0] // 2, b.shape[1] // 2
    padded_a = np.pad(a, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=0)
    result = np.zeros_like(a)
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            result[i, j] = np.sum(padded_a[i:i + b.shape[0], j:j + b.shape[1]] * b)
    return result

def _max_filter(arr, size: int, use_cuda: bool):
    xp = cp if (use_cuda and HAS_CUDA) else np
    if use_cuda and HAS_CUDA:
        return cpx_nd.maximum_filter(_as_xp(arr, True), size=size, mode="nearest")
    if HAS_SCIPY:
        return sp_nd.maximum_filter(np.asarray(arr), size=size, mode="nearest")
    # 退化：简单实现
    a = np.asarray(arr)
    k = size
    out = np.zeros_like(a)
    pad = k//2
    ap = np.pad(a, pad, mode="edge")
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i,j]=ap[i:i+k,j:j+k].max()
    return out

def load_gray01(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0

def load_radius_scale_from_info(daily_dir: str) -> Optional[float]:
    # 尝试读取自适应或普通估计结果
    for fn in ["radius_scale_adaptive.json", "radius_scale.json"]:
        p = os.path.join(daily_dir, "info", fn)
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if "radius_scale" in obj:
                    return float(obj["radius_scale"])
            except Exception:
                pass
    return None

def local_maxima_mask_gpu(arr_np: np.ndarray, thresh: float = 0.1) -> np.ndarray:
    """CUDA: 3x3 最大滤波得到局部极大值掩码，返回 numpy.bool_"""
    arr_cp = cp.asarray(arr_np, dtype=cp.float32)
    maxf = cpx_nd.maximum_filter(arr_cp, size=3, mode="nearest")
    mask = (arr_cp >= thresh) & (arr_cp >= maxf)
    mask = mask.get()
    # 清理边界
    if mask.ndim == 2:
        mask[0, :] = False; mask[-1, :] = False; mask[:, 0] = False; mask[:, -1] = False
    return mask

def local_maxima_mask_cpu(arr: np.ndarray, thresh: float = 0.1) -> np.ndarray:
    """CPU: 8 邻域比较得到局部极大值掩码"""
    H, W = arr.shape
    mask = np.ones((H, W), dtype=bool)
    mask[0, :] = False; mask[-1, :] = False; mask[:, 0] = False; mask[:, -1] = False
    mask &= (arr >= thresh)
    c = arr
    yy0, yy1, xx0, xx1 = 1, H - 1, 1, W - 1
    cc = c[yy0:yy1, xx0:xx1]
    m = (cc >= thresh)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = c[yy0+dy:yy1+dy, xx0+dx:xx1+dx]
            m &= (cc >= nb)
    out = np.zeros_like(mask)
    out[yy0:yy1, xx0:xx1] = m
    return out

def local_maxima_2d_fast(arr: np.ndarray, thresh: float = 0.1, use_cuda: bool = True) -> np.ndarray:
    """根据可用性选择 GPU/CPU 的局部极大值掩码"""
    if use_cuda and HAS_CUDA:
        try:
            return local_maxima_mask_gpu(arr, thresh=thresh)
        except Exception:
            pass
    return local_maxima_mask_cpu(arr, thresh=thresh)

def nms_peaks(arr: np.ndarray, peaks_mask: np.ndarray, min_dist: int = 3, topk: Optional[int] = None) -> List[Tuple[int, int, float]]:
    """
    非极大值抑制：按强度从大到小选择峰，剔除欧氏距离<min_dist的邻近峰。
    返回[(row,col,val), ...]
    """
    ys, xs = np.where(peaks_mask)
    vals = arr[ys, xs]
    order = np.argsort(-vals)
    ys = ys[order]; xs = xs[order]; vals = vals[order]
    selected: List[Tuple[int, int, float]] = []
    for y, x, v in zip(ys, xs, vals):
        ok = True
        for yy, xx, _ in selected:
            if (yy - y) ** 2 + (xx - x) ** 2 < (min_dist ** 2):
                ok = False
                break
        if ok:
            selected.append((int(y), int(x), float(v)))
            if topk is not None and len(selected) >= topk:
                break
    return selected

def peaks_from_plane_disk(
    img: np.ndarray,
    axis_name: str,
    grid: int = 256,
    origin: str = "upper",
    radius_scale: Optional[float] = None,
    radii: Optional[List[int]] = None,
    use_cuda: bool = True,
    nms_dist_px: Optional[int] = None,
    topk: Optional[int] = None,
    resp_thresh_rel: float = 0.3,  # 相对响应阈值（相对全图最大）
) -> List[Dict]:
    """
    基于圆盘模板多尺度匹配的峰值提取，鲁棒于边缘与重叠
    返回字典含: row,col,score,radius_px,e_norm_est,t_norm,coord_norm
    """
    H, W = img.shape
    # 候选半径集合：若未指定，从 radius_scale 推导（三档能量）
    if radii is None:
        if radius_scale is not None:
            qs = [0.4, 0.7, 0.9]
            radii = sorted({int(np.clip(radius_scale * q * grid, 2, grid//3)) for q in qs})
        else:
            # 无先验时用经验档
            radii = [3, 5, 7, 9, 12]
    if not radii:
        return []
    xp = cp if (use_cuda and HAS_CUDA) else np

    # 多尺度响应与取最大半径
    resp_max = np.full((H, W), -1.0, dtype=np.float32)
    rad_map = np.zeros((H, W), dtype=np.int16)
    for r in radii:
        k = _disk_kernel(r, xp)
        resp = _to_np(_conv2_norm(img, k, use_cuda=use_cuda))
        better = resp > resp_max
        resp_max[better] = resp[better]
        rad_map[better] = r

    # 阈值与 NMS
    thr = float(resp_max.max()) * float(resp_thresh_rel)
    cand = (resp_max >= thr)
    win = int(max(3, (nms_dist_px if nms_dist_px else max(3, int(np.median(radii)//2)))))
    mx = _to_np(_max_filter(resp_max, size=win, use_cuda=use_cuda))
    peaks_mask = cand & (resp_max >= mx)  # 允许边缘

    ys, xs = np.where(peaks_mask)
    vals = resp_max[ys, xs]
    order = np.argsort(-vals)
    ys = ys[order]; xs = xs[order]; vals = vals[order]
    rows: List[Dict] = []
    for i,(y,x,v) in enumerate(zip(ys, xs, vals)):
        if topk is not None and i >= topk:
            break
        r_px = int(rad_map[y,x])
        # 按半径反推能量估计
        if radius_scale:
            e_est = float(np.clip(r_px / (radius_scale * grid + 1e-8), 0.0, 1.0))
        else:
            e_est = float(np.clip(img[y,x], 0.0, 1.0))
        t_norm = (x + 0.5) / W
        coord_norm = (y + 0.5) / H
        if origin.lower() == "lower":
            coord_norm = 1.0 - coord_norm
        rows.append({
            "axis": axis_name,
            "row": int(y),
            "col": int(x),
            "score": float(v),
            "radius_px": int(r_px),
            "val_norm": float(np.clip(e_est, 0.0, 1.0)),
            "t_col": int(x),
            "t_norm": float(np.clip(t_norm, 0.0, 1.0)),
            "coord_norm": float(np.clip(coord_norm, 0.0, 1.0)),
        })
    return rows

def peaks_from_plane(
    img: np.ndarray,
    axis_name: str,
    origin: str = "upper",
    thresh: float = 0.1,
    min_dist: int = 3,
    use_cuda: bool = True,
    method: str = "disk",
    grid: int = 256,
    radius_scale: Optional[float] = None,
) -> List[Dict]:
    """
    选择提取方式：'disk' 使用圆盘匹配(推荐)；'local' 使用8邻域局部极大值
    """
    if method == "disk":
        return peaks_from_plane_disk(
            img=img, axis_name=axis_name, grid=grid, origin=origin,
            radius_scale=radius_scale, radii=None, use_cuda=use_cuda,
            nms_dist_px=None, topk=None, resp_thresh_rel=0.3
        )
    # fallback: 原有局部极大值法（允许边缘）
    if use_cuda and HAS_CUDA:
        maxf = cpx_nd.maximum_filter(_as_xp(img, True), size=3, mode="nearest"); resp = _to_np(maxf)
    else:
        maxf = sp_nd.maximum_filter(img, size=3, mode="nearest") if HAS_SCIPY else img
        resp = np.asarray(maxf)
    peaks_mask = (img >= thresh) & (img >= resp)
    ys, xs = np.where(peaks_mask)
    rows = []
    H, W = img.shape
    for y, x in zip(ys, xs):
        t_norm = (x + 0.5) / W
        coord_norm = (y + 0.5) / H
        if origin.lower() == "lower":
            coord_norm = 1.0 - coord_norm
        rows.append({
            "axis": axis_name, "row": int(y), "col": int(x),
            "val_norm": float(np.clip(img[y,x], 0.0, 1.0)),
            "t_col": int(x), "t_norm": float(np.clip(t_norm, 0.0, 1.0)),
            "coord_norm": float(np.clip(coord_norm, 0.0, 1.0)),
        })
    rows.sort(key=lambda d: d["t_col"])
    return rows


def match_events_by_t(tx_peaks: List[Dict], ty_peaks: List[Dict], tz_peaks: List[Dict], tol_t: int = 2) -> List[Dict]:
    """
    基于t轴像素列近邻匹配 tx/ty/tz 峰，贪心生成完整事件
    tol_t: 允许的列差容差（像素）
    """
    used_y = np.zeros(len(ty_peaks), dtype=bool)
    used_z = np.zeros(len(tz_peaks), dtype=bool)
    events: List[Dict] = []

    def nearest(peaks: List[Dict], used: np.ndarray, t_col: int) -> Optional[int]:
        idxs = [i for i, p in enumerate(peaks) if (not used[i]) and abs(p["t_col"] - t_col) <= tol_t]
        if not idxs:
            return None
        # 最小列差优先，其次强度大
        idxs.sort(key=lambda i: (abs(peaks[i]["t_col"] - t_col), -peaks[i]["val_norm"]))
        return idxs[0]

    for px in tx_peaks:
        iy = nearest(ty_peaks, used_y, px["t_col"])
        iz = nearest(tz_peaks, used_z, px["t_col"])
        if iy is None or iz is None:
            continue
        used_y[iy] = True
        used_z[iz] = True
        py = ty_peaks[iy]
        pz = tz_peaks[iz]
        e_mean = float(np.clip(np.mean([px["val_norm"], py["val_norm"], pz["val_norm"]]), 0.0, 1.0))
        events.append({
            "t_norm": px["t_norm"],
            "x_norm": px["coord_norm"],
            "y_norm": py["coord_norm"],
            "z_norm": pz["coord_norm"],
            "e_norm": e_mean,
            "t_col": px["t_col"],
        })
    return events


def list_dates(daily_dir: str) -> List[str]:
    """列出 daily/tx 下的日期文件名（YYYY-MM-DD.png），并取 tx/ty/tz 共同日期交集"""
    tx_dir = os.path.join(daily_dir, "tx")
    ty_dir = os.path.join(daily_dir, "ty")
    tz_dir = os.path.join(daily_dir, "tz")
    def names(d):
        if not os.path.isdir(d):
            return set()
        return set(re.sub(r"\.png$", "", f) for f in os.listdir(d) if f.endswith(".png"))
    s = names(tx_dir) & names(ty_dir) & names(tz_dir)
    return sorted(s)


def extract_from_daily(daily_dir: str, grid: int = 256, origin_in_files: str = "upper",
                       thresh: float = 0.1, min_dist: int = 3, tol_t: int = 2,
                       use_cuda: bool = True,
                       peak_method: str = "disk",
                       radius_scale: Optional[float] = None) -> pd.DataFrame:
    """
    提取每日事件，合并为 x,y,z,t,e 的归一化结果
    返回列：date,t_norm,x_norm,y_norm,z_norm,e_norm,radius_px
    """
    if radius_scale is None:
        radius_scale = load_radius_scale_from_info(daily_dir)
    dates = list_dates(daily_dir)
    rows: List[Dict] = []
    for d in dates:
        img_tx = load_gray01(os.path.join(daily_dir, "tx", f"{d}.png"))
        img_ty = load_gray01(os.path.join(daily_dir, "ty", f"{d}.png"))
        img_tz = load_gray01(os.path.join(daily_dir, "tz", f"{d}.png"))

        tx_peaks = peaks_from_plane(img_tx, "x", origin=origin_in_files, thresh=thresh, min_dist=min_dist,
                                    use_cuda=use_cuda, method=peak_method, grid=grid, radius_scale=radius_scale)
        ty_peaks = peaks_from_plane(img_ty, "y", origin=origin_in_files, thresh=thresh, min_dist=min_dist,
                                    use_cuda=use_cuda, method=peak_method, grid=grid, radius_scale=radius_scale)
        tz_peaks = peaks_from_plane(img_tz, "z", origin=origin_in_files, thresh=thresh, min_dist=min_dist,
                                    use_cuda=use_cuda, method=peak_method, grid=grid, radius_scale=radius_scale)

        events = match_events_by_t(tx_peaks, ty_peaks, tz_peaks, tol_t=tol_t)
        for ev in events:
            # e_norm 取三平面的均值（若有）
            e_vals = []
            for lst, key in [(tx_peaks,"x"),(ty_peaks,"y"),(tz_peaks,"z")]:
                # 找到同列最接近的那个峰，取其 val_norm
                if not lst: continue
                diffs = [abs(p["t_col"]-ev["t_col"]) for p in lst]
                i = int(np.argmin(diffs))
                if "val_norm" in lst[i]:
                    e_vals.append(lst[i]["val_norm"])
            e_mean = float(np.clip(np.mean(e_vals), 0.0, 1.0)) if e_vals else ev.get("e_norm", 0.0)
            rows.append({"date": d, **ev, "e_norm": e_mean})
    df = pd.DataFrame(rows, columns=["date", "t_norm", "x_norm", "y_norm", "z_norm", "e_norm", "t_col"])
    return df


def compute_global_stats_for_denorm(src_xyzet_csv: str) -> Dict[str, Tuple[float, float]]:
    """
    读取原始 xyzet 数据，按与渲染一致的方式得到全局 min/max:
      - e_raw -> e_log = log10(1+e_raw) 再取 min/max
      - x,y,z 直接取 min/max
    返回 dict: {'x':(min,max), 'y':..., 'z':..., 'e_log':(min,max)}
    """
    df = pd.read_csv(src_xyzet_csv)
    stats: Dict[str, Tuple[float, float]] = {}
    for c in ("x", "y", "z"):
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").to_numpy()
            stats[c] = (float(np.nanmin(vals)), float(np.nanmax(vals)))
    if "e" in df.columns:
        e_raw = pd.to_numeric(df["e"], errors="coerce").clip(lower=0.0).to_numpy()
        e_log = np.log10(1.0 + e_raw)
        stats["e_log"] = (float(np.nanmin(e_log)), float(np.nanmax(e_log)))
    return stats


def build_day_time_bounds(src_all_csv: str) -> pd.DataFrame:
    """
    从含“日期”“时间”的原始表构造每日时间范围
    返回列：date, dt_min, dt_max
    """
    df2 = pd.read_csv(src_all_csv, encoding="gb2312")
    df2["日期"] = df2["日期"].astype(str).str.strip()
    df2["时间"] = df2["时间"].astype(str).str.strip()
    dt = pd.to_datetime(df2["日期"] + " " + df2["时间"], errors="coerce")
    df2 = df2.loc[~dt.isna()].copy()
    df2["_date"] = dt.dt.strftime("%Y-%m-%d")
    df2["_dt"] = dt
    g = df2.groupby("_date")["_dt"]
    day = pd.DataFrame({"date": g.min().index})
    day["dt_min"] = g.min().values
    day["dt_max"] = g.max().values
    return day


def denorm_events(df_norm: pd.DataFrame, stats: Dict[str, Tuple[float, float]], day_bounds: pd.DataFrame) -> pd.DataFrame:
    """
    反归一化 xyz e，并将 t_norm 映射到每日时间范围得到 dt_est
    """
    out = df_norm.copy()
    # xyz
    for c in ("x", "y", "z"):
        cmin, cmax = stats[c]
        out[c] = cmin + out[f"{c}_norm"] * (cmax - cmin)
    # e
    emin, emax = stats["e_log"]
    e_log = emin + out["e_norm"] * (emax - emin)
    out["e"] = np.power(10.0, e_log) - 1.0
    # t -> dt
    day_bounds = day_bounds.set_index("date")
    tmins = []; tmaxs = []
    for d in out["date"]:
        if d in day_bounds.index:
            tmins.append(day_bounds.loc[d, "dt_min"])
            tmaxs.append(day_bounds.loc[d, "dt_max"])
        else:
            tmins.append(pd.NaT); tmaxs.append(pd.NaT)
    out["dt_min"] = tmins
    out["dt_max"] = tmaxs
    # 线性插值
    def lerp_time(r):
        if pd.isna(r["dt_min"]) or pd.isna(r["dt_max"]):
            return pd.NaT
        delta = (r["dt_max"] - r["dt_min"])
        return r["dt_min"] + pd.to_timedelta(r["t_norm"] * delta.total_seconds(), unit="s")
    out["dt_est"] = out.apply(lerp_time, axis=1)
    # 清理列
    keep = ["date", "dt_est", "t_norm", "x", "y", "z", "e", "e_norm"]
    return out[keep]


def prepare_original_with_dt(src_xyzet_csv: str, src_all_csv: str) -> pd.DataFrame:
    """
    组合原始 xyzet 与 日期时间，得到原始对照数据
    返回列：date, dt, x,y,z,e,t (若存在)
    注意：假设两个CSV按行一一对应（与渲染流程一致）
    """
    df1 = pd.read_csv(src_xyzet_csv)
    df2 = pd.read_csv(src_all_csv, encoding="gb2312")
    df2["日期"] = df2["日期"].astype(str).str.strip()
    df2["时间"] = df2["时间"].astype(str).str.strip()
    dt = pd.to_datetime(df2["日期"] + " " + df2["时间"], errors="coerce")
    mask = ~dt.isna()
    df1 = df1.loc[mask].reset_index(drop=True)
    dt = dt.loc[mask].reset_index(drop=True)
    date = dt.dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({"date": date, "dt": dt})
    for c in ("x", "y", "z", "e", "t"):
        if c in df1.columns:
            out[c] = pd.to_numeric(df1[c], errors="coerce")
    return out


def match_recon_to_original(recon: pd.DataFrame, original: pd.DataFrame, tol_seconds: int = 120) -> pd.DataFrame:
    """
    按日期分组，对 recon.dt_est 与 original.dt 做最近邻时间对齐（±tol_seconds）
    输出对比表与误差
    """
    recon = recon.copy()
    original = original.copy()
    recon = recon.dropna(subset=["dt_est"])
    original = original.dropna(subset=["dt"])
    # merge_asof 需要按键排序
    recon = recon.sort_values(["date", "dt_est"])
    original = original.sort_values(["date", "dt"])
    out_rows: List[pd.DataFrame] = []
    for d, grp_r in recon.groupby("date"):
        grp_o = original[original["date"] == d]
        if grp_o.empty:
            continue
        merged = pd.merge_asof(
            grp_r.sort_values("dt_est"),
            grp_o.sort_values("dt"),
            left_on="dt_est",
            right_on="dt",
            direction="nearest",
            tolerance=pd.to_timedelta(tol_seconds, unit="s"),
            suffixes=("_recon", "_orig"),
        )
        out_rows.append(merged)
    if not out_rows:
        return pd.DataFrame()
    comp = pd.concat(out_rows, ignore_index=True)

    # 健壮列名选择工具
    def pick(cols, candidates):
        for nm in candidates:
            if nm in cols:
                return nm
        return None

    # 误差列：优先使用 *_recon 与 *_orig
    for c in ("x", "y", "z", "e"):
        left = pick(comp.columns, [f"{c}_recon", c])
        right = pick(comp.columns, [f"{c}_orig"])
        if left is not None and right is not None:
            comp[f"{c}_err"] = comp[left] - comp[right]

    # 时间误差
    if "dt_est" in comp.columns and "dt" in comp.columns:
        comp["dt_err_s"] = (comp["dt_est"] - comp["dt"]).dt.total_seconds()

    return comp

def _plot_one_day(orig: pd.DataFrame, recon: pd.DataFrame, title: str, out_path: str):
    """在同一图中绘制 tx/ty/tz/te 折线对比"""
    cols = [("x", "t-x"), ("y", "t-y"), ("z", "t-z"), ("e", "t-e")]
    # 仅保留存在的列
    cols = [(c, lab) for c, lab in cols if c in orig.columns and c in recon.columns]
    if not cols:
        return
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 2.6 * len(cols)), sharex=True, dpi=150)
    if len(cols) == 1:
        axes = [axes]
    # 时间轴
    if "dt" in orig.columns:
        t1 = orig["dt"]
    else:
        t1 = orig["dt_est"] if "dt_est" in orig.columns else None
    t2 = recon["dt_est"] if "dt_est" in recon.columns else (recon["dt"] if "dt" in recon.columns else None)

    for ax, (c, lab) in zip(axes, cols):
        if t1 is not None and c in orig.columns and not orig.empty:
            ax.plot(t1, orig[c], "-", color="#1f77b4", lw=1.2, label=f"原始 {c}")
            ax.scatter(t1, orig[c], s=6, color="#1f77b4", alpha=0.7)
        if t2 is not None and c in recon.columns and not recon.empty:
            ax.plot(t2, recon[c], "-", color="#d62728", lw=1.2, label=f"提取 {c}")
            ax.scatter(t2, recon[c], s=8, color="#d62728", alpha=0.9)
        ax.set_ylabel(lab)
        ax.grid(True, ls=":", alpha=0.3)
        ax.legend(loc="best", fontsize=9)
    axes[0].set_title(title)
    # 统一时间格式
    if t1 is not None or t2 is not None:
        axx = axes[-1]
        axx.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M:%S"))
        fig.autofmt_xdate()
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def plot_compare_lines(df_orig: pd.DataFrame, df_recon: pd.DataFrame, out_dir: str, per_date: bool = True, also_all: bool = True):
    """
    可视化对比：原始 vs 提取 的 t-x/t-y/t-z/t-e 折线
    - per_date: 按“date”分别输出
    - also_all: 额外输出全量合并图
    """
    os.makedirs(out_dir, exist_ok=True)
    # 只保留有效时间并排序
    o = df_orig.copy()
    r = df_recon.copy()
    if "dt" in o.columns:
        o = o.dropna(subset=["dt"]).sort_values(["date", "dt"])
    if "dt_est" in r.columns:
        r = r.dropna(subset=["dt_est"]).sort_values(["date", "dt_est"])

    if per_date and "date" in o.columns and "date" in r.columns:
        dates = sorted(set(o["date"]).intersection(set(r["date"])))
        for d in dates:
            oo = o[o["date"] == d]
            rr = r[r["date"] == d]
            if oo.empty and rr.empty:
                continue
            _plot_one_day(oo, rr, title=f"原始 vs 提取 折线对比 - {d}", out_path=os.path.join(out_dir, f"compare_{d}.png"))

    if also_all:
        _plot_one_day(o, r, title="原始 vs 提取 折线对比 - 全量", out_path=os.path.join(out_dir, "compare_all.png"))


def main():
    # 路径配置
    daily_dir = r"e:\workspace\python3\chazhi2\daily"
    src_xyzet = r"e:\workspace\python3\chazhi2\data\7303_xyzet_rotated.csv"
    src_all = r"e:\workspace\python3\chazhi2\data\7303_all.csv"

    # 1) 从日图提取并合并为 xyzte（归一化）
    df_norm = extract_from_daily(
        daily_dir=daily_dir,
        grid=256,
        origin_in_files="upper",  # 若保存时使用了 origin="lower"，这里改为 "lower"
        thresh=0.08,              # 能量阈值，视图像强度调整
        min_dist=1, # 3              # 峰间最小像素距离
        tol_t=3, # 2                 # t列匹配容差
        use_cuda=True,            # 优先使用 CUDA 加速
    )
    os.makedirs(os.path.join(daily_dir, "info"), exist_ok=True)
    df_norm.to_csv(os.path.join(daily_dir, "info", "recon_norm_xyzte.csv"), index=False, encoding="utf-8")

    # 2) 反归一化到原单位并估计发震时间
    stats = compute_global_stats_for_denorm(src_xyzet)
    day_bounds = build_day_time_bounds(src_all)
    df_recon = denorm_events(df_norm, stats, day_bounds)
    df_recon.to_csv(os.path.join(daily_dir, "info", "recon_xyzte_denorm.csv"), index=False, encoding="utf-8")

    # 3) 原始数据准备 + 对齐比较
    df_orig = prepare_original_with_dt(src_xyzet, src_all)
    comp = match_recon_to_original(df_recon, df_orig, tol_seconds=120)
    comp.to_csv(os.path.join(daily_dir, "info", "compare_recon_vs_original.csv"), index=False, encoding="utf-8")

     # 4) 可视化对比折线
    plots_dir = os.path.join(daily_dir, "info", "plots")
    plot_compare_lines(df_orig, df_recon, plots_dir, per_date=True, also_all=True)
    
    # 简要统计
    print(f"提取事件数(归一化): {len(df_norm)}")
    print(f"反归一化事件数: {len(df_recon)}")
    print(f"成功匹配原始事件数: {comp['dt'].notna().sum() if not comp.empty else 0}")
    if not comp.empty:
        for c in ("x_err", "y_err", "z_err", "e_err", "dt_err_s"):
            if c in comp.columns:
                s = comp[c].dropna()
                if not s.empty:
                    print(f"{c}: mean={s.mean():.3f}, median={s.median():.3f}, std={s.std():.3f}")


if __name__ == "__main__":
    main()