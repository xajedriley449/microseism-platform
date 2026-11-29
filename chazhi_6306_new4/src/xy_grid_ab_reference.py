"""冻结逐格XY与固定AB历史参照的等面积评价原语。"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter, label


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ab_reference(counts, day_index, area, sigma_cells=16.0):
    """仅用D-9..D-1 AB计数；返回概率与是否存在非空AB历史。"""
    if day_index < 9:
        raise ValueError("需要D-9..D-1完整历史")
    raw = counts[day_index - 9:day_index, 0:2].sum((0, 1), dtype=np.int64)
    kernel = gaussian_filter(raw.astype(np.float64), sigma_cells, mode="constant", truncate=4.0)
    area_prob = np.asarray(area, np.float64) / np.asarray(area, np.float64).sum()
    probability = .99 * kernel / kernel.sum() + .01 * area_prob if kernel.sum() else area_prob.copy()
    return probability, bool(raw.sum()), raw


def fixed_area_selection(probability, fraction, cell_area=25.0, tol=1e-12):
    """按密度、固定flatten索引tie-break和floor格数选严格同面积区域。"""
    p = np.asarray(probability, np.float64)
    n = p.size
    k = int(np.floor(float(fraction) * n))
    density = p.ravel() / cell_area
    order = np.lexsort((np.arange(n), -density))
    selected = np.zeros(n, bool)
    selected[order[:k]] = True
    if not k:
        lower = upper = selected.copy()
        cutoff = np.nan
    else:
        cutoff = density[order[k - 1]]
        higher = density > cutoff
        tied = np.isclose(density, cutoff, rtol=tol, atol=tol)
        lower, upper = higher, higher | tied
    return selected.reshape(p.shape), lower.reshape(p.shape), upper.reshape(p.shape), cutoff


def rank_area(probability, y, x, cell_area=25.0, tol=1e-12):
    p = np.asarray(probability, np.float64)
    density = p.ravel() / cell_area
    flat = np.ravel_multi_index((y, x), p.shape)
    target = density[flat]
    higher = density > target + tol
    tied = np.isclose(density, target, rtol=tol, atol=tol)
    tie_before = tied & (np.arange(p.size) < flat)
    total_area = p.size * cell_area
    return {
        "area_lower_fraction": higher.sum() * cell_area / total_area,
        "area_upper_fraction": (higher | tied).sum() * cell_area / total_area,
        "area_fixed_fraction": (higher.sum() + tie_before.sum() + 1) * cell_area / total_area,
        "area_lower_m2": higher.sum() * cell_area,
        "area_upper_m2": (higher | tied).sum() * cell_area,
    }


def rectangle_distance(x, y, mask, x_edges, y_edges):
    iy, ix = np.nonzero(mask)
    if not len(ix):
        return np.nan
    dx = np.maximum.reduce([x_edges[ix] - x, np.zeros(len(ix)), x - x_edges[ix + 1]])
    dy = np.maximum.reduce([y_edges[iy] - y, np.zeros(len(iy)), y - y_edges[iy + 1]])
    return float(np.sqrt(dx * dx + dy * dy).min())


def boundary_length(mask, dx=5.0, dy=5.0):
    m = np.asarray(mask, bool)
    return float(
        (m[:, 0].sum() + m[:, -1].sum()) * dy
        + (m[0].sum() + m[-1].sum()) * dx
        + np.logical_xor(m[:, 1:], m[:, :-1]).sum() * dy
        + np.logical_xor(m[1:], m[:-1]).sum() * dx
    )


def region_geometry(mask, probability, cell_area=25.0):
    m = np.asarray(mask, bool)
    lab, n = label(m, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sizes = np.bincount(lab.ravel())[1:]
    return {
        "connectivity": 4,
        "components": int(n),
        "actual_area_m2": float(m.sum() * cell_area),
        "largest_component_area_fraction": float(sizes.max() / m.sum()) if m.any() else np.nan,
        "small_component_area_fraction": float(sizes[sizes <= 4].sum() / m.sum()) if m.any() else np.nan,
        "boundary_length_m": boundary_length(m),
        "selected_probability_mass": float(np.asarray(probability)[m].sum()),
    }


def conditional_region_metrics(probability, region, y, x):
    """历史定义区域内的条件NLL与内部固定tie排名；区域外返回None。"""
    p = np.asarray(probability, np.float64)
    r = np.asarray(region, bool)
    if not r[y, x]:
        return None
    mass = float(p[r].sum())
    values = p[r]
    target = float(p[y, x])
    flat_region = np.flatnonzero(r.ravel())
    target_flat = np.ravel_multi_index((y, x), p.shape)
    higher = values > target + 1e-12
    tied_before = np.isclose(values, target, rtol=1e-12, atol=1e-12) & (flat_region < target_flat)
    return {
        "conditional_probability": target / mass,
        "conditional_nll": float(-np.log(max(target / mass, 1e-300))),
        "internal_rank_fraction": float((higher.sum() + tied_before.sum() + 1) / len(values)),
        "region_mass": mass,
    }


def month_bootstrap(rows, months, metrics, n=1000, seed=42):
    """完整月份簇配对bootstrap；所有指标共用同一组月份抽样。"""
    by_source = {}
    for row in rows:
        by_source.setdefault(row["source_row"], {})[row["method"]] = row
    month_sources = {m: sorted(s for s, q in by_source.items() if q["grid"]["month"] == m) for m in months}
    rng = np.random.default_rng(seed)
    draws = [list(rng.choice(months, len(months), replace=True)) for _ in range(n)]
    digest = hashlib.sha256("\n".join("|".join(x) for x in draws).encode()).hexdigest()
    point_sources = [s for m in months for s in month_sources[m]]
    out = []
    for metric in metrics:
        values = []
        zero = 0
        source_metric = metric.replace("distance_p90_source_", "distance_")
        for draw in draws:
            sources = [s for month in draw for s in month_sources[month]]
            if not sources:
                values.append(np.nan)
                zero += 1
                continue
            grid = np.array([float(by_source[s]["grid"][source_metric]) for s in sources])
            ref = np.array([float(by_source[s]["H_AB"][source_metric]) for s in sources])
            value = np.percentile(grid, 90) - np.percentile(ref, 90) if metric.startswith("distance_p90_source_") else np.mean(grid - ref)
            values.append(float(value))
        grid = np.array([float(by_source[s]["grid"][source_metric]) for s in point_sources])
        ref = np.array([float(by_source[s]["H_AB"][source_metric]) for s in point_sources])
        point = np.percentile(grid, 90) - np.percentile(ref, 90) if metric.startswith("distance_p90_source_") else np.mean(grid - ref)
        valid = np.asarray(values)[np.isfinite(values)]
        lo, median, hi = np.quantile(valid, [.025, .5, .975])
        out.append({
            "comparison": "grid-H_AB", "metric": metric, "point_estimate": float(point),
            "ci_low": float(lo), "bootstrap_median": float(median), "ci_high": float(hi),
            "zero_event_resamples": zero, "valid_resamples": int(len(valid)),
        })
    return out, digest
