import hashlib
import json

import numpy as np
import pandas as pd


def to_local(world_xy, transform):
    xy = np.asarray(world_xy, dtype=float) - np.asarray(transform["origin_world_xy_m"])
    theta = np.deg2rad(float(transform["clockwise_degrees"]))
    c, s = np.cos(theta), np.sin(theta)
    return xy @ np.array([[c, -s], [s, c]])


def to_world(local_xy, transform):
    theta = np.deg2rad(float(transform["clockwise_degrees"]))
    c, s = np.cos(theta), np.sin(theta)
    return np.asarray(local_xy) @ np.array([[c, s], [-s, c]]) + np.asarray(transform["origin_world_xy_m"])


def polygon_contains(points, vertices):
    """Ray casting; points on polygon edges are inside. Coordinates are local metres."""
    p, v = np.asarray(points, float), np.asarray(vertices, float)
    if len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("工作面多边形至少需要三个有效顶点")
    x, y = p[:, 0], p[:, 1]
    inside = np.zeros(len(p), dtype=bool)
    on_edge = np.zeros(len(p), dtype=bool)
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        vx, vy = b - a
        cross = (x - a[0]) * vy - (y - a[1]) * vx
        on_edge |= (np.abs(cross) <= 1e-7 * max(1, np.hypot(vx, vy))) & (x >= min(a[0], b[0]) - 1e-7) & (x <= max(a[0], b[0]) + 1e-7) & (y >= min(a[1], b[1]) - 1e-7) & (y <= max(a[1], b[1]) + 1e-7)
        if vy != 0:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < vx * (y - a[1]) / vy + a[0])
    return inside | on_edge


def validate_polygon(vertices):
    v = np.asarray(vertices, float)
    if len(v) > 1 and np.allclose(v[0], v[-1], rtol=0, atol=1e-8):
        v = v[:-1]
    if len(v) < 3 or not np.isfinite(v).all() or len(np.unique(v, axis=0)) != len(v):
        raise ValueError("多边形顶点非法或重复")
    area = abs(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - v[:, 1] * np.roll(v[:, 0], -1))) / 2
    if area < 1e-6:
        raise ValueError("多边形面积为零")
    # Reject crossing/touching non-adjacent edges, including collinear overlaps.
    def orientation(a, b, c):
        u, w = b - a, c - a
        return float(u[0] * w[1] - u[1] * w[0])
    def between(a, b, p):
        return np.all(p >= np.minimum(a, b) - 1e-8) and np.all(p <= np.maximum(a, b) + 1e-8)
    n = len(v)
    for i in range(n):
        a, b = v[i], v[(i + 1) % n]
        for j in range(i + 1, n):
            if j == (i + 1) % n or i == (j + 1) % n:
                continue
            c, d = v[j], v[(j + 1) % n]
            o = [orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)]
            cross = o[0] * o[1] < 0 and o[2] * o[3] < 0
            touch = any(abs(k) < 1e-8 and between(u, w, p) for k, u, w, p in [(o[0], a, b, c), (o[1], a, b, d), (o[2], c, d, a), (o[3], c, d, b)])
            if cross or touch:
                raise ValueError("工作面多边形存在自交或非相邻边接触")
    return v


def define_grid(events, cfg, coordinate_frame=None):
    step = np.asarray(cfg["cell_size_m"], float)
    if step.shape != (3,) or not np.isfinite(step).all() or (step <= 0).any():
        raise ValueError("体素边长必须是三个正数，顺序为X/Y/Z")
    if cfg["bounds_mode"] == "history_proposal":
        cutoff = pd.Timestamp(cfg["proposal_before"])
        if cutoff.tzinfo is None:
            raise ValueError("proposal_before 必须带时区")
        sample = events.loc[events.timestamp < cutoff, ["local_x_m", "local_y_m", "z_m"]].to_numpy()
        if not len(sample):
            raise ValueError("截止日前没有有效事件，不能生成范围草案")
        margin = np.asarray(cfg["buffer_m"], float)
        if margin.shape != (3,) or not np.isfinite(margin).all() or (margin < 0).any():
            raise ValueError("buffer_m 必须是三个非负有限数")
        low = np.floor((sample.min(axis=0) - margin) / step) * step
        high = np.ceil((sample.max(axis=0) + margin) / step) * step
        high = np.maximum(high, low + step)
        source = {"mode": "history_proposal", "before_exclusive": cutoff.isoformat(), "events_used": len(sample), "buffer_m": margin.tolist()}
    elif cfg["bounds_mode"] == "fixed":
        bounds = np.asarray(cfg["fixed_bounds_local_m"], float)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or not (bounds[:, 1] > bounds[:, 0]).all():
            raise ValueError("固定边界格式必须为 [[xmin,xmax],[ymin,ymax],[zmin,zmax]]")
        if not cfg.get("fixed_bounds_source", "").strip():
            raise ValueError("固定边界必须填写 fixed_bounds_source")
        low, high = bounds[:, 0], bounds[:, 1]
        source = {"mode": "fixed", "source": cfg["fixed_bounds_source"]}
    else:
        raise ValueError("bounds_mode 仅支持 history_proposal 或 fixed")
    exact_shape = (high - low) / step
    if not np.allclose(exact_shape, np.round(exact_shape), rtol=0, atol=1e-7):
        raise ValueError("固定边界长度必须是体素边长的整数倍；程序不会静默修改边界")
    shape = np.round(exact_shape).astype(int)
    if int(np.prod(shape, dtype=np.int64)) > cfg.get("max_voxels", 2000000):
        raise ValueError("体素总数超过 max_voxels；请先检查范围和分辨率")
    definition = {"min_xyz_m": low.tolist(), "max_xyz_m": high.tolist(), "cell_size_xyz_m": step.tolist(), "shape_xyz": shape.tolist(), "coordinate_frame": coordinate_frame}
    identity = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[:16]
    return {**definition, "grid_id": identity, "status": "DRAFT" if source["mode"] == "history_proposal" else cfg["status"],
            "source": source, "voxel_count": int(np.prod(shape)), "voxel_volume_m3": float(np.prod(step)),
            "index_order": "voxel_id = ix + nx * (iy + ny * iz); ix/iy/iz start at 0",
            "boundary_rule": "[min,max) per cell; global maximum included in last cell; outside points remain -1"}


def assign_voxels(xyz, grid):
    xyz = np.asarray(xyz, float)
    low, high, step = [np.asarray(grid[k]) for k in ("min_xyz_m", "max_xyz_m", "cell_size_xyz_m")]
    shape = np.asarray(grid["shape_xyz"])
    inside = np.isfinite(xyz).all(axis=1) & (xyz >= low).all(axis=1) & (xyz <= high).all(axis=1)
    indices = np.full((len(xyz), 3), -1, dtype=int)
    indices[inside] = np.minimum(np.floor((xyz[inside] - low) / step).astype(int), shape - 1)
    ids = np.full(len(xyz), -1, dtype=np.int64)
    i = indices[inside]
    ids[inside] = i[:, 0] + shape[0] * (i[:, 1] + shape[1] * i[:, 2])
    return inside, indices, ids


def sparse_daily_fields(events):
    data = events.loc[events.in_study_domain].copy()
    data["day"] = data.timestamp.dt.strftime("%Y-%m-%d")
    keys = ["day", "voxel_id", "ix", "iy", "iz", "energy_band"]
    fields = data.groupby(keys, as_index=False).agg(count=("event_id", "size"), energy_sum_j=("energy_j", "sum"), energy_max_j=("energy_j", "max"))
    # Long form has an explicit energy band, retaining four count/sum pairs (8 channels).
    expected_energy = data.energy_j.sum()
    if int(fields["count"].sum()) != len(data) or not np.isclose(fields.energy_sum_j.sum(), expected_energy, rtol=1e-12):
        raise AssertionError("体素聚合不守恒")
    collisions = fields.loc[fields["count"] > 1].copy()
    return fields, collisions
