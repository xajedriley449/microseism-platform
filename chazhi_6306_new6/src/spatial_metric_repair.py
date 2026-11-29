"""冻结概率场的空间指标修复：真实面积/体积密度与到入选区域的精确距离。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

VIEWS = ("XYZ", "XY", "XZ", "YZ")

def domain_axes(path):
    c = json.loads(Path(path).read_text(encoding="utf8"))
    xe = np.arange(c["x_min_m"], c["x_max_m"] + c["xy_cell_m"]/2, c["xy_cell_m"])
    ye = np.arange(c["y_min_m"], c["y_max_m"] + c["xy_cell_m"]/2, c["xy_cell_m"])
    ze = np.r_[np.arange(c["z_min_m"], c["z_max_m"], c["z_nominal_cell_m"]), c["z_max_m"]]
    assert (len(xe)-1, len(ye)-1, len(ze)-1) == tuple(c["shape_xyz"])
    return xe, ye, ze

def measures(xe, ye, ze):
    dx, dy, dz = np.diff(xe), np.diff(ye), np.diff(ze)
    return {
        "XYZ": dz[:,None,None]*dy[None,:,None]*dx[None,None,:],
        "XY": dy[:,None]*dx[None,:],
        "XZ": dz[:,None]*dx[None,:],
        "YZ": dz[:,None]*dy[None,:],
    }

def marginal(p, view):
    if view == "XYZ": return p
    if view == "XY": return p.sum(0)
    if view == "XZ": return p.sum(1)
    if view == "YZ": return p.sum(2)
    raise ValueError(view)

def stable_budget_mask(probability, measure, fraction):
    p, m = np.asarray(probability), np.asarray(measure)
    density = (p/m).ravel()
    order = np.lexsort((np.arange(density.size), -density))
    count = np.searchsorted(np.cumsum(m.ravel()[order]), fraction*m.sum(), side="left") + 1
    out = np.zeros(density.size, bool); out[order[:count]] = True
    return out.reshape(p.shape)

def event_index(event, view):
    iz, iy, ix = int(event["iz"]), int(event["iy"]), int(event["ix"])
    return {"XYZ":(iz,iy,ix), "XY":(iy,ix), "XZ":(iz,ix), "YZ":(iz,iy)}[view]

def event_point(event, view):
    z, y, x = float(event["z_m"]), float(event["local_y_m"]), float(event["local_x_m"])
    return np.asarray({"XYZ":(z,y,x), "XY":(y,x), "XZ":(z,x), "YZ":(z,y)}[view])

def view_edges(view, xe, ye, ze):
    return {"XYZ":(ze,ye,xe), "XY":(ye,xe), "XZ":(ze,xe), "YZ":(ze,ye)}[view]

def point_to_selected_regions(point, mask, edges):
    """点到并集轴对齐矩形/长方体的精确欧氏距离；命中区域严格为0。"""
    ids = np.argwhere(mask)
    if not len(ids): return float("nan")
    sq = np.zeros(len(ids), dtype=np.float64)
    for axis, edge in enumerate(edges):
        lo, hi = edge[ids[:,axis]], edge[ids[:,axis]+1]
        delta = np.maximum.reduce((lo-point[axis], np.zeros(len(ids)), point[axis]-hi))
        sq += delta*delta
    return float(np.sqrt(sq.min()))

def evaluate_event(p, event, view, fraction, measure, xe, ye, ze):
    q = marginal(p, view); idx = event_index(event, view); mask = stable_budget_mask(q, measure, fraction)
    density_nll = -float(np.log(max(q[idx]/measure[idx], 1e-300)))
    hit = bool(mask[idx])
    distance = point_to_selected_regions(event_point(event, view), mask, view_edges(view,xe,ye,ze))
    return density_nll, hit, distance