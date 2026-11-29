"""P->PS单因素：仅把采动条件index 1改为有限代理线段距离/80。"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from xy_clean_legacy_protocol import ROOT, build_mining_conditions

def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def finite_segment_distance(x, y, u, vmin, vmax):
    side=np.maximum(np.maximum(vmin-y, 0), y-vmax)
    return np.sqrt((x-u)**2+side**2)

def build_segment_conditions(data):
    """返回PS条件、旧P条件与逐日差异；不改变旧有效性规则。"""
    p,audit,meta=build_mining_conditions(data); ps=p.copy()
    face={r["source_day"]:r for r in _rows(ROOT/"data/reference/mining_positions_calibrated.csv")}
    yc=(data.y_edges[:-1]+data.y_edges[1:])/2;xc=(data.x_edges[:-1]+data.x_edges[1:])/2
    Y,X=np.meshgrid(yc,xc,indexing="ij"); rows=[]
    for i,d in enumerate(data.days):
        r=face.get(str(d));ok=bool(r and r["chainage_status"]=="reported_valid" and r.get("interpolated","0") not in ("1","true"))
        if ok:
            u=float(r["face_u_m"]);lo=float(r["v_min_m"]);hi=float(r["v_max_m"])
            ps[i,1]=(finite_segment_distance(X,Y,u,lo,hi)/80).astype(np.float16)
        diff=np.abs(ps[i].astype(np.float32)-p[i].astype(np.float32))
        rows.append({"date":d,"geometry_valid":int(ok),"changed_channels":int(np.any(diff,axis=(1,2)).sum()),"index1_changed_cells":int(np.count_nonzero(diff[1])),"index1_max_delta":float(diff[1].max()),"other19_max_delta":float(np.delete(diff,1,axis=0).max())})
    return ps,p,rows,audit,meta

def endpoint_group(x,y,u,vmin,vmax,valid=True):
    if not valid:return "geometry_invalid"
    return "endpoint_inside" if vmin<=y<=vmax else "endpoint_outside"