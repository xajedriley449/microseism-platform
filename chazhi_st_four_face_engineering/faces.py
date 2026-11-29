"""Adapt prior engineering-only XY packets to a common four-workface interface."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.append(str(WORKSPACE / "chazhi_st_multiworkface_relative"))
from data import load_site


def panel_6306():
    path = WORKSPACE / "chazhi_st_geology_graph/artifacts/cad/segments.csv"
    segments = pd.read_csv(path)
    # The two long mining roadways and connecting cut are geometry, not event limits.
    road = segments.loc[segments.feature_id.isin(["6306_transport", "6306_rail"])]
    if len(road) != 2:
        raise ValueError("6306 needs both CAD roadway centerlines")
    return (float(road[["x1", "x2"]].min().min()), float(road[["x1", "x2"]].max().max()),
            float(road[["y1", "y2"]].min().min()), float(road[["y1", "y2"]].max().max()))


def adapted(name):
    site = load_site(name)
    if name == "6306":
        bounds = panel_6306()
        static = "Approximate fixed 6306 CAD roadway envelope, ~1462 m by 266 m."
    else:
        bounds = (0.0, 3240.0, 0.0, 288.6613805294037)
        static = "Mine design length 3240 m and CAD cross-track span 288.66138 m at cut."
    keep = ~site.event_explicit_blast
    original = dict(vars(site))
    original.update(panel_bounds=bounds, provenance={**site.provenance, "static_panel": static,
        "excluded_explicit_blasts": int((~keep).sum())})
    for key in ("event_day", "event_id", "event_xy", "event_cells", "event_energy"):
        original[key] = np.asarray(original[key])[keep]
    return SimpleNamespace(**original)


def load_all(names=("6306", "1208", "7303", "7304")):
    sites = {}
    for name in names:
        if name in {"6306", "1208"}:
            sites[name] = adapted(name)
        else:
            import zhaolou
            sites[name] = zhaolou.load_zhaolou(name)
    return sites
