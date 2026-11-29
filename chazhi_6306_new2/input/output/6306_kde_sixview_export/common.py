import csv
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HORIZONS = (24, 48, 72, 96, 120, 168)
STEPS = (6, 12, 24, 36, 48, 72)
HIGH = 100_000


def load(archive, cell=5):
    with ZipFile(archive) as z:
        page = z.read("sixviews6_2.html").decode("utf-8")
    data, _ = json.JSONDecoder().raw_decode(page.split("const D=", 1)[1].lstrip())
    days = np.array([row["day"] for row in data["calendar"]], dtype="datetime64[D]")
    if np.any(np.diff(days).astype(int) != 1):
        raise ValueError("目录日期必须逐日连续")
    rows = [(i * 24 + p[0], *p[1:4], np.nan if p[6] is None else p[6])
            for i, day in enumerate(days) for p in data["events"].get(str(day), []) if p[5]]
    events = np.array(sorted(rows, key=lambda p: p[0]), dtype=float)
    edges = {axis: np.asarray(data["edges"][axis], dtype=float) for axis in "XYZ"}
    if cell != 5:
        edges = {axis: np.r_[np.arange(edge[0], edge[-1], cell), edge[-1]]
                 for axis, edge in edges.items()}
    for i, axis in enumerate("XYZ", 1):
        if np.any((events[:, i] < edges[axis][0]) | (events[:, i] > edges[axis][-1])):
            raise ValueError(f"区内事件超出 {axis} 格网范围")
    grid = np.column_stack([np.clip(np.searchsorted(edges[a], events[:, i], side="right") - 1,
                                   0, len(edges[a])-2) for i, a in enumerate("XYZ", 1)])
    voxel = np.ravel_multi_index(grid.T, tuple(len(edges[a])-1 for a in "XYZ"))
    cuts = [0, int(.70*len(days))*24, int(.85*len(days))*24, len(days)*24]
    splits = dict(zip(("calibration", "validation", "test"), zip(cuts, cuts[1:])))
    return days, events, edges, voxel, splits, data["polygons"]


def spans(events, starts, hours):
    starts = np.asarray(starts)
    return np.searchsorted(events[:, 0], starts), np.searchsorted(events[:, 0], starts + hours)


def stamp(days, hour):
    return str(days[0].astype("datetime64[h]") + np.timedelta64(int(hour), "h")) + ":00"


def csv_write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def cli(description):
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument("archive", type=Path, help="原始 6306_sixviews6_2_python.zip")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--cell", type=float, default=5, help="默认 5 m，原样读取原包格边界")
    return p
