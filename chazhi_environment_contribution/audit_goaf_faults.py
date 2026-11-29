"""Overlay high-energy events ahead of the working face on the mine CAD faults."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import ezdxf
from ezdxf.path import make_path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results_goaf_fault_audit"
E_MIN = 10_000
PLAN6306 = "东滩煤矿2024年4月采掘工程平面图.dxf"
TRACE_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "SPLINE", "ARC"}
FAULT6306 = {"断层", "物探断层", "精细解释断层", "3下煤实见断层"}
FAULT1208 = "20---断层"
EXAMPLES = {
    "6306": (
        "2021-02-01 07:28:54", "2021-04-05 07:11:55",
        "2021-04-16 17:26:27", "2022-07-01 10:34:05",
    ),
    "1208": (
        "2022-07-25 13:03:28", "2023-06-30 14:20:20",
        "2023-06-30 18:21:37", "2023-07-31 23:35:28",
    ),
}

INK = "#1C3141"
MUTED = "#536D7F"
ROAD = "#8598A4"
FAULT = "#8B527E"
FRONT = "#117C75"
EVENT = "#C44C38"
GOAF = "#DDE2E5"
OWN = "#CBE3DF"


@dataclass(frozen=True)
class FaultTrace:
    handle: str
    layer: str
    line: LineString


@dataclass
class MinePlan:
    name: str
    source: str
    faults: list[FaultTrace]
    roads: list[LineString]
    neighbors: dict
    panel: Polygon
    cases: pd.DataFrame
    fronts: dict


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def catalogue(path):
    events = pd.read_csv(path)
    events["day"] = events.timestamp.str[:10]
    events["time"] = events.timestamp.str[:19]
    return events.loc[events.energy_j.gt(E_MIN)].copy()


def native_line(entity, convert):
    points = np.array([(p.x, p.y) for p in make_path(entity).flattening(.25)])
    if len(points) >= 2 and not np.all(points == points[0]):
        return LineString(convert(points))
    return None


def make_faults(model, layers, convert, expand_blocks=False):
    faults = []
    for e in model:
        if e.dxf.layer not in layers:
            continue
        if e.dxftype() == "INSERT" and expand_blocks and e.dxf.name == "单线正断层":
            parts = e.virtual_entities()
        else:
            parts = (e,)
        for part in parts:
            if part.dxftype() in TRACE_TYPES:
                line = native_line(part, convert)
                if line is not None:
                    faults.append(FaultTrace(e.dxf.handle, e.dxf.layer, line))
    if not faults:
        raise ValueError(f"No trace geometry in {layers}")
    return faults


def clipping_roads(model, layer, convert, region):
    roads = []
    for entity in model:
        if entity.dxf.layer == layer and entity.dxftype() in TRACE_TYPES:
            line = native_line(entity, convert)
            if line is not None and line.intersects(region):
                roads.append(line)
    return roads


def dongtan():
    project = ROOT / "chazhi_6306_new2"
    registered = project / "6306_stage02_registration_v3/results"
    reg = read_json(registered / "cad_registration.json")
    local = reg["world_to_face_local"]
    radians = np.deg2rad(local["clockwise_degrees"])
    sine, cosine = np.sin(radians), np.cos(radians)
    spin = np.array([[cosine, sine], [-sine, cosine]])
    grid = np.asarray(reg["cad_to_world_column_vector_matrix"])
    offset = np.asarray(reg["cad_to_world_translation_m"]) - local["origin_world_xy_m"]

    def convert(p):
        return (p @ grid.T + offset) @ spin.T

    native = next((project / "data/raw/materials").rglob(PLAN6306))
    model = ezdxf.readfile(native).modelspace()
    faults = make_faults(model, FAULT6306, convert)
    references = read_json(project / "stage05_domain/outputs/engineering_reference_polygons.geojson")
    regions = {f["properties"]["id"]: shape(f["geometry"]) for f in references["features"]}
    panel = regions.pop("6306_reference")
    neighbors = {"6305": regions["6305_mined_reference"], "6304": regions["6304_mined_envelope"]}
    roads = clipping_roads(model, "煤巷", convert, box(-150, -230, 1700, 660))
    paths = ROOT / "chazhi_6306_new6/data"
    events = catalogue(paths / "source/events_local.csv")
    positions = pd.read_csv(paths / "reference/mining_positions_calibrated.csv")
    positions = positions.loc[positions.chainage_status.eq("reported_valid")].set_index("source_day")
    events = events.join(positions[["face_u_m", "v_min_m", "v_max_m"]], on="day")
    rows, fronts = [], {}
    for row in events.loc[events.local_x_m.gt(events.face_u_m)].itertuples(index=False):
        p = Point(row.local_x_m, row.local_y_m)
        if not panel.contains(p) or any(g.covers(p) for g in neighbors.values()):
            continue
        record = row._asdict()
        record["front_kind"] = "daily_progress_cad_calibrated"
        record["ahead_m"] = p.x - row.face_u_m
        record["panel_edge_m"] = p.distance(panel.boundary)
        for name, region in neighbors.items():
            record[f"goaf_{name}_m"] = p.distance(region)
        rows.append(record)
        fronts[row.day] = [(row.face_u_m, row.v_min_m), (row.face_u_m, row.v_max_m)]
    return MinePlan("6306", "东滩 2024-04 矿图", faults, roads, neighbors, panel, pd.DataFrame(rows), fronts)


def shilawusu():
    project = ROOT / "chazhi_1208_new6"
    sys.path.insert(0, str(project / "scripts"))
    from build_sixviews import event_catalog, reporting_calendar, load_positions

    reg = read_json(project / "data/source/cad_registration.json")
    domain = read_json(project / "config/domain.json")
    frame = reg["cad_to_workface"]
    matrix = np.asarray(frame["column_vector_matrix"])
    origin = np.asarray(frame["origin_xy_m"])

    def convert(p):
        return (p - origin) @ matrix.T

    model = ezdxf.readzip(project / "data/raw/geometry/1208_mine_map_dxf.zip", filename="mine_map.dxf").modelspace()
    faults = make_faults(model, {FAULT1208}, convert, expand_blocks=True)
    roads = clipping_roads(model, "18---巷道", convert, box(2050, -350, 3820, 650))
    old = [Polygon(native_line(model.doc.entitydb[h], convert).coords).buffer(0)
           for h in ("105A4", "105A5", "105AA")]
    neighbors = {"1206A": unary_union(old)}
    # A conservative lateral strip is used only for the SOS map-anchor cohort.
    # The source roadway traces below are the display geometry.
    panel = box(2220, 10, 3310, 280)
    cal, production = reporting_calendar(event_catalog(domain["energy_edges_j"]), domain["calendar"])
    positions, _, _ = load_positions(project, reg, production, cal)
    events = catalogue(project / "data/source/events_local.csv")
    rows, fronts = [], {}
    for row in events.itertuples(index=False):
        position = positions.get(row.day)
        if position is None or row.event_type_hint == "explicit_blast_or_presplit":
            continue
        if position["kind"] != "mapped" and row.time not in EXAMPLES["1208"]:
            continue
        p = Point(row.local_x_m, row.local_y_m)
        if not panel.contains(p) or neighbors["1206A"].covers(p):
            continue
        ends = position["endpoints"]
        (x1, y1), (x2, y2) = ends
        front_x = x1 + (x2 - x1) * (p.y - y1) / (y2 - y1)
        if p.x <= front_x:
            continue
        record = row._asdict()
        record["front_kind"] = position["kind"]
        record["ahead_m"] = p.x - front_x
        record["goaf_1206A_m"] = p.distance(neighbors["1206A"])
        rows.append(record)
        fronts[row.day] = ends
    return MinePlan("1208", "石拉乌素 2023-02 矿图", faults, roads, neighbors, panel, pd.DataFrame(rows), fronts)


def measured(plan):
    lines = [item.line for item in plan.faults]
    index = STRtree(lines)
    cases = plan.cases.copy()
    assert cases.timestamp.is_unique and cases.energy_j.gt(E_MIN).all()
    cases["site"] = plan.name
    cases["shown"] = cases.time.isin(EXAMPLES[plan.name])
    assert set(cases.loc[cases.shown, "time"]) == set(EXAMPLES[plan.name])
    results = []
    for row in cases.itertuples(index=False):
        point = Point(row.local_x_m, row.local_y_m)
        nearest = plan.faults[index.nearest(point)]
        if plan.name == "1208":
            lower, upper = sorted(v[1] for v in plan.fronts[row.day])
            assert lower < point.y < upper
        foot = nearest_points(point, nearest.line)[1]
        distance = point.distance(foot)
        results.append((distance, nearest.handle, nearest.layer, foot.x, foot.y))
    cols = ["fault_distance_xy_m", "fault_handle", "fault_layer", "fault_x_m", "fault_y_m"]
    cases[cols] = pd.DataFrame(results, index=cases.index)
    return cases


def shade(axis, region, color, edge, hatch=None):
    if region.is_empty:
        return
    if region.geom_type == "Polygon":
        axis.fill(*region.exterior.xy, color=color, ec=edge, lw=.7, hatch=hatch, zorder=1)
    elif hasattr(region, "geoms"):
        for part in region.geoms:
            shade(axis, part, color, edge, hatch)


def panel_view(axis, plan, items):
    day = items.day.iat[0]
    ends = plan.fronts[day]
    x1, x2 = min(v[0] for v in ends), max(v[0] for v in ends)
    coords = pd.concat([items[["local_x_m", "local_y_m"]].rename(columns=lambda s: s[6:]),
                        items[["fault_x_m", "fault_y_m"]].rename(columns=lambda s: s[6:])])
    xmin = min(x1, coords.x_m.min()) - 115
    xmax = max(x2, coords.x_m.max()) + 145
    if xmax - xmin < 670:
        extra = (670 - xmax + xmin) / 2
        xmin, xmax = xmin - extra, xmax + extra
    ymin, ymax = -115, 560
    bounds = box(xmin, ymin, xmax, ymax)
    panel = plan.panel
    if plan.name == "1208":
        # Reconstruct only the visible historical back-of-front patch between
        # its documented endpoints, with the dated trace itself unmodified.
        front_s, front_n = sorted(ends, key=lambda e: e[1])
        mined = Polygon([(xmin, front_s[1]), front_s, front_n, (xmin, front_n[1])])
        note = "同日 SOS 读线" if items.front_kind.iat[0] == "mapped" else "进尺内插前缘"
    else:
        mined = panel.intersection(box(xmin, ymin, x2, ymax))
        note = "当日进尺校准前缘"
    shade(axis, mined, OWN, "#A7CFC8")
    for region in plan.neighbors.values():
        shade(axis, region.intersection(bounds), GOAF, "#BAC8CF")
    roads = [list(road.coords) for road in plan.roads if road.intersects(bounds)]
    lines = [list(trace.line.coords) for trace in plan.faults if trace.line.intersects(bounds)]
    axis.add_collection(LineCollection(roads, colors=ROAD, linewidths=.6, alpha=.7, zorder=2))
    axis.add_collection(LineCollection(lines, colors=FAULT, linewidths=1.05, alpha=.82, zorder=3))
    axis.plot(*np.asarray(ends).T, color=FRONT, lw=3, zorder=5)
    for order, item in enumerate(items.itertuples(index=False)):
        x, y = item.local_x_m, item.local_y_m
        fx, fy = item.fault_x_m, item.fault_y_m
        axis.plot([x, fx], [y, fy], color=EVENT, lw=1.25, linestyle=(0, (3, 2)), zorder=4)
        axis.scatter([fx], [fy], s=25, facecolor="white", edgecolor=FAULT, linewidth=1, zorder=5)
        axis.scatter([x], [y], s=75, facecolor=EVENT, edgecolor="white", linewidth=1, zorder=6)
        offset = 21 if len(items) > 1 and order == 0 else -22
        toward_left = x > xmin + .77 * (xmax - xmin)
        axis.annotate(f"{item.time[11:]}  {item.energy_j / 1000:.1f} kJ\n距迹线 {item.fault_distance_xy_m:.0f} m",
                      (x, y), xytext=(-9 if toward_left else 9, offset), textcoords="offset points", color=INK,
                      fontsize=9.3, weight="medium", ha="right" if toward_left else "left", va="center", zorder=7,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 2})
    axis.set(xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="沿推进方向 X（m）", ylabel="横向 Y（m）")
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(f"{day}   {note}", loc="left", color=INK, fontsize=12.5, weight="bold", pad=9)
    axis.grid(color="#E7EEF1", linewidth=.65)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=8.2, colors=MUTED, length=2)
    for spine in axis.spines.values():
        spine.set_color("#D9E4E8")


def figure(plan, cases):
    chosen = cases.loc[cases.shown].sort_values("time")
    batches = list(chosen.groupby("day"))
    fig, axes = plt.subplots(2, 2, figsize=(14, 11.2), facecolor="white")
    fig.subplots_adjust(left=.067, right=.97, top=.795, bottom=.1, hspace=.39, wspace=.22)
    for axis, (_, batch) in zip(axes.flat, batches):
        panel_view(axis, plan, batch)
    for axis in list(axes.flat)[len(batches):]:
        axis.axis("off")
        axis.text(.04, .68, "怎样读图", transform=axis.transAxes, fontsize=21, weight="bold", color=INK)
        for i, text in enumerate(("每幅图使用震发当日的工作面前缘。",
                                  "红点在前缘推进方向一侧，为本面未采区。",
                                  "红色虚线连接震源投影和最近图示断层迹线。",
                                  "图中距离均为水平距离，单位为米。")):
            axis.text(.04, .52 - i * .12, text, transform=axis.transAxes, fontsize=11, color=MUTED)
    handles = [
        Line2D([], [], marker="o", color=EVENT, lw=0, markersize=7, label="目录震源投影"),
        Line2D([], [], color=FAULT, lw=1.6, label="图示断层或物探迹线"),
        Line2D([], [], color=FRONT, lw=2.5, label="震发当日煤壁前缘"),
        Patch(facecolor=OWN, edgecolor="#A7CFC8", label="本面前缘后侧"),
        Patch(facecolor=GOAF, edgecolor="#BAC8CF", label="邻面已有回采范围"),
    ]
    fig.text(.062, .94, f"{plan.name} 工作面未采区高能事件与断层迹线", fontsize=25,
             weight="bold", color=INK)
    fig.text(.063, .895, f"{plan.source}配准底图 · 能量严格大于 10,000 J · 每图前缘按震发日期绘制",
             fontsize=11, color=MUTED)
    fig.legend(handles=handles, ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(.056, .864), fontsize=10.5)
    fig.text(.063, .043, "距离量到 CAD 中已绘出的有限迹线。图中线划、高能位置与成因判定分别有各自的证据范围。",
             fontsize=10, color=MUTED)
    fig.savefig(OUT / f"{plan.name}_未采区高能与断层叠加.png", dpi=210, facecolor="white")
    plt.close(fig)


def save(plan, cases):
    prefix = ["site", "time", "source_row", "energy_j", "world_x_m", "world_y_m", "z_m",
              "local_x_m", "local_y_m", "front_kind", "ahead_m", "fault_distance_xy_m",
              "fault_handle", "fault_layer", "fault_x_m", "fault_y_m", "shown"]
    remainder = [col for col in cases if col.startswith("goaf_") or col in ("early_xls_rows", "panel_edge_m")]
    cases.loc[:, prefix + remainder].sort_values("time").to_csv(
        OUT / f"{plan.name}_逐震距离.csv", index=False, encoding="utf-8-sig")
    layers = Counter(item.layer for item in plan.faults)
    print(plan.name, dict(layers), "samples", len(cases))
    print({threshold: int(cases.fault_distance_xy_m.gt(threshold).sum()) for threshold in (25, 50, 100, 200)})
    print(cases.loc[cases.shown, ["time", "energy_j", "ahead_m", "fault_distance_xy_m",
                                "fault_handle", "fault_layer"]].round(3).to_string(index=False))
    figure(plan, cases)


if __name__ == "__main__":
    known = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in known]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "axes.unicode_minus": False})
    OUT.mkdir(exist_ok=True)
    for load in (dongtan, shilawusu):
        plan = load()
        save(plan, measured(plan))
