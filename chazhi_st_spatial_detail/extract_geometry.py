"""Export audited face-local drawings to the small geometry source manifest.

Use `--zhaolou-dxf` for a read-only DXF export of the original July 2023
Zhaolou mine plan, or omit it to export the archived DWG with Core Console.
No event catalogue or predicted spatial field is consulted.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import ezdxf
from ezdxf.path import make_path
import numpy as np

from geometry_data import HERE, SOURCE


ROOT = HERE.parent
ZHAOLOU = ROOT / "chazhi_7303-llm/data/赵楼"
DWG = ZHAOLOU / "赵楼煤矿7月份3煤采工图（5000）23.7.31(1).dwg"
CONSOLE = Path("E:/Program Files/Autodesk/AutoCAD 2026/accoreconsole.exe")
FRAME = ROOT / "chazhi_st_four_face_engineering/zhaolou_frames.json"
FILE_6306 = ROOT / "chazhi_st_geology_graph/artifacts/cad/segments.csv"
PROJECT_1208 = ROOT / "chazhi_1208_new6"
ARCHIVE_1208 = PROJECT_1208 / "data/raw/geometry/1208_mine_map_dxf.zip"
TRACE_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "SPLINE", "ARC"}
ROADS_1208 = {
    "1208胶运巷": ("B202", "B197", "B196", "B192", "B190", "B158", "B081"),
    "1208辅运巷": ("B708", "B709", "4313", "B70A", "B707", "430F", "B70B", "B706",
                 "4309", "42A6", "42A4", "42A2"),
}
ZHAOLOU_FAULTS = {"r18断煤交线断层", "s19实测断层"}
ZHAOLOU_ROADS = {"c3煤层巷道", "b2主要巷道"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _scope_file(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _points(entity, convert):
    source = np.asarray([(p.x, p.y) for p in make_path(entity).flattening(0.65)])
    return convert(source)


def _lines(points):
    return np.stack((points[:-1], points[1:]), axis=1)


def _packed(lines):
    if not lines:
        return []
    raw = np.concatenate(lines, axis=0)
    raw = raw[np.linalg.norm(raw[:, 1] - raw[:, 0], axis=1) > 0.05]
    return np.round(raw, 3).tolist()


def _in_bounds(points, bounds):
    lx, ux, ly, uy = bounds
    low, high = points.min(axis=0), points.max(axis=0)
    return high[0] >= lx and low[0] <= ux and high[1] >= ly and low[1] <= uy


def collect_6306():
    with FILE_6306.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    def take_rows(selected):
        return [
            [[round(float(row[k]), 3) for k in ("x1", "y1")],
             [round(float(row[k]), 3) for k in ("x2", "y2")]]
            for row in selected
        ]

    ref_kinds = {"road": "road_centerline", "fault": "fault_trace", "goaf": "goaf_edge"}
    reference = {key: take_rows(row for row in rows if row["kind"] == kind) for key, kind in ref_kinds.items()}
    return {"reference": reference, "provenance": {
        "base": "Nominal 6306 planned corridor. 2021-01-11 restart and 2021-FC-007 corroborate both main roads and the cut; the imported frame retains the engineering-scale bounds reconstructed from the 2024 plan. Exact historical grid tie and walls unverified.",
        "reference": "Retrospective 2024-04-30 drawings. The 6305 extraction predates 2021 but the traced boundary, other goaf boundaries and faults lack exact contemporaneous coordinate verification and do not enter model rasters.",
        "sources": [_scope_file(FILE_6306)], "strata": "No audited common horizontal strata surface supplied.",
    }}


def collect_1208():
    reg_file = PROJECT_1208 / "data/source/cad_registration.json"
    frame = _json(reg_file)["cad_to_workface"]
    origin, matrix = np.asarray(frame["origin_xy_m"]), np.asarray(frame["column_vector_matrix"])

    def convert(points):
        return (points - origin) @ matrix.T

    drawing = ezdxf.readzip(ARCHIVE_1208, filename="mine_map.dxf")
    roads, extents = [], []
    for handles in ROADS_1208.values():
        pieces = []
        for handle in handles:
            entity = drawing.entitydb[handle]
            if entity.dxf.layer != "18---巷道":
                raise ValueError(f"Wrong 1208 roadway layer at {handle}")
            vertices = _points(entity, convert)
            pieces.append(vertices)
        all_points = np.concatenate(pieces)
        extents.append([float(all_points[:, 0].min()), float(all_points[:, 0].max())])
        roads.extend(_lines(piece) for piece in pieces)
    faults = []
    for entity in drawing.modelspace():
        if entity.dxf.layer != "20---断层":
            continue
        parts = entity.virtual_entities() if entity.dxftype() == "INSERT" and entity.dxf.name == "单线正断层" else (entity,)
        for part in parts:
            if part.dxftype() not in TRACE_TYPES:
                continue
            points = _points(part, convert)
            if len(points) > 1 and _in_bounds(points, (-450, 3700, -450, 740)):
                faults.append(_lines(points))
    near_goaf_handles = ("105A4", "105A5", "105AA")
    goaf = []
    for handle in near_goaf_handles:
        points = _points(drawing.entitydb[handle], convert)
        goaf.append(_lines(np.vstack((points, points[0]))))
    # Keep design-scale roadway support only where no source-resolution road is available.
    x1, y1 = 3240.0, 288.6613805294037
    for (lo, hi), y in zip(extents, (0.0, y1), strict=True):
        roads.append(np.asarray([[[0, y], [lo, y]]]))
        if hi < x1:
            roads.append(np.asarray([[[hi, y], [x1, y]]]))
    return {"dated": {"available_from": "2023-03-01", "road": _packed(roads), "fault": _packed(faults), "goaf": _packed(goaf)},
            "provenance": {
                "base": "1208 operating-regulation nominal 3240 m length and 289 m width. The geometry frame uses the registered 288.661 m cut width.",
                "dated": "Archive map audit identifies a 2023-02 map. March 1 is a conservative day-level cutoff. Outer lines are traced around 2474–3326 m and 2495–3293 m. Outside those spans the nominal design-scale corridor is retained. Archived fault layer 20---断层 and 1206A goaf outline are supplied after the cutoff; historical availability of the archive before March is unverified.",
                "roadway_handles": ROADS_1208, "goaf_handles": near_goaf_handles,
                "sources": [_scope_file(ARCHIVE_1208), _scope_file(reg_file)],
                "strata": "No audited common horizontal strata surface supplied.",
            }}


def collect_zhaolou(drawing, name):
    frame = _json(FRAME)[name]
    length = frame["panel_bounds"][1]
    origin, axes = np.asarray(frame["origin_cad_xy"]), np.asarray(frame["local_axes_cad_columns"])

    def convert(points):
        return (points - origin) @ axes

    faults, routes = [], []
    handles = {"road": [], "fault": []}
    limits = (100, 162) if name == "7304" else (126, 142)
    for entity in drawing.modelspace():
        layer = entity.dxf.layer
        if entity.dxftype() not in TRACE_TYPES or layer not in ZHAOLOU_FAULTS | ZHAOLOU_ROADS:
            continue
        points = _points(entity, convert)
        if len(points) < 2:
            continue
        if layer in ZHAOLOU_FAULTS:
            if _in_bounds(points, (-300, length + 300, -460, 460)):
                faults.append(_lines(points))
                handles["fault"].append(entity.dxf.handle)
            continue
        lx, ly = points.min(axis=0)
        ux, uy = points.max(axis=0)
        abs_y = np.abs(points[:, 1])
        in_pair = np.all((abs_y >= limits[0]) & (abs_y <= limits[1]))
        alternate_7303 = name == "7303" and lx > 490 and np.all((points[:, 1] >= 61) & (points[:, 1] <= 72))
        if lx >= -35 and ux <= length + 90 and ux - lx >= 8 and ly * uy > 0 and (in_pair or alternate_7303):
            routes.append(_lines(points))
            handles["road"].append(entity.dxf.handle)
    data = {"road": _packed(routes), "fault": _packed(faults)}
    if not all(data.values()):
        raise ValueError(f"Source drawing did not produce 7303/7304 road and fault geometry for {name}")
    scope = {
        "sources": [_scope_file(DWG), _scope_file(FRAME)],
        "roadway_handles": handles["road"], "fault_handles": handles["fault"],
        "fault_layers": sorted(ZHAOLOU_FAULTS),
        "base": "Mine-plan corridor in the registered CAD frame. The 7304 common along-road end is a map support boundary; the final stop line is unverified.",
        "dated": "Native July 31 2023 mine plan, saved 2023-08-02; D−2 map-date gate. Road linework selects in-corridor side traces from the roadway layers and preserves actual CAD gaps. 7303 includes alternate roadway traces and uses dated measured width from the front adapter; the exact transition shape of the panel polygon is unavailable.",
        "goaf": "No corroborated neighboring extraction polygons at this time; mapped water areas are not treated as goaf.",
        "strata": "Floor contours exist but no validated common level range and aligned roof/overburden fields for cross-site use.",
    }
    if name == "7303":
        return {"dated": {"available_from": "2023-08-02", **data}, "provenance": scope}
    return {"base": data, "provenance": scope}


def export_dxf(scratch):
    copied = scratch / "mine.dwg"
    output = scratch / "mine.dxf"
    profile = scratch / "profile"
    script = scratch / "extract.scr"
    profile.mkdir()
    shutil.copyfile(DWG, copied)
    script.write_text(f'(setvar "FILEDIA" 0)\n_.DXFOUT\n"{output.as_posix()}"\n\n_.QUIT\n_N\n', encoding="ascii")
    completed = subprocess.run(
        [str(CONSOLE), "/i", str(copied), "/s", str(script), "/l", "en-US", "/isolate", "spatial7304", str(profile), "/readonly"],
        cwd=scratch, input=b"", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=dict(os.environ, TEMP=str(scratch), TMP=str(scratch)), timeout=95, check=True,
    )
    if not output.is_file():
        raise RuntimeError(completed.stdout.decode("utf-16-le", errors="replace")[-3000:])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zhaolou-dxf", type=Path)
    args = parser.parse_args()
    inventory = {"6306": collect_6306(), "1208": collect_1208()}
    with tempfile.TemporaryDirectory(prefix="workface_geometry_") as directory:
        drawing = ezdxf.readfile(args.zhaolou_dxf or export_dxf(Path(directory)))
        inventory.update({name: collect_zhaolou(drawing, name) for name in ("7303", "7304")})
    SOURCE.write_text(json.dumps(inventory, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print({name: {layer: len(lines) for layer, lines in data.get("dated", data.get("base", {})).items() if isinstance(lines, list)}
           for name, data in inventory.items()})


if __name__ == "__main__":
    main()
