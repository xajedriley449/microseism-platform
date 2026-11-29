"""Build the two offline 1208 six-view HTML applications."""

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from sixviews_cad import load_cad
from sixviews_faces import load_positions


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source"
BANDS = "ABCD"
DAY_STATUS = {
    "catalog_has_records": "records",
    "report_confirmed_zero": "zero",
    "no_catalog_record_target_unknown": "unknown",
}
EVIDENCE = {
    "cad_text_with_symbol": "CAD 文字与符号",
    "direct_cad_text": "CAD 岩性文字",
    "named_coal_crosscheck": "煤层标注交叉核对",
    "outline_gap": "绘图空段",
    "unresolved": "岩性待核",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def optional_float(value):
    return float(value) if value else None


def grid_edges(lo, hi, spacing):
    size = round((hi - lo) / spacing)
    if not math.isclose(size * spacing, hi - lo):
        raise ValueError(f"Range {lo}–{hi} does not align with {spacing} m cells")
    return [lo + i * spacing for i in range(size + 1)]


def event_catalog(thresholds):
    events = defaultdict(list)
    for row in read_rows(SOURCE / "events_local.csv"):
        at = datetime.fromisoformat(row["timestamp"])
        if at.utcoffset() != timedelta(hours=8) or at.microsecond:
            raise ValueError(f"Unexpected timestamp for {row['event_id']}: {at}")
        energy = float(row["energy_j"])
        if not math.isfinite(energy) or energy < 0:
            energy = None
        band = sum(energy >= limit for limit in thresholds) if energy is not None else None
        if band != (int(row["energy_band"]) if row["energy_band"] else None):
            raise ValueError(f"Energy band mismatch for {row['event_id']}")
        hour = at.hour + at.minute / 60 + at.second / 3600
        events[at.date().isoformat()].append([
            hour,
            float(row["local_x_m"]),
            float(row["local_y_m"]),
            float(row["z_m"]),
            int(row["source_row"]),
            energy,
            band,
            row["event_id"],
            Path(row["source_catalog"]).name,
            row["source_catalog_rows"],
        ])
    return events


def reporting_calendar(events, bounds):
    first, last = map(date.fromisoformat, bounds)
    dates = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    calendar = []
    production = {}
    for row in read_rows(SOURCE / "daily_catalog.csv"):
        day = row["date"]
        points = events.get(day, [])
        counts = Counter(point[6] for point in points)
        status = DAY_STATUS[row["catalog_status"]]
        daily_counts = [row["n_" + band.lower()] for band in BANDS]
        counts_match = (
            not any(daily_counts)
            if status == "unknown"
            else [counts[i] for i in range(4)] == list(map(int, daily_counts))
        )
        if (
            len(points) != int(row["n_catalog"])
            or not counts_match
            or bool(points) != (status == "records")
        ):
            raise ValueError(f"Catalog and daily ledger disagree on {day}")
        calendar.append({"day": day, "events": len(points), "status": status})
        daily = optional_float(row["direct_report_daily_advance_m"])
        cumulative = optional_float(row["direct_report_cumulative_m"])
        reported = daily is not None or cumulative is not None
        if not reported:
            daily = optional_float(row["daily_advance_m"])
            cumulative = optional_float(row["cumulative_advance_m"])
        if daily is not None or cumulative is not None:
            production[day] = {
                "advance": daily,
                "cumulative": cumulative,
                "source": (
                    row["sos_report_source"] or "同日防冲监测日报"
                    if reported else row["advance_report_source"] or "进尺统计表"
                ),
                "reported": reported,
            }
    if [day["day"] for day in calendar] != dates or set(events).difference(dates):
        raise ValueError("Calendar and catalog date coverage disagree")
    return calendar, production


def k47_profile():
    inventory = read_json(ROOT / "data/raw/geology/geology_inventory.json")
    candidate = inventory["borehole_archive"]["near_face_candidates"]["map_and_report_candidate"]
    section = candidate["section_lithology_profile"]
    layers = []
    for row in read_rows(SOURCE / "k47_section_layers.csv"):
        stated = row["lithology"] or row["coal_seam"]
        status = row["evidence_status"]
        layers.append({
            "id": row["interval_id"],
            "top": float(row["section_top_elevation_m"]),
            "bottom": float(row["section_bottom_elevation_m"]),
            "thickness": float(row["vertical_thickness_m"]),
            "rock": stated or ("绘图空段" if status == "outline_gap" else "岩性待核"),
            "seam": row["coal_seam"],
            "evidence": EVIDENCE[status],
            "handles": row["outline_handles"],
            "named": bool(stated),
        })
    return {
        "xy": candidate["face_local_xy_m"],
        "title": section["title"],
        "layers": layers,
        "coal_focus": [
            math.floor(min(layer["bottom"] for layer in layers if layer["seam"]) / 5) * 5 - 30,
            math.ceil(max(layer["top"] for layer in layers if layer["seam"]) / 5) * 5 + 35,
        ],
    }


def load_data():
    domain = read_json(ROOT / "config/domain.json")
    registration = read_json(SOURCE / "cad_registration.json")
    thresholds = domain["energy_edges_j"]
    events = event_catalog(thresholds)
    calendar, production = reporting_calendar(events, domain["calendar"])
    positions, position_gaps, anchors = load_positions(ROOT, registration, production, calendar)
    x0, x1, y0, y1 = domain["catalog_preview_xy"]["bounds_xy_m"]
    z_cell = domain["z_nominal_cell_m"]
    xyz = [point[1:4] for points in events.values() for point in points]
    z0 = math.floor(min(p[2] for p in xyz) / z_cell) * z_cell
    z1 = math.ceil(max(p[2] for p in xyz) / z_cell) * z_cell
    bounds = {"X": [x0, x1], "Y": [y0, y1], "Z": [z0, z1], "T": [0, 24]}
    for axis, (lo, hi) in enumerate((bounds["X"], bounds["Y"], bounds["Z"])):
        if any(not lo <= point[axis] <= hi for point in xyz):
            raise ValueError("A catalog point is outside the visualization bounds")
    edges = {
        "X": grid_edges(x0, x1, domain["xy_cell_m"]),
        "Y": grid_edges(y0, y1, domain["xy_cell_m"]),
        "Z": grid_edges(z0, z1, z_cell),
        "T": list(range(25)),
    }
    return {
        "calendar": calendar,
        "events": events,
        "bounds": bounds,
        "edges": edges,
        "thresholds": thresholds,
        "production": production,
        "positions": positions,
        "positionGaps": position_gaps,
        "faceNotes": (
            "工作面线的 SOS 日图控制点为 " + "、".join(anchor["date"] for anchor in anchors)
            + "。实线来自采空区填充前缘读图，虚线为日报或统计表累计进尺内插或外推。"
            "累计进尺回退、与相邻控制点次序冲突或缺测的日子留空。"
            "XZ 标示沿推进方向的 X 位置，YZ 标示横向跨度，TX/TY 按日展示。"
        ),
        "cad": load_cad(ROOT, registration),
        "k47": k47_profile(),
    }


def build():
    template = Path(__file__).with_name("sixviews_template.html").read_text(encoding="utf-8")
    data = load_data()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    output = ROOT / "input/output"
    output.mkdir(parents=True, exist_ok=True)
    for version, feature in [("5_2", "false"), ("5_3", "true")]:
        page = template.replace("__DATA__", payload).replace("__ENERGY_FILTER__", feature)
        page = page.replace("__VERSION__", version)
        path = output / f"sixviews{version}.html"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(page)
        print(f"{path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
