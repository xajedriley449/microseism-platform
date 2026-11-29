"""External roadway eligibility check prior to any new predictive fit for 1208."""
from bisect import bisect_right
from datetime import timedelta
import json
import sys

import ezdxf
from ezdxf.path import make_path
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from replay_road import HERE, WORKSPACE, original, write_json


PROJECT = WORKSPACE / "chazhi_1208_new6"
SOURCE = PROJECT / "data/source"
MAP = PROJECT / "data/raw/geometry/1208_mine_map_dxf.zip"
COHORT = WORKSPACE / "chazhi_st_event_process/results/v3_marked_process/1208/cohort.csv"
OUTSIDE_ROADS = {
    "1208胶运巷": ("B202", "B197", "B196", "B192", "B190", "B158", "B081"),
    "1208辅运巷": ("B708", "B709", "4313", "B70A", "B707", "430F", "B70B", "B706", "4309",
               "42A6", "42A4", "42A2"),
}
CORRIDOR_WIDTH_M = 50.0

sys.path.insert(0, str(PROJECT / "scripts"))
from sixviews_faces import read_anchors


def read_roads(registration):
    ox, oy = registration["cad_to_workface"]["origin_xy_m"]
    drawing = ezdxf.readzip(MAP, filename="mine_map.dxf")
    roads, gaps = [], {}
    for name, handles in OUTSIDE_ROADS.items():
        traces = []
        for handle in handles:
            entity = drawing.entitydb[handle]
            if entity.dxf.layer != "18---巷道":
                raise ValueError(f"Wrong roadway evidence layer for handle {handle}")
            vertices = [[p.y - oy, ox - p.x] for p in make_path(entity).flattening(0.35)]
            vertices = np.array(sorted(vertices, key=lambda point: point[0]))
            traces.append(vertices)
        lengths = [float(np.linalg.norm(a[-1] - b[0])) for a, b in zip(traces, traces[1:])]
        if max(lengths) > 15:
            raise ValueError(f"Implausibly long traced break for {name}: {lengths}")
        stack = np.concatenate(traces)
        keep = np.r_[True, np.linalg.norm(np.diff(stack, axis=0), axis=1) > 1e-5]
        trace = LineString(stack[keep])
        if not trace.is_simple:
            raise ValueError(f"Self-crossing roadway geometry for {name}")
        roads.append(trace)
        gaps[name] = lengths
    return roads, gaps


def map_calendar(frame, anchors, roads, require_direct=False):
    calendar = pd.read_csv(COHORT).query("eligible == 1").set_index("date")
    by_anchor = [a["date"] for a in anchors]
    reports = frame.set_index("date")
    rows = []
    for day, row in calendar.iterrows():
        source = (pd.Timestamp(day) - timedelta(days=2)).date().isoformat()
        index = bisect_right(by_anchor, source) - 1
        report = reports.loc[source]
        direct = pd.notna(report.direct_report_cumulative_m)
        value = report.direct_report_cumulative_m if direct else report.cumulative_advance_m
        record = {"date": day, "split": row.split, "source_day": source, "catalog_events": row.n_cd,
                  "source_type": "direct" if direct else "statistical_table"}
        if index < 0 or pd.isna(value) or (require_direct and not direct):
            rows.append({**record, "status": "no_eligible_chainage_or_past_anchor"})
            continue
        anchor = anchors[index]
        face = anchor["x"] + value - anchor["cumulative"]
        if value < anchor["cumulative"]:
            rows.append({**record, "status": "chainage_behind_last_past_anchor"})
            continue
        if any(not road.bounds[0] <= face <= road.bounds[2] for road in roads):
            rows.append({**record, "status": "face_outside_confirmed_parallel_traces"})
            continue
        starts = original.start_arclength(roads, face)
        n_segments = sum(np.floor((road.length - start) / original.LENGTH_M) for road, start in zip(roads, starts))
        status = "usable" if n_segments >= 4 else "less_than_400m"
        rows.append({**record, "face_x_m": float(face), "anchor_date": anchor["date"],
                     "segment_n": int(n_segments), "status": status})
    return pd.DataFrame(rows)


def event_membership(rows, events, roads):
    event_rows = []
    for day, data in rows.loc[rows.status.eq("usable")].groupby("date"):
        face = data.face_x_m.iloc[0]
        starts = original.start_arclength(roads, face)
        number, offsets, segments = original.make_segments(roads, starts)
        measured = events.loc[events.date.eq(day)]
        xy = measured[["local_x_m", "local_y_m"]].to_numpy()
        projected = original.project(roads, xy)
        if len(xy) != data.catalog_events.iloc[0]:
            raise ValueError(f"1208 source and frozen calendar differ on {day}")
        labels = original.membership(*projected, xy[:, 0], face, starts, number, offsets, CORRIDOR_WIDTH_M)
        event_rows.extend({"date": day, "event_id": event_id, "segment_id": int(label),
                           "road_index": segments[label][0] if label >= 0 else None,
                           "relative_block": segments[label][1] + 1 if label >= 0 else None}
                          for event_id, label in zip(measured.event_id, labels, strict=True))
    return pd.DataFrame(event_rows)


def main():
    registration = json.loads((SOURCE / "cad_registration.json").read_text(encoding="utf-8"))
    roads, gaps = read_roads(registration)
    frame = pd.read_csv(SOURCE / "daily_catalog.csv")
    production = {row.date: {"cumulative": (row.direct_report_cumulative_m if
                  pd.notna(row.direct_report_cumulative_m) else row.cumulative_advance_m)}
                  for row in frame.itertuples()}
    anchors = read_anchors(PROJECT, registration, production)
    verification = [{"date": current["date"], "past_anchor": previous["date"],
                     "proxy_minus_map_m": previous["x"] + current["cumulative"] - previous["cumulative"] - current["x"]}
                    for previous, current in zip(anchors, anchors[1:])]
    catalog = pd.read_csv(SOURCE / "events_local.csv").query("energy_j >= 10000").copy()
    catalog["date"] = catalog.timestamp.str[:10]
    outcomes = {}
    for require_direct in (False, True):
        variant = "direct_only" if require_direct else "direct_and_statistical_workbook"
        calendar = map_calendar(frame, anchors, roads, require_direct)
        events = event_membership(calendar, catalog, roads)
        own = events.assign(road_event=events.segment_id.ge(0)).groupby("date").road_event.sum()
        daily = calendar.set_index("date")
        daily["road_event"] = own.reindex(daily.index).fillna(0).astype(int)
        if require_direct:
            daily.reset_index().to_csv(HERE / "1208_geometry_days.csv", index=False)
            events.to_csv(HERE / "1208_geometry_events.csv", index=False)
        summaries = daily.groupby(["split", "status"]).agg(
            days=("catalog_events", "size"), events=("catalog_events", "sum"), targets=("road_event", "sum"))
        outcomes[variant] = [
            {"split": split, "status": status, **{key: int(value) for key, value in row.items()}}
            for (split, status), row in summaries.iterrows()
        ]
    summary = {"geometry": "Outer CAD parallel traces of 1208 across the physical working face. Middle roadway is separate.",
               "source_scope": "Archived map and prior SOS anchors, reconstructed geometrically. Historical operability unverified.",
               "chainage_formula": "D-2 reported advance + (latest no-later mapped SOS anchor X minus its reported advance)",
               "thresholds": "Four full 100 m arc segments or more, across both sides. Horizontal eligibility half-width 50 m.",
               "maximum_geometry_gap_m": {key: max(values) for key, values in gaps.items()},
               "outer_road_extents_m": {side: list(road.bounds) for side, road in zip(OUTSIDE_ROADS, roads)},
               "map_controls_causal_checks": verification, "data_support": outcomes}
    write_json(HERE / "1208_geometry_audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
