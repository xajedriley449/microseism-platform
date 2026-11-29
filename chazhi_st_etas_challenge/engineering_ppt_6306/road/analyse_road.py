"""Equal-mileage review of two CAD gate-road edge traces in the locked 6306 replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString
from shapely.ops import substring

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
STAGE = PROJECT / "chazhi_6306_new2/stage05_domain"
BASE = PROJECT / "chazhi_st_etas_challenge/trained_optimization"
CATALOGUE = PROJECT / "chazhi_6306_new6/data/source/events_local.csv"
MARGINALS = HERE.parent / "probability_marginals.npz"
EDGE_HANDLES = {
    "06运顺": ("2E560", "2E528", "2E527", "2E525", "2EEBE"),
    "06轨顺": ("2E6A0", "2E69F", "2E69E"),
}
LENGTH_M = 100.0
BUDGET_BLOCKS = 4
WIDTHS_M = (25.0, 50.0, 100.0)
PRIMARY_WIDTH = 50.0
EXAMPLE_DATE = "2023-06-09"
METHODS = ("reference", "corrected", "nearest_face")

sys.path.insert(0, str(STAGE))
from core import transform_cad


def source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_road_edges():
    records = json.loads((STAGE / "inputs/cad_boundary_evidence.json").read_text(encoding="utf-8"))
    registration = json.loads((STAGE / "inputs/registration.json").read_text(encoding="utf-8"))
    by_handle = {row["top_handle"]: row for row in records}
    roads, lengths, gaps = [], {}, {}
    for name, handles in EDGE_HANDLES.items():
        traces = [transform_cad(by_handle[h]["cad_wcs_xyz"], registration) for h in handles]
        if any(by_handle[h]["layer"] != "煤巷" for h in handles):
            raise ValueError(f"Unexpected road drawing layer for {name}")
        for i, trace in enumerate(traces):
            if trace[0, 0] > trace[-1, 0]:
                traces[i] = trace[::-1]
        end_gaps = [float(np.linalg.norm(a[-1] - b[0])) for a, b in zip(traces, traces[1:])]
        if max(end_gaps) > 15:
            raise ValueError(f"Unbounded trace gap for {name}: {end_gaps}")
        vertices = np.concatenate(traces)
        kept = np.r_[True, np.linalg.norm(np.diff(vertices, axis=0), axis=1) > 1e-5]
        road = LineString(vertices[kept])
        if not road.is_simple:
            raise ValueError(f"Unexpected self-crossing for {name}")
        roads.append(road)
        lengths[name] = float(road.length)
        gaps[name] = end_gaps
    return roads, lengths, gaps


def project(roads, xy):
    points = shapely.points(xy)
    dist = np.stack([shapely.distance(road, points) for road in roads])
    sid = np.argmin(dist, axis=0)
    arclen = np.stack([shapely.line_locate_point(road, points) for road in roads])
    idx = np.arange(len(xy))
    return sid, arclen[sid, idx], dist[sid, idx]


def start_arclength(roads, face_x):
    cut = LineString([(face_x, -500), (face_x, 800)])
    arcs = []
    for road in roads:
        root = road.intersection(cut)
        if root.geom_type == "Point" and not root.is_empty:
            point = root
        elif root.geom_type == "MultiPoint":
            # A slight backtracking polyline around a recess may meet the cut more than once.
            point = max(root.geoms, key=road.project)
        else:
            raise ValueError(f"Untraceable intersection at advance coordinate {face_x}")
        arcs.append(road.project(point))
    return np.array(arcs)


def make_segments(roads, starts):
    number = np.floor(np.array([r.length for r in roads]) / LENGTH_M - starts / LENGTH_M).astype(int)
    offsets = np.r_[0, np.cumsum(number)[:-1]]
    segments = [(sid, k, substring(road, starts[sid] + k * LENGTH_M, starts[sid] + (k + 1) * LENGTH_M))
                for sid, road in enumerate(roads) for k in range(number[sid])]
    if len(segments) < BUDGET_BLOCKS or any(abs(seg.length - LENGTH_M) > 1e-8 for _, _, seg in segments):
        raise ValueError("Comparison loses its equal review mileage")
    return number, offsets, segments


def membership(sid, s, d, x, face, starts, number, offsets, width):
    advance_index = np.floor((s - starts[sid]) / LENGTH_M).astype(int)
    valid = (advance_index >= 0) & (advance_index < number[sid]) & (d <= width) & (x >= face)
    return np.where(valid, offsets[sid] + advance_index, -1)


def bootstrap(daily, reference, candidate, seed=6306):
    data = daily.pivot(index="date", columns="method", values="hits").sort_index()
    dates = pd.to_datetime(data.index)
    denominators = daily[daily.method.eq(reference)].set_index("date").reindex(data.index).eligible.to_numpy()
    delta = (data[candidate] - data[reference]).to_numpy()
    origin = dates[0]
    block_ids = {"14d": (dates - origin).days // 14, "month": dates.to_period("M")}
    out = {}
    for name, blocks in block_ids.items():
        _, codes = np.unique(blocks, return_inverse=True)
        counts = np.bincount(codes, weights=denominators)
        gains = np.bincount(codes, weights=delta)
        rng = np.random.default_rng(seed)
        ix = rng.integers(0, len(counts), size=(20000, len(counts)))
        n = counts[ix].sum(axis=1)
        samples = gains[ix].sum(axis=1)[n > 0] / n[n > 0]
        q = np.quantile(samples, (0.025, 0.975))
        out[name] = [float(x) for x in q]
    return {"point_delta": float(delta.sum() / denominators.sum()), "paired_95_ci": out}


def event_frame():
    sample = pd.read_csv(BASE / "6306/extended/evaluation_events.csv")
    sample = sample.loc[sample.cohort.eq("common"), ["date", "event_id"]].sort_values(["date", "event_id"])
    coords = pd.read_csv(CATALOGUE, usecols=["event_id", "timestamp", "local_x_m", "local_y_m"])
    events = sample.merge(coords, on="event_id", validate="one_to_one")
    if len(events) != 137 or not events.date.eq(events.timestamp.str[:10]).all():
        raise ValueError("Strict observed events differ from the spatial replay archive")
    return events


def analyse(output_dir):
    # Locked, readily interpretable primary scenario. Secondary widths are sensitivity analyses.
    data = dict(np.load(MARGINALS))
    roads, lengths, gaps = read_road_edges()
    events = event_frame()
    dates = data["dates"].astype(str)
    if len(dates) != 254 or not events.date.isin(dates).all():
        raise ValueError("Strict calendar is not available")
    x = (data["x_edges"][1:] + data["x_edges"][:-1]) / 2
    y = (data["y_edges"][1:] + data["y_edges"][:-1]) / 2
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    cell_proj = project(roads, xy)
    loc = events[["local_x_m", "local_y_m"]].to_numpy()
    event_proj = project(roads, loc)
    event_pieces = {day: np.flatnonzero(events.date.eq(day)) for day in events.date.unique()}
    daily, outcomes, example = [], [], None

    for idx, (day, face) in enumerate(zip(dates, data["face_x"], strict=True)):
        starts = start_arclength(roads, face)
        number, offsets, segments = make_segments(roads, starts)
        selected_dates = event_pieces.get(day, np.empty(0, dtype=int))
        for width in WIDTHS_M:
            yseg = membership(*(a[selected_dates] for a in event_proj), loc[selected_dates, 0], face,
                              starts, number, offsets, width)
            eligible = yseg >= 0
            cell_segments = membership(*cell_proj, xy[:, 0], face, starts, number, offsets, width)
            in_area = cell_segments >= 0
            segment_midpoints = np.array([line.interpolate(0.5, normalized=True).x for _, _, line in segments])

            selected = {}
            for name in METHODS:
                if name == "nearest_face":
                    score = -np.abs(segment_midpoints - face)
                else:
                    field = data[f"{name}_xy"][idx].ravel()
                    score = np.bincount(cell_segments[in_area], weights=field[in_area], minlength=len(segments))
                # Descending score, then distance along X to the current face, then a fixed segment index.
                order = np.lexsort((np.arange(len(segments)), np.abs(segment_midpoints-face), -score))
                top = order[:BUDGET_BLOCKS]
                selected[name] = top.tolist()
                hit = np.isin(yseg, top)
                if np.any(hit & ~eligible):
                    raise ValueError("Ineligible event counted")
                selected_lines = shapely.union_all([segments[j][2] for j in top])
                distance = shapely.distance(selected_lines, shapely.points(loc[selected_dates][eligible]))
                daily.append({"date": day, "corridor_half_width_m": width, "method": name,
                              "eligible": int(eligible.sum()), "all_events": len(selected_dates),
                              "hits": int(hit.sum()), "distance_m_sum_eligible": float(distance.sum()),
                              "budget_m": BUDGET_BLOCKS * LENGTH_M, "candidate_segments": len(segments),
                              "selected_segment_ids": ";".join(f"{segments[j][0]}-{segments[j][1]+1}" for j in top)})
                for j, event_id in enumerate(events.event_id.to_numpy()[selected_dates]):
                    outcomes.append({"date": day, "event_id": event_id, "corridor_half_width_m": width,
                                     "method": name, "eligible": int(eligible[j]), "hit": int(hit[j])})
            if day == EXAMPLE_DATE and width == PRIMARY_WIDTH:
                example = {"date": day, "face": float(face),
                           "segments": [{"road": s, "index": j, "xy": list(line.coords)}
                                        for s, j, line in segments],
                           "selected": selected, "event_xy": loc[selected_dates].tolist(),
                           "eligible": eligible.tolist()}
    frame = pd.DataFrame(daily)
    evout = pd.DataFrame(outcomes)
    frame.to_csv(output_dir / "road_daily.csv", index=False)
    evout.to_csv(output_dir / "road_event_results.csv", index=False)
    settings = {
        "fixed_mileage_m": BUDGET_BLOCKS * LENGTH_M, "candidate_road_edge_handles": EDGE_HANDLES,
        "roads_length_m": lengths, "drawing_gap_lengths_m": gaps, "segment_length_m": LENGTH_M,
        "candidate_rule": "100 m full arc-length blocks forward of D-2 face on archived CAD inner road edges only; unfinished tail excluded",
        "geometry_limit": "horizontal XY proxy and archived geometric scenario; daily road operability and mine-approved buffer not verified",
        "source_geometry_note": "April 2024 CAD references reused retrospectively; not a date-specific roadway availability record.",
        "primary_half_width_m": PRIMARY_WIDTH, "sensitivity_half_width_m": WIDTHS_M,
        "analysis_width_note": "same analytical horizontal buffer for all methods, no physical danger boundary",
        "observations": 137, "dates": len(dates), "model_sha": source_sha(MARGINALS),
    }
    summary = []
    for width, group in frame.groupby("corridor_half_width_m", sort=True):
        summary_group = []
        for name, q in group.groupby("method", sort=False):
            total = int(q.hits.sum())
            denom = int(q.eligible.sum())
            summary_group.append({"method": name, "eligible": denom, "hits": total,
                                  "eligible_cover": total / denom, "overall_cover": total / 137,
                                  "mean_distance_to_selected_edges_m": float(q.distance_m_sum_eligible.sum() / denom)})
        event_rows = evout.loc[evout.corridor_half_width_m.eq(width)]
        pairs = event_rows.pivot(index=["date", "event_id"], columns="method", values="hit")
        selections = group.pivot(index="date", columns="method", values="selected_segment_ids")
        selections = selections.apply(lambda column: column.map(lambda value: tuple(sorted(value.split(";")))))
        equal_days = int(((selections.reference == selections.corrected) & (selections.reference == selections.nearest_face)).sum())
        summary.append({"half_width_m": width, "methods": summary_group, "n_candidate_min": int(group.candidate_segments.min()),
                        "n_candidate_max": int(group.candidate_segments.max()), "identical_selected_sets_all_three_days": equal_days,
                        "corrected_vs_reference": bootstrap(group, "reference", "corrected"),
                        "corrected_vs_nearest_face": bootstrap(group, "nearest_face", "corrected"),
                        "reference_vs_nearest_face": bootstrap(group, "nearest_face", "reference"),
                        "gain_vs_reference": int(((pairs.corrected==1) & (pairs.reference==0)).sum()),
                        "loss_vs_reference": int(((pairs.corrected==0) & (pairs.reference==1)).sum())})
    out = {"settings": settings, "summary": summary, "example": example}
    (output_dir / "road_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"settings": settings, "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-blocks", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    BUDGET_BLOCKS = args.budget_blocks
    args.out.mkdir(parents=True, exist_ok=True)
    analyse(args.out)


