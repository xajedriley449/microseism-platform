"""Extract K47's drawn lithology intervals from the 1208 B–B′ CAD section."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import ezdxf
from ezdxf import bbox
import numpy as np
from shapely.geometry import LineString, Polygon

from register_shilawusu_1208 import CONTINUATION, SITE, read_catalog, read_continuation, read_json, sha256


INVENTORY = SITE / "geology/geology_inventory.json"
DEFAULT_CONSOLE = Path("E:/Program Files/Autodesk/AutoCAD 2026/accoreconsole.exe")
PROFILE_CSV = "K47_section_layers.csv"
PROFILE_AUDIT = "K47_section_extraction.json"
ROCK_CLASSES = {
    "泥岩": "mudstone", "砂质泥岩": "sandy_mudstone", "粉砂岩": "siltstone",
    "细砂岩": "fine_sandstone", "细粒砂岩": "fine_sandstone",
    "中砂岩": "medium_sandstone", "中粒砂岩": "medium_sandstone",
}
COAL_OUTLINES = {
    "CE7BC": ("2-2上", ["CE5A0", "CE5A1", "CE555"], 700.80, 695.38),
    "CE7BF": ("2-2中", ["CE575", "CE576", "CE555"], 694.56, 690.61),
}


def export_section_dxf(source, console, scratch):
    drawing = scratch / "section.dwg"
    dxf = drawing.with_suffix(".dxf")
    macro = drawing.with_suffix(".scr")
    shutil.copyfile(source, drawing)
    macro.write_text(f'(setvar "FILEDIA" 0)\n(command "_.DXFOUT" "{dxf.as_posix()}" 16)\n(princ)\n', encoding="ascii")
    result = subprocess.run([str(console), "/i", str(drawing), "/s", str(macro), "/l", "en-US"],
                            cwd=scratch, capture_output=True)
    if result.returncode or not dxf.is_file():
        raise RuntimeError(f"AutoCAD failed to export the source drawing (exit code {result.returncode}).")
    return dxf


def collect_geometry(doc, axis_origin, z_at_origin):
    track = LineString(np.asarray(doc.entitydb["CE680"].get_points("xy")) - axis_origin)
    sections = []
    for entity in doc.modelspace().query('LWPOLYLINE[layer=="钻孔岩性"]'):
        vertices = np.array(entity.get_points("xy"))
        if len(vertices) < 4:
            continue
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        # Column-wide outlines in the verified K47 detail. Narrow marks carry symbology.
        if (hi[0] - lo[0] < 39 or lo[0] < 19393201 or hi[0] > 19393281
                or lo[1] < axis_origin[1] + track.bounds[1] - .001 or hi[1] > axis_origin[1] + track.bounds[3] + .001):
            continue
        outline = Polygon(vertices - axis_origin)
        if not outline.is_valid:
            continue
        cut = outline.intersection(track)
        if cut.geom_type != "LineString" or cut.is_empty:
            continue
        bottom, top = (cut.bounds[i] + z_at_origin for i in (1, 3))
        previous = next((row for row in sections if abs(row["top"] - top) < .005
                         and abs(row["bottom"] - bottom) < .005), None)
        if previous:
            previous["outline_handles"].append(entity.dxf.handle)
        else:
            sections.append({"top": top, "bottom": bottom, "outline_handles": [entity.dxf.handle], "labels": []})
    sections.sort(key=lambda row: -row["top"])
    for index, row in enumerate(sections, 1):
        row["id"] = index
    gaps = []
    for upper, lower in zip(sections, sections[1:]):
        width = upper["bottom"] - lower["top"]
        if width < -.01:
            raise ValueError(f"CAD outline intervals {upper['id']} and {lower['id']} overlap")
        if width > .01:
            gaps.append({"id": f"gap{len(gaps) + 1}", "top": upper["bottom"], "bottom": lower["top"],
                         "outline_handles": [], "labels": []})
    np.testing.assert_allclose([sections[0]["top"], sections[-1]["bottom"]],
                               [track.bounds[3] + z_at_origin, track.bounds[1] + z_at_origin], atol=.0001, rtol=0)
    return sections, gaps


def collect_label_evidence(doc, sections, gaps, datum_y):
    labels = []
    for entity in doc.modelspace().query('TEXT[layer=="孔结构"]'):
        p = entity.dxf.insert
        z = p.y - datum_y
        if not 19393155 < p.x < 19393275 or not sections[-1]["bottom"] <= z <= sections[0]["top"]:
            continue
        probes = z + entity.dxf.height * np.array([0, .15, .30, .45, .60])
        label = {"handle": entity.dxf.handle, "text": entity.dxf.text.strip(), "insertion_z_m": z,
                 "probe_z_m": probes.tolist()}
        for row in sections + gaps:
            inside = (row["bottom"] <= probes) & (probes < row["top"])
            if inside.any():
                row["labels"].append({**label, "stable": bool(inside.all())})
        labels.append(label)
    return labels


def collect_symbols(doc, datum_y):
    symbols = []
    header = doc.entitydb["CEE14"].dxf.insert
    for entity in doc.modelspace().query('*[layer=="钻孔岩性"]'):
        bounds = bbox.extents([entity], fast=True)
        if not bounds.has_data or bounds.extmax.x < header.x - 95 or bounds.extmin.x > header.x + 105:
            continue
        size = bounds.extmax - bounds.extmin
        if .85 <= size.x <= 1.15 and .85 <= size.y <= 1.15:
            kind = "small_dot"
        elif 1.35 <= size.x <= 1.65 and 1.35 <= size.y <= 1.65:
            kind = "large_dot"
        elif 9 <= size.x <= 16 and size.y < .30:
            kind = "dash"
        else:
            continue
        symbols.append({"z_m": bounds.center.y - datum_y, "kind": kind, "handle": entity.dxf.handle})
    return symbols


def symbol_class(row, symbols):
    marks = [item for item in symbols if row["bottom"] <= item["z_m"] <= row["top"]]
    counts = Counter(item["kind"] for item in marks)
    cluster_tops, cluster_sizes = [], []
    small_dots = sorted((item["z_m"] for item in marks if item["kind"] == "small_dot"), reverse=True)
    for z in small_dots:
        if not cluster_tops or cluster_tops[-1] - z > .66:
            cluster_tops.append(z)
            cluster_sizes.append(0)
        cluster_sizes[-1] += 1
    if counts["dash"] and not (counts["large_dot"] or counts["small_dot"]):
        rock = "mudstone"
    elif counts["dash"] == counts["large_dot"] > 0 and not counts["small_dot"]:
        rock = "sandy_mudstone"
    elif len(set(cluster_sizes)) == 1 and not (counts["dash"] or counts["large_dot"]):
        rock = {2: "medium_sandstone", 3: "fine_sandstone", 4: "siltstone"}.get(cluster_sizes[0])
    else:
        rock = None
    return rock, [item["handle"] for item in marks]


def classify(sections, gaps, symbols):
    calibration, comparisons, pending = [], [], []
    for row in sections + gaps:
        row.update(lithology=None, seam=None, status="outline_gap" if not row["outline_handles"] else "unresolved",
                   text_handles=[], seam_evidence_handles=[])
        row["symbol_class"], row["symbol_handles"] = symbol_class(row, symbols)
        seam = next((COAL_OUTLINES[h] for h in row["outline_handles"] if h in COAL_OUTLINES), None)
        if seam:
            name, handles, map_top, map_bottom = seam
            row.update(lithology="煤", seam=name, status="named_coal_crosscheck", seam_evidence_handles=handles)
            comparisons.append({"seam": name, "section_top_bottom_m": [row["top"], row["bottom"]],
                                "mine_map_top_bottom_m": [map_top, map_bottom],
                                "section_minus_map_top_bottom_m": [row["top"] - map_top, row["bottom"] - map_bottom],
                                "section_thickness_m": row["top"] - row["bottom"],
                                "mine_map_thickness_m": map_top - map_bottom})
            continue
        if not row["outline_handles"]:
            continue
        candidates = {text["text"] for text in row["labels"]}
        direct = [text for text in row["labels"] if text["stable"] and len(candidates) == 1]
        if direct:
            rock = direct[0]["text"]
            row.update(lithology=rock, status="direct_cad_text", text_handles=[text["handle"] for text in direct])
            if row["symbol_class"]:
                if ROCK_CLASSES.get(rock) != row["symbol_class"]:
                    raise ValueError(f"Text and symbol disagree in calibration interval {row['id']}")
                calibration.append(row["id"])
        elif row["symbol_class"]:
            possible = [text for text in row["labels"] if ROCK_CLASSES.get(text["text"]) == row["symbol_class"]]
            if len(possible) == 1:
                pending.append((row, possible[0]))
    used_direct = {handle for row in sections for handle in row["text_handles"]}
    usage = Counter(text["handle"] for _, text in pending)
    for row, text in pending:
        handle = text["handle"]
        if usage[handle] == 1 and handle not in used_direct:
            row.update(lithology=text["text"], status="cad_text_with_symbol", text_handles=[handle])
    return comparisons, calibration


def write_layers(path, rows, coal_floor, collar):
    names = ["interval_id", "section_top_elevation_m", "section_bottom_elevation_m", "vertical_thickness_m",
             "vertical_depth_top_below_collar_m", "vertical_depth_bottom_below_collar_m",
             "top_above_upper_coal_floor_m", "bottom_above_upper_coal_floor_m", "lithology", "coal_seam", "evidence_status",
             "outline_handles", "matched_text_handles", "candidate_text_labels", "symbol_handles", "seam_evidence_handles"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for row in rows:
            top, bottom = row["top"], row["bottom"]
            dimensions = [top, bottom, top - bottom, collar - top, collar - bottom, top - coal_floor, bottom - coal_floor]
            candidate_labels = " | ".join(f"{item['handle']} {item['text']}" for item in row["labels"])
            writer.writerow([row["id"], *(f"{value:.3f}" for value in dimensions), row["lithology"], row["seam"], row["status"],
                             "|".join(row["outline_handles"]), "|".join(row["text_handles"]), candidate_labels,
                             "|".join(row["symbol_handles"]), "|".join(row["seam_evidence_handles"])])


def event_span_check(low, high, sections):
    project = read_json(SITE / "project.json")
    source = SITE / project["catalog"]["path"]
    _, rows, original = read_catalog(source, project["catalog"]["source_records"])
    supplemental, _, _ = read_continuation(CONTINUATION, rows, original)
    events = np.vstack([original, np.array([row[2:] for row in supplemental])])
    z = events[:, 2]
    inside = (z >= low) & (z <= high)
    inside_named = np.zeros(len(events), dtype=bool)
    for row in sections:
        if row["lithology"]:
            inside_named |= (z >= row["bottom"]) & (z < row["top"])
    cd = events[:, 3] >= project["catalog"]["target_energy_min_j"]
    return {"assumption": "Compare original SOS Z numerically to the drawing elevation range. Event geological assignments are not made.",
            "event_count": len(events), "inside_count": int(inside.sum()), "c_plus_d_count": int(cd.sum()),
            "c_plus_d_inside_count": int((inside & cd).sum()), "inside_named_interval_count": int(inside_named.sum()),
            "c_plus_d_inside_named_interval_count": int((inside_named & cd).sum()),
            "event_source_sha256": sha256(source), "continuation_sha256": sha256(CONTINUATION)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", type=Path, help="Use an existing native AutoCAD export of the source DWG")
    parser.add_argument("--core-console", type=Path, default=DEFAULT_CONSOLE)
    parser.add_argument("--output-dir", type=Path, default=SITE / "geology")
    args = parser.parse_args()
    record = read_json(INVENTORY)["borehole_archive"]["near_face_candidates"]["map_and_report_candidate"]["section_lithology_profile"]
    source = SITE / record["source_dwg"]
    dwg_hash = sha256(source)
    if dwg_hash != record["source_dwg_sha256"]:
        raise ValueError("The source drawing differs from the audited K47 section")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="K47-", dir=output) as temporary:
        scratch = Path(temporary)
        dxf = args.dxf or export_section_dxf(source, args.core_console.resolve(), scratch)
        doc = ezdxf.readfile(dxf)
        if doc.entitydb["CEE14"].dxf.text != "K47":
            raise ValueError("The DXF does not contain the expected K47 collar label")
        datum = doc.entitydb["CEBC1"].dxf.start.y - 1350.0
        low_tick, high_tick = (doc.entitydb[handle].dxf for handle in ("CEBC3", "CEBD2"))
        np.testing.assert_allclose(high_tick.insert.y - low_tick.insert.y,
                                   float(high_tick.text) - float(low_tick.text), atol=.001, rtol=0)
        axis_origin = np.array(doc.entitydb["CE680"].get_points("xy")[0])
        collar = float(doc.entitydb["CEE0D"].dxf.text)
        np.testing.assert_allclose(axis_origin[1] - datum, collar, atol=.001, rtol=0)
        sections, gaps = collect_geometry(doc, axis_origin, axis_origin[1] - datum)
        labels = collect_label_evidence(doc, sections, gaps, datum)
        comparisons, calibration = classify(sections, gaps, collect_symbols(doc, datum))
        period = [sections[-1]["bottom"], sections[0]["top"]]
        rows = sorted(sections + gaps, key=lambda row: -row["top"])
        total = sum(row["top"] - row["bottom"] for row in rows)
        np.testing.assert_allclose(total, period[1] - period[0], atol=.01, rtol=0)
        counts = Counter(row["status"] for row in rows)
        named_m = sum(row["top"] - row["bottom"] for row in rows if row["lithology"])
        coal_floor = next(row["bottom"] for row in rows if row["seam"] == "2-2上")
        layers = scratch / PROFILE_CSV
        write_layers(layers, rows, coal_floor, collar)
        audit = {
            "status": "K47_drawn_section_extraction_z_tie_pending", "source_dwg": record["source_dwg"],
            "source_dwg_sha256": dwg_hash, "source_dxf_sha256": sha256(dxf), "source_section": record["title"],
            "section_elevation_range_m": period, "section_collar_m": collar, "section_drawing_y_minus_elevation_m": datum,
            "axis_handle": "CE680", "reference_elevation_handle": "CEBC1", "scale_check_text_handles": ["CEBC3", "CEBD2"],
            "terminal_reported_borehole_depth_m": 856.15,
            "outlined_intervals": len(sections), "outline_gaps": [[row["top"], row["bottom"]] for row in gaps],
            "native_lithology_text_count": len(labels), "status_counts": dict(counts), "named_vertical_thickness_m": named_m,
            "visible_vertical_thickness_m": total, "named_vertical_fraction": named_m / total,
            "symbol_checked_against_clear_text_interval_ids": calibration, "coal_comparison": comparisons,
            "upper_coal_floor_section_relative_origin_m": coal_floor,
            "vertical_policy": "Use native section elevations. Near-coal differences from the mine plan are not applied to the entire borehole or SOS Z.",
            "lithology_policy": "Name layers by stable drawing text, unique text cross-checked by CAD symbols, or the two independently identified coal bodies. Keep ambiguous and nonclosed rows unresolved.",
            "event_span_check": event_span_check(*period, sections), "profile_csv_sha256": sha256(layers),
        }
        check = scratch / PROFILE_AUDIT
        check.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for artifact in (layers, check):
            artifact.replace(output / artifact.name)
    print(f"{len(sections)} outlines, {len(gaps)} gaps, {sum(bool(row['lithology']) for row in rows)} named intervals: {output}")


if __name__ == "__main__":
    main()
