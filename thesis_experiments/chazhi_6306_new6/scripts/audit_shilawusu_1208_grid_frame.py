"""Match the text at the 1208 map border to its actual CAD grid ordinates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import ezdxf


ROOT = Path(__file__).resolve().parents[1] / "data/external/shilawusu_1208"
GEOMETRY = ROOT / "geometry"
MAP = ROOT / "raw/石拉乌素煤矿2023年2月份采掘工程平面图 （1：5000）.dwg"
COMPARISON = ROOT / "raw/地质资料/20年4月井上下对照图10000.dwg"
EVENTS = ROOT / "intake/events_intake.csv"


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_copy(dwg, original, dxf):
    digest = hash_file(original)
    if hash_file(dwg) != digest:
        raise ValueError(f"Conversion input differs from staged source: {dwg}")
    return {"drawing": original.relative_to(ROOT).as_posix(), "dwg_sha256": digest, "exported_dxf_sha256": hash_file(dxf)}


def verify_border(doc):
    grid = "4---坐标网格"
    model = doc.modelspace()
    segments = [(e.dxf.handle, tuple(e.dxf.start)[:2], tuple(e.dxf.end)[:2])
                for e in model.query("LINE") if e.dxf.layer == grid]
    edge = list(doc.entitydb["1A06A"].get_points("xy"))
    frame_middle = [(min(p[i] for p in edge) + max(p[i] for p in edge)) / 2 for i in (0, 1)]
    segments += [("1A06A", a, b) for a, b in zip(edge, edge[1:])]
    rows = []
    for label in model.query("TEXT"):
        number = label.dxf.text.strip()
        if label.dxf.layer not in (grid, "2--图框") or not number.isdecimal():
            continue
        value = int(number)
        axis = 0 if value >= 10_000_000 else 1
        coordinate = label.dxf.insert[axis]
        matches = [s for s in segments if abs(s[1][axis] - value) < 1e-6
                   and abs(s[2][1 - axis] - s[1][1 - axis]) > 1000]
        assert matches, (label.dxf.handle, value)
        handle, start, end = min(matches, key=lambda row: abs(row[2][axis] - value))
        side_names = ("south", "north") if axis == 0 else ("west", "east")
        side = side_names[int(label.dxf.insert[1 - axis] > frame_middle[1 - axis])]
        rows.append({"label_handle": label.dxf.handle, "label_layer": label.dxf.layer,
                     "label_value_m": value, "axis": "east_X" if axis == 0 else "north_Y", "frame_side": side,
                     "label_anchor_x_m": label.dxf.insert.x, "label_anchor_y_m": label.dxf.insert.y,
                     "label_anchor_offset_on_numbered_axis_m": coordinate - value,
                     "grid_handle": handle, "line_start_ordinate_m": start[axis], "line_end_ordinate_m": end[axis],
                     "max_endpoint_minus_label_abs_m": max(abs(start[axis] - value), abs(end[axis] - value))})
    assert len(rows) == 24
    return rows


def comparison_notes(doc):
    bbox_datum = []
    for handle in ("611A", "611B"):
        note = doc.entitydb[handle]
        bbox_datum.append({"handle": handle, "layer": note.dxf.layer, "text": note.dxf.text})
    grid = sorted({int(e.dxf.text.strip()) for e in doc.modelspace().query("TEXT")
                   if e.dxf.layer == "经纬网" and e.dxf.text.strip().isdecimal()})
    assert 19_377_000 in grid
    return {"frame_datum_text": bbox_datum, "printed_easting_ordinates_m": [n for n in grid if n >= 10_000_000],
            "printed_northing_ordinates_m": [n for n in grid if 4_300_000 < n < 4_400_000]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("mine-dxf", "mine-conversion-input", "comparison-dxf", "comparison-conversion-input"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    mine_source = check_copy(args.mine_conversion_input, MAP, args.mine_dxf)
    comparison_source = check_copy(args.comparison_conversion_input, COMPARISON, args.comparison_dxf)
    mine = ezdxf.readfile(args.mine_dxf)
    pairs = verify_border(mine)
    comparison = comparison_notes(ezdxf.readfile(args.comparison_dxf))
    with EVENTS.open(encoding="utf-8-sig", newline="") as stream:
        events = list(csv.DictReader(stream))
    event_bounds = {}
    for axis in "xy":
        values = [float(row[f"source_{axis}_m"]) for row in events]
        event_bounds[axis] = [min(values), max(values)]
    grid_values = {axis: sorted({r["label_value_m"] for r in pairs if r["axis"] == axis}) for axis in ("east_X", "north_Y")}
    by_side = {side: sorted(r["label_value_m"] for r in pairs if r["frame_side"] == side)
               for side in ("north", "south", "east", "west")}
    assert by_side["north"] == by_side["south"] == grid_values["east_X"]
    assert by_side["east"] == grid_values["north_Y"]
    with (GEOMETRY / "cad_grid_frame_pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    audit = {"map_source": mine_source, "primary_label_pairs": len(pairs),
             "primary_grid_values_by_axis_m": grid_values,
             "primary_grid_values_by_frame_side_m": by_side,
             "frame_reading_order": "Cross-check X on north/south borders and read the full Y series on the east border.",
             "CAD_grid_findings": "Printed labels correspond directly to projected metre ordinates on the CAD axes. Pair against lines rather than text anchors.",
             "comparison_map": {**comparison_source, **comparison}, "raw_catalog_xy_bounds_m": event_bounds,
             "candidate_offsets_checked_against_printed_values": {
                 "easting_19377000": 19377000 in comparison["printed_easting_ordinates_m"],
                 "northing_4315000": 4315000 in comparison["printed_northing_ordinates_m"] or 4315000 in grid_values["north_Y"]},
             "catalog_registration": "unresolved. A printed ordinate matching a candidate offset does not establish the monitoring export origin."}
    (GEOMETRY / "cad_grid_frame_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"Verified {len(pairs)} frame-label-to-grid pairs and archived 2020 datum notes.")


if __name__ == "__main__":
    main()
