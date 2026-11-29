"""Read AutoCAD DXFOUT files and retain evidence in the mine map's own WCS."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import ezdxf


OUTPUT = Path(__file__).resolve().parent
MAP_DIR = OUTPUT.parent / "raw"
MINE_MAP = MAP_DIR / "石拉乌素煤矿2023年2月份采掘工程平面图 （1：5000）.dwg"
SEISMIC_MAP = MAP_DIR / "地质资料" / "石拉乌素煤矿矿震事件图平剖图（南翼+北翼）2.9(1).dwg"
FACE_HANDLES = ("1059F", "105A0", "105A7", "105A8", "105A9", "105B6")
LABEL_HANDLES = ("10659", "202A", "2041", "2047", "2051", "2052", "2053", "2059", "205A", "207D")
PLAN_LABEL_PAIRS = (("84FC", "202A"), ("8510", "2051"), ("8511", "2052"), ("8512", "2053"), ("8519", "205A"))
WIDTH_HANDLE = "1059F"


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def xy(point):
    return tuple(point)[:2]


def polyline(entity):
    if entity.dxftype() == "LINE":
        return [xy(entity.dxf.start), xy(entity.dxf.end)]
    assert entity.dxftype() == "LWPOLYLINE"
    return [(float(x), float(y)) for x, y in entity.get_points("xy")]


def source_entity(entity):
    record = {"handle": entity.dxf.handle, "type": entity.dxftype(), "layer": entity.dxf.layer}
    if entity.dxftype() in ("TEXT", "MTEXT"):
        record.update(text=entity.dxf.text, insert_xy=xy(entity.dxf.insert))
    else:
        record["vertices_xy"] = polyline(entity)
        if entity.dxftype() == "LWPOLYLINE":
            record["vertices_xy_bulge"] = [tuple(float(v) for v in p) for p in entity.get_points("xyb")]
            record["closed_flag"] = entity.closed
    return record


def grid_evidence(model):
    positions = {"x": [], "y": []}
    for entity in model.query('LINE[layer=="4---坐标网格"]'):
        a, b = polyline(entity)
        if math.dist(a, b) < 2000.0:
            continue
        for i, axis in enumerate(positions):
            if abs(a[i] - b[i]) < 1e-6 and abs(a[i] / 1000 - round(a[i] / 1000)) < 1e-9:
                positions[axis].append({"handle": entity.dxf.handle, "ordinate": a[i]})
    for axis, records in positions.items():
        assert len({r["ordinate"] for r in records}) >= 4, axis
    return positions


def compare_plan_labels(mine, regulations):
    shifts = []
    for appendix_handle, mine_handle in PLAN_LABEL_PAIRS:
        a, b = regulations.entitydb[appendix_handle], mine.entitydb[mine_handle]
        assert a.dxf.text == b.dxf.text
        shifts.append({"text": a.dxf.text, "appendix_handle": appendix_handle, "mine_map_handle": mine_handle,
                       "appendix_xy": xy(a.dxf.insert), "mine_map_xy": xy(b.dxf.insert),
                       "difference_xy": xy(b.dxf.insert - a.dxf.insert)})
    anchor = shifts[0]["difference_xy"]
    residual = max(math.dist(anchor, row["difference_xy"]) for row in shifts)
    assert residual < 1e-5
    return {"tested_formula": "mine_map_xy = appendix_xy + translation_xy", "translation_xy": anchor,
            "max_label_anchor_residual_m": residual, "controls": shifts,
            "scope": "agreement of named CAD annotation positions between drawings; no microseismic catalog registration"}


def preview(model, candidate_edges, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    origin = (19382500.0, 4317800.0)
    xlim, ylim = (-430, 510), (-130, 3420)

    def relative(points):
        return [(x - origin[0], y - origin[1]) for x, y in points]

    base = []
    for entity in model.query('LINE LWPOLYLINE[layer=="18---巷道"]'):
        points = relative(polyline(entity))
        xs, ys = zip(*points)
        if min(xs) <= xlim[1] and max(xs) >= xlim[0] and min(ys) <= ylim[1] and max(ys) >= ylim[0]:
            base.append(points)

    fig, ax = plt.subplots(figsize=(5.4, 10), layout="constrained")
    ax.add_collection(LineCollection(base, linewidths=0.35, colors="#adb6be", alpha=0.7, label="Roadway linework"))
    for record in candidate_edges:
        if record["handle"] == "105A0":
            continue
        points = relative(record["vertices_xy"])
        xs, ys = zip(*points)
        transverse = record["handle"] == WIDTH_HANDLE
        ax.plot(xs, ys, color="#c6543d" if transverse else "#167b81", linewidth=2 if transverse else 1.45,
                label="South transverse candidate 1059F" if transverse else ("Recovery extent fragments" if record["handle"] == "105A7" else None))
    names = {"10659": "1208 face", "2059": "Auxiliary roadway", "205A": "Conveyor roadway",
             "2052": "Central roadway", "207D": "Crosscut"}
    for row in labels:
        tag = names.get(row["handle"])
        if tag:
            ((x, y),) = relative([row["insert_xy"]])
            ax.scatter(x, y, color="#192937", s=7, zorder=4)
            left = row["handle"] == "2059"
            ax.annotate(tag, (x, y), xytext=(-5 if left else 5, 5), textcoords="offset points",
                        ha="right" if left else "left", fontsize=7, color="#192937")
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="CAD X minus 19,382,500 (m)", ylabel="CAD Y minus 4,317,800 (m)")
    ax.set_title("1208 CAD evidence in map WCS\nCatalog registration and final perimeter pending", fontsize=10)
    ax.grid(color="#dce1e5", linewidth=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.065), fontsize=6, framealpha=0.97)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mine_map_dxf", type=Path)
    parser.add_argument("regulations_appendix_dxf", type=Path)
    parser.add_argument("seismic_map_dxf", type=Path)
    parser.add_argument("--appendix-dwg", required=True, type=Path)
    args = parser.parse_args()
    mine = ezdxf.readfile(args.mine_map_dxf)
    model = mine.modelspace()
    appendix = ezdxf.readfile(args.regulations_appendix_dxf)
    seismic = ezdxf.readfile(args.seismic_map_dxf)
    assert model.entitydb["10659"].dxf.text == "1208工作面"
    edges = [source_entity(model.entitydb[h]) for h in FACE_HANDLES]
    labels = [source_entity(model.entitydb[h]) for h in LABEL_HANDLES]
    width = math.dist(*polyline(model.entitydb[WIDTH_HANDLE]))
    assert 288 < width < 290
    borehole_centers = [xy(model.entitydb[h].dxf.center) for h in ("F58", "F5A")]
    assert borehole_centers[0] == borehole_centers[1] and model.entitydb["103C"].dxf.text == "S08"
    hole_log_xy = (4322003.19, 385977.47)
    mapped_hole = (19000000 + hole_log_xy[1], hole_log_xy[0])
    hole_residual = math.dist(mapped_hole, borehole_centers[0])
    assert hole_residual <= 0.002
    # Retain the original coordinate text as evidence, including discrepancies.
    comparison_text = {h: seismic.entitydb[h].dxf.text for h in ("D56B2", "D58A4", "D58A2", "D58A3", "EAD85", "EAD86", "EAD8A", "EAD88", "EAD89")}
    audit = {
        "state": "CAD-native geometry extracted and independently traceable; catalog registration pending",
        "source_hashes": {"engineering_map_DWG": hash_file(MINE_MAP), "seismic_map_DWG": hash_file(SEISMIC_MAP),
                          "regulation_appendix_3_DWG_OLE_Contents": hash_file(args.appendix_dwg)},
        "regulation_appendix_source": {"document": "raw/生产资料/1208综放工作面作业规程10.1.docx",
                                      "OLE_member": "word/embeddings/oleObject117.bin", "stream": "Contents",
                                      "appendix": "附图3：1208工作面位置与巷道布置平面图"},
        "extraction": "AutoCAD 2026 Core Console DXFOUT with precision 16 on disposable DWG copies; modelspace evidence read by ezdxf",
        "model_space_entities": len(model),
        "cad_unit_evidence": {"INSUNITS_code": mine.units, "grid_spacing_m": 1000,
                              "lines_on_numbered_grid": grid_evidence(model),
                              "interpretation": "Grid coordinates and candidate face width support metres despite the INSUNITS setting."},
        "map_cad_entities": {"roadway_labels": labels, "face_and_recovery_extent_candidates": edges,
                             "south_transverse_candidate_length_m": width,
                             "status": "Original CAD features. Cut origin, final stop line and closed analysis polygon require separate confirmation."},
        "regulation_appendix_label_tie": compare_plan_labels(mine, appendix),
        "S08_independent_collar_check": {"borehole_log_original_XY": hole_log_xy, "formula": "map (19000000+source_Y, source_X)",
                                        "CAD_symbol_handles": ["F58", "F5A"], "CAD_label_handle": "103C", "map_xy": borehole_centers[0],
                                        "residual_m": hole_residual, "log_elevation_H_m": 1340.36,
                                        "CAD_elevation_label": model.entitydb["F59"].dxf.text, "CAD_elevation_label_handle": "F59",
                                        "scope": "Single named collar; not an event-catalog control or a validated 1208 local geology profile"},
        "seismic_figure_annotations": comparison_text,
        "event_catalog_registration": {"status": "unresolved", "formula": None,
                                       "reason": "No accepted common points between the event table (local XY) and the CAD modelspace. Candidate event annotations vary in Z or place across the two sources."},
    }
    (OUTPUT / "cad_geometry_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    preview(model, edges, labels, OUTPUT / "1208_cad_evidence.png")
    print(f"1208 audit exported from {len(model)} modelspace entities; width candidate {width:.3f} m.")


if __name__ == "__main__":
    main()
