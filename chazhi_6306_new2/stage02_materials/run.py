"""Read-only DXF evidence extraction. Does not approve geometry or define a domain."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import traceback
from datetime import datetime

DXF_NAME = "东滩煤矿2024年4月采掘工程平面图.dxf"
KEY = re.compile(r"63.?0[4-7]|补(?:30|37)|东30|(?<!\d)170(?!\d)|LF.?22|LFQ.?4|DF.?2")
TEXT_TYPES = {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}
CURVES = {"LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "ARC", "ELLIPSE", "SPLINE", "HELIX"}


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(p, rows, fields):
    with Path(p).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def local_xy(points, transform, swapped=False):
    ox, oy = transform["origin_world_xy_m"]
    a = math.radians(transform["clockwise_degrees"])
    c, s = math.cos(a), math.sin(a)
    out = []
    for p in points:
        x, y = (p[1], p[0]) if swapped else p[:2]
        x, y = x - ox, y - oy
        out.append([x * c + y * s, -x * s + y * c])
    return out


def overlaps(points, roi):
    """Bounding-box overlap, including long entities crossing the search window."""
    xs, ys = zip(*points)
    x0, x1, y0, y1 = roi
    return max(xs) >= x0 and min(xs) <= x1 and max(ys) >= y0 and min(ys) <= y1


def flatten(e, trace, inherited_layer, issues, depth=0):
    typ = e.dxftype()
    layer = str(e.dxf.get("layer", "0"))
    layer = inherited_layer if layer == "0" and inherited_layer else layer
    if depth > 16:
        issues.append({"trace": trace, "type": typ, "reason": "block_depth_limit"})
        return
    if typ == "INSERT":
        block = e.block()
        if block is not None and (block.block.is_xref or block.block.is_xref_overlay):
            issues.append({"trace": trace, "type": typ, "reason": "external_reference_not_loaded", "name": e.dxf.name})
        instances = e.multi_insert() if e.mcount > 1 else [e]
        for i, ins in enumerate(instances):
            prefix = f"{trace}/INSERT:{ins.dxf.name}[{i}]"
            for j, att in enumerate(ins.attribs):
                yield att, f"{prefix}/ATTRIB[{j}]", layer

            def skipped(entity, reason):
                issues.append({"trace": prefix, "type": entity.dxftype(), "reason": str(reason)})

            try:
                for j, sub in enumerate(ins.virtual_entities(skipped_entity_callback=skipped)):
                    yield from flatten(sub, f"{prefix}/{j}", layer, issues, depth + 1)
            except Exception as ex:
                issues.append({"trace": prefix, "type": typ, "reason": repr(ex)})
    elif typ in {"DIMENSION", "LEADER", "MLEADER", "MULTILEADER"} and hasattr(e, "virtual_entities"):
        try:
            for j, sub in enumerate(e.virtual_entities()):
                yield from flatten(sub, f"{trace}/{typ}[{j}]", layer, issues, depth + 1)
        except Exception as ex:
            issues.append({"trace": trace, "type": typ, "reason": repr(ex)})
    else:
        yield e, trace, layer


def entity_parts(e, tolerance):
    from ezdxf import path
    typ = e.dxftype()
    if typ in TEXT_TYPES:
        text = e.plain_text() if hasattr(e, "plain_text") else str(e.dxf.get("text", ""))
        if typ == "MTEXT":
            pos = e.dxf.insert
        else:
            _, pos, _ = e.get_placement()
            pos = e.ocs().to_wcs(pos)
        return [("text_anchor", [list(pos)], text)]
    if typ == "POINT":
        return [("point", [list(e.dxf.location)], "")]
    if typ in CURVES:
        paths = [path.make_path(e)]
    elif typ == "HATCH":
        paths = list(path.from_hatch(e))
    else:
        raise NotImplementedError(typ)
    result = []
    for p in paths:
        for sub in p.sub_paths():
            pts = [list(v) for v in sub.flattening(tolerance)]
            if pts:
                result.append(("closed_curve" if sub.is_closed else "curve", pts, ""))
    return result


def read_event_overlay(project, transform, explicit=None):
    candidates = [explicit] if explicit else list((project / "outputs").rglob("events_local.csv"))
    candidates = [Path(p) for p in candidates if p and Path(p).is_file()]
    if not candidates:
        return [], {"status": "not_found"}
    p = max(candidates, key=lambda q: q.stat().st_mtime_ns)
    rows = []
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"world_x_m", "world_y_m", "energy_j"}
        if not required.issubset(reader.fieldnames or []):
            return [], {"status": "unsupported_columns", "path": str(p)}
        for n, r in enumerate(reader, 2):
            vals = [float(r["world_x_m"]), float(r["world_y_m"]), float(r["energy_j"])]
            if not all(math.isfinite(x) for x in vals):
                raise ValueError(f"Nonfinite event overlay at {p}:{n}")
            u, v = local_xy([vals[:2]], transform)[0]
            rows.append([u, v, vals[2]])
    return rows, {"status": "loaded_for_descriptive_overlay_only", "path": str(p), "sha256": sha256(p), "count": len(rows)}


def plot_review(folder, roi, events, label_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib import font_manager
    families = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next((n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei") if n in families), None)
    if chinese:
        plt.rcParams["font.sans-serif"] = [chinese, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    translit = {"补37": "Bu37", "补30": "Bu30", "东30": "Dong30", "上": "U"}
    for hypothesis in ("direct", "swapped"):
        source = folder / f"geometry_{hypothesis}.jsonl"
        if source.stat().st_size == 0:
            continue
        lines, anchors = [], []
        with source.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["kind"] in {"curve", "closed_curve"}:
                    lines.append(r["local_uv_assuming_m"])
                elif r["kind"] == "point":
                    anchors.extend(r["local_uv_assuming_m"])
        fig, ax = plt.subplots(figsize=(15, 10))
        ax.add_collection(LineCollection(lines, colors="#65717d", linewidths=.35, alpha=.75))
        if anchors:
            xs, ys = zip(*anchors)
            ax.scatter(xs, ys, s=4, color="#273f50", alpha=.7)
        if events:
            for high, color, size in ((False, "#188794", 3), (True, "#e34032", 32)):
                sub = [r for r in events if (r[2] >= 100000) == high]
                if sub:
                    ax.scatter([r[0] for r in sub], [r[1] for r in sub], s=size, c=color,
                               alpha=.85 if high else .25, label="E >= 100000 J" if high else "E < 100000 J", zorder=3)
            ax.legend(loc="upper right")
        for r in label_rows:
            if r["hypothesis"] != hypothesis or not r["key_match"]:
                continue
            if not overlaps([[r["u_assuming_m"], r["v_assuming_m"]]], roi):
                continue
            txt = r["text"]
            if not chinese:
                for a, b in translit.items():
                    txt = txt.replace(a, b)
                txt = txt.encode("ascii", errors="ignore").decode()
            ax.text(r["u_assuming_m"], r["v_assuming_m"], txt[:60], fontsize=7, color="#132b66", clip_on=True)
        ax.set(xlim=roi[:2], ylim=roi[2:], xlabel="Local u (m assumed; registration pending)",
               ylabel="Local v (m assumed; registration pending)",
               title=f"6306 CAD review: {hypothesis} axis hypothesis — NOT a final study domain")
        ax.set_aspect("equal")
        ax.grid(alpha=.16)
        fig.tight_layout()
        fig.savefig(folder / f"cad_review_{hypothesis}.png", dpi=170)
        plt.close(fig)


def extract(dxf, project, out, transform, roi, tolerance=.5, events_path=None, make_plot=True):
    import ezdxf
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    summary = {"status": "RUNNING", "dxf": str(dxf), "source_sha256_before": sha256(dxf),
               "transform": transform, "lookup_roi_local_assuming_m": roi,
               "roi_purpose": "Engineering drawing lookup only. Not a study domain or event inclusion rule.",
               "pdf_role": "Already face-aligned. Not read or rotated by this script.",
               "registration_verified": False, "face_polygon_verified": False,
               "geology_integrated": False, "ezdxf_version": ezdxf.__version__}
    try:
        print("Reading original DXF (raw file is never saved)...", flush=True)
        doc = ezdxf.readfile(dxf)  # No recover(), audit repair, explode(), or save().
        summary.update(dxf_version=doc.dxfversion, insunits=int(doc.header.get("$INSUNITS", 0)),
                       source_size_bytes=dxf.stat().st_size, layouts=list(doc.layout_names()))
        summary["unit_status"] = "header_metres_not_survey_verified" if summary["insunits"] == 6 else "metres_assumed_requires_confirmation"
        summary["limitations"] = [
            "Only modelspace is extracted; paper-space views are not georeferenced.",
            "Both direct and X/Y-swapped hypotheses are exported; neither is automatically approved.",
            "Text insertion anchors are not surveyed borehole collar positions.",
            "CAD entity Z may be zero or drafting elevation; it is not interpreted as geological elevation.",
            "Curves are approximated at the recorded tolerance in CAD units; originals remain available by handle.",
            "Hidden/frozen layers are retained; CAD layer/style and clipping are not a geological classifier.",
            "External references, proprietary entities and block clipping may be incomplete; inspect issue counts.",
            "Full event catalog, if available, is only a descriptive overlay and does not choose the lookup window."
        ]
        summary["curve_tolerance_cad_units"] = tolerance
        issues, labels, layers = [], [], collections.Counter()
        unsupported, retained = collections.Counter(), collections.Counter()
        total = 0
        paths = {k: (out / f"geometry_{k}.jsonl").open("w", encoding="utf-8") for k in ("direct", "swapped")}
        try:
            for i, top in enumerate(doc.modelspace()):
                if i and i % 25000 == 0:
                    print(f"Scanned {i:,} modelspace entities", flush=True)
                handle = str(top.dxf.get("handle", f"index:{i}"))
                for e, trace, layer in flatten(top, handle, None, issues):
                    total += 1
                    typ = e.dxftype()
                    layers[(layer, typ)] += 1
                    try:
                        parts = entity_parts(e, tolerance)
                    except NotImplementedError:
                        unsupported[typ] += 1
                        continue
                    except Exception as ex:
                        issues.append({"trace": trace, "type": typ, "reason": repr(ex)})
                        continue
                    for part_index, (kind, pts, text) in enumerate(parts):
                        if not all(math.isfinite(v) for p in pts for v in p):
                            issues.append({"trace": trace, "type": typ, "reason": "nonfinite_coordinates"})
                            continue
                        key = bool(KEY.search(re.sub(r"\s+", "", text)))
                        for name, swap in (("direct", False), ("swapped", True)):
                            uv = local_xy(pts, transform, swapped=swap)
                            hit = overlaps(uv, roi)
                            if kind == "text_anchor" and (hit or key):
                                labels.append({"hypothesis": name, "handle": handle, "trace": trace,
                                               "layer": layer, "type": typ, "text": text, "key_match": key,
                                               "lookup_roi_hit": hit, "cad_x": pts[0][0], "cad_y": pts[0][1],
                                               "cad_z": pts[0][2], "u_assuming_m": uv[0][0], "v_assuming_m": uv[0][1]})
                            if hit:
                                r = {"top_handle": handle, "trace": trace, "part_index": part_index, "layer": layer,
                                     "type": typ, "kind": kind, "text": text, "cad_wcs_xyz": pts,
                                     "local_uv_assuming_m": uv, "axis_hypothesis": name}
                                paths[name].write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                                retained[name] += 1
        finally:
            for f in paths.values():
                f.close()
        fields = ["hypothesis", "handle", "trace", "layer", "type", "text", "key_match", "lookup_roi_hit", "cad_x", "cad_y", "cad_z", "u_assuming_m", "v_assuming_m"]
        write_csv(out / "labels.csv", labels, fields)
        write_csv(out / "layers.csv", [{"layer": l, "type": t, "count": c} for (l, t), c in sorted(layers.items())], ["layer", "type", "count"])
        write_json(out / "entity_issues.json", issues)
        overlay, overlay_meta = read_event_overlay(project, transform, events_path)
        summary.update(flattened_entities=total, retained_parts=dict(retained), unsupported_types=dict(unsupported),
                       entity_issue_count=len(issues), label_rows=len(labels), event_overlay=overlay_meta)
        if make_plot:
            plot_review(out, roi, overlay, labels)
        summary["source_sha256_after"] = sha256(dxf)
        if summary["source_sha256_after"] != summary["source_sha256_before"]:
            raise RuntimeError("DXF changed while it was being read; extraction cannot be trusted")
        summary["status"] = "EXTRACTED_UNVERIFIED" if retained else "NO_ROI_MATCH_CHECK_AXES_UNITS_AND_CONTROL_POINTS"
        evidence = Path(__file__).parent / "source_evidence.json"
        if evidence.exists():
            shutil.copy2(evidence, out / evidence.name)
        write_json(out / "summary.json", summary)
        return summary
    except Exception as ex:
        summary.update(status="FAILED", error=repr(ex), traceback=traceback.format_exc())
        write_json(out / "summary.json", summary)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dxf", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--roi", type=float, nargs=4, default=[-500, 2200, -800, 1100], metavar=("UMIN", "UMAX", "VMIN", "VMAX"))
    parser.add_argument("--tolerance", type=float, default=.5)
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in args.roi) or args.roi[0] >= args.roi[1] or args.roi[2] >= args.roi[3]:
        parser.error("ROI must be finite ascending bounds")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("tolerance must be positive and finite")
    project = args.project.resolve()
    cfg = json.loads((project / "config/project.json").read_text(encoding="utf-8-sig"))
    transform = cfg["transform"]
    params = list(transform["origin_world_xy_m"]) + [transform["clockwise_degrees"]]
    if len(params) != 3 or not all(math.isfinite(float(v)) for v in params):
        raise ValueError("Invalid project coordinate transform")
    if args.dxf:
        dxf = args.dxf.resolve()
    else:
        found = sorted((project / "data/raw/materials").rglob(DXF_NAME))
        if len(found) != 1:
            raise ValueError(f"Expected exactly one {DXF_NAME}; found {len(found)}. Use --dxf with the exact file.")
        dxf = found[0]
    session = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out = project / "outputs/stage02_cad" / session
    try:
        result = extract(dxf, project, out, transform, args.roi, args.tolerance, args.events)
    finally:
        if out.exists():
            archive = shutil.make_archive(str(out.parent / (session + "_cad_feedback")), "zip", root_dir=out)
            print(f"\nFeedback ZIP: {archive}", flush=True)
    print(f"Status: {result['status']}; coordinate registration remains unverified.")
    return 0 if result["status"] == "EXTRACTED_UNVERIFIED" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
