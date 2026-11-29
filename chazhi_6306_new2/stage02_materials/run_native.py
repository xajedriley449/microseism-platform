"""Extract native CAD geometry and coordinate-grid evidence without seismic alignment."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shutil
import sys
import traceback

# Reuse the tested, read-only entity decomposition from the installed v1 package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as core

FACE_NAMES = {"63上06工作面", "63上06", "6306工作面", "6306"}
GRID_LAYERS = ("经纬网", "坐标网", "坐标格", "坐标标注")
ENGINEERING = re.compile(r"煤巷|岩巷|断层|工作面|钻孔|等值|底板|经纬|坐标|采区|井田|切眼|停采|风氧化|煤层露头|向斜|背斜|煤柱")


def jsonable(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    return [jsonable(x) for x in v]


def is_grid(layer):
    return any(word in layer for word in GRID_LAYERS)


class ChunkWriter:
    """Bounded JSONL files that can be read independently by the connector."""
    def __init__(self, folder, prefix, limit=220000):
        self.folder, self.prefix, self.limit = folder, prefix, limit
        self.file = None
        self.size = 0
        self.files = []
        self.count = 0

    def write(self, record):
        data = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        if self.file is None or self.size + len(data) > self.limit:
            self.close()
            p = self.folder / f"{self.prefix}_{len(self.files)+1:03d}.jsonl"
            self.files.append(p.name)
            self.file = p.open("wb")
            self.size = 0
        self.file.write(data)
        self.size += len(data)
        self.count += 1

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def fragmented(record, points, max_points=1000):
    if len(points) <= max_points:
        yield {**record, "fragment_index": 0, "fragmented": False, "cad_wcs_xyz": points}
    else:
        # Shared end vertices keep every original segment. No coordinate rounding.
        for n, start in enumerate(range(0, len(points)-1, max_points-1)):
            yield {**record, "fragment_index": n, "fragmented": True,
                   "cad_wcs_xyz": points[start:start+max_points]}


def select_anchor(labels):
    candidates = [r for r in labels if re.sub(r"\s+", "", r["text"]) in FACE_NAMES]
    exact = [r for r in candidates if re.sub(r"\s+", "", r["text"]) == "63上06工作面"]
    choices = exact or candidates
    if len(choices) != 1:
        return None, candidates
    return choices[0], candidates


def plot_native(out, center, radius, regional_lines, grid_lines, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    name_map = {"补37": "Bu37", "补30": "Bu30", "东30": "Dong30", "170": "170", "63上06工作面": "63U06"}
    fig, ax = plt.subplots(figsize=(12, 12))
    local = [[[p[0]-center[0], p[1]-center[1]] for p in line] for line in regional_lines]
    ax.add_collection(LineCollection(local, linewidths=.5, colors="#4e6374", alpha=.7))
    for r in labels:
        if r["text"] in name_map:
            x, y, _ = r["cad_wcs_xyz"]
            ax.scatter([x-center[0]], [y-center[1]], s=16, color="#b52823")
            ax.annotate(name_map[r["text"]], (x-center[0], y-center[1]), xytext=(5, 5), textcoords="offset points", fontsize=9, clip_on=True)
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius),
           xlabel="CAD X - label anchor X (drawing units)", ylabel="CAD Y - label anchor Y (drawing units)",
           title="6306 native CAD review | NO seismic registration or metre conversion")
    ax.set_aspect("equal"); ax.grid(alpha=.18); fig.tight_layout()
    fig.savefig(out / "native_region.png", dpi=170); plt.close(fig)

    if grid_lines:
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.add_collection(LineCollection([[[p[0], p[1]] for p in line] for line in grid_lines], linewidths=.5, colors="#466882"))
        for r in labels:
            if is_grid(r["layer"]):
                # All exact text remains in JSONL; diagram uses ASCII numeric labels.
                txt = r["text"].encode("ascii", "ignore").decode()[:60]
                if txt:
                    x, y, _ = r["cad_wcs_xyz"]
                    ax.text(x, y, txt, fontsize=5, rotation=float(r.get("rotation_deg") or 0), clip_on=True)
        ax.autoscale(); ax.set_aspect("equal"); ax.ticklabel_format(style="plain", useOffset=False)
        ax.set(xlabel="CAD WCS X (drawing units)", ylabel="CAD WCS Y (drawing units)",
               title="Coordinate-grid drawing evidence | labels are not control-point pairs yet")
        fig.tight_layout(); fig.savefig(out / "native_coordinate_grid.png", dpi=190); plt.close(fig)


def extract(dxf, out, radius=2400., tolerance=.5, make_plot=True):
    import ezdxf
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    summary = {"status": "RUNNING", "coordinate_mode": "NATIVE_CAD_WCS_ONLY", "source_dxf": str(dxf),
               "source_sha256_before": core.sha256(dxf), "registration_verified": False,
               "seismic_overlay_performed": False, "units_scaled": False,
               "face_aligned_rotation_applied": False, "pdf_read_or_rotated": False,
               "source_script_sha256": core.sha256(Path(__file__)), "core_script_sha256": core.sha256(Path(core.__file__))}
    writers = {p: ChunkWriter(out, p) for p in ("all_text", "coordinate_grid", "native_region")}
    issues, labels, regional_lines, grid_lines = [], [], [], []
    try:
        print("Reading original DXF in its own coordinate system...", flush=True)
        doc = ezdxf.readfile(dxf)
        keys = ["$INSUNITS", "$MEASUREMENT", "$LUNITS", "$LUPREC", "$INSBASE", "$EXTMIN", "$EXTMAX",
                "$UCSNAME", "$UCSORG", "$UCSXDIR", "$UCSYDIR", "$UCSORTHOREF", "$UCSBASE", "$UCSORTHOVIEW",
                "$PUCSNAME", "$PUCSORG", "$PUCSXDIR", "$PUCSYDIR"]
        metadata = {"header": {k: jsonable(doc.header.get(k)) for k in keys},
                    "named_ucs": [jsonable(e.dxfattribs()) for e in doc.ucs],
                    "dxf_version": doc.dxfversion, "ezdxf_version": ezdxf.__version__,
                    "layouts": list(doc.layout_names()),
                    "units_note": "INSUNITS=4 denotes millimetres as insertion metadata. No scale is inferred or applied."}
        core.write_json(out / "cad_coordinate_metadata.json", metadata)
        for top in doc.modelspace():
            handle = str(top.dxf.get("handle", ""))
            for e, trace, layer in core.flatten(top, handle, None, issues):
                if e.dxftype() not in core.TEXT_TYPES:
                    continue
                try:
                    _, pts, text = core.entity_parts(e, tolerance)[0]
                    r = {"top_handle": handle, "trace": trace, "layer": layer, "type": e.dxftype(),
                         "text": text, "cad_wcs_xyz": pts[0],
                         "rotation_deg": float(e.dxf.get("rotation", 0)),
                         "height": float(e.dxf.get("char_height", 0) if e.dxftype()=="MTEXT" else e.dxf.get("height", 0)),
                         "insert_dxf": jsonable(e.dxf.get("insert")),
                         "extrusion": jsonable(e.dxf.get("extrusion", (0, 0, 1)))}
                    if not all(math.isfinite(v) for v in pts[0]):
                        raise ValueError("Nonfinite text position")
                    labels.append(r); writers["all_text"].write(r)
                except Exception as ex:
                    issues.append({"trace": trace, "stage": "text", "reason": repr(ex)})
        anchor, candidates = select_anchor(labels)
        core.write_json(out / "face_label_candidates.json", candidates)
        center = anchor["cad_wcs_xyz"][:2] if anchor else None
        summary.update(text_count=len(labels), anchor=anchor, radius_drawing_units=radius,
                       lookup_only_not_research_domain=True)
        roi = [center[0]-radius, center[0]+radius, center[1]-radius, center[1]+radius] if center else None
        counts, unsupported = Counter(), Counter()
        print(f"Text pass complete: {len(labels):,} labels; unique 6306 anchor: {bool(anchor)}", flush=True)
        for i, top in enumerate(doc.modelspace()):
            if i and i % 30000 == 0:
                print(f"Geometry pass: {i:,} modelspace entities", flush=True)
            handle = str(top.dxf.get("handle", ""))
            for e, trace, layer in core.flatten(top, handle, None, issues):
                if e.dxftype() in core.TEXT_TYPES:
                    continue
                try:
                    parts = core.entity_parts(e, tolerance)
                except NotImplementedError:
                    unsupported[e.dxftype()] += 1; continue
                except Exception as ex:
                    issues.append({"trace": trace, "stage": "geometry", "reason": repr(ex)}); continue
                for part_index, (kind, pts, _) in enumerate(parts):
                    if not all(math.isfinite(v) for p in pts for v in p):
                        issues.append({"trace": trace, "reason": "nonfinite_geometry"}); continue
                    hit = bool(roi and core.overlaps([p[:2] for p in pts], roi))
                    grid = is_grid(layer)
                    r = {"top_handle": handle, "trace": trace, "layer": layer, "type": e.dxftype(),
                         "original_kind": kind, "part_index": part_index}
                    for fragment in fragmented(r, pts):
                        if grid:
                            writers["coordinate_grid"].write(fragment); counts["coordinate_grid_parts"] += 1
                        if hit:
                            writers["native_region"].write(fragment); counts["native_region_parts"] += 1
                    if len(pts) >= 2:
                        if grid: grid_lines.append(pts)
                        if hit and (layer == "0" or ENGINEERING.search(layer)): regional_lines.append(pts)
        if make_plot and center:
            plot_native(out, center, radius, regional_lines, grid_lines, labels)
        summary.update(counts=dict(counts), unsupported_types=dict(unsupported), entity_issue_count=len(issues),
                       source_sha256_after=core.sha256(dxf))
        if summary["source_sha256_after"] != summary["source_sha256_before"]:
            raise RuntimeError("DXF changed during extraction")
        summary["status"] = "NATIVE_EVIDENCE_EXTRACTED_UNREGISTERED" if center else "AMBIGUOUS_FACE_ANCHOR_GLOBAL_TEXT_AND_GRID_EXPORTED"
        summary["limitations"] = ["Text anchors are not surveyed collar or grid-line intersection coordinates.",
                                  "Native lookup radius is in drawing units, not an approved physical domain.",
                                  "This export does not assign any CAD point to the seismic coordinate system.",
                                  "Modelspace only; external references, proxy entities and block clipping may be incomplete.",
                                  "Global text and coordinate-grid geometry are preserved for later registration."]
        return summary
    except Exception as ex:
        summary.update(status="FAILED", error=repr(ex), traceback=traceback.format_exc())
        raise
    finally:
        for w in writers.values(): w.close()
        summary["output_chunks"] = {k: {"records": v.count, "files": v.files} for k, v in writers.items()}
        core.write_json(out / "entity_issues.json", issues)
        core.write_json(out / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--dxf", type=Path)
    p.add_argument("--radius", type=float, default=2400.)
    args = p.parse_args()
    if not math.isfinite(args.radius) or args.radius <= 0:
        p.error("radius must be finite and positive")
    project = args.project.resolve()
    found = [args.dxf.resolve()] if args.dxf else sorted((project / "data/raw/materials").rglob(core.DXF_NAME))
    if len(found) != 1:
        raise ValueError(f"Expected one original DXF, found {len(found)}. Use --dxf.")
    session = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out = project / "outputs/stage02_native" / session
    try:
        result = extract(found[0], out, args.radius)
    finally:
        if out.exists():
            archive = shutil.make_archive(str(out.parent / (session + "_native_feedback")), "zip", root_dir=out)
            print(f"\nFeedback ZIP: {archive}", flush=True)
    print(f"Status: {result['status']}")
    return 0 if result["status"] == "NATIVE_EVIDENCE_EXTRACTED_UNREGISTERED" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc(); sys.exit(1)
