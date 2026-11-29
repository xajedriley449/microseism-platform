"""Prepare the registered 1208 mine-plan linework for the offline six views."""

import json
from pathlib import Path

import ezdxf
from ezdxf.math import Vec2
from ezdxf.math.clipping import ClippingRect2d
from ezdxf.path import make_path


ROADWAY_LAYER = "18---巷道"
ROADWAY_COLOR = "#72818b"
RECOVERY_COLOR = "#158477"
CUT_COLOR = "#b64a31"
RECOVERY_HANDLES = ("105A7", "105A8", "105A9", "105B6")
ROADWAY_LABELS = {
    "2053": ("1208辅运巷", "42A9"),
    "2052": ("1208中间巷", "B18E"),
    "2051": ("1208胶运巷", "B081"),
}
TRACE_TYPES = {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "SPLINE"}


def encode_points(points):
    return [[round(point.x, 4), round(point.y, 4)] for point in points]


def load_cad(project: Path, registration: dict) -> dict:
    """Return clipped mine-plan traces in workface coordinates.

    Each line consists of point pairs and one CSS stroke color. The four
    recovery outlines remain individual traces because the plan does not
    supply a verified closed workface boundary.
    """
    frame = registration["cad_to_workface"]
    origin = Vec2(frame["origin_xy_m"])
    first_row, second_row = map(Vec2, frame["column_vector_matrix"])

    def local(point):
        delta = Vec2(point) - origin
        return Vec2(first_row.dot(delta), second_row.dot(delta))

    def local_trace(entity):
        return [local(point) for point in make_path(entity).flattening(0.35)]

    domain = json.loads((project / "config/domain.json").read_text(encoding="utf-8-sig"))
    x_min, x_max, y_min, y_max = domain["catalog_preview_xy"]["bounds_xy_m"]
    clip = ClippingRect2d(Vec2(x_min, y_min), Vec2(x_max, y_max))
    archive = project / "data/raw/geometry/1208_mine_map_dxf.zip"
    drawing = ezdxf.readzip(archive, filename="mine_map.dxf")
    model = drawing.modelspace()

    lines = []
    for entity in model:
        if entity.dxf.layer == ROADWAY_LAYER and entity.dxftype() in TRACE_TYPES:
            for trace in clip.clip_polyline(local_trace(entity)):
                lines.append([encode_points(trace), ROADWAY_COLOR])
    if not lines:
        raise ValueError("The 1208 CAD preview contains no roadway geometry inside its display bounds.")

    for handle in RECOVERY_HANDLES:
        for trace in clip.clip_polyline(local_trace(drawing.entitydb[handle])):
            lines.append([encode_points(trace), RECOVERY_COLOR])

    cut = local_trace(drawing.entitydb[frame["origin_entity_handle"]])
    expected = list(map(Vec2, frame["south_cut_local_endpoints_m"]))
    if len(cut) != len(expected) or any(not point.isclose(reference, abs_tol=1e-6)
                                        for point, reference in zip(cut, expected)):
        raise ValueError("The mapped CAD cut does not match the registered cut endpoints.")

    labels = []
    for text_handle, (label, edge_handle) in ROADWAY_LABELS.items():
        text = drawing.entitydb[text_handle]
        if text.dxf.text != label:
            raise ValueError(f"CAD label {text_handle} does not match {label}.")
        edge = drawing.entitydb[edge_handle]
        start, end = edge.dxf.start, edge.dxf.end
        # Use the corresponding roadway edge, not the offset label insertion point.
        fraction = (text.dxf.insert.y - start.y) / (end.y - start.y)
        anchor = local(start.lerp(end, min(max(fraction, 0.0), 1.0)))
        labels.append([*encode_points([anchor])[0], label])

    return {"lines": lines, "boundary": [], "cut": encode_points(cut), "labels": labels}
