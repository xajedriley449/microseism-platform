"""Horizontal engineering rasters aligned to each workface's native 5 m grid.

The common static model inputs use design-scale corridors. Where raw CAD
evidence supplies time-qualified refinements, callers can request a dated
raster with an issue date. Reference overlays are for retrospective audits.
"""

from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.path import Path as PolygonPath
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "geometry_sources.json"
DISTANCE_SCALE_M = 200.0
REPORT_LAG_DAYS = 2
CHANNELS = (
    "road_distance", "road_available", "panel_distance", "panel_inside",
    "fault_distance", "fault_available", "goaf_distance", "goaf_available",
)


def _segments(lines):
    return np.asarray(lines, dtype=np.float64).reshape(-1, 2, 2)


def _ring_segments(ring):
    ring = np.asarray(ring, dtype=np.float64)
    return np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)


def _grid_points(edges):
    centers = tuple((edge[:-1] + edge[1:]) / 2 for edge in edges)
    x, y = np.meshgrid(*centers, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel())), x.shape


def _line_rasters(points, shape, lines):
    if not len(lines):
        blank = np.zeros(len(points), dtype=np.float32)
        return blank, blank
    grid = points.reshape(*shape, 2)
    x, y = grid[:, 0, 0], grid[0, :, 1]
    distance2 = np.full(shape, DISTANCE_SCALE_M ** 2)
    for start, end in lines:
        vector = end - start
        length2 = float(vector @ vector)
        if length2 <= 1e-8:
            continue
        # Limit each distance calculation to the area where that segment can
        # lower the clipped nearest-neighbor distance.
        low = np.minimum(start, end) - DISTANCE_SCALE_M
        high = np.maximum(start, end) + DISTANCE_SCALE_M
        x_slice = slice(x.searchsorted(low[0]), x.searchsorted(high[0], side="right"))
        y_slice = slice(y.searchsorted(low[1]), y.searchsorted(high[1], side="right"))
        delta = grid[x_slice, y_slice] - start
        fraction = np.clip(np.multiply(delta, vector).sum(axis=-1) / length2, 0, 1)
        residual = delta - fraction[..., None] * vector
        nearest = distance2[x_slice, y_slice]
        np.minimum(nearest, np.square(residual).sum(axis=-1), out=nearest)
    distance = (np.sqrt(distance2).ravel() / DISTANCE_SCALE_M).astype(np.float32)
    return distance, np.ones_like(distance)


def _geometry_rasters(points, shape, panel, road, faults, goaf):
    closed = np.vstack((panel, panel[0]))
    inside = PolygonPath(closed, closed=True).contains_points(points)
    panel_distance, _ = _line_rasters(points, shape, _ring_segments(panel))
    values = (
        *_line_rasters(points, shape, road), panel_distance, inside,
        *_line_rasters(points, shape, faults), *_line_rasters(points, shape, goaf),
    )
    result = np.stack(values).reshape(len(CHANNELS), *shape).astype(np.float32, copy=False)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Geometry:
    static: np.ndarray
    channels: tuple
    provenance: dict
    overlays: dict
    dated: np.ndarray | None = None
    dated_available_from: str | None = None

    def raster(self, issue_day):
        """Geometry at the issue cutoff, including any qualifying dated CAD."""
        if self.dated is None:
            return self.static
        cutoff = np.datetime64(issue_day, "D") - np.timedelta64(REPORT_LAG_DAYS, "D")
        if cutoff < np.datetime64(self.dated_available_from, "D"):
            return self.static
        return self.dated


def load_geometry(site):
    """Provide `[channel, x, y]` engineering quantities from a Site's grid.

    Distances are divided by 200 m and clipped to [0, 1]. A zero-valued
    availability channel identifies missing geometry. A road trace's scope
    comes from its finite endpoints, so the transform does not extend it.
    """
    metadata = json.loads(SOURCE.read_text(encoding="utf-8"))[str(site.name)]
    x0, x1, y0, y1 = site.panel_bounds
    default_outline = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    base = metadata.get("base", {})
    dated = metadata.get("dated")
    panel = np.asarray(base.get("outline", default_outline), dtype=np.float64)
    road = _segments(base.get("road", [[[x0, y0], [x1, y0]], [[x0, y1], [x1, y1]]]))
    faults = _segments(base.get("fault", ()))
    goaf = _segments(base.get("goaf", ()))
    points, shape = _grid_points(site.edges)
    static_rasters = _geometry_rasters(points, shape, panel, road, faults, goaf)
    overlays = {
        "road_segments": road,
        "outline_segments": _ring_segments(panel),
        "fault_segments": faults,
        "goaf_segments": goaf,
    }
    for layer, lines in metadata.get("reference", {}).items():
        if layer == "outline":
            overlays["reference_outline_segments"] = _ring_segments(lines)
        else:
            overlays[f"reference_{layer}_segments"] = _segments(lines)
    dated_rasters = None
    if dated:
        p = np.asarray(dated.get("outline", panel), dtype=np.float64)
        r = _segments(dated.get("road", road))
        f = _segments(dated.get("fault", faults))
        g = _segments(dated.get("goaf", goaf))
        dated_rasters = _geometry_rasters(points, shape, p, r, f, g)
        overlays.update(dated_road_segments=r, dated_outline_segments=_ring_segments(p),
                        dated_fault_segments=f, dated_goaf_segments=g)
    scope = dict(metadata["provenance"])
    scope.update(distance_scale_m=DISTANCE_SCALE_M, issue_cutoff_days=REPORT_LAG_DAYS,
                 source_manifest=SOURCE.as_posix(),
                 layer_counts={key: len(value) for key, value in overlays.items()})
    return Geometry(static_rasters, CHANNELS, scope, overlays, dated_rasters,
                    dated["available_from"] if dated else None)
