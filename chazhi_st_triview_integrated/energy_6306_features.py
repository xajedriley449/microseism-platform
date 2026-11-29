"""Read-only 6306 frozen spatial features for the energy allocation experiment."""

from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from numbers import Integral

import numpy as np
import torch

from predict import ArchivedForecast, Fields, normalized_mass


FEATURE_NAMES = tuple(
    [f"{view}_{i}" for view in ("xy", "xz", "yz") for i in range(8)]
    + [f"layer_{index:02d}" for index in range(6, 21)]
    + ["unknown_layer", "x", "y", "z"]
)


@dataclass(frozen=True)
class Energy6306Day:
    """One prepared day's three small projected tensors on the native grid."""

    adapter: "Energy6306Features"
    day: int
    date: str
    projected: tuple

    @torch.no_grad()
    def point_features(self, indices_zyx):
        """Gather only requested [iz, iy, ix] rows, in caller order, as float32."""
        cells = np.asarray(indices_zyx)
        if cells.ndim != 2 or cells.shape[1] != 3 or cells.dtype.kind not in "iu":
            raise ValueError("Expected an integer array shaped [n, 3] in ZYX order")
        if np.any(cells < 0) or np.any(cells >= self.adapter.shape_zyx):
            raise IndexError("A query cell is outside the archived 6306 grid")
        # np.ascontiguousarray accommodates a reversed view of catalogue XYZ IDs.
        z, y, x = torch.as_tensor(np.ascontiguousarray(cells, dtype=np.int64), device=self.adapter.device).T
        xy, xz, yz = self.projected
        geology = self.adapter.geology[:, z].T.to(xy)
        coords = self.adapter.coordinates[z, y, x].to(xy)
        features = torch.cat((xy[0, :, y, x].T, xz[0, :, z, x].T, yz[0, :, z, y].T, geology, coords), dim=1)
        return features.float().cpu().numpy()

    @torch.no_grad()
    def feature_slab(self, start, stop):
        """Return [Z, Y, X, 43] features for one contiguous half-open Z slab."""
        nz, ny, nx = self.adapter.shape_zyx
        if not 0 <= start < stop <= nz:
            raise IndexError("The requested Z slab is outside the archived 6306 grid")
        thickness = stop - start
        xy, xz, yz = (value[0].movedim(0, -1) for value in self.projected)
        xy = xy[None].expand(thickness, -1, -1, -1)
        xz = xz[start:stop, None].expand(-1, ny, -1, -1)
        yz = yz[start:stop, :, None].expand(-1, -1, nx, -1)
        geology = self.adapter.geology[:, start:stop].T[:, None, None].to(xy).expand(-1, ny, nx, -1)
        coords = self.adapter.coordinates[start:stop].to(xy)
        return torch.cat((xy, xz, yz, geology, coords), dim=-1).float().cpu().numpy()

    def iter_feature_slabs(self, chunk=8):
        """Yield slabs without materializing the entire four-dimensional tensor."""
        if not isinstance(chunk, Integral) or chunk < 1:
            raise ValueError("Slab thickness must be a positive integer")
        nz = self.adapter.shape_zyx[0]
        for start in range(0, nz, chunk):
            stop = min(start + chunk, nz)
            yield slice(start, stop), self.feature_slab(start, stop)

    @torch.no_grad()
    def fields(self):
        """Return archived-scale corrected and reference probability mass in ZYX."""
        adapter = self.adapter
        reference = adapter.reference_for(self.day).components(self.day, "raw_dynamic").density_field().transpose(2, 1, 0)
        nz = adapter.shape_zyx[0]
        with torch.autocast("cuda", dtype=torch.float16):
            slabs = [adapter.decoder.score_chunk(self.projected, adapter.geology, adapter.coordinates,
                                                 start, min(start + 8, nz))
                     for start in range(0, nz, 8)]
            delta = adapter.trainer.bounded(torch.cat(slabs, dim=1)[0]).cpu().numpy()
        primary = reference.astype(np.float64) * np.exp(adapter.archive.strength * delta)
        return Fields(normalized_mass(primary), normalized_mass(reference))


class Energy6306Features:
    """Apply the latest occurrence backbone as frozen features on any valid issue date.

    The archival weights and normalization were fitted on the original study splits.
    Training-date encodings are a frozen feature transfer, while each dynamic input
    respects D−9 through D−1 catalogue history and the D−2 mining boundary. For a
    training-date probability field, the Route 3 prior and coefficients are fitted
    only on a prefix preceding the issue date. Validation and evaluation use the
    unmodified archived reference and correction.
    """

    feature_names = FEATURE_NAMES

    def __init__(self, archive=None):
        self.archive = ArchivedForecast("6306") if archive is None else archive
        if self.archive.name != "6306":
            raise ValueError("The 6306 energy adapter requires the frozen 6306 run")
        self.site = self.archive.site
        self.trainer = self.archive.engine
        self.device = self.trainer.device
        self.decoder = self.trainer.model.decoder
        self.geology = self.trainer.geology
        self.coordinates = self.trainer.xyz
        self.edges_xyz = self.site.edges
        self.shape_zyx = tuple(len(axis) - 1 for axis in reversed(self.edges_xyz))
        if tuple(self.coordinates.shape) != (*self.shape_zyx, 3) or self.geology.shape != (16, self.shape_zyx[0]):
            raise ValueError("Frozen geological and coordinate inputs do not match the 6306 grid")
        self._prefix_reference = lru_cache(maxsize=12)(self._fit_prefix_reference)

    def _fit_prefix_reference(self, prefix):
        from train_residual import KernelLibrary, mark_inputs

        frozen = self.trainer.r3
        eligible = (self.site.split == "train") & (np.arange(len(self.site.dates)) < prefix)
        indices = self.site.times.astype(int)
        informative = eligible & self.site.strict
        # The initial pre-lookback dates have no strict targets but do provide past
        # events for a causal startup prior before strict history accumulates.
        if np.unique(frozen.library.is_cd[informative[indices]]).size != 2:
            informative = eligible
        mark = mark_inputs(self.site, frozen.face, informative, float(frozen.mark_audit["ridge"]))
        return replace(frozen, library=KernelLibrary(self.site, informative), mark_audit=mark)

    def reference_for(self, day):
        if self.site.split[day] != "train":
            return self.trainer.r3
        from train_residual import PREFIX_DAYS, PREFIX_STEP

        # Match the archived residual's later prefix boundaries and use a few
        # smaller causal startup blocks for the early training days it omitted.
        prefix = max(9, day // 28 * 28) if day < PREFIX_DAYS else PREFIX_DAYS + (day - PREFIX_DAYS) // PREFIX_STEP * PREFIX_STEP
        return self._prefix_reference(prefix)

    @torch.no_grad()
    def prepare(self, day):
        """Prepare a date string, date object, or zero-based canonical day index."""
        if isinstance(day, Integral):
            index = int(day)
            if not 0 <= index < len(self.site.dates):
                raise ValueError("Issue day is outside the 6306 catalogue calendar")
            day = self.site.dates[index].isoformat()
        else:
            day = date.fromisoformat(str(day)).isoformat()
            index = self.archive.dates.get(day, -1)
        if index < 9:
            raise ValueError("The issue date needs nine preceding days in the 6306 catalogue calendar")
        history = self.trainer.r3.library.history_indices(index)
        timestamps = self.site.times[history]
        if np.any(timestamps < index - 9) or np.any(timestamps >= index):
            raise ValueError(f"The event history crosses the issue boundary for {day}")
        engine_day = self.trainer.t_index[day]
        self.trainer.replay.check_batch(self.trainer.context, engine_day, self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            projected = self.decoder.project(self.trainer.features(index))
        self.trainer.cache.pop(index, None)
        return Energy6306Day(self, index, day, projected)
