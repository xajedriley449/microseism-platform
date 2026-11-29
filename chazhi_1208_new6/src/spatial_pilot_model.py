"""Shared 1208 XYZ probability field from observed, causal view histories."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


ARM_VIEWS = {
    "XY": ("XY",),
    "XY_XZ": ("XY", "XZ"),
    "XYZ": ("XY", "XZ", "YZ"),
    "XYZ_M": ("XY", "XZ", "YZ"),
    "XYZ_MS": ("XY", "XZ", "YZ"),
}
VIEWS = ("XY", "XZ", "YZ")
HISTORY_FRAMES = 9
HISTORY_CHANNELS = 2
VIEW_FEATURES = 8
DECODER_HIDDEN = 16
MINING_FEATURES = 8


class GridGeometry:
    """Rectangular cell geometry with actual widths on all three axes."""

    def __init__(self, x_edges, y_edges, z_edges, device=None):
        self.x_edges, self.y_edges, self.z_edges = (
            torch.as_tensor(values, dtype=torch.float32, device=device)
            for values in (x_edges, y_edges, z_edges)
        )
        coordinates = []
        log_widths = []
        for edges in (self.x_edges, self.y_edges, self.z_edges):
            if edges.ndim != 1 or edges.numel() < 2:
                raise ValueError("Each axis needs at least two ordered cell edges")
            widths = edges.diff()
            if not bool(torch.all(torch.isfinite(edges))) or not bool(torch.all(widths > 0)):
                raise ValueError("Cell edges must be finite and strictly increasing")
            centers = edges[:-1] + widths / 2
            coordinates.append(2 * (centers - edges[0]) / (edges[-1] - edges[0]) - 1)
            log_widths.append(widths.log())
        self.x, self.y, self.z = coordinates
        self.log_dx, self.log_dy, self.log_dz = log_widths
        self.shape_zyx = (self.z.numel(), self.y.numel(), self.x.numel())


class SpatialPilotModel(nn.Module):
    """Five nested input arms, with the same parameters and loss per seed.

    Active view tensors are [batch, 9, 2, rows, columns]. XY uses [Y, X],
    XZ uses [Z, X], and YZ uses [Z, Y]. The two historical channels and
    preprocessing are defined by the experiment's data protocol.
    """

    def __init__(self, arm, seed, mining_dim=10, strata_dim=16, chunk_z=8):
        super().__init__()
        if arm not in ARM_VIEWS:
            raise ValueError(f"Unknown spatial pilot arm {arm!r}")
        if min(mining_dim, strata_dim, chunk_z) < 1:
            raise ValueError("Input dimensions and Z chunk size must be positive")
        self.arm = arm
        self.active_views = ARM_VIEWS[arm]
        self.use_mining = arm in ("XYZ_M", "XYZ_MS")
        self.use_strata = arm == "XYZ_MS"
        self.mining_dim = mining_dim
        self.strata_dim = strata_dim
        self.chunk_z = chunk_z
        self.coordinate_start = len(VIEWS) * VIEW_FEATURES
        self.mining_start = self.coordinate_start + 3
        self.strata_start = self.mining_start + MINING_FEATURES
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.encoders = nn.ModuleDict({
                view: nn.Sequential(
                    nn.Conv2d(HISTORY_FRAMES * HISTORY_CHANNELS, VIEW_FEATURES, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(VIEW_FEATURES, VIEW_FEATURES, 3, padding=1),
                    nn.SiLU(),
                )
                for view in VIEWS
            })
            self.mining_encoder = nn.Sequential(nn.Linear(mining_dim, MINING_FEATURES), nn.SiLU())
            self.input_affine = nn.Linear(self.strata_start + strata_dim, DECODER_HIDDEN)
            self.voxel_head = nn.Sequential(nn.Linear(DECODER_HIDDEN, 8), nn.SiLU(), nn.Linear(8, 1))

    def _plane_features(self, histories, geometry, mining, strata):
        nz, ny, nx = geometry.shape_zyx
        shapes = {"XY": (ny, nx), "XZ": (nz, nx), "YZ": (nz, ny)}
        planes = {}
        weights = self.input_affine.weight
        batch_size = None
        for view_index, view in enumerate(VIEWS):
            if view not in self.active_views:
                continue
            history = histories[view]
            expected_shape = (HISTORY_FRAMES, HISTORY_CHANNELS, *shapes[view])
            if history.ndim != 5 or history.shape[1:] != expected_shape:
                raise ValueError(f"{view} history must have shape [B, {expected_shape}]")
            if batch_size is not None and history.shape[0] != batch_size:
                raise ValueError("All active view histories must have the same batch size")
            batch_size = history.shape[0]
            start = view_index * VIEW_FEATURES
            feature = self.encoders[view](history.flatten(1, 2).float())
            planes[view] = F.linear(feature.movedim(1, -1), weights[:, start:start + VIEW_FEATURES])

        # Apply the first voxel affine to each view and axis before broadcasting.
        # This is equivalent to concatenating all inputs at each voxel, without
        # allocating a full voxel tensor for each individual feature slot.
        reference = planes["XY"]
        x, y, z = (coordinates.to(reference) for coordinates in (geometry.x, geometry.y, geometry.z))
        wx, wy, wz = weights[:, self.coordinate_start:self.mining_start].T.to(reference)
        xy = reference + x[None, None, :, None] * wx + y[None, :, None, None] * wy
        xy = xy + self.input_affine.bias.to(reference)
        vertical = z[:, None] * wz
        if self.use_mining:
            if mining is None or mining.shape != (batch_size, self.mining_dim):
                raise ValueError(f"{self.arm} needs a [B, {self.mining_dim}] lagged mining tensor")
            mining_features = self.mining_encoder(mining.float())
            mine = F.linear(mining_features, weights[:, self.mining_start:self.strata_start])
            xy = xy + mine[:, None, None]
        if self.use_strata:
            if strata is None or strata.shape != (self.strata_dim, nz):
                raise ValueError(f"{self.arm} needs strata of shape [{self.strata_dim}, {nz}]")
            vertical = vertical + F.linear(strata.T.float(), weights[:, self.strata_start:])
        xz = planes.get("XZ")
        xz = vertical[None, :, None] if xz is None else xz + vertical[None, :, None]
        return xy, xz, planes.get("YZ")

    def _chunk(self, xy, xz, yz, geometry, first, stop):
        hidden = xy[:, None] + xz[:, first:stop, None]
        if yz is not None:
            hidden = hidden + yz[:, first:stop, :, None]
        score = self.voxel_head(F.silu(hidden)).squeeze(-1).float()
        log_volume = (
            geometry.log_dz[first:stop, None, None]
            + geometry.log_dy[None, :, None]
            + geometry.log_dx[None, None, :]
        )
        return score + log_volume

    def _z_chunks(self, geometry):
        nz = geometry.shape_zyx[0]
        return ((first, min(first + self.chunk_z, nz)) for first in range(0, nz, self.chunk_z))

    def log_mass(self, histories, geometry, mining=None, strata=None):
        """Return normalized log probability mass as [B, Z, Y, X]."""
        planes = self._plane_features(histories, geometry, mining, strata)
        raw = torch.cat([
            self._chunk(*planes, geometry, first, stop)
            for first, stop in self._z_chunks(geometry)
        ], dim=1)
        return raw - torch.logsumexp(raw.flatten(1), 1)[:, None, None, None]

    def _chunk_loss_inputs(self, xy, xz, yz, geometry, first, stop, cells):
        raw = self._chunk(xy, xz, yz, geometry, first, stop)[0]
        z, y, x = cells.T
        in_chunk = (z >= first) & (z < stop)
        event_raw = raw[(z - first).clamp(0, stop - first - 1), y, x]
        event_raw = torch.where(in_chunk, event_raw, 0.0)
        return (
            torch.logsumexp(raw, dim=0),
            torch.logsumexp(raw, dim=1),
            torch.logsumexp(raw, dim=2),
            event_raw,
        )

    def loss(self, histories, geometry, cells_zyx, mining=None, strata=None):
        """Summed XYZ density NLL plus mean projected density NLL for one day.

        Repeated voxel indices represent distinct events. Return (total,
        terms), where the four terms are tensors summed over the same events.
        Callers accumulate numerators and divide by the number of events.
        """
        xy, xz, yz = self._plane_features(histories, geometry, mining, strata)
        if xy.shape[0] != 1:
            raise ValueError("Spatial loss takes one day at a time")
        cells = torch.as_tensor(cells_zyx, device=xy.device, dtype=torch.long)
        if cells.ndim != 2 or cells.shape[1] != 3 or cells.shape[0] == 0:
            raise ValueError("Spatial loss requires one or more [Z, Y, X] event cell indices")
        if bool(torch.any((cells < 0) | (cells >= cells.new_tensor(geometry.shape_zyx)))):
            raise ValueError("An event cell lies outside the grid")
        xy_log_mass = None
        xz_parts = []
        yz_parts = []
        event_parts = []
        for first, stop in self._z_chunks(geometry):
            def part(xy_input, xz_input, yz_input, first=first, stop=stop):
                return self._chunk_loss_inputs(xy_input, xz_input, yz_input, geometry, first, stop, cells)

            if self.training and torch.is_grad_enabled():
                xy_part, xz_part, yz_part, event_part = checkpoint(
                    part, xy, xz, yz, use_reentrant=False, preserve_rng_state=False,
                )
            else:
                xy_part, xz_part, yz_part, event_part = part(xy, xz, yz)
            xy_log_mass = xy_part if xy_log_mass is None else torch.logaddexp(xy_log_mass, xy_part)
            xz_parts.append(xz_part)
            yz_parts.append(yz_part)
            event_parts.append(event_part)

        norm = torch.logsumexp(xy_log_mass.flatten(), 0)
        z, y, x = cells.T
        dx, dy, dz = geometry.log_dx[x], geometry.log_dy[y], geometry.log_dz[z]
        xyz_events = torch.stack(event_parts).sum(0)
        xy_events = xy_log_mass[y, x]
        xz_events = torch.cat(xz_parts)[z, x]
        yz_events = torch.cat(yz_parts)[z, y]
        terms = {
            "xyz": (norm + dx + dy + dz - xyz_events).sum(),
            "xy": (norm + dx + dy - xy_events).sum(),
            "xz": (norm + dx + dz - xz_events).sum(),
            "yz": (norm + dy + dz - yz_events).sum(),
        }
        return terms["xyz"] + (terms["xy"] + terms["xz"] + terms["yz"]) / 3, terms
