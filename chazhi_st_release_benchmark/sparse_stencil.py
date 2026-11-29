"""Submanifold convolution on occupied XYZ and time bins using CPU Torch."""

import math
from dataclasses import dataclass
from numbers import Integral

import torch
from torch import nn


AXIAL_XYZ = (
    (0, 0, 0),
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
)
CAUSAL_4D_OFFSETS = tuple((*xyz, dt) for dt in (0, -1) for xyz in AXIAL_XYZ)


def _normalize_offsets(offsets):
    offsets = tuple(tuple(offset) for offset in offsets)
    if not offsets or any(
        len(offset) != 4 or any(not isinstance(value, Integral) for value in offset)
        for offset in offsets
    ):
        raise ValueError("offsets must be nonempty integer XYZ-time tuples")
    if len(set(offsets)) != len(offsets) or any(offset[3] > 0 for offset in offsets):
        raise ValueError("offsets must be unique and cannot reach into future time bins")
    return offsets


@dataclass(frozen=True)
class ActiveStencil:
    """For each offset, source and destination rows in the original COO order."""

    num_cells: int
    offsets: tuple
    pairs: tuple


def compile_stencil(coordinates, offsets=CAUSAL_4D_OFFSETS):
    """Index occupied neighbors at destination + offset without a dense grid.

    Coordinates have integer columns [x, y, z, t], or [sample, x, y, z, t]
    for independently indexed windows. Preaggregate repeated cells before
    compiling. Features passed to the convolution must keep this row order.
    """
    coordinates = torch.as_tensor(coordinates)
    if coordinates.device.type != "cpu" or coordinates.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
    ):
        raise ValueError("coordinates must be CPU integers")
    if coordinates.ndim != 2 or coordinates.shape[1] not in (4, 5):
        raise ValueError("coordinates must have shape (n, 4) or (n, 5)")
    offsets = _normalize_offsets(offsets)
    keys = [tuple(row) for row in coordinates.tolist()]
    row_index = {key: index for index, key in enumerate(keys)}
    if len(row_index) != len(keys):
        raise ValueError("duplicate active cells must be aggregated before convolution")

    pairs = []
    for dx, dy, dz, dt in offsets:
        sources, destinations = [], []
        for destination, key in enumerate(keys):
            x, y, z, t = key[-4:]
            neighbor = (*key[:-4], x + dx, y + dy, z + dz, t + dt)
            source = row_index.get(neighbor)
            if source is not None:
                sources.append(source)
                destinations.append(destination)
        pairs.append((
            torch.tensor(sources, dtype=torch.long),
            torch.tensor(destinations, dtype=torch.long),
        ))
    return ActiveStencil(len(keys), offsets, tuple(pairs))


def sparse_stencil(features, weight, index, bias=None):
    """Apply an offset-specific linear transform and sum at occupied cells.

    Weight has shape (offsets, in_channels, out_channels). Missing cells
    contribute zero. The output has the same occupied coordinates as features.
    """
    if features.ndim != 2 or len(features) != index.num_cells:
        raise ValueError("feature rows must match the compiled occupied coordinates")
    if weight.ndim != 3 or weight.shape[:2] != (len(index.offsets), features.shape[1]):
        raise ValueError("weight shape must be (offsets, in_channels, out_channels)")
    if bias is not None and bias.shape != (weight.shape[2],):
        raise ValueError("bias must have one entry per output channel")
    if features.device.type != "cpu" or weight.device.type != "cpu":
        raise ValueError("sparse_stencil runs on CPU")

    output = features.new_zeros((index.num_cells, weight.shape[2]))
    for kernel, (sources, destinations) in zip(weight.unbind(0), index.pairs, strict=True):
        values = features.index_select(0, sources) @ kernel
        output.index_add_(0, destinations, values)
    if bias is not None:
        output = output + bias
    return output


class SparseStencil4D(nn.Module):
    """Trainable offset kernels for a reusable compiled stencil."""

    def __init__(self, in_channels, out_channels, offsets=CAUSAL_4D_OFFSETS, bias=True):
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError("channel counts must be positive")
        self.offsets = _normalize_offsets(offsets)
        self.weight = nn.Parameter(torch.empty(len(self.offsets), in_channels, out_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        bound = 1 / math.sqrt(in_channels * len(self.offsets))
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def build_index(self, coordinates):
        return compile_stencil(coordinates, self.offsets)

    def forward(self, features, index):
        if index.offsets != self.offsets:
            raise ValueError("layer offsets must match the compiled stencil order")
        return sparse_stencil(features, self.weight, index, self.bias)
