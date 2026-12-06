"""CPU submanifold XYZ-time convolution and paired active-cell controls."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


ROUTE = Path(__file__).resolve().parents[1]
V3 = ROUTE / 'v3_history_points'
BENCHMARK = ROUTE.parent / 'chazhi_st_release_benchmark'
for directory in (BENCHMARK, V3):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from history_encoders import FEATURES, SPARSE_SIZE_XYZ, WIDTH, _bounds, prepare_nodes
from sparse_stencil import ActiveStencil, CAUSAL_4D_OFFSETS, SparseStencil4D, compile_stencil


VARIANTS = ('sparse_conv4d', 'masked_self4d', 'cell_mlp4d')
MESSAGE_WIDTH = 6
CELL_HIDDEN_WIDTH = 39


@dataclass(frozen=True)
class PreparedOccupied:
    features: torch.Tensor
    counts: torch.Tensor
    coordinates: torch.Tensor
    stencil: ActiveStencil


def prepare_occupied(history, bounds_xyz):
    """Use the frozen v3 cell features with their integer XYZt cell keys."""
    bounds = _bounds(bounds_xyz)
    prepared = prepare_nodes(history, bounds, 'sparse_4d')
    points = np.asarray(history, dtype=np.float64).reshape(-1, 5)
    lower, upper = bounds
    max_bin = np.ceil((upper - lower) / SPARSE_SIZE_XYZ).astype(np.int64) - 1
    xyz = np.floor((points[:, :3] - lower) / SPARSE_SIZE_XYZ).astype(np.int64)
    t = np.floor(points[:, 3]).astype(np.int64)
    keys = np.column_stack((np.minimum(xyz, max_bin), t))
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    coordinates = torch.from_numpy(unique)
    if not np.array_equal(counts, prepared.counts.numpy()):
        raise ValueError('Frozen v3 cell counts do not match XYZt rows')
    return PreparedOccupied(prepared.features, prepared.counts, coordinates, compile_stencil(coordinates))


def batched_stencil(prepared_collection, *, self_messages=False):
    """Concatenate independent window indexes as a block diagonal stencil."""
    sizes = [len(item.features) for item in prepared_collection]
    starts = np.cumsum([0, *sizes])[:-1].tolist()
    pairs = []
    for offset_index in range(len(CAUSAL_4D_OFFSETS)):
        src, dst = [], []
        for item, start in zip(prepared_collection, starts, strict=True):
            sources, destinations = item.stencil.pairs[offset_index]
            if not self_messages:
                src.append(sources + start)
            dst.append(destinations + start)
        destinations = torch.cat(dst) if dst else torch.empty(0, dtype=torch.long)
        sources = destinations if self_messages else (torch.cat(src) if src else destinations)
        pairs.append((sources, destinations))
    return ActiveStencil(sum(sizes), CAUSAL_4D_OFFSETS, tuple(pairs))


class OccupiedEncoder(nn.Module):
    """Common pooling/readout with convolution or per-cell message transforms."""

    def __init__(self, n_components, variant, day_feature_count):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'unknown occupied-cell variant: {variant}')
        self.variant = variant
        self.day_feature_count = day_feature_count

        # Initialize shared modules in the same order for every paired seed.
        self.embedding = nn.Sequential(nn.Linear(FEATURES, WIDTH), nn.SiLU())
        self.compress = nn.Sequential(nn.Linear(WIDTH, MESSAGE_WIDTH), nn.SiLU())
        self.expand = nn.Sequential(nn.Linear(MESSAGE_WIDTH, WIDTH), nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(2 * WIDTH + day_feature_count, WIDTH), nn.SiLU(),
                                     nn.Linear(WIDTH, n_components))

        if variant == 'cell_mlp4d':
            self.message = nn.Sequential(nn.Linear(MESSAGE_WIDTH, CELL_HIDDEN_WIDTH), nn.SiLU(),
                                         nn.Linear(CELL_HIDDEN_WIDTH, MESSAGE_WIDTH))
        else:
            self.message = SparseStencil4D(MESSAGE_WIDTH, MESSAGE_WIDTH)

    def forward_batch(self, prepared_collection, day_features):
        parameter = self.embedding[0].weight
        if parameter.device.type != 'cpu':
            raise ValueError('occupied-cell encoder must run on CPU')
        day_features = torch.as_tensor(day_features, dtype=parameter.dtype, device=parameter.device)
        batch_size = len(prepared_collection)
        if day_features.shape != (batch_size, self.day_feature_count):
            raise ValueError('day_features shape does not match prepared windows')
        sizes = [len(item.features) for item in prepared_collection]
        if not sum(sizes):
            empty = day_features.new_zeros((batch_size, 2 * WIDTH))
            return self.readout(torch.cat((empty, day_features), dim=1))

        features = torch.cat([item.features for item in prepared_collection], dim=0).to(dtype=parameter.dtype)
        weights = torch.cat([item.counts for item in prepared_collection], dim=0).to(dtype=parameter.dtype)
        group = torch.arange(batch_size).repeat_interleave(torch.tensor(sizes))
        local = self.embedding(features)
        compressed = self.compress(local)
        if self.variant == 'cell_mlp4d':
            messages = self.message(compressed)
        else:
            index = batched_stencil(prepared_collection, self_messages=self.variant == 'masked_self4d')
            messages = self.message(compressed, index)
        node_features = self.combine(torch.cat((local, self.expand(messages)), dim=1))

        total = local.new_zeros((batch_size, WIDTH)).index_add(0, group, node_features * weights[:, None])
        mass = local.new_zeros(batch_size).index_add(0, group, weights)
        mean = total / mass[:, None].clamp_min(1)
        indices = group[:, None].expand_as(node_features)
        peak = local.new_full((batch_size, WIDTH), -torch.inf).scatter_reduce(
            0, indices, node_features, reduce='amax', include_self=True)
        peak = torch.where(mass[:, None] > 0, peak, 0)
        return self.readout(torch.cat((mean, peak, day_features), dim=1))

    def forward(self, prepared_collection, day_features):
        return self.forward_batch(prepared_collection, day_features)


def _self_check():
    torch.set_num_threads(1)
    bounds = np.array([[0.0, -10.0, -70.0], [120.0, 70.0, 0.0]])
    history = np.array([[5, 0, -60, -9, 10], [5, 5, -60, -9, 50_000], [55, 0, -60, -9, 300],
                        [5, 0, -60, -8, 200], [55, 0, -60, -8, 400], [120, 70, 0, -0.001, 100]])
    prepared = prepare_occupied(history, bounds)
    prior = prepare_nodes(history, bounds, 'sparse_4d')
    assert torch.equal(prepared.features, prior.features) and torch.equal(prepared.counts, prior.counts)
    reverse = prepare_occupied(history[::-1], bounds)
    assert torch.equal(prepared.coordinates, reverse.coordinates) and torch.equal(prepared.features, reverse.features)
    empty = prepare_occupied(np.empty((0, 5)), bounds)
    assert empty.coordinates.shape == (0, 4)
    assert batched_stencil([]).num_cells == 0
    shifted = prepare_occupied(history + [0, 0, 0, 0, 173], bounds)
    windows = (prepared, empty, shifted)
    concat_coordinates = torch.cat([item.coordinates for item in windows])
    sample_id = torch.arange(len(windows)).repeat_interleave(torch.tensor([len(item.coordinates) for item in windows]))
    conv = batched_stencil(windows)
    masked = batched_stencil(windows, self_messages=True)
    for offset, (source, dest), (self_source, self_dest) in zip(conv.offsets, conv.pairs, masked.pairs, strict=True):
        assert torch.equal(sample_id[source], sample_id[dest])
        assert torch.all(concat_coordinates[source] - concat_coordinates[dest] == torch.tensor(offset))
        assert (concat_coordinates[source, 3] <= concat_coordinates[dest, 3]).all()
        assert torch.equal(self_source, dest) and torch.equal(self_dest, dest)
    layer = SparseStencil4D(1, 1, bias=False)
    only = layer.offsets.index((1, 0, 0, 0))
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[only] = 1.0
    values = torch.arange(conv.num_cells, dtype=torch.float32).unsqueeze(1)
    source, dest = conv.pairs[only]
    expected_conv, expected_masked = torch.zeros_like(values), torch.zeros_like(values)
    expected_conv[dest] = values[source]
    expected_masked[dest] = values[dest]
    assert len(dest) and not torch.equal(expected_conv, expected_masked)
    assert torch.equal(layer(values, conv), expected_conv) and torch.equal(layer(values, masked), expected_masked)

    models, counts = {}, {}
    stats = torch.tensor([[0.0, 1.0, 0.3, 1], [1, 0.5, 0, 0.2], [0.1, 0, 0.3, 0]], dtype=torch.float32)
    for variant in VARIANTS:
        torch.manual_seed(42)
        model = OccupiedEncoder(10, variant, 4)
        models[variant] = model
        counts[variant] = sum(parameter.numel() for parameter in model.parameters())
        output = model(windows, stats)
        separate = torch.cat([model([window], stats[i:i + 1]) for i, window in enumerate(windows)])
        assert output.shape == (3, 10) and torch.allclose(output, separate, rtol=1e-6, atol=1e-7)
        output.square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert counts['sparse_conv4d'] == counts['masked_self4d'] == counts['cell_mlp4d'] - 3
    assert all(torch.equal(a, b) for a, b in zip(models['sparse_conv4d'].parameters(),
                                               models['masked_self4d'].parameters(), strict=True))
    print('v3 features, COO, time direction, batch isolation, masked routing, '
          f'empty windows, gradients and matched initialization verified; parameters {counts}')


if __name__ == '__main__':
    _self_check()
