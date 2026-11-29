"""Same-capacity CPU point, causal-event graph, and occupied 4D cell encoders."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn


VARIANTS = ('point_set', 'causal_graph', 'sparse_4d')
WIDTH = 24
FEATURES = 6
NEIGHBORS = 8
LOOKBACK_DAYS = 9
ENERGY_THRESHOLD_J = 10_000
LINK_SCALES = np.array([100.0, 100.0, 50.0, 2.0], dtype=np.float64)
SPARSE_SIZE_XYZ = np.array([50.0, 50.0, 25.0], dtype=np.float64)


@dataclass(frozen=True)
class PreparedNodes:
    features: torch.Tensor
    counts: torch.Tensor
    predecessors: torch.Tensor | None


def _bounds(bounds_xyz):
    bounds = np.asarray(bounds_xyz, dtype=np.float64)
    if bounds.shape == (3, 2):
        bounds = bounds.T
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any():
        raise ValueError('bounds_xyz needs finite, increasing (lower XYZ, upper XYZ) vectors')
    return bounds


def _sorted_history(history, bounds):
    points = np.asarray(history, dtype=np.float64)
    if not points.size:
        return np.empty((0, 5), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 5 or not np.isfinite(points).all():
        raise ValueError('history must have finite columns X, Y, Z, relative days, energy J')
    if (points[:, 3] < -LOOKBACK_DAYS).any() or (points[:, 3] >= 0).any():
        raise ValueError('history times must be in [-9, 0) days from issuance')
    if (points[:, 4] < 0).any():
        raise ValueError('history energies must be nonnegative')
    if ((points[:, :3] < bounds[0]) | (points[:, :3] > bounds[1])).any():
        raise ValueError('history coordinates must lie in the common XYZ integration domain')
    # This order also makes cutoff ties reproducible without depending on input row order.
    return points[np.lexsort((points[:, 4], points[:, 2], points[:, 1], points[:, 0], points[:, 3]))]


def _causal_predecessors(points):
    n_nodes = len(points)
    if not n_nodes:
        return np.empty((0, NEIGHBORS), dtype=np.int64)
    metric_coords = points[:, :4] / LINK_SCALES
    distance = cdist(metric_coords, metric_coords, metric='sqeuclidean')
    distance[points[None, :, 3] >= points[:, None, 3]] = np.inf
    nearest = np.argsort(distance, axis=1, kind='stable')[:, :NEIGHBORS]
    valid = np.isfinite(np.take_along_axis(distance, nearest, axis=1))
    indices = np.full((n_nodes, NEIGHBORS), -1, dtype=np.int64)
    indices[:, :nearest.shape[1]] = np.where(valid, nearest, -1)
    return indices


def _sparse_cells(points, bounds, values):
    lower, upper = bounds
    max_bin = np.ceil((upper - lower) / SPARSE_SIZE_XYZ).astype(np.int64) - 1
    spatial = np.floor((points[:, :3] - lower) / SPARSE_SIZE_XYZ).astype(np.int64)
    cells = np.column_stack((np.minimum(spatial, max_bin), np.floor(points[:, 3]).astype(np.int64)))
    unique, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cell_lower = lower + SPARSE_SIZE_XYZ * unique[:, :3]
    cell_upper = np.minimum(cell_lower + SPARSE_SIZE_XYZ, upper)
    coordinate = np.column_stack(((cell_lower + cell_upper) / 2, unique[:, 3] + 0.5))
    moments = np.column_stack([
        np.bincount(inverse, weights=column, minlength=len(counts)) / counts for column in values.T
    ])
    return coordinate, moments, counts


def prepare_nodes(history, bounds_xyz, variant):
    """Prepare an in-domain N×5 history [X, Y, Z, relative days, energy J].

    Features are normalized XYZ, relative time, log1p energy, and C+D status.
    The graph aggregates one hop from strictly earlier nodes. Occupied cells
    hold fixed centers, mean log-energy, C+D fraction, and multiplicity.
    """
    if variant not in VARIANTS:
        raise ValueError(f'unknown encoder variant: {variant}')
    bounds = _bounds(bounds_xyz)
    points = _sorted_history(history, bounds)
    energy = points[:, 4]
    values = np.column_stack((np.log1p(energy) / np.log1p(ENERGY_THRESHOLD_J), energy >= ENERGY_THRESHOLD_J))
    if variant == 'sparse_4d':
        coordinate, values, counts = _sparse_cells(points, bounds, values)
    else:
        coordinate = points[:, :4]
        counts = np.ones(len(points), dtype=np.int64)
    xyz = 2 * (coordinate[:, :3] - bounds[0]) / (bounds[1] - bounds[0]) - 1
    time = coordinate[:, 3] / LOOKBACK_DAYS
    features = np.column_stack((xyz, time, values)).astype(np.float32)
    predecessor = torch.from_numpy(_causal_predecessors(points)) if variant == 'causal_graph' else None
    return PreparedNodes(torch.from_numpy(features), torch.as_tensor(counts, dtype=torch.float32), predecessor)


class Encoder(nn.Module):
    """Three variants share exactly the same trainable modules and readout."""

    def __init__(self, n_components, variant, day_feature_count):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'unknown encoder variant: {variant}')
        self.variant = variant
        self.day_feature_count = day_feature_count
        self.embedding = nn.Sequential(nn.Linear(FEATURES, WIDTH), nn.SiLU())
        self.message = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(2 * WIDTH + day_feature_count, WIDTH), nn.SiLU(),
                                     nn.Linear(WIDTH, n_components))

    def forward_batch(self, prepared_collection, day_features):
        parameter = self.embedding[0].weight
        if parameter.device.type != 'cpu':
            raise ValueError('history encoders must run on CPU')
        day_features = torch.as_tensor(day_features, dtype=parameter.dtype, device=parameter.device)
        batch_size = len(prepared_collection)
        if day_features.shape != (batch_size, self.day_feature_count):
            raise ValueError('day_features shape does not match the prepared days or readout')
        sizes = [len(item.features) for item in prepared_collection]
        graph = self.variant == 'causal_graph'
        if any((item.predecessors is not None) != graph for item in prepared_collection):
            raise ValueError('prepared nodes do not match the requested graph or independent encoder')
        if not sum(sizes):
            empty = day_features.new_zeros((batch_size, 2 * WIDTH))
            return self.readout(torch.cat((empty, day_features), dim=1))

        features = torch.cat([item.features for item in prepared_collection], dim=0).to(dtype=parameter.dtype)
        weights = torch.cat([item.counts for item in prepared_collection], dim=0).to(dtype=parameter.dtype)
        group = torch.arange(batch_size).repeat_interleave(torch.tensor(sizes))
        local = self.embedding(features)
        projected = self.message(local)
        messages = projected
        if graph:
            offsets = np.cumsum([0, *sizes[:-1]])
            edge = torch.cat([torch.where(item.predecessors >= 0, item.predecessors + int(offset), -1)
                              for item, offset in zip(prepared_collection, offsets, strict=True)], dim=0)
            exists = edge >= 0
            degree = exists.sum(dim=1, keepdim=True)
            total = (projected[edge.clamp_min(0)] * exists.unsqueeze(-1)).sum(dim=1)
            messages = torch.where(degree > 0, total / degree.clamp_min(1), projected)
        node_features = self.combine(torch.cat((local, messages), dim=1))

        # Weighted means and maxima equal pooling over explicit repetitions of cell representatives.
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
    bounds = np.array([[0.0, -5.0, -67.0], [213.0, 80.0, 12.0]])
    history = np.array([[23, 1, -54, -9, 12], [68, 1, -25, -6, 20000], [25, 23, -31, -6, 24],
                        [43, 25, -52, -2, 122], [213, 80, 12, -0.1, 33]], dtype=float)
    day_features = torch.zeros((2, 4))
    prep = {name: prepare_nodes(history, bounds, name) for name in VARIANTS}
    t = _sorted_history(history, bounds)[:, 3]
    neighbors = prep['causal_graph'].predecessors.numpy()
    sources, slots = np.nonzero(neighbors >= 0)
    assert np.all(t[neighbors[sources, slots]] < t[sources])
    later = np.vstack((history, [62, 44, -25, -0.05, 351]))
    augmented = prepare_nodes(later, bounds, 'causal_graph').predecessors.numpy()
    assert np.array_equal(augmented[:len(history)], neighbors)
    rng = np.random.default_rng(766)
    tied = np.column_stack((np.tile([1.0, 2.0, 3.0], (12, 1)), np.r_[-np.ones(11)*2, -1], np.arange(12)))
    tied_neighbors = prepare_nodes(tied, bounds, 'causal_graph').predecessors.numpy()
    assert np.all(tied_neighbors[:11] < 0) and len(set(tied_neighbors[11])) == NEIGHBORS
    parameters = set()
    one_models = {}
    for name in VARIANTS:
        torch.manual_seed(42)
        model = Encoder(10, name, 4)
        parameters.add(sum(t.numel() for t in model.parameters()))
        one_models[name] = model
        empty = prepare_nodes(np.zeros((0, 5)), bounds, name)
        permuted = prepare_nodes(history[rng.permutation(len(history))], bounds, name)
        assert torch.equal(prep[name].features, permuted.features)
        if name == 'causal_graph':
            assert torch.equal(prep[name].predecessors, permuted.predecessors)
        assert prep[name].counts.sum().item() == len(history)
        logits = model.forward_batch([prep[name], empty], day_features)
        assert logits.shape == (2, 10) and torch.isfinite(logits).all()
        logits.square().sum().backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert len(parameters) == 1
    assert all(torch.equal(point, graph) for point, graph in zip(one_models['point_set'].parameters(),
               one_models['causal_graph'].parameters(), strict=True))
    peer = history[1:3]
    outputs = [one_models[name]([prepare_nodes(peer, bounds, name)], day_features[:1])
               for name in ('point_set', 'causal_graph')]
    assert torch.equal(outputs[0], outputs[1])
    repeated = np.vstack((history, history[:1], history[:1]))
    compressed = prepare_nodes(repeated, bounds, 'sparse_4d')
    expanded_features = torch.repeat_interleave(compressed.features, compressed.counts.to(torch.int64), dim=0)
    expanded = PreparedNodes(expanded_features, torch.ones(len(expanded_features)), None)
    assert torch.allclose(one_models['sparse_4d']([compressed], day_features[:1]),
                          one_models['sparse_4d']([expanded], day_features[:1]))
    print('causality, tied times, future isolation, permutation invariance, empty days, '
          f'sparse multiplicity, gradients, and shared parameterization verified ({parameters.pop()} params with four day features)')


if __name__ == '__main__':
    _self_check()
