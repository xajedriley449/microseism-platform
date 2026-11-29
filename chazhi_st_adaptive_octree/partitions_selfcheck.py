"""Check the compact scorer against an explicit native-order voxel sort."""

from itertools import product

import numpy as np

from partitions import partition, score


def dense_reference(boxes, weights, edges, targets, budgets, uniform, ceil):
    nz, ny, nx = (len(axis) - 1 for axis in reversed(edges))
    voxel_density = np.zeros((nz, ny, nx))
    visited = np.zeros_like(voxel_density, dtype=np.int64)
    voxel_volumes = (
        np.diff(edges[2])[:, None, None]
        * np.diff(edges[1])[None, :, None]
        * np.diff(edges[0])[None, None, :]
    )
    total = np.prod([axis[-1] - axis[0] for axis in edges])
    for box, weight in zip(boxes, weights):
        x0, y0, z0, x1, y1, z1 = box
        segment = np.s_[z0:z1, y0:y1, x0:x1]
        volume = np.prod([axis[stop] - axis[start]
                          for axis, start, stop in zip(edges, box[:3], box[3:])])
        density = (1 - uniform) * (weight / weights.sum()) / volume + uniform / total
        voxel_density[segment] = density
        visited[segment] += 1
    assert np.all(visited == 1)
    assert np.isclose(np.sum(voxel_density * voxel_volumes), 1.0)
    measure = voxel_volumes.ravel()
    flat_density = voxel_density.ravel()
    order = np.argsort(-flat_density, kind="stable")
    cumulative = np.cumsum(measure[order])
    flat_targets = np.ravel_multi_index(targets[:, ::-1].T, voxel_density.shape)
    tolerance = 16 * np.finfo(np.float64).eps * total
    expected_hit = np.zeros((len(targets), len(budgets)), dtype=bool)
    expected_volumes = np.zeros(len(budgets))
    for j, fraction in enumerate(budgets):
        if fraction == 0:
            continue
        elif fraction == 1:
            count = len(order)
        elif ceil:
            count = np.searchsorted(cumulative, fraction * total - tolerance) + 1
        else:
            count = np.searchsorted(cumulative, fraction * total + tolerance, side="right")
        expected_hit[:, j] = np.isin(flat_targets, order[:count])
        expected_volumes[j] = cumulative[count - 1] / total if count else 0.0
    return -np.log(flat_density[flat_targets]), expected_hit, expected_volumes


def main():
    rng = np.random.default_rng(8504)
    cases = 0
    for shape in [(5, 6, 7), (1, 2, 3), (12, 3, 6)]:
        targets = np.asarray(list(product(*(range(size) for size in shape))))
        points = np.column_stack([rng.integers(0, size, size=64) for size in shape])
        for regular_edges in [True, False]:
            edges = tuple(np.r_[0, np.cumsum(np.full(size, 5.0) if regular_edges
                                             else rng.uniform(0.4, 5.7, size=size))]
                          for size in shape)
            for scheme, value in [("octree", 2), ("octree", 5), ("regular", 1), ("regular", 3)]:
                for history in ["weight", "ties", "none"]:
                    sample = points if history != "none" else points[:0]
                    weights = rng.integers(1, 10, size=len(sample)) if history == "weight" else np.ones(len(sample))
                    boxes, mass = partition(shape, sample, weights, scheme, value, min_child_cells=1)
                    assert np.isclose(mass.sum(), weights.sum())
                    # The scorer uses a uniform density if there is no history.
                    dense_mass = mass if len(sample) else np.prod(np.column_stack([
                        axis[boxes[:, k + 3]] - axis[boxes[:, k]]
                        for k, axis in enumerate(edges)
                    ]), axis=1)
                    budgets = (0, .0001, .01, .025, .05, .1, .13, .25, .5, .8, .999, 1)
                    for uniform in ([0.05, 1.0] if len(sample) else [1.0]):
                        for ceil in [True, False]:
                            actual = score(boxes, mass, edges, targets, budgets, uniform, ceil)
                            nll, hit, realized = dense_reference(
                                boxes, dense_mass, edges, targets, budgets, uniform, ceil
                            )
                            np.testing.assert_allclose(actual["density_nll"], nll)
                            np.testing.assert_array_equal(actual["hits"], hit)
                            np.testing.assert_allclose(actual["realized_budgets"], realized, atol=1e-14)
                            cases += 1
    print(f"{cases} compact-versus-dense scoring cases passed.")


if __name__ == "__main__":
    main()
