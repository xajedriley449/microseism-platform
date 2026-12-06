"""Run targeted checks for graph topology, physical distance and 3D mass lift."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.csgraph import dijkstra

from graph_features import EngineeringGraph


def main():
    with TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix=".graph_smoke_") as tmp:
        source = Path(tmp) / "input.csv"
        fields = ["x1", "y1", "x2", "y2", "kind", "graph_group", "source_id"]
        routes = [
            (0, 0, 100, 0, "road_centerline", "upper", "south"),
            (0, 0, 0, 30, "road_centerline", "upper", "crosscut"),
            (0, 30, 100, 30, "road_centerline", "upper", "north"),
            (50, -10, 50, 0, "road_centerline", "upper", "unverified_crossing"),
            (0, 0, -10, -10, "road_centerline", "lower", "different_level"),
            (100, 0, 100, 30, "goaf_edge", "upper", "boundary"),
        ]
        with source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(routes)
        axes = np.array([50, 100, 150]), np.array([-10, 0, 30]), np.array([-9.5, -6.535])
        graph = EngineeringGraph(axes, source, attach_m=15)
        assert graph.diagnostics["components"] == 3
        assert graph.diagnostics["edge_length_max_m"] <= 10
        assert graph.diagnostics["edge_length_sum_m"] == 240 + np.sqrt(200)
        south, north, crossing = (np.flatnonzero(np.all(graph.nodes == xy, axis=1))[0]
                                 for xy in ([100, 0], [100, 30], [50, -10]))
        shortest = dijkstra(graph.adjacency, directed=False, indices=south)
        assert shortest[north] == 230
        assert np.linalg.norm(graph.nodes[south] - graph.nodes[north]) == 30
        assert not np.isfinite(shortest[crossing])
        assert graph.voxel_node[1, 0] == -1
        volume = np.broadcast_to(np.array([125, 23.25])[:, None, None], graph.shape)
        base = volume / volume.sum()
        history = np.array([[-9.5, 0, 100]])
        network = graph.mass(history, base, volume)
        straight = graph.mass(history, base, volume, metric_only=True)
        np.testing.assert_allclose(network.sum(), 1)
        np.testing.assert_allclose(straight.sum(), 1)
        assert straight[:, 2, 1].sum() > network[:, 2, 1].sum()
        assert network[:, 0, 0].sum() == 0 < straight[:, 0, 0].sum()
        np.testing.assert_allclose(network[1, 1, 1] / network[0, 1, 1], 23.25 / 125)
        assert graph.mass(np.empty((0, 3)), base, volume) is None
        assert graph.mass(np.array([[-9.5, 100, 200]]), base, volume) is None

        source.write_text(",".join(fields) + "\n", encoding="utf-8")
        empty = EngineeringGraph(axes, source)
        assert empty.diagnostics["components"] == 0
        assert empty.mass(history, base, volume) is None
    print("Passed graph topology, metre distance, metric-only control, attachment and mass-lift checks")


if __name__ == "__main__":
    main()
