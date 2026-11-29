"""Check the registered 6306 roadway graph before evaluating a forecast."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

from graph_features import EngineeringGraph

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT.parent / "chazhi_6306_new6"
OUTPUT = ROOT / "artifacts" / "graph"


def main():
    sys.path.insert(0, str(FROZEN / "src"))
    from spatial_metric_repair import domain_axes

    edges = domain_axes(FROZEN / "config" / "domain.json")
    centers = tuple((axis[1:] + axis[:-1]) / 2 for axis in edges)
    graph = EngineeringGraph(centers, ROOT / "artifacts" / "cad" / "graph_segments.csv")
    metric = cdist(graph.nodes, graph.nodes)
    network = dijkstra(graph.adjacency, directed=False)
    reachable = np.isfinite(network)
    assert graph.diagnostics["edges_undirected"] > 0
    assert graph.diagnostics["edge_length_max_m"] <= graph.diagnostics["edge_step_max_m"] + 1e-9
    assert np.array_equal(reachable, reachable.T)
    assert np.min(network[reachable] - metric[reachable]) >= -1e-8
    termini = np.flatnonzero(np.diff(graph.adjacency.indptr) == 1)
    assert len(termini) == 2 and graph.diagnostics["components"] == 1
    first, second = termini
    assert np.all(graph.nodes[termini, 0] > 1400)
    assert 250 < metric[first, second] < 280
    assert network[first, second] > 3000

    graph.write_diagnostics(OUTPUT)
    checks = {
        "nonzero_undirected_edges": True,
        "edge_length_bounded_by_subdivision_step": True,
        "finite_connectivity_symmetric": True,
        "all_shortest_paths_at_least_euclidean": True,
        "east_ends_independent": True,
        "east_terminal_nodes": termini.tolist(),
        "east_terminal_xy_m": graph.nodes[termini].tolist(),
        "east_terminal_straight_distance_m": float(metric[first, second]),
        "east_terminal_roadway_path_m": float(network[first, second]),
        "route_distances_use_planimetric_xy": True,
        "date_scope": "2024-04 CAD and interpreted alignments for retrospective proxy only",
    }
    (OUTPUT / "topology_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")

    canonical = FROZEN / "results" / "new6_spatial_aligned_final_v1" / "canonical_event_keys.csv"
    with canonical.open(encoding="utf-8-sig", newline="") as stream:
        targets = list(csv.DictReader(stream))
    with (OUTPUT / "graph_target_voxel_support.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "target_count", "occupied_target_xy_columns_within_attachment_limit",
                         "targets_in_columns_within_attachment_limit"])
        for split in sorted({row["split"] for row in targets}):
            indices = [(int(row["iy"]), int(row["ix"])) for row in targets if row["split"] == split]
            attached = [(iy, ix) for iy, ix in indices if graph.voxel_node[iy, ix] >= 0]
            writer.writerow([split, len(indices), len(set(attached)), len(attached)])
    print(f"{len(graph.nodes)} nodes; {graph.diagnostics['edges_undirected']} edges; "
          f"terminal route {network[first, second]:.2f} m / direct {metric[first, second]:.2f} m")


if __name__ == "__main__":
    main()
