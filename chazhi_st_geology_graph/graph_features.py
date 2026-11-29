"""Roadway XY transport on the common 6306 event lattice.

The segment table supplies all allowed incidences. Assessment-time filtering of
CAD sources and selection of a retrospective run belong to the caller.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


class EngineeringGraph:
    """An undirected, metre-weighted graph of explicitly eligible CAD centrelines."""

    def __init__(self, axes_xyz, segment_csv, *, step_m=10.0, attach_m=50.0,
                 path_bandwidth_m=100.0):
        if not all(np.isfinite(k) and k > 0 for k in (step_m, attach_m, path_bandwidth_m)):
            raise ValueError("Graph step, attachment distance and bandwidth must be finite and positive")
        x, y, z = [np.asarray(axis, dtype=float) for axis in axes_xyz]
        if any(axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all()
               or np.any(np.diff(axis) <= 0) for axis in (x, y, z)):
            raise ValueError("Graph requires three increasing 1D voxel-centre axes in XYZ order")
        self.shape = (len(z), len(y), len(x))
        self.attach_m = float(attach_m)
        self.path_bandwidth_m = float(path_bandwidth_m)
        source_path = Path(segment_csv)
        self.nodes, self.node_groups, self.edges, self.segments = self._read_graph(source_path, step_m)
        start, stop = np.array(tuple(self.edges), dtype=int).reshape(-1, 2).T
        lengths = np.linalg.norm(self.nodes[start] - self.nodes[stop], axis=1)
        indices = (np.r_[start, stop], np.r_[stop, start])
        self.adjacency = csr_matrix((np.r_[lengths, lengths], indices),
                                    shape=(len(self.nodes), len(self.nodes)))
        component_count, self.component = connected_components(self.adjacency, directed=False)
        self.tree = cKDTree(self.nodes)
        xx, yy = np.meshgrid(x, y)
        node_ids, offsets = self._attach(np.column_stack((xx.ravel(), yy.ravel())))
        self.voxel_node = node_ids.reshape(self.shape[-2:])
        self.voxel_taper = self._taper(offsets).reshape(self.shape[-2:])
        degree = np.diff(self.adjacency.indptr)
        self.diagnostics = {
            "segment_table": str(source_path),
            "segment_table_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "axis_order_xyz": [len(x), len(y), len(z)],
            "cad_segments": len(self.segments),
            "cad_source_ids": sorted({row["source_id"] for row in self.segments}),
            "source_date_values": sorted({row.get("available_from", "") for row in self.segments}),
            "graph_groups": sorted(set(self.node_groups)),
            "nodes": len(self.nodes),
            "edges_undirected": len(lengths),
            "degree_counts": {int(d): int((degree == d).sum()) for d in np.unique(degree)},
            "components": int(component_count),
            "component_sizes_nodes": np.bincount(self.component, minlength=component_count).tolist(),
            "edge_step_max_m": float(step_m),
            "endpoint_rounding_m": 0.001,
            "edge_length_min_m": float(lengths.min()) if len(lengths) else None,
            "edge_length_max_m": float(lengths.max()) if len(lengths) else None,
            "edge_length_sum_m": float(lengths.sum()),
            "xy_columns_attached": int(np.count_nonzero(node_ids >= 0)),
            "xy_columns_total": len(node_ids),
            "attachment_max_m": self.attach_m,
            "max_voxel_offset_m": float(offsets[node_ids >= 0].max()) if (node_ids >= 0).any() else None,
            "path_bandwidth_m": self.path_bandwidth_m,
            "kernel_truncation_bandwidths": 4,
            "topology": "shared snapped source endpoints within each explicit graph_group; no automatic crossing joins",
            "boundary": "supplied roadway support may extend beyond the voxel XY crop; no added edges outside source support",
            "voxel_projection": "voxel XY taper times history path kernel; reweight input mass with uniform multiplier across Z",
        }
        # Cache only within this graph instance and bound memory for denser CAD inputs.
        self._kernel = lru_cache(maxsize=min(1024, max(1, 2_000_000 // max(1, len(self.nodes)))))(
            self._source_kernel
        )

    @staticmethod
    def _read_graph(path, step_m):
        nodes = []
        node_groups = []
        endpoint_ids = {}
        edges = defaultdict(set)
        segments = []

        def add_node(xy, group):
            nodes.append(xy)
            node_groups.append(group)
            return len(nodes) - 1

        def endpoint_id(xy, group):
            key = (group, *xy)
            if key not in endpoint_ids:
                endpoint_ids[key] = add_node(xy, group)
            return endpoint_ids[key]

        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"x1", "y1", "x2", "y2", "kind", "graph_group", "source_id"}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError(f"Graph CSV requires columns {sorted(required)}")
            for row in rows:
                group = row["graph_group"].strip()
                if row["kind"] != "road_centerline" or not group:
                    continue
                segment = np.array([[row["x1"], row["y1"]], [row["x2"], row["y2"]]], dtype=float)
                if not np.isfinite(segment).all() or not row["source_id"].strip():
                    raise ValueError("Eligible graph rows require finite XY coordinates and source IDs")
                a, b = np.round(segment, decimals=3)
                length = np.linalg.norm(a - b)
                if length == 0:
                    raise ValueError(f"Eligible graph row has coincident endpoints: {row['source_id']}")
                a_id, b_id = endpoint_id(a, group), endpoint_id(b, group)
                key = tuple(sorted((a_id, b_id)))
                segments.append(row)
                edges[key].add(row["source_id"])

        # Densify each unique endpoint pair once; interior subdivisions never join
        # another segment without a shared source endpoint.
        densified = defaultdict(set)
        for (a_id, b_id), source_ids in edges.items():
            a, b = nodes[a_id], nodes[b_id]
            intervals = int(np.ceil(np.linalg.norm(a - b) / step_m))
            chain = [a_id]
            for fraction in np.arange(1, intervals) / intervals:
                chain.append(add_node(a + fraction * (b - a), node_groups[a_id]))
            chain.append(b_id)
            for start, stop in zip(chain, chain[1:]):
                densified[tuple(sorted((start, stop)))].update(source_ids)
        return np.asarray(nodes, dtype=float).reshape(-1, 2), node_groups, dict(densified), segments

    def _attach(self, xy):
        """Return nearest stations and offsets; shared XY of unjoined lines is ambiguous."""
        offsets, candidates = self.tree.query(xy, k=2)
        nearest = candidates[:, 0].copy()
        offset = offsets[:, 0].copy()
        coincident = (offsets[:, 0] < np.inf) & (offsets[:, 1] <= offsets[:, 0] + 0.001)
        first, second = candidates[coincident].T
        ambiguous = np.zeros(len(xy), dtype=bool)
        ambiguous[coincident] = np.linalg.norm(self.nodes[first] - self.nodes[second], axis=1) <= 0.001
        outside = ambiguous | (offset > self.attach_m)
        nearest[outside] = -1
        offset[outside] = np.inf
        return nearest, offset

    def _taper(self, offsets):
        return np.exp(-0.5 * (offsets / (self.attach_m / 2)) ** 2)

    def _source_kernel(self, source_id, metric_only):
        cutoff = 4 * self.path_bandwidth_m
        if metric_only:
            distance = np.linalg.norm(self.nodes - self.nodes[source_id], axis=1)
            distance[distance > cutoff] = np.inf
        else:
            distance = dijkstra(self.adjacency, directed=False, indices=source_id, limit=cutoff)
        return np.exp(-0.5 * (distance / self.path_bandwidth_m) ** 2)

    def history_weights(self, history_zyx, *, metric_only=False):
        """Compute a 2D history weight per XY column and attachment counts."""
        history = np.asarray(history_zyx, dtype=float)
        if history.ndim != 2 or history.shape[1] != 3 or not np.isfinite(history).all():
            raise ValueError("History is an (n, 3) finite array of physical ZYX coordinates")
        stats = {"history_total": len(history), "history_attached": 0, "history_components": 0}
        if not len(history) or not len(self.nodes):
            return None, stats
        source_ids, offsets = self._attach(history[:, [2, 1]])
        valid = source_ids >= 0
        if not valid.any():
            return None, stats
        stats["history_attached"] = int(valid.sum())
        stats["history_components"] = len(np.unique(self.component[source_ids[valid]]))
        weighted_sources = np.bincount(source_ids[valid], weights=self._taper(offsets[valid]),
                                       minlength=len(self.nodes))
        node_weights = np.zeros(len(self.nodes))
        for source_id in np.flatnonzero(weighted_sources):
            node_weights += weighted_sources[source_id] * self._kernel(int(source_id), metric_only)
        xy_weights = node_weights[self.voxel_node] * self.voxel_taper
        return xy_weights, stats

    def mass(self, history_zyx, base_mass_zyx, volume_zyx, *, metric_only=False):
        """Return normalized roadway-supported mass, or None for neutral fallback.

        The base is probability mass in each voxel, so volume enters this method
        only through lattice conformity. The XY factor preserves base P(Z|XY).
        """
        base = np.asarray(base_mass_zyx)
        if base.shape != self.shape or np.shape(volume_zyx) != self.shape:
            raise ValueError("Base voxel mass and physical volume must use the graph's common ZYX lattice")
        weights, _ = self.history_weights(history_zyx, metric_only=metric_only)
        if weights is None:
            return None
        mass = np.multiply(base, weights[None])
        total = float(mass.sum())
        if not np.isfinite(total):
            raise ValueError("Graph component mass must be finite")
        if total <= 0:
            return None
        mass /= total
        return mass

    def write_diagnostics(self, output_dir):
        """Write source-incidence and edge metric tables for replay and inspection."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "graph_metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(self.diagnostics, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        with (output / "graph_nodes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["node_id", "x_m", "y_m", "graph_group", "component_id"])
            for i, (xy, group, component) in enumerate(zip(self.nodes, self.node_groups, self.component)):
                writer.writerow([i, *xy, group, component])
        with (output / "graph_edges.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["start_node", "end_node", "length_m", "source_ids"])
            for (start, stop), sources in self.edges.items():
                length = float(np.linalg.norm(self.nodes[start] - self.nodes[stop]))
                writer.writerow([start, stop, length, "|".join(sorted(sources))])
