"""Audit occupancy and strict causal edges on the exact experiment histories, without scoring targets."""

import json
from pathlib import Path

import numpy as np

from event_data import file_sha256, load_mine
from history_encoders import NEIGHBORS, _bounds, _sorted_history, prepare_nodes


ROOT = Path(__file__).resolve().parent


def summarize(days, bounds_xyz):
    bounds = _bounds(bounds_xyz)
    nodes = edges = sources_without_predecessors = sparse_cells = 0
    maximum_nodes = maximum_edges = 0
    no_history = tied_timestamp_days = 0
    minimum_lag_days = None
    for day in days:
        history = np.column_stack((day.history_xyz, -day.history_age_days, day.history_energy_j))
        sorted_days = _sorted_history(history, bounds)[:, 3]
        graph = prepare_nodes(history, bounds, 'causal_graph')
        occupied = prepare_nodes(history, bounds, 'sparse_4d')
        neighbors = graph.predecessors.numpy()
        degree = np.sum(neighbors >= 0, axis=1)
        earlier_count = np.searchsorted(sorted_days, sorted_days, side='left')
        if not np.array_equal(degree, np.minimum(earlier_count, NEIGHBORS)):
            raise ValueError(f'Incorrect causal degree on {day.day}')
        row, col = np.nonzero(neighbors >= 0)
        if len(row):
            lag = sorted_days[row] - sorted_days[neighbors[row, col]]
            if (lag <= 0).any():
                raise ValueError(f'Noncausal edge on {day.day}')
            smallest = float(lag.min())
            minimum_lag_days = smallest if minimum_lag_days is None else min(smallest, minimum_lag_days)
        if occupied.counts.sum().item() != len(history):
            raise ValueError(f'Sparse occupancy did not conserve history events on {day.day}')
        nodes += len(history)
        edges += len(row)
        sources_without_predecessors += int(np.count_nonzero(degree == 0))
        sparse_cells += len(occupied.features)
        maximum_nodes = max(maximum_nodes, len(history))
        maximum_edges = max(maximum_edges, len(row))
        no_history += int(not len(history))
        tied_timestamp_days += int(np.unique(sorted_days).size < len(history))
    return {
        'days': len(days), 'empty_history_days': no_history, 'days_with_equal_timestamps': tied_timestamp_days,
        'repeated_window_nodes': nodes, 'strictly_earlier_neighbor_edges': edges,
        'nodes_with_no_earlier_neighbor': sources_without_predecessors, 'occupied_4d_representatives': sparse_cells,
        'representatives_per_window_node': sparse_cells / nodes if nodes else None,
        'max_nodes_in_one_day': maximum_nodes, 'max_edges_in_one_day': maximum_edges,
        'minimum_positive_neighbor_lag_s': minimum_lag_days * 86400 if minimum_lag_days is not None else None,
    }


def main():
    payload = {'coordinates': 'Common XYZ in meters; relative times in days at 00:00 Asia/Shanghai',
               'counting': 'History events repeat across overlapping forecast windows; counts are not distinct archive events',
               'source_sha256': {name: file_sha256(ROOT / name)
                                 for name in ('history_encoders.py', 'event_data.py', 'encoder_audit.py')},
               'mines': {}}
    for mine in ('1208', '6306'):
        data = load_mine(mine)
        bounds = ([edge[0] for edge in data.edges_xyz], [edge[-1] for edge in data.edges_xyz])
        payload['mines'][mine] = {split: summarize(days, bounds) for split, days in data.splits.items()}
    output = ROOT / 'encoder_runtime_audit.json'
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
