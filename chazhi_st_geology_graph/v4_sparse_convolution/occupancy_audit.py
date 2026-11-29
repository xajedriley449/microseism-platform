"""Check occupied 4D cells and template connectivity on the frozen histories."""

import csv
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / 'v3_history_points'
BENCHMARK = HERE.parent.parent / 'chazhi_st_release_benchmark'
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(V3))

from event_data import load_mine
from history_encoders import LOOKBACK_DAYS, SPARSE_SIZE_XYZ, prepare_nodes
from occupied_encoder import batched_stencil, prepare_occupied
from sparse_stencil import CAUSAL_4D_OFFSETS, compile_stencil

BATCH_SIZE = 16
CENTER = (0, 0, 0, 0)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def occupied(day, bounds):
    """Reconstruct old integer cells independently from the catalogue and bounds."""
    history = np.column_stack((day.history_xyz, -day.history_age_days, day.history_energy_j))
    xyz_size = np.ceil((bounds[1] - bounds[0]) / SPARSE_SIZE_XYZ).astype(np.int64)
    spatial = np.floor((history[:, :3] - bounds[0]) / SPARSE_SIZE_XYZ).astype(np.int64)
    grid = np.column_stack((np.minimum(spatial, xyz_size - 1), np.floor(history[:, 3]).astype(np.int64)))
    coo, counts = np.unique(grid, axis=0, return_counts=True)
    old = prepare_nodes(history, bounds, 'sparse_4d')
    if not np.array_equal(old.counts.numpy(), counts) or counts.sum() != len(history):
        raise ValueError(f'v3 multiplicity mismatch on {day.day}')
    centers = (bounds[0] + SPARSE_SIZE_XYZ * coo[:, :3] +
               np.minimum(bounds[0] + SPARSE_SIZE_XYZ * (coo[:, :3] + 1), bounds[1])) / 2
    xyz_features = 2 * (centers - bounds[0]) / (bounds[1] - bounds[0]) - 1
    time_features = (coo[:, 3] + .5) / LOOKBACK_DAYS
    expected = np.column_stack((xyz_features, time_features)).astype(np.float32)
    if not np.array_equal(old.features.numpy()[:, :4], expected):
        raise ValueError(f'v3 cell centers mismatch on {day.day}')
    prepared = prepare_occupied(history, bounds)
    if (not np.array_equal(prepared.coordinates.numpy(), coo)
        or not np.array_equal(prepared.counts.numpy(), counts)
        or not np.array_equal(prepared.features.numpy(), old.features.numpy())):
        raise ValueError(f'v4 model-ready coordinates, feature rows or counts differ on {day.day}')
    return coo, prepared


def _batch(iterable):
    iterator = iter(iterable)
    while window := list(islice(iterator, BATCH_SIZE)):
        yield window


def audit_batch(windows, bounds):
    """Verify all compiled COO pairs against independent mixed-radix occupancy checks."""
    groups, prepared = zip(*(occupied(day, bounds) for day in windows), strict=True)
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    xyz_size = np.ceil((bounds[1] - bounds[0]) / SPARSE_SIZE_XYZ).astype(np.int64)
    dimensions = np.r_[len(windows), xyz_size, LOOKBACK_DAYS]
    sample = np.repeat(np.arange(len(groups)), sizes)
    coo = np.column_stack((sample, np.concatenate(groups, axis=0)))
    stencil = compile_stencil(coo)
    model_stencil = batched_stencil(prepared)
    self_stencil = batched_stencil(prepared, self_messages=True)
    shift = np.array([0, 0, 0, 0, LOOKBACK_DAYS])
    if any(index.num_cells != len(sample) or index.offsets != CAUSAL_4D_OFFSETS
           for index in (stencil, model_stencil, self_stencil)):
        raise ValueError('Compiled rows or offsets differ from the locked template')
    keys = np.ravel_multi_index((coo + shift).T, dimensions)
    if len(np.unique(keys)) != len(keys):
        raise ValueError('Found duplicate active site coordinates within one forecast sample')
    offsets = {}
    linked_current = np.zeros(len(sample), dtype=bool)
    linked_past = np.zeros(len(sample), dtype=bool)
    for offset, (source, destination), (model_source, model_dest), (self_source, self_dest) in zip(
        stencil.offsets, stencil.pairs, model_stencil.pairs, self_stencil.pairs, strict=True
    ):
        source, destination = source.numpy(), destination.numpy()
        if (not np.array_equal(source, model_source.numpy()) or not np.array_equal(destination, model_dest.numpy())
            or not np.array_equal(destination, self_source.numpy()) or not np.array_equal(destination, self_dest.numpy())):
            raise ValueError(f'Model or masked-self batch stencil differs at {offset}')
        delta = np.r_[0, offset]
        if offset[3] > 0 or not np.array_equal(coo[source], coo[destination] + delta):
            raise ValueError(f'Future, cross-window or incorrect sparse edge at {offset}')
        candidate = coo + shift + delta
        feasible = ((candidate >= 0) & (candidate < dimensions)).all(axis=1)
        possible_destination = np.flatnonzero(feasible)
        candidate_ids = np.ravel_multi_index(candidate[feasible].T, dimensions)
        expected_destination = possible_destination[np.isin(candidate_ids, keys)]
        if not np.array_equal(np.sort(destination), expected_destination):
            raise ValueError(f'Compiled edge endpoints differ from independent occupancy at {offset}')
        actual = np.bincount(sample[destination], minlength=len(windows))
        feasible_count = np.bincount(sample[feasible], minlength=len(windows))
        offsets[offset] = actual, feasible_count
        if offset[3] == -1:
            linked_past[destination] = True
        elif offset != CENTER:
            linked_current[destination] = True
    if not np.array_equal(offsets[CENTER][0], sizes):
        raise ValueError('Expected exactly one center pair for each active cell')

    def counts(mask):
        return np.bincount(sample[mask], minlength=len(windows))

    return sizes, offsets, counts(linked_current | linked_past), counts(linked_current), counts(linked_past)


def fraction(count, total):
    return int(count) / int(total) if total else None


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_ratios(row):
    row['fraction_cells_with_noncenter_link'] = fraction(row['active_with_noncenter_link'], row['active_cells'])
    row['fraction_cells_with_current_link'] = fraction(row['active_with_current_link'], row['active_cells'])
    row['fraction_cells_with_past_link'] = fraction(row['active_with_past_link'], row['active_cells'])
    row['fraction_noncenter_slots_filled'] = fraction(row['noncenter_edges'], row['noncenter_template_slots'])
    row['fraction_feasible_noncenter_slots_filled'] = fraction(row['noncenter_edges'], row['noncenter_feasible_slots'])
    row['fraction_current_slots_filled'] = fraction(row['current_noncenter_edges'], row['current_noncenter_template_slots'])
    row['fraction_past_slots_filled'] = fraction(row['past_edges'], row['past_template_slots'])
    return row


def summarize(days, old, mine, split, bounds):
    current = [offset for offset in CAUSAL_4D_OFFSETS if offset[3] == 0 and offset != CENTER]
    past = [offset for offset in CAUSAL_4D_OFFSETS if offset[3] == -1]
    targets = {'all_days': [], 'positive_days': []}
    by_offset = {subset: {offset: np.zeros(3, dtype=np.int64) for offset in CAUSAL_4D_OFFSETS}
                 for subset in targets}
    index_started = perf_counter()
    for batch in _batch(days):
        active, offsets, linked, current_linked, past_linked = audit_batch(batch, bounds)
        for i, day in enumerate(batch):
            active_cells = int(active[i])
            n_target = len(day.target_xyz)
            active_counts = {offset: int(value[0][i]) for offset, value in offsets.items()}
            feasible_counts = {offset: int(value[1][i]) for offset, value in offsets.items()}
            current_edges = sum(active_counts[offset] for offset in current)
            past_edges = sum(active_counts[offset] for offset in past)
            current_feasible = sum(feasible_counts[offset] for offset in current)
            past_feasible = sum(feasible_counts[offset] for offset in past)
            row = add_ratios(dict(
                mine=mine, split=split, target_day=day.day, cd_targets=n_target,
                repeated_history_points=len(day.history_xyz), active_cells=active_cells,
                empty_history_window=int(active_cells == 0), center_edges=active_counts[CENTER],
                noncenter_edges=current_edges + past_edges, current_noncenter_edges=current_edges,
                past_edges=past_edges, active_with_noncenter_link=int(linked[i]),
                active_with_current_link=int(current_linked[i]), active_with_past_link=int(past_linked[i]),
                noncenter_template_slots=active_cells * (len(CAUSAL_4D_OFFSETS) - 1),
                current_noncenter_template_slots=active_cells * len(current), past_template_slots=active_cells * len(past),
                noncenter_feasible_slots=current_feasible + past_feasible,
                current_noncenter_feasible_slots=current_feasible, past_feasible_slots=past_feasible
            ))
            subsets = ('all_days', 'positive_days') if n_target else ('all_days',)
            for subset in subsets:
                targets[subset].append(row)
                for offset, counter in by_offset[subset].items():
                    counter += [active_counts[offset], active_cells, feasible_counts[offset]]
    elapsed = perf_counter() - index_started
    if (sum(row['active_cells'] for row in targets['all_days']) != old['occupied_4d_representatives']
        or sum(row['repeated_history_points'] for row in targets['all_days']) != old['repeated_window_nodes']
        or len(targets['all_days']) != old['days']):
        raise ValueError(f'Frozen v3 occupancy census changed for {mine} {split}')
    summary_rows, offset_rows = [], []
    for subset, selected in targets.items():
        integer_columns = [key for key, value in targets['all_days'][0].items() if isinstance(value, int)]
        totals = {key: sum(row[key] for row in selected) for key in integer_columns}
        summary_rows.append(add_ratios(dict(mine=mine, split=split, subset=subset, days=len(selected), **totals)))
        for offset, (actual, slots, feasible) in by_offset[subset].items():
            offset_rows.append(dict(mine=mine, split=split, subset=subset,
                                    dx=offset[0], dy=offset[1], dz=offset[2], dt=offset[3],
                                    directed_edges=int(actual), template_slots=int(slots), feasible_slots=int(feasible),
                                    fraction_slots_filled=fraction(actual, slots),
                                    fraction_feasible_slots_filled=fraction(actual, feasible)))
    return targets['all_days'], summary_rows, offset_rows, elapsed


def main():
    frozen = json.loads((V3 / 'encoder_runtime_audit.json').read_text(encoding='utf-8'))
    daily, summary, offsets, timings = [], [], [], {}
    for mine in ('1208', '6306'):
        data = load_mine(mine)
        bounds = np.array([[edge[0] for edge in data.edges_xyz], [edge[-1] for edge in data.edges_xyz]])
        timings[mine] = {}
        for split, days in data.splits.items():
            daily_rows, summary_rows, offset_rows, elapsed = summarize(
                days, frozen['mines'][mine][split], mine, split, bounds)
            daily.extend(daily_rows)
            summary.extend(summary_rows)
            offsets.extend(offset_rows)
            timings[mine][split] = elapsed
    output = HERE / 'occupancy'
    output.mkdir(exist_ok=True)
    write_csv(output / 'daily_active_links.csv', daily)
    write_csv(output / 'summary_active_links.csv', summary)
    write_csv(output / 'offset_active_links.csv', offsets)
    paths = [Path(__file__), V3 / 'encoder_runtime_audit.json', V3 / 'event_data.py',
             V3 / 'history_encoders.py', BENCHMARK / 'sparse_stencil.py', HERE / 'occupied_encoder.py', HERE / '试验方案.md']
    payload = dict(
        counting='Directed edges from occupied source to occupied destination. Forecast windows repeat observations.',
        offsets=list(CAUSAL_4D_OFFSETS), coordinate_order='sample,X,Y,Z,T for batched audit',
        positive_days='Forecast dates with at least one observed target CD event. Audit stratification, never a model input.',
        feasible_slots='Destinations plus offset restricted to common XYZ grid and relative T bins -9 through -1.',
        center_in_noncenter_denominator=False, batch_size=BATCH_SIZE, timings_seconds=timings,
        independent_checks=dict(v3_occupancy_census=True, v3_counts_and_centers_each_day=True,
                                v4_features_counts_and_coo_equal_v3_and_independent_grid=True,
                                model_batches_equal_independent_index=True, masked_self_sources_equal_destinations=True,
                                active_edges_equal_mixed_radix_lookup=True, zero_future_edges=True,
                                zero_cross_sample_edges=True, exact_one_center_edge_per_cell=True),
        input_sha256={str(path): file_hash(path) for path in paths}
    )
    (output / 'audit.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for row in summary:
        if row['split'] == 'evaluation':
            print(row['mine'], row['subset'], row['days'], row['active_cells'], row['noncenter_edges'],
                  f'{row["fraction_noncenter_slots_filled"]:.6f}',
                  f'{row["fraction_cells_with_noncenter_link"]:.6f}',
                  f'{row["fraction_cells_with_past_link"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
