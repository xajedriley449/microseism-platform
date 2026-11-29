"""Replay the three frozen 6306 history-only XY checkpoints on the 1208 spatial pilot."""
from collections import defaultdict
import csv
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / 'chazhi_6306_new4'
TARGET = HERE.parent.parent / 'chazhi_1208_new6'
sys.path[:0] = [str(SOURCE / 'src'), str(TARGET / 'src')]
from xy_clean_legacy_protocol import XYModel
from spatial_pilot_data import load_spatial_pilot
from spatial_pilot_metrics import DEFAULT_BUDGETS, _distance_to_mask, _top_budget_masks

SOURCE_RUN = SOURCE / 'results/xy_clean_legacy_protocol_v1'
SOURCE_CACHE = SOURCE_RUN / 'prediction_cache/fields.npz'
NORM = SOURCE / 'results/xy_plan_conditioned_v1/protocol.json'
SOURCE_EVENTS = SOURCE / 'data/source/events_local.csv'
SOURCE_DOMAIN = SOURCE / 'config/domain.json'
TARGET_RUN = TARGET / 'results/new6_spatial_pilot_v1'
BASELINE_EVENTS = TARGET_RUN / 'evaluation/event_metrics.csv'
SEEDS = (42, 43, 44)
CELL = 5.0


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def daily_frame(iy, ix, is_cd, shape, mean, std):
    keys = np.ravel_multi_index((is_cd, iy, ix), (2, *shape))
    counts = np.bincount(keys, minlength=2 * math.prod(shape)).reshape(2, *shape)
    raw = np.log1p(counts).astype(np.float32)
    return ((raw - mean[:, None, None]) / std[:, None, None]).astype(np.float16)


def target_frame(event, shape, mean, std):
    return daily_frame(event.zyx[:, 1], event.zyx[:, 2], event.bands >= 2, shape, mean, std)


def previous_nine(day):
    return tuple((day - timedelta(days=lag)).isoformat() for lag in range(9, 0, -1))


def source_examples(indices, mean, std, domain):
    start = date.fromisoformat(domain['calendar'][0])
    edges = {axis: np.arange(domain[f'{axis}_min_m'], domain[f'{axis}_max_m'] + CELL / 2, CELL)
             for axis in ('x', 'y')}
    shape = (len(edges['y']) - 1, len(edges['x']) - 1)
    windows = [previous_nine(start + timedelta(days=int(index))) for index in indices]
    grouped = {day: [] for window in windows for day in window}
    for row in read_csv(SOURCE_EVENTS):
        day = row['timestamp'][:10]
        if day not in grouped:
            continue
        x, y, z = (float(row[key]) for key in ('local_x_m', 'local_y_m', 'z_m'))
        if not (edges['x'][0] <= x <= edges['x'][-1] and edges['y'][0] <= y <= edges['y'][-1]
                and domain['z_min_m'] <= z <= domain['z_max_m']):
            continue
        ix = min(np.searchsorted(edges['x'], x, side='right') - 1, shape[1] - 1)
        iy = min(np.searchsorted(edges['y'], y, side='right') - 1, shape[0] - 1)
        grouped[day].append((iy, ix, float(row['energy_j']) >= 1e4))
    frames = {}
    for day, values in grouped.items():
        iy, ix, is_cd = np.asarray(values, dtype=int).reshape(-1, 3).T
        frames[day] = daily_frame(iy, ix, is_cd, shape, mean, std)
    return np.stack([np.stack([frames[day] for day in window]) for window in windows])


def forward(model, windows):
    x = torch.as_tensor(windows, device='cuda')
    log_area = torch.zeros(windows.shape[-2:], device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        mass = model(x, log_area).exp().cpu().numpy()
    totals = mass.sum(axis=(1, 2), dtype=np.float64)
    if not np.allclose(totals, 1.0, rtol=0, atol=1e-4):
        raise ValueError(f'XY probability mass did not sum to one: {totals}')
    return mass / totals[:, None, None]


def event_scores(mass, pilot_day, method, seed, xy_origin_yx):
    yx_index = pilot_day.cd_zyx[:, 1:]
    yx = pilot_day.cd_xyz_m[:, (1, 0)]
    nll = -np.log(mass[tuple(yx_index.T)] / CELL**2)
    masks = _top_budget_masks(mass, DEFAULT_BUDGETS)
    hit5, distance5 = _distance_to_mask(yx, yx_index, masks[0.05], xy_origin_yx, CELL)
    hit10, distance10 = _distance_to_mask(yx, yx_index, masks[0.10], xy_origin_yx, CELL)
    return [dict(arm=method, seed=seed, split=pilot_day.split, date=pilot_day.day, event_id=event_id,
                 density_nll=float(nll[i]), hit_5=bool(hit5[i]), distance_5_m=float(distance5[i]),
                 hit_10=bool(hit10[i]), distance_10_m=float(distance10[i]))
            for i, event_id in enumerate(pilot_day.cd_event_ids)]


def target_references(expected_keys):
    references = []
    keys = defaultdict(set)
    for row in read_csv(BASELINE_EVENTS):
        if row['view'] != 'XY' or row['arm'] not in {'History_AB', 'History_CD', 'XY'}:
            continue
        row.pop('view')
        row['arm'] = '1208_XY_local' if row['arm'] == 'XY' else row['arm']
        group = keys[row['arm'], row['seed']]
        key = (row['split'], row['date'], row['event_id'])
        if key in group:
            raise ValueError(f'Duplicate reference event: {key}')
        group.add(key)
        for field in ('hit_5', 'hit_10'):
            row[field] = row[field] == 'True'
        for field in ('density_nll', 'distance_5_m', 'distance_10_m'):
            row[field] = float(row[field])
        references.append(row)
    required = {('History_AB', 'baseline'), ('History_CD', 'baseline')} | {('1208_XY_local', str(seed)) for seed in SEEDS}
    if set(keys) != required or any(group != expected_keys for group in keys.values()):
        raise ValueError('Stored 1208 references and frozen predictions have different event keys')
    return references


def summaries(rows, by_month=False):
    groups = defaultdict(list)
    for row in rows:
        period = row['date'][:7] if by_month else 'all'
        groups[row['split'], period, row['arm'], row['seed']].append(row)
    result = []
    for (split, period, arm, seed), group in sorted(groups.items()):
        result.append(dict(split=split, period=period, arm=arm, seed=seed,
                           days=len({row['date'] for row in group}), events=len(group),
                           density_nll=np.mean([row['density_nll'] for row in group]),
                           hit_5_n=sum(row['hit_5'] for row in group),
                           hit_5=np.mean([row['hit_5'] for row in group]),
                           distance_5_m=np.mean([row['distance_5_m'] for row in group]),
                           hit_10_n=sum(row['hit_10'] for row in group),
                           hit_10=np.mean([row['hit_10'] for row in group]),
                           distance_10_m=np.mean([row['distance_10_m'] for row in group])))
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required to replay the source FP16 inference path')
    norm = json.loads(NORM.read_text(encoding='utf-8'))['normalization']
    mean, std = (np.asarray(norm[key][:2], dtype=np.float32) for key in ('mean', 'std'))
    domain = json.loads(SOURCE_DOMAIN.read_text(encoding='utf-8'))
    target_domain = json.loads((TARGET / 'config/domain.json').read_text(encoding='utf-8'))
    if domain['energy_edges_j'] != target_domain['energy_edges_j'] or domain['energy_edges_j'] != [1e3, 1e4, 1e5]:
        raise ValueError('Energy bands do not match')
    pilot = load_spatial_pilot(TARGET)
    cohort = read_csv(TARGET_RUN / 'cohort.csv')
    cohort_expected = {(row['date'], row['split'], int(row['n_cd'])) for row in cohort}
    if (len(cohort) != 392 or len(cohort_expected) != 392 or cohort_expected !=
            {(record.day, record.split, record.n_cd) for record in pilot.days.values()}):
        raise ValueError('The live data does not reproduce the stored pilot cohort')
    if pilot.config['grid']['cell_m'] != CELL or domain['xy_cell_m'] != CELL:
        raise ValueError('Spatial cell sizes do not match')
    shape = pilot.view_shapes['XY']
    days = [pilot.days[day] for split in ('validation', 'evaluation')
            for day in pilot.splits[split] if pilot.days[day].n_cd]
    needed_history = {day for record in days for day in record.history_days}
    frames = {day: target_frame(pilot.catalog_days[day], shape, mean, std) for day in needed_history}
    source_paths = [NORM, SOURCE_DOMAIN, SOURCE_EVENTS, SOURCE_CACHE, SOURCE / 'src/xy_clean_legacy_protocol.py',
                    TARGET_RUN / 'cohort.csv', BASELINE_EVENTS, TARGET / 'src/spatial_pilot_data.py',
                    TARGET / 'src/spatial_pilot_metrics.py', TARGET / 'config/spatial_pilot.json']
    checkpoints = [SOURCE_RUN / f'checkpoints/N_seed{seed}_best.pt' for seed in SEEDS]
    pinned = {name: checksum for checksum, name in
              (line.strip().split(maxsplit=1) for line in
               (SOURCE_RUN / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())}
    models = []
    for seed, path in zip(SEEDS, checkpoints, strict=True):
        if digest(path) != pinned[path.relative_to(SOURCE_RUN).as_posix()]:
            raise ValueError(f'Unpinned checkpoint: {path.name}')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['seed'], payload['model_id'], payload['source_hash'], payload['domain_hash']) != (
                seed, 'N', digest(SOURCE_EVENTS), digest(SOURCE_DOMAIN)):
            raise ValueError(f'Checkpoint metadata mismatch: {path.name}')
        model = XYModel(False)
        model.load_state_dict(payload['state_dict'], strict=True)
        models.append(model.requires_grad_(False).cuda().eval())
    parity = []
    with np.load(SOURCE_CACHE) as cache:
        pick = [0, 28, 72, 135]
        examples = source_examples(cache['ids'][pick], mean, std, domain)
        for seed, model in zip(SEEDS, models, strict=True):
            inferred = forward(model, examples)
            max_error = float(np.abs(inferred - cache[f'N{seed}'][pick]).max())
            if max_error > 2e-6:
                raise ValueError(f'Source cache parity failed for seed {seed}: {max_error}')
            parity.append(dict(seed=seed, predictions=len(pick), max_abs_mass_difference=max_error))
    results = []
    origin_yx = [pilot.edges[axis][0] for axis in ('Y', 'X')]
    uniform = np.full(shape, 1.0 / math.prod(shape), dtype=np.float64)
    for start in range(0, len(days), 4):
        chunk = days[start:start + 4]
        windows = np.stack([np.stack([frames[day] for day in record.history_days]) for record in chunk])
        by_seed = [forward(model, windows) for model in models]
        ensemble = np.mean(by_seed, axis=0, dtype=np.float64)
        for i, record in enumerate(chunk):
            for seed, mass in zip(SEEDS, by_seed, strict=True):
                results.extend(event_scores(mass[i], record, '6306_N_frozen', str(seed), origin_yx))
            results.extend(event_scores(ensemble[i], record, '6306_N_frozen_ensemble', 'ensemble', origin_yx))
            results.extend(event_scores(uniform, record, 'Uniform_XY', 'baseline', origin_yx))
    expected = {(record.split, record.day, event_id) for record in days for event_id in record.cd_event_ids}
    results.extend(target_references(expected))
    if not all(math.isfinite(row['density_nll']) for row in results):
        raise ValueError('Nonfinite target density NLL')
    write_csv(HERE / 'event_metrics.csv', results)
    write_csv(HERE / 'summary.csv', summaries(results))
    write_csv(HERE / 'monthly_summary.csv', summaries(results, by_month=True))
    protocol = dict(arm='6306 N legacy pure XY, frozen source weights', seeds=list(SEEDS), optimizer_updates=0,
                    input='9 x 2 channels, oldest first, direct AB/CD counts per 5 m XY cell; log1p, source normalization, FP16 storage and autocast',
                    input_norm_mean=mean.tolist(), input_norm_std=std.tolist(), target_cohort=pilot.checks,
                    origin_yx_m=origin_yx, cell_m=CELL, shape_yx=list(shape), targets='validation/evaluation positive-day events',
                    budget_area_m2={str(b): math.floor(math.prod(shape) * b) * CELL**2 for b in DEFAULT_BUDGETS},
                    tie_order='increasing row-major cell index', runtime=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    source_parity=parity, files_sha256={str(path): digest(path) for path in source_paths + checkpoints})
    (HERE / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Comparisons scored on {len(expected)} C+D events across {len(days)} positive days. Source parity: {parity}')


if __name__ == '__main__':
    main()
