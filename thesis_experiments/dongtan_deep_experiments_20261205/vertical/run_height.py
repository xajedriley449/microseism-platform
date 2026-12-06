"""Fit and evaluate D-2 vertical probability corrections on frozen XYZ fields."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from height_history import (
    FRONT_BUFFER_M, HALFLIVES, HEIGHT_KERNEL_M, MAX_LOOKBACK_DAYS, SHRINK_EVENTS,
    UNIFORM_MASS, HeightHistory, correction,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT / 'chazhi_6306_new6'
ABLATION = ROOT / 'dongtan_environment_extension_20261205' / 'ablation' / 'results'
ARCHIVE = ROOT / 'dongtan_multilevel_coupling_20261205' / 'coupling' / 'results_convgru'
OUT = HERE / 'results'
sys.path.insert(0, str(PROJECT / 'scripts'))
from run_new6_t_gap_evaluation import read_csv, write_csv, write_json


CATALOG = PROJECT / 'data/source/events_local.csv'
EXTENSION = PROJECT / 'results/6306_frozen_temporal_extension_v1/extension_events_local.csv'
PRODUCTION = PROJECT / 'data/reference/production_daily.csv'
TRAINING_PROTOCOL = PROJECT / 'results/strict_d2_history_100j_v1/protocol.json'
ALPHAS = (0.125, 0.25, 0.5, 0.75, 1.0)
BETAS = (0.0, 0.125, 0.25, 0.5, 1.0)
HISTORY_BANDS = {'C+D': (0, 2), 'D': (0, 2, 3)}
STATIC_ARMS = ('no_static', 'static')
ARM_NAMES = {'none': '', 'global': '+height', 'front': '+height+front'}
GROUPS = {'C+D': (2, 3), 'D': (3,)}
COHORT_TOTALS = {'validation': (36, 6), 'evaluation': (139, 10), 'extension': (10, 1)}
METRICS = ('nll_xyz', 'nll_xy', 'nll_z_given_xy', 'nll_xz', 'nll_yz', 'crps_z_given_xy_m',
           'hit_xyz_1pct', 'hit_xyz_5pct', 'hit_xy_5pct', 'hit_xz_5pct', 'hit_yz_5pct')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def ident(shape):
    return np.arange(np.prod(shape)).reshape(shape)


class Scorer:
    def __init__(self, edges):
        dx, dy, dz = (np.diff(axis) for axis in edges)
        self.dz = dz
        self.measure = {'xyz': dz[:, None, None] * dy[None, :, None] * dx[None, None, :],
                        'xy': dy[:, None] * dx[None, :], 'xz': dz[:, None] * dx[None, :],
                        'yz': dz[:, None] * dy[None, :]}
        self.indices = {axis: ident(m.shape) for axis, m in self.measure.items()}
        self.total = {axis: m.sum() for axis, m in self.measure.items()}
        self.z_center = (edges[2][1:] + edges[2][:-1]) / 2
        self.distances = np.abs(self.z_center[:, None] - self.z_center)

    def density(self, p):
        return {axis: mass / self.measure[axis] for axis, mass in
                (('xyz', p), ('xy', p.sum(axis=0)), ('xz', p.sum(axis=1)), ('yz', p.sum(axis=2)))}

    def rank_measure(self, density, view, cell):
        threshold = density[cell]
        above = density > threshold
        tied_up_to_cell = (density == threshold) & (self.indices[view] <= self.indices[view][cell])
        return self.measure[view][above | tied_up_to_cell].sum() / self.total[view]

    def event(self, p, densities, item):
        z, y, x = item['cell']
        cells = {'xyz': (z, y, x), 'xy': (y, x), 'xz': (z, x), 'yz': (z, y)}
        metrics = {f'nll_{view}': float(-np.log(densities[view][cell])) for view, cell in cells.items()}
        height = p[:, y, x] / p[:, y, x].sum()
        metrics['nll_z_given_xy'] = float(-np.log(height[z] / self.dz[z]))
        assert abs(metrics['nll_xy'] + metrics['nll_z_given_xy'] - metrics['nll_xyz']) < 1e-10
        actual = item['position_zyx'][0]
        metrics['crps_z_given_xy_m'] = float(height @ np.abs(self.z_center - actual) - height @ self.distances @ height / 2)
        for view, cell in cells.items():
            fraction = self.rank_measure(densities[view], view, cell)
            metrics[f'hit_{view}_5pct'] = int(fraction <= .05 + 1e-12)
            if view == 'xyz':
                metrics['hit_xyz_1pct'] = int(fraction <= .01 + 1e-12)
        return metrics


def setup():
    receipt = read_json(ARCHIVE / 'inference_receipt.json')
    assert receipt['cohort_sha256'] == sha(ARCHIVE / 'cohort.json')
    assert receipt['axes_sha256'] == sha(ARCHIVE / 'axes.npz')
    no_strata = read_json(OUT / 'mass_no_static_receipt.json')
    assert no_strata['archive_cohort'] == receipt['cohort_sha256']
    assert no_strata['cache_sha256'] == sha(OUT / 'mass_no_static.npy')
    dates = read_json(ARCHIVE / 'cohort.json')
    with np.load(ARCHIVE / 'axes.npz', allow_pickle=False) as axes:
        edges = tuple(axes[f'{axis}_edges'] for axis in 'xyz')
    cache = {'no_static': np.load(OUT / 'mass_no_static.npy', mmap_mode='r'),
             'static': np.load(ARCHIVE / 'mass_cache.npy', mmap_mode='r')}
    for field in cache.values():
        assert field.shape == tuple(receipt['shape'])
    offset = read_json(TRAINING_PROTOCOL)['training_setup']['offset_m']
    rows = read_csv(CATALOG) + read_csv(EXTENSION)
    history = HeightHistory(rows, read_csv(PRODUCTION), edges, offset)
    manifest = {'method': 'Validation-only minimum conditional-height NLL; global correction and incremental front coefficient fit sequentially; tie -> simpler option.',
                'forecast_time': 'D-2 dates inclusive; moving height memory excludes later seisms; source-date chainage D-2.',
                'training_anchor_end': '2021-12-31', 'selection_year': 2022,
                'half_lives_days': HALFLIVES, 'alphas': ALPHAS, 'betas': BETAS, 'height_kernel_m': HEIGHT_KERNEL_M,
                'front_buffer_m': FRONT_BUFFER_M, 'uniform_probability_floor': UNIFORM_MASS,
                'memory_days': MAX_LOOKBACK_DAYS, 'shrink_event_equivalent': SHRINK_EVENTS,
                'history_minimum_band_per_group': HISTORY_BANDS, 'metrics': METRICS,
                'sha256': {str(path): sha(path) for path in (Path(__file__), HERE / 'height_history.py',
                          CATALOG, EXTENSION, PRODUCTION, TRAINING_PROTOCOL, ARCHIVE / 'cohort.json',
                          ARCHIVE / 'axes.npz', ARCHIVE / 'inference_receipt.json', OUT / 'mass_no_static_receipt.json')}}
    return dates, cache, history, edges, manifest


def event_column_probability(p, events):
    columns = np.asarray([e['cell'] for e in events]).T
    z, y, x = columns
    distributions = p[:, y, x].T.copy()
    distributions /= distributions.sum(axis=1, keepdims=True)
    return distributions.T[:, None, :], z, x


def conditional_losses(p, events, reference, dz, alpha, method, beta=0.0):
    columns, z, x = event_column_probability(p, events)
    if reference[-1] is not None:
        reference = (*reference[:-1], reference[-1][x])
    adjusted = correction(columns, alpha, method, reference, beta)
    return float(-np.log(adjusted[z, 0, np.arange(len(z))] / dz[z]).sum())


def select(dates, cache, history, dz):
    # Candidate ID 0 is the original field and is always preferred on a tie.
    table, locked = [], {}
    validation = [(i, day) for i, day in enumerate(dates) if day['split'] == 'validation']
    for group, bands in GROUPS.items():
        cases = [(idx, day['date'], [e for e in day['events'] if e['band'] in bands]) for idx, day in validation]
        cases = [(idx, day, events) for idx, day, events in cases if events]
        count = sum(len(events) for _, _, events in cases)
        choices = [(0.0, 'tilt', bands[0], 42), *product(ALPHAS, ('tilt', 'blend'), HISTORY_BANDS[group], HALFLIVES)]
        references = {(day, band, half): history.reference(day, band, half)
                      for (_, day, _), (band, half) in product(cases, {(c[2], c[3]) for c in choices})}
        for arm in STATIC_ARMS:
            probabilities = [(day, events, np.asarray(cache[arm][idx], np.float64)) for idx, day, events in cases]
            scored = {}
            for alpha, method, band, half in choices:
                scored[alpha, method, band, half] = sum(
                    conditional_losses(p, events, references[day, band, half], dz, alpha, method)
                    for day, events, p in probabilities) / count
            global_choice = min(scored, key=lambda key: (scored[key], *key))
            alpha, method, band, half = global_choice
            for config, nll in scored.items():
                table.append(dict(zip(('alpha', 'method', 'band_min', 'half_life'), config, strict=True),
                                  group=group, static_arm=arm, stage='global', beta=0, nll_z_given_xy=nll,
                                  selected=int(config == global_choice), events=count))
            local = {beta: sum(conditional_losses(p, events, references[day, band, half], dz,
                                                 alpha, method, beta) for day, events, p in probabilities) / count
                     for beta in BETAS}
            winner = min(local, key=lambda beta: (local[beta], beta))
            for beta, nll in local.items():
                table.append({'alpha': alpha, 'method': method, 'band_min': band, 'half_life': half,
                              'group': group, 'static_arm': arm, 'stage': 'front', 'beta': beta,
                              'nll_z_given_xy': nll, 'selected': int(beta == winner), 'events': count})
            locked[group + '/' + arm] = {'alpha': alpha, 'method': method, 'band_min': band, 'half_life': half,
                                        'beta': winner, 'validation_events': count}
    return locked, table


def evaluate(dates, cache, history, edges, locked):
    scorer = Scorer(edges)
    rows, maximum_xy = [], 0.0
    for idx, day in enumerate(dates):
        date, split = day['date'], day['split']
        for arm in STATIC_ARMS:
            p = cache[arm][idx].astype(np.float64)
            p /= p.sum()
            xy = p.sum(axis=0)
            evaluated = {}
            for group, bands in GROUPS.items():
                selected_events = [e for e in day['events'] if e['band'] in bands]
                if not selected_events:
                    continue
                params = locked[group + '/' + arm]
                alpha, beta = params['alpha'], params['beta']
                args = (params['method'], history.reference(date, params['band_min'], params['half_life']))
                for mode, ab in (('none', (0, 0)), ('global', (alpha, 0)), ('front', (alpha, beta))):
                    key = (ab, tuple(params.items()) if any(ab) else ())
                    if key not in evaluated:
                        q = correction(p, ab[0], *args, ab[1])
                        maximum_xy = max(maximum_xy, np.max(np.abs(q.sum(axis=0) - xy)))
                        assert q.min() > 0 and abs(q.sum() - 1) < 1e-10
                        dens = scorer.density(q)
                        evaluated[key] = {event['event_id']: scorer.event(q, dens, event) for event in day['events']}
                    for event in selected_events:
                        rows.append({'split': split, 'date': date, 'group': group, 'model': arm + ARM_NAMES[mode],
                                     'static_arm': arm, 'mode': mode, 'event_id': event['event_id'], 'band': event['band'],
                                     **evaluated[key][event['event_id']]})
        if (idx + 1) % 20 == 0 or idx + 1 == len(dates):
            print(f'Scoring {idx + 1} / {len(dates)}', flush=True)
    assert maximum_xy < 1e-12
    return rows, float(maximum_xy)


def summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['split'], row['group'], row['model']].append(row)
    totals, pairs = [], []
    for (split, group, model), subset in grouped.items():
        totals.append({'split': split, 'group': group, 'model': model, 'events': len(subset),
                       **{metric: sum(r[metric] for r in subset) if metric.startswith('hit_') else
                           np.mean([r[metric] for r in subset]) for metric in METRICS}})
        assert len(subset) == COHORT_TOTALS[split][group == 'D']
        arm, mode = subset[0]['static_arm'], subset[0]['mode']
        contrasts = ({'none': [], 'global': [arm], 'front': [arm + '+height']}[mode] +
                     ([model.replace('static', 'no_static', 1)] if arm == 'static' else []))
        for control in contrasts:
            reference = {row['event_id']: row for row in grouped[split, group, control]}
            months = sorted({e['date'][:7] for e in subset})
            sizes = np.array([sum(row['date'][:7] == month for row in subset) for month in months])
            draws = np.random.default_rng(20261205).integers(len(months), size=(4000, len(months)))
            for metric in METRICS:
                differences = np.asarray([row[metric] - reference[row['event_id']][metric] for row in subset])
                monthly = np.asarray([sum(diff for row, diff in zip(subset, differences, strict=True)
                                          if row['date'][:7] == month) for month in months])
                interval = ('', '') if len(months) < 2 else np.quantile(monthly[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
                pairs.append({'split': split, 'group': group, 'model': model, 'control': control,
                              'metric': metric, 'events': len(subset), 'months': len(months),
                              'avg_difference': np.mean(differences), 'q025': interval[0], 'q975': interval[1]})
    return totals, pairs


def audit_baselines(rows):
    archived = {(r['split'], r['model'], r['event_id']): r for r in read_csv(ABLATION / 'event_scores.csv')}
    error, coverage_mismatches = 0., 0
    for row in rows:
        if row['mode'] != 'none':
            continue
        model = {'no_static': 'no_strata', 'static': 'full'}[row['static_arm']]
        base = archived[row['split'], model, row['event_id']]
        error = max(error, abs(row['nll_xyz'] - float(base['nll'])))
        coverage_mismatches += sum(row[f'hit_xyz_{b}pct'] != int(base[f'hit_{b}pct']) for b in (1, 5))
    assert error < 1e-5 and not coverage_mismatches, (error, coverage_mismatches)
    return {'max_abs_xyz_reference_nll_difference': error, 'volume_coverage_mismatches': coverage_mismatches}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('select', 'evaluate'))
    stage = parser.parse_args().stage
    dates, cache, history, edges, protocol = setup()
    lock_path = OUT / 'locked_weights.json'
    if stage == 'select':
        write_json(OUT / 'protocol.json', protocol)
        lock, rows = select(dates, cache, history, np.diff(edges[2]))
        write_json(lock_path, {'protocol_sha256': sha(OUT / 'protocol.json'), 'weights': lock})
        write_csv(OUT / 'validation_grid.csv', rows)
        print(json.dumps(lock, indent=2))
    else:
        assert read_json(OUT / 'protocol.json') == json.loads(json.dumps(protocol))
        lock = read_json(lock_path)
        assert lock['protocol_sha256'] == sha(OUT / 'protocol.json')
        rows, xy_change = evaluate(dates, cache, history, edges, lock['weights'])
        totals, pairs = summary(rows)
        write_csv(OUT / 'event_scores.csv', rows)
        write_csv(OUT / 'summary.csv', totals)
        write_csv(OUT / 'paired_month_blocks.csv', pairs)
        write_json(OUT / 'audit.json', {**audit_baselines(rows), 'maximum_xy_probability_change': xy_change,
                                      'weights_sha256': sha(lock_path)})


if __name__ == '__main__':
    main()
