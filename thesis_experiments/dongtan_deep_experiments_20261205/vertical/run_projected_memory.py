"""Test causal position-conditioned XZ and YZ height memories in a joint XYZ field."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

import run_height as vertical
from height_history import MAX_LOOKBACK_DAYS, correction, ordinal, sector


RANGES_M = {'xz': 80, 'front_xz': 80, 'yz': 60}
LOCAL_SHRINK_EVENTS = 4.0
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
HORIZONTAL_FRAMES = ('xz', 'front_xz')


class ProjectedMemory:
    def __init__(self, history, edges):
        positions = []
        for row in vertical.read_csv(vertical.CATALOG) + vertical.read_csv(vertical.EXTENSION):
            if float(row['energy_j']) < 100:
                continue
            point = tuple(float(row[key]) for key in ('local_x_m', 'local_y_m', 'z_m'))
            if not all(bounds[0] <= value <= bounds[-1] for value, bounds in zip(point, edges, strict=True)):
                continue
            day = ordinal(row['timestamp'][:10])
            archived_front = history.front.get(day - 2)
            chainage = np.nan if archived_front is None else point[0] - archived_front
            band = int(row['energy_band'])
            zone = -1 if archived_front is None else sector(chainage)
            positions.append((day, band, zone, point[2], row['event_id'], point[0], point[1], chainage))
        ordered = sorted(positions)
        np.testing.assert_array_equal(history.days, [r[0] for r in ordered])
        np.testing.assert_array_equal(history.bands, [r[1] for r in ordered])
        self.position = {view: np.asarray([r[i] for r in ordered])
                         for i, view in enumerate(('xz', 'yz', 'front_xz'), start=5)}
        self.height = history
        self.x, self.y = tuple((axis[1:] + axis[:-1]) / 2 for axis in edges[:2])

    def residuals(self, target, band_min, half_life, base_reference):
        date = ordinal(target)
        age = date - 2 - self.height.days
        available = (age >= 0) & (age < MAX_LOOKBACK_DAYS) & (self.height.bands >= band_min)
        front = self.height.front.get(date - 2)
        recent = base_reference[1]
        query = {'xz': self.x, 'yz': self.y, 'front_xz': self.x if front is None else self.x - front}
        residuals = {}
        for view in ('xz', 'front_xz', 'yz'):
            if view == 'front_xz' and front is None:
                residuals[view] = np.zeros((len(recent), len(query[view])))
                continue
            use = available & np.isfinite(self.position[view])
            distance = (self.position[view][use, None] - query[view][None]) / RANGES_M[view]
            weight = np.exp(-distance ** 2 / 2) * np.exp2(-age[use] / half_life)[:, None]
            conditional = (weight.T @ self.height.kernel[use] + LOCAL_SHRINK_EVENTS * recent)
            conditional /= (weight.sum(axis=0) + LOCAL_SHRINK_EVENTS)[:, None]
            np.testing.assert_allclose(conditional.sum(axis=1), 1., atol=1e-12, rtol=0)
            residuals[view] = np.clip(np.log(conditional.T / recent[:, None]), -np.log(10), np.log(10))
        return residuals


def calibrate(p, logits):
    old_xy = p.sum(axis=0)
    mass = p * np.exp(logits)
    mass *= old_xy / mass.sum(axis=0)
    return mass


def select(dates, cache, memory, edges, lock):
    results, selections = [], {}
    for group, bands in vertical.GROUPS.items():
        params = lock[group + '/static']
        choices = list(product(HORIZONTAL_FRAMES, WEIGHTS, WEIGHTS))
        values = dict.fromkeys(choices, 0.0)
        val_count = 0
        for idx, day in enumerate(dates):
            if day['split'] != 'validation':
                continue
            events = [e for e in day['events'] if e['band'] in bands]
            if not events:
                continue
            val_count += len(events)
            reference = memory.height.reference(day['date'], params['band_min'], params['half_life'])
            residual = memory.residuals(day['date'], params['band_min'], params['half_life'], reference)
            z, y, x = np.asarray([e['cell'] for e in events]).T
            p, _, _ = vertical.event_column_probability(cache[idx].astype(np.float64), events)
            p = correction(p, params['alpha'], params['method'], reference)
            for frame, alpha, beta in choices:
                logits = (alpha * residual[frame][:, x] + beta * residual['yz'][:, y])[:, None, :]
                q = calibrate(p, logits)
                values[frame, alpha, beta] -= np.log(q[z, 0, np.arange(len(z))] / np.diff(edges[2])[z]).sum()
        families = {'xz_only': [c for c in choices if c[2] == 0.0 and c[0] == 'xz'],
                    'front_xz_only': [c for c in choices if c[2] == 0.0 and c[0] == 'front_xz'],
                    'yz_only': [c for c in choices if c[0] == 'xz' and c[1] == 0.0],
                    'xz_yz': [c for c in choices if c[0] == 'xz'],
                    'front_xz_yz': [c for c in choices if c[0] == 'front_xz']}
        selections[group] = {}
        for name, options in families.items():
            best = min(options, key=lambda c: (values[c], c[1] + c[2], c[1], c[2]))
            selections[group][name] = best
            results.extend({'group': group, 'family': name, 'frame': frame, 'xz_weight': alpha, 'yz_weight': beta,
                            'val_events': val_count, 'val_conditional_nll': values[frame, alpha, beta] / val_count,
                            'selected': int((frame, alpha, beta) == best)} for frame, alpha, beta in options)
    return selections, results


def evaluate(dates, cache, memory, edges, lock, selections):
    scorer = vertical.Scorer(edges)
    rows, max_xy = [], 0.0
    reference = {(r['split'], r['group'], r['event_id']): r for r in vertical.read_csv(vertical.OUT / 'event_scores.csv')
                 if r['model'] == 'static+height'}
    for idx, day in enumerate(dates):
        p = cache[idx].astype(np.float64).copy()
        p /= p.sum()
        for group, bands in vertical.GROUPS.items():
            events = [e for e in day['events'] if e['band'] in bands]
            if not events:
                continue
            params = lock[group + '/static']
            history = memory.height.reference(day['date'], params['band_min'], params['half_life'])
            residual = memory.residuals(day['date'], params['band_min'], params['half_life'], history)
            base = correction(p, params['alpha'], params['method'], history)
            xy = base.sum(axis=0)
            models = {'global_height': ('xz', 0., 0.), **selections[group]}
            scores = {}
            for name, case in models.items():
                frame, alpha, beta = case
                key = (frame if alpha else '', alpha, beta)
                if key not in scores:
                    q = calibrate(base, alpha * residual[frame][:, None, :] + beta * residual['yz'][:, :, None])
                    max_xy = max(max_xy, np.max(np.abs(q.sum(axis=0) - xy)))
                    densities = scorer.density(q)
                    scores[key] = [scorer.event(q, densities, e) for e in events]
                for e, score in zip(events, scores[key], strict=True):
                    if name == 'global_height':
                        check = reference[day['split'], group, e['event_id']]
                        assert all(abs(float(check[m]) - score[m]) < 1e-11 for m in vertical.METRICS)
                    rows.append({'split': day['split'], 'date': day['date'], 'group': group, 'model': name,
                                 'event_id': e['event_id'], **score})
        if (idx + 1) % 24 == 0:
            print(f'Projected memory {idx + 1} / {len(dates)}', flush=True)
    assert max_xy < 1e-12
    return rows, float(max_xy)


def summarize(rows):
    sections, table = {}, []
    for row in rows:
        sections.setdefault((row['split'], row['group'], row['model']), []).append(row)
    for (split, group, model), items in sections.items():
        baseline = {r['event_id']: r for r in sections[split, group, 'global_height']}
        table.append({'split': split, 'group': group, 'model': model, 'events': len(items),
                      **{m: sum(r[m] for r in items) if m.startswith('hit_') else np.mean([r[m] for r in items])
                          for m in vertical.METRICS},
                      'delta_nll_xyz': np.mean([r['nll_xyz'] - baseline[r['event_id']]['nll_xyz'] for r in items])})
    return table


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('select', 'evaluate'))
    stage = parser.parse_args().stage
    dates, cache, history, edges, protocol = vertical.setup()
    assert vertical.read_json(vertical.OUT / 'protocol.json') == vertical.json.loads(vertical.json.dumps(protocol))
    memory = ProjectedMemory(history, edges)
    weight_path = vertical.OUT / 'locked_weights.json'
    base_lock = vertical.read_json(weight_path)['weights']
    selection_path = vertical.OUT / 'projected_memory_lock.json'
    setup = {'inherited_height_lock_sha256': vertical.sha(weight_path), 'script_sha256': vertical.sha(Path(__file__)),
             'ranges_m': RANGES_M, 'local_equivalent_shrink_events': LOCAL_SHRINK_EVENTS, 'weights': WEIGHTS}
    if stage == 'select':
        selections, grid = select(dates, cache['static'], memory, edges, base_lock)
        vertical.write_json(selection_path, {'setup': setup, 'selections': selections})
        vertical.write_csv(vertical.OUT / 'projected_memory_validation_grid.csv', grid)
    else:
        lock = vertical.read_json(selection_path)
        assert lock['setup'] == vertical.json.loads(vertical.json.dumps(setup))
        rows, max_xy = evaluate(dates, cache['static'], memory, edges, base_lock, lock['selections'])
        vertical.write_csv(vertical.OUT / 'projected_memory_events.csv', rows)
        vertical.write_csv(vertical.OUT / 'projected_memory_summary.csv', summarize(rows))
        vertical.write_json(vertical.OUT / 'projected_memory_audit.json', {'maximum_xy_probability_change': max_xy,
                            'weight_sha256': vertical.sha(selection_path), 'baseline_replay': 'all scores match'})


if __name__ == '__main__':
    main()
