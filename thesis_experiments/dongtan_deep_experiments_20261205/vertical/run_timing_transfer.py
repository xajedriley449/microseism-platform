"""Measure the contribution of height timing and combine it with a fixed XY donor."""

from collections import defaultdict
import sys

import numpy as np

import run_height as vertical
from height_history import correction


ROOT = vertical.ROOT
COUPLING = ROOT / 'dongtan_multilevel_coupling_20261205' / 'coupling'
DONOR = COUPLING.parent / 'donor' / 'results' / 'prior_6306.npz'
sys.path.insert(0, str(COUPLING))
from run_coupling import read_maps, tilt


def static_reference(causal):
    anchor, _, local_anchor, _, sectors = causal
    return anchor, anchor, local_anchor, local_anchor, sectors


def select_static(dates, cache, history, edges, locked):
    fitted = {}
    for group, bands in vertical.GROUPS.items():
        historical = locked['weights'][group + '/static']
        scores = dict.fromkeys((0.0, *vertical.ALPHAS), 0.0)
        for idx, day in enumerate(dates):
            if day['split'] != 'validation':
                continue
            events = [e for e in day['events'] if e['band'] in bands]
            if not events:
                continue
            causal = history.reference(day['date'], historical['band_min'], historical['half_life'])
            p = cache['static'][idx].astype(np.float64)
            for alpha in scores:
                scores[alpha] += vertical.conditional_losses(p, events, static_reference(causal),
                                                              np.diff(edges[2]), alpha, 'blend')
        fitted[group] = min(scores, key=lambda alpha: (scores[alpha], alpha))
    return fitted


def evaluate(dates, cache, history, edges, locked, fitted, weights, ratio):
    scorer = vertical.Scorer(edges)
    errors = {'joint_order': 0.0, 'additive_event_nll_difference': 0.0, 'donor_xyz_volume_mismatches': 0,
              'donor_old_replay_nll': 0.0}
    original = {(item['split'], item['group'], item['event_id']): item for item in
                vertical.read_csv(vertical.ARCHIVE / 'event_scores.csv') if item['model'] == 'direct_d'}
    rows = []
    for idx, day in enumerate(dates):
        p = cache['static'][idx].astype(np.float64)
        p /= p.sum()
        for group, bands in vertical.GROUPS.items():
            events = [e for e in day['events'] if e['band'] in bands]
            if not events:
                continue
            params = locked['weights'][group + '/static']
            strength, method = params['alpha'], params['method']
            assert method == 'blend'
            recent = history.reference(day['date'], params['band_min'], params['half_life'])
            stationary = static_reference(recent)
            dynamic = correction(p, strength, method, recent)
            transfer_strength = weights['selected'][group]['direct_d']
            transfer = tilt(p.copy(), ratio, transfer_strength)
            joint = correction(transfer, strength, method, recent)
            reverse = tilt(dynamic.copy(), ratio, transfer_strength)
            errors['joint_order'] = max(errors['joint_order'], float(np.max(np.abs(joint - reverse))))
            fields = {'baseline': p, 'stationary_matched': correction(p, strength, method, stationary),
                      'stationary_fitted': correction(p, fitted[group], method, stationary),
                      'dynamic_height': dynamic, 'donor': transfer, 'donor_and_height': joint}
            daily = {}
            for model, field in fields.items():
                density = scorer.density(field)
                daily[model] = {e['event_id']: scorer.event(field, density, e) for e in events}
            for event in events:
                key = event['event_id']
                base, height, donor, both = (daily[name][key] for name in
                    ('baseline', 'dynamic_height', 'donor', 'donor_and_height'))
                additivity_error = abs(both['nll_xyz'] - height['nll_xyz'] - donor['nll_xyz'] + base['nll_xyz'])
                errors['additive_event_nll_difference'] = max(errors['additive_event_nll_difference'], additivity_error)
                archive = original[day['split'], group, key]
                errors['donor_old_replay_nll'] = max(errors['donor_old_replay_nll'],
                                                   abs(float(archive['xyz_density_nll']) - donor['nll_xyz']))
                errors['donor_xyz_volume_mismatches'] += sum(
                    donor[f'hit_xyz_{bound}pct'] != int(archive[f'hit_{bound}pct']) for bound in (1, 5))
                rows.extend({'split': day['split'], 'date': day['date'], 'group': group, 'model': name,
                             'event_id': key, **predictions[key]} for name, predictions in daily.items())
        if (idx + 1) % 24 == 0:
            print(f'Timing and donor scores {idx + 1} / {len(dates)}', flush=True)
    assert max(errors.values()) < 1e-10, errors
    return rows, errors


CONTRASTS = (('dynamic_height', 'stationary_matched'), ('dynamic_height', 'stationary_fitted'),
             ('stationary_fitted', 'baseline'), ('donor_and_height', 'baseline'), ('donor_and_height', 'donor'))


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['split'], row['group'], row['model']].append(row)
    output, paired = [], []
    for (split, group, model), cases in groups.items():
        output.append({'split': split, 'group': group, 'model': model, 'events': len(cases),
                       **{metric: sum(row[metric] for row in cases) if metric.startswith('hit_') else
                           np.mean([row[metric] for row in cases]) for metric in vertical.METRICS}})
        for selected, control in CONTRASTS:
            if model != selected:
                continue
            other = {row['event_id']: row for row in groups[split, group, control]}
            blocks = defaultdict(list)
            for row in cases:
                blocks[row['date'][:7]].append(row['nll_xyz'] - other[row['event_id']]['nll_xyz'])
            totals = np.asarray([sum(blocks[key]) for key in sorted(blocks)])
            counts = np.asarray([len(blocks[key]) for key in sorted(blocks)])
            interval = ('', '')
            if len(blocks) > 1:
                draws = np.random.default_rng(20261205).integers(len(blocks), size=(4000, len(blocks)))
                interval = np.quantile(totals[draws].sum(1) / counts[draws].sum(1), [.025, .975])
            paired.append({'split': split, 'group': group, 'model': model, 'control': control, 'events': len(cases),
                           'delta_nll_xyz': totals.sum() / counts.sum(), 'q025': interval[0], 'q975': interval[1]})
    return output, paired


def main():
    dates, cache, history, edges, protocol = vertical.setup()
    assert vertical.read_json(vertical.OUT / 'protocol.json') == vertical.json.loads(vertical.json.dumps(protocol))
    height_lock = vertical.OUT / 'locked_weights.json'
    donor_lock = vertical.ARCHIVE / 'locked_weights.json'
    locked = vertical.read_json(height_lock)
    weights = vertical.read_json(donor_lock)
    assert weights['donor_prior_sha256'] == vertical.sha(DONOR)
    fitted = select_static(dates, cache, history, edges, locked)
    vertical.write_json(vertical.OUT / 'timing_transfer_lock.json', {'static_comparator_2022_only': fitted,
                        'input_height_lock_sha256': vertical.sha(height_lock),
                        'input_donor_lock_sha256': vertical.sha(donor_lock), 'script_sha256': vertical.sha(vertical.Path(__file__))})
    ratio = read_maps(DONOR, edges)['direct_d']
    rows, errors = evaluate(dates, cache, history, edges, locked, fitted, weights, ratio)
    output, paired = report(rows)
    vertical.write_csv(vertical.OUT / 'timing_transfer_events.csv', rows)
    vertical.write_csv(vertical.OUT / 'timing_transfer_summary.csv', output)
    vertical.write_csv(vertical.OUT / 'timing_transfer_pairs.csv', paired)
    vertical.write_json(vertical.OUT / 'timing_transfer_audit.json', errors)


if __name__ == '__main__':
    main()
