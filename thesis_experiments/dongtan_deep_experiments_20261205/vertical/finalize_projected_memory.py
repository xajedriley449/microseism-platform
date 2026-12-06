"""Paired effects of projected memory and the pre-existing planar donor."""

from collections import defaultdict
from pathlib import Path

import numpy as np

import run_height as vertical
import run_projected_memory as projected
import run_timing_transfer as transfer


def paired(rows):
    by = defaultdict(dict)
    for row in rows:
        by[row['split'], row['group'], row['model']][row['event_id']] = row
    results = []
    for (split, group, model), after in by.items():
        if model in ('original', 'global_height'):
            continue
        controls = ('original', 'global_height', 'validation_selected') if model == 'selected_with_donor' else ('original', 'global_height')
        for control in controls:
            before = by[split, group, control]
            assert before.keys() == after.keys()
            for metric in ('nll_xyz', 'nll_xz', 'nll_yz', 'crps_z_given_xy_m'):
                blocks = defaultdict(list)
                for ident, row in after.items():
                    assert row['date'] == before[ident]['date']
                    blocks[row['date'][:7]].append(float(row[metric]) - float(before[ident][metric]))
                months = sorted(blocks)
                counts = np.asarray([len(blocks[m]) for m in months])
                sums = np.asarray([sum(blocks[m]) for m in months])
                low = high = ''
                if len(months) > 1:
                    r = np.random.default_rng(20261205).integers(len(months), size=(4000, len(months)))
                    low, high = np.quantile(sums[r].sum(axis=1) / counts[r].sum(axis=1), (0.025, 0.975))
                results.append({'split': split, 'group': group, 'model': model, 'control': control,
                                'metric': metric, 'events': len(after), 'months': len(months),
                                'delta': sums.sum() / counts.sum(), 'q025': low, 'q975': high})
    return results


def main():
    dates, cache, history, edges, _ = vertical.setup()
    projected_lock = vertical.OUT / 'projected_memory_lock.json'
    projected_weights = vertical.read_json(projected_lock)
    assert projected_weights['setup']['script_sha256'] == vertical.sha(Path(projected.__file__))
    height_lock = vertical.OUT / 'locked_weights.json'
    assert projected_weights['setup']['inherited_height_lock_sha256'] == vertical.sha(height_lock)
    tuning = vertical.read_csv(vertical.OUT / 'projected_memory_validation_grid.csv')
    selected = {}
    for group in vertical.GROUPS:
        best = min((r for r in tuning if r['group'] == group and r['selected'] == '1'),
                   key=lambda r: (float(r['val_conditional_nll']), r['family']))
        selected[group] = best['family']
    donor_lock = vertical.ARCHIVE / 'locked_weights.json'
    donor = vertical.read_json(donor_lock)
    assert donor['donor_prior_sha256'] == vertical.sha(transfer.DONOR)
    source_run = vertical.OUT / 'projected_memory_events.csv'
    source_base = vertical.OUT / 'event_scores.csv'
    vertical.write_json(vertical.OUT / 'projected_memory_donor_lock.json', {
        'selected_by_2022_minimum_conditional_nll': selected,
        'projected_lock_sha256': vertical.sha(projected_lock), 'donor_lock_sha256': vertical.sha(donor_lock),
        'static_height_lock_sha256': vertical.sha(height_lock), 'script_sha256': vertical.sha(Path(__file__))})
    height_weights = vertical.read_json(height_lock)['weights']
    rows = vertical.read_csv(source_run)
    rows.extend({**r, 'model': 'original'} for r in vertical.read_csv(source_base) if r['model'] == 'static')
    for group, name in selected.items():
        rows.extend([{**r, 'model': 'validation_selected'} for r in rows if r['group'] == group and r['model'] == name])
    score = vertical.Scorer(edges)
    memory = projected.ProjectedMemory(history, edges)
    ratio = transfer.read_maps(transfer.DONOR, edges)['direct_d']
    by_group = {(r['split'], r['group'], r['event_id']): r for r in rows if r['model'] == 'validation_selected'}
    replay = {(r['split'], r['group'], r['event_id']): r for r in vertical.read_csv(vertical.OUT / 'timing_transfer_events.csv')
              if r['model'] == 'donor'}
    # The original and donor snapshots give the exact marginal XY scoring change.
    xy_reference = {(r['split'], r['group'], r['event_id']): float(r['nll_xy']) for r in rows if r['model'] == 'original'}
    nll_error = 0.0
    for idx, day in enumerate(dates):
        p = cache['static'][idx].astype(np.float64)
        p /= p.sum()
        for group, bands in vertical.GROUPS.items():
            events = [e for e in day['events'] if e['band'] in bands]
            if not events:
                continue
            params = height_weights[group + '/static']
            reference = history.reference(day['date'], params['band_min'], params['half_life'])
            residual = memory.residuals(day['date'], params['band_min'], params['half_life'], reference)
            base = projected.correction(p, params['alpha'], params['method'], reference)
            frame, alpha, beta = projected_weights['selections'][group][selected[group]]
            adjusted = projected.calibrate(base, alpha * residual[frame][:, None, :] + beta * residual['yz'][:, :, None])
            joint = transfer.tilt(adjusted, ratio, donor['selected'][group]['direct_d'])
            densities = score.density(joint)
            for event in events:
                key = day['split'], group, event['event_id']
                values = score.event(joint, densities, event)
                expected = float(by_group[key]['nll_xyz']) + float(replay[key]['nll_xy']) - xy_reference[key]
                nll_error = max(nll_error, abs(expected - values['nll_xyz']))
                rows.append({'split': day['split'], 'group': group, 'model': 'selected_with_donor',
                             'date': day['date'], 'event_id': event['event_id'], **values})
    assert nll_error < 1e-12
    converted = [{**r, **{metric: float(r[metric]) for metric in vertical.METRICS}} for r in rows]
    vertical.write_csv(vertical.OUT / 'projected_memory_paired.csv', paired(converted))
    vertical.write_csv(vertical.OUT / 'projected_memory_joint_summary.csv', projected.summarize(converted))
    vertical.write_json(vertical.OUT / 'projected_memory_donor_audit.json', {'max_abs_additivity_error': nll_error})


if __name__ == '__main__':
    main()
