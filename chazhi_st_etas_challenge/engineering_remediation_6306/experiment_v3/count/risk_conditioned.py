"""Calibrate only comparable historical risk states at each issue date."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from count_distribution import (HERE, delayed_weights, interval, losses, metrics, probability_poisson,
                                sha, site_inputs, write)

PROTOCOL = HERE / '按风险状态校正规则.md'


def build(data):
    rate, y, available = (data[key] for key in ('rates', 'y', 'available'))
    risk = np.log(rate)
    anchors = risk[available]
    gap = risk[:, None] - anchors[None, :]
    recent = data['feature'][0][:, -1] > 0
    phase = recent[:, None] == recent[None, available]
    result = {'route3': rate}
    # Relative rates in the long past may still inform calibration, with much less weight.
    for half_life in (28., 70.):
        time = delayed_weights(len(y), available, half_life)
        for radius in (.35, .75):
            spatial = np.exp(-.5 * (gap / radius)**2)
            for use_phase, reg in ((False, 6.), (True, 6.), (True, 16.)):
                weights = time * spatial * (np.where(phase, 1., .2) if use_phase else 1.)
                scale = np.clip((weights @ y[available] + reg) /
                                (weights @ rate[available] + reg), .6, 1.7)
                name = f'kernel_{half_life:g}_{radius:g}_phase{int(use_phase)}_prior{reg:g}'
                result[name] = rate * scale
    center = np.median(risk[data['train']])
    for slope in (-.3, -.15, .15, .30, .45):
        lift = np.exp(slope * np.tanh((risk - center) / .75))
        result[f'sharpen_{slope:g}'] = rate * lift
    # No day may use a future label. Verify a later label cannot change the first result.
    check_days = np.flatnonzero(available)
    assert np.all(delayed_weights(len(y), available, 28.)[check_days[0], :] == 0)
    return result


def score(day_range, data, candidates):
    truth = data['y'][day_range]
    summary, raw = {}, {}
    selected = max(1, int(np.ceil(.2 * len(truth))))
    for name, rate in candidates.items():
        daily = losses(probability_poisson(rate[day_range]), truth)
        summary[name] = metrics(daily, truth)
        indexes = np.argsort(-daily['p1'], kind='stable')[:selected]
        positives = truth > 0
        summary[name]['top20pct_positive_days'] = int(positives[indexes].sum())
        summary[name]['top20pct_events'] = int(truth[indexes].sum())
        raw[name] = daily
    return summary, raw


def run(site, stage):
    output = HERE / site
    output.mkdir(exist_ok=True)
    d = site_inputs(site, stage)
    predictions = build(d)
    signature = {'site': site, 'code_sha256': sha(Path(__file__)), 'protocol_sha256': sha(PROTOCOL),
                 'inputs_sha256': sha(HERE / 'count_distribution.py'), 'site_source_sha256': d['site'].source_hashes}
    path = output / 'risk_lock.json'
    if stage == 'freeze':
        specs, _ = score(d['windows']['validation'], d, predictions)
        ref = specs['route3']
        keys = ('mean_poisson_nll', 'mae_positive', 'mae_zero', 'mae', 'brier1')
        admissible = [name for name, row in specs.items() if name != 'route3' and all(row[k] <= ref[k] + 1e-10 for k in keys)]
        selected = {'nll': min(specs, key=lambda k: specs[k]['nll']),
                    'mae': min(specs, key=lambda k: specs[k]['mae']),
                    'pareto': min(admissible, key=lambda k: specs[k]['nll']) if admissible else 'route3'}
        pd.DataFrame(specs).T.sort_values('nll').to_csv(output / 'risk_validation_scores.csv')
        write(path, {'provenance': signature, 'choice': selected, 'n_admissible': len(admissible), 'candidates': len(specs)})
        print(site, selected, 'guard', len(admissible), flush=True)
        return
    locked = json.loads(path.read_text(encoding='utf-8'))
    assert locked['provenance'] == signature
    use = ['route3', *locked['choice'].values()]
    chosen = {name: predictions[name] for name in use}
    result = {}
    days = d['windows']['common']
    truth = d['y'][days]
    date = d['dates'][days]
    summary, raw = score(days, d, chosen)
    comparisons = {}
    for name, daily in raw.items():
        if name == 'route3':
            continue
        base = raw['route3']
        comparison = {key: interval(daily[key] - base[key], date) for key in ('nll', 'mae', 'brier1', 'brier2')}
        for name_metric, sel in (('mae_positive', truth > 0), ('mae_zero', truth == 0)):
            comparison[name_metric] = interval(daily['mae'] - base['mae'], date, sel)
        comparisons[name] = comparison
    result['common'] = {'scores': summary, 'pairs': comparisons}
    if 'zero_stress_57' in d['windows']:
        result['zero_stress_57'] = score(d['windows']['zero_stress_57'], d, chosen)[0]
    write(output / 'risk_evaluation.json', {'lock': locked, 'results': result})
    rows = [pd.DataFrame({'method': name, 'date': date, 'observed': truth, **daily}) for name, daily in raw.items()]
    pd.concat(rows, ignore_index=True).to_csv(output / 'risk_daily_predictions.csv', index=False)
    print(site, {key: {k: v for k, v in row.items() if k in ('nll', 'mae', 'mae_positive', 'mae_zero', 'expected_total', 'top20pct_positive_days')} for key, row in summary.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', choices=('6306', '1208'))
    parser.add_argument('stage', choices=('freeze', 'evaluate'))
    args = parser.parse_args()
    run(args.site, args.stage)
