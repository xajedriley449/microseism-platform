"""One post-primary optimization check on the fixed research cohorts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy.special import logit

from neural_diagnostic import probability
from run import (QUOTA, ROOT, SITES, brier, budget, cohorts, intervals, prepare_site,
                 scores, sha256, write_json)


def value_changes(reference, prediction):
    change = np.abs(prediction - reference)
    return {'max_abs_probability_change': float(change.max()),
            'median_abs_probability_change': float(np.median(change))}


def compare(y, p, ref, day_index):
    return {'delta_brier_gain': brier(y, ref) - brier(y, p),
            'delta_budget_recall': (budget(y, p)[0] - budget(y, ref)[0]) / y.sum() if y.sum() else None,
            **intervals(y, p, ref, day_index // 14, .95, 20261125)}


def main():
    torch.set_num_threads(1)
    out = ROOT / 'results'
    lock = json.loads((out / 'selection_lock.json').read_text(encoding='utf-8'))
    for name, expected in lock['code_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'The original implementation or protocol changed: {name}')
    winner = lock['selected_single']
    archived = pd.read_csv(out / 'daily_forecasts.csv', dtype={'site': str})
    summary, paired, validation, daily = [], [], [], []
    for name in SITES:
        state = prepare_site(name)
        site, train, val, y_all = state['site'], state['train'], state['validation'], state['y']
        if site.source_hashes != lock['sites'][name]['source_sha256']:
            raise ValueError(f'Inputs changed for {name}')
        base = state['predictions']['activity']
        future = np.arange(train.max() + 1, len(base))
        predictions = np.full(len(base), np.nan)
        predictions[future] = probability(site, train, y_all, logit(base), future)
        threshold = float(np.quantile(predictions[val], 1 - QUOTA, method='higher'))
        validation.append({'site': name, 'days': len(val), 'brier_activity': brier(y_all[val], base[val]),
                           'brier_diagnostic': brier(y_all[val], predictions[val]), 'frozen_threshold': threshold,
                           **value_changes(base[val], predictions[val])})
        for scope, idx in cohorts(state).items():
            dates = [site.dates[i].isoformat() for i in idx]
            new, ref, y = predictions[idx], base[idx], y_all[idx]
            records = archived.loc[(archived.site == name) & (archived.scope == scope)]
            table = records.pivot(index='date', columns='method', values='probability').loc[dates]
            if not np.allclose(table['activity'], ref, atol=1e-12, rtol=0):
                raise ValueError(f'Activity replay not reproducible for {name} / {scope}')
            key = {'site': name, 'scope': scope}
            summary.append({**key, **scores(y, new, threshold), **value_changes(ref, new)})
            daily.extend({**key, 'date': date, 'label': int(yi), 'p_diagnostic': pi, 'p_activity': ri}
                         for date, yi, pi, ri in zip(dates, y, new, ref, strict=True))
            comparisons = [('point_set_diagnostic', new, 'activity', ref)]
            for method, p in [(winner, table[winner].to_numpy()),
                              ('all_scalars', table['all_scalars'].to_numpy()), ('point_set_diagnostic', new)]:
                comparisons.append((method, p, 'archive_route3', table['archive_route3'].to_numpy()))
            for candidate, p, reference, baseline in comparisons:
                paired.append({**key, 'candidate': candidate, 'reference': reference,
                               **compare(y, p, baseline, idx)})
    pd.DataFrame(validation).to_csv(out / 'diagnostic_validation.csv', index=False)
    pd.DataFrame(summary).to_csv(out / 'diagnostic_scores.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'diagnostic_paired_intervals.csv', index=False)
    pd.DataFrame(daily).to_csv(out / 'diagnostic_daily_forecasts.csv', index=False)
    audit_files = ('diagnostics.py', 'neural_diagnostic.py', '点集优化诊断协议.md', 'results/selection_lock.json')
    write_json(out / 'diagnostic_receipt.json', {name: sha256(ROOT / name) for name in audit_files})


if __name__ == '__main__':
    main()
