"""Check count upper limits on the same archived days without modifying mean forecasts."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import poisson

from count_distribution import HERE, interval, site_inputs, write


def quantile(values, level):
    n = len(values)
    index = min(n - 1, int(np.ceil((n + 1) * level)) - 1)
    return float(np.partition(values, index)[index])


def forecasts(data, days, level):
    r = data['rates']
    y = data['y']
    v = data['windows']['validation']
    k = data['available']
    spread = np.sqrt(np.maximum(.05, r))
    residual = (y - r) / spread
    cutoff = float(np.median(r[data['train']]))
    phase = r >= cutoff
    assert v[-1] < days[0]
    base = quantile(residual[v], level)
    global_q = np.full(len(days), base)
    group_q = np.empty(len(days))
    online_q = np.empty(len(days))
    for i, d in enumerate(days):
        similar_validation = v[phase[v] == phase[d]]
        group_q[i] = quantile(residual[similar_validation], level) if len(similar_validation) >= 25 else base
        elapsed = d - np.arange(len(y))
        known = k & (elapsed >= 2) & (elapsed <= 90) & (phase == phase[d])
        online_q[i] = quantile(residual[known], level) if known.sum() >= 25 else group_q[i]
    return {'route3_poisson_upper': poisson.ppf(level, r[days]).astype(int),
            'calibrated_global': as_integer_upper(r[days] + spread[days] * global_q),
            'calibrated_by_risk': as_integer_upper(r[days] + spread[days] * group_q),
            'rolling_by_risk': as_integer_upper(r[days] + spread[days] * online_q)}


def as_integer_upper(values):
    return np.maximum(0, np.floor(values + 1e-10)).astype(int)


def run(site):
    data = site_inputs(site, 'evaluate')
    result, rows = {}, []
    for name, days in data['windows'].items():
        if name == 'validation':
            continue
        target = data['y'][days]
        dates = data['dates'][days]
        result[name] = {}
        for level in (.8, .9):
            methods = forecasts(data, days, level)
            penalty = 1 / (1 - level)
            expected = {}
            for method, upper in methods.items():
                hit = upper >= target
                loss = upper + penalty * np.maximum(target - upper, 0)
                expected[method] = {'days': len(days), 'hit': int(hit.sum()), 'coverage': float(hit.mean()),
                                    'mean_upper': float(upper.mean()), 'upper_zero_days': int((upper == 0).sum()),
                                    'upper_two_or_more_days': int((upper >= 2).sum()), 'one_sided_loss': float(loss.mean())}
                base = methods['route3_poisson_upper']
                baseline_loss = base + penalty * np.maximum(target - base, 0)
                expected[method]['paired_vs_route3_upper_loss'] = interval(loss - baseline_loss, dates)
                rows.append(pd.DataFrame({'window': name, 'date': dates, 'level': level, 'method': method,
                                          'upper_count': upper, 'target': target, 'covered': hit}))
            result[name][str(level)] = expected
    output = HERE / site
    pd.concat(rows, ignore_index=True).to_csv(output / 'count_upper_limits.csv', index=False)
    write(output / 'count_upper_limit_scores.json', {
        'week_data_note': 'Time-blocked retrospective calibration; cross-stage exchangeability is not assumed.',
        'count_mean': 'original Route3 retained', 'windows': result})
    print(site, {k: {l: {m: (p['hit'], p['mean_upper'], p['one_sided_loss']) for m, p in e.items()} for l, e in v.items()}
                 for k, v in result.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', choices=('6306', '1208'))
    run(parser.parse_args().site)
