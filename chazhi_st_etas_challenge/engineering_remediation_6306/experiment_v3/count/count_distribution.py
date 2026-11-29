"""Train threshold-based count distributions and validate causal adjustments."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, xlogy
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PROCESS = PROJECT.parent / 'chazhi_st_event_process'
V5 = PROCESS / 'results/v5_end_to_end'
sys.path[:0] = [str(V5), str(PROCESS)]
from catalog import load_site
from fit_rates import load_fit
from windows import load_windows

PROTOCOL = HERE / '实验规则.md'
ARCHIVE = PROJECT / 'trained_optimization'
TAIL = np.arange(257, dtype=float)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def probability_poisson(rate):
    return poisson.pmf(TAIL[None, :], rate[:, None])


def probability_nb(rate, dispersion):
    number = 1. / dispersion
    return nbinom.pmf(TAIL[None, :], number, number / (number + rate[:, None]))


def probability_threshold(h, c, tail_mean):
    p = np.zeros((len(h), len(TAIL)))
    p[:, 0] = 1. - h
    p[:, 1] = h * (1. - c)
    tail = (tail_mean - 2.) / (tail_mean - 1.)
    p[:, 2:] = (h * c)[:, None] * ((1. - tail) * tail**(TAIL[2:] - 2.))
    return p


def take_prefix(array, lag):
    return np.r_[np.zeros(lag), array[:-lag]]


def trailing(values, observed, width):
    cs = np.r_[0, np.cumsum(values)]
    days = np.r_[0, np.cumsum(observed)]
    i = np.arange(len(values))
    j = np.maximum(i - width, 0)
    return (cs[i] - cs[j]) / np.maximum(days[i] - days[j], 1)


def features(times, energy, mining, observed):
    n = len(mining)
    day = times.astype(int)
    cd_times = times[energy >= 1e4]
    cd = np.bincount(day[energy >= 1e4], minlength=n)
    c = np.r_[0., np.cumsum(cd)]
    i = np.arange(n)
    prior = np.searchsorted(cd_times, i, side='left')
    last = cd_times[np.maximum(prior - 1, 0)]
    gap = np.where(prior > 0, i - last, 30.)
    activity = []
    for low, high in ((0., 1e3), (1e3, 1e4), (1e4, np.inf)):
        daily = np.bincount(day[(energy >= low) & (energy < high)], minlength=n)
        activity.extend(np.log1p(trailing(daily, observed, w)) for w in (2, 7, 21))
    compact = np.column_stack((np.log1p(np.clip(mining, 0, 1e4)), activity[5], activity[7],
                               np.log1p(np.minimum(gap, 30.)), np.log1p(c[i] - c[np.maximum(i - 2, 0)])))
    active = trailing(cd > 0, observed, 9)
    rich = np.column_stack((compact, activity[1], activity[4], activity[8], active,
                            take_prefix(cd, 2), activity[6] - activity[8]))
    return compact, rich, cd


def standardized(a, train):
    median = np.nanmedian(a[train], axis=0)
    median = np.where(np.isfinite(median), median, 0.)
    a = np.where(np.isfinite(a), a, median)
    spread = np.maximum(a[train].std(axis=0), .05)
    return np.column_stack((np.ones(len(a)), np.clip((a - median) / spread, -4., 4.)))


def fit_link(x, y, ridge, link):
    initial = np.zeros(x.shape[1])
    value = np.clip(y.mean(), .001, .999) if link == 'logistic' else max(.001, y.mean())
    initial[0] = logit(value) if link == 'logistic' else np.log(value)

    def objective(beta):
        eta = x @ beta
        if link == 'logistic':
            mean = expit(eta)
            partition = np.logaddexp(0., eta)
        else:
            mean = np.exp(eta)
            partition = mean
        penalty = beta.copy()
        penalty[0] = 0.
        loss = np.mean(partition - y * eta) + .5 * ridge * (penalty @ penalty)
        grad = x.T @ (mean - y) / len(y) + ridge * penalty
        return loss, grad

    fit = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=[(-5., 5.)] * len(initial))
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def delayed_weights(n, available, half_life):
    days = np.arange(n)
    ages = days[:, None] - days[available][None, :]
    return np.where(ages >= 2, np.exp2(-np.maximum(ages, 0.) / half_life), 0.)


def shifted_hazard(anchor, available, truth, usable, weights, pseudo):
    p = np.clip(anchor, .0001, .9999)
    yes = weights @ (usable * truth)
    exposure = weights @ usable.astype(float)
    forecast = weights @ (usable * p[available])
    smoothed_obs = np.clip((yes + .5 * pseudo) / (exposure + pseudo), .0001, .9999)
    smoothed_ref = np.clip((forecast + .5 * pseudo) / (exposure + pseudo), .0001, .9999)
    offset = np.clip(logit(smoothed_obs) - logit(smoothed_ref), -.85, .85)
    return expit(logit(p) + offset)


def old_forecasts(site):
    baseline = pd.read_csv(ARCHIVE / 'results/count_forecasts.csv', dtype={'site': str})
    online = pd.read_csv(ARCHIVE / 'count/online/daily_forecasts.csv', dtype={'site': str}).rename(columns={'window': 'cohort'})
    use = (baseline.site.eq(site) & baseline.cohort.eq('common'))
    common = baseline.loc[use, ['method', 'date', 'n_cd', 'mu']]
    replay = online.loc[online.site.eq(site) & online.cohort.eq('common'), ['method', 'date', 'n_cd', 'mu']]
    return pd.concat([common, replay]).drop_duplicates(['method', 'date']).sort_values(['method', 'date'])


def site_inputs(name, stage):
    site = load_site(name)
    rates, _, _ = load_fit(site)
    stop = (np.flatnonzero(site.split == 'validation')[-1] + 1 if stage == 'freeze' else len(site.dates))
    times = site.times[site.times < stop]
    energy = site.energy_j[:len(times)]
    compact, rich, y = features(times, energy, site.mining[:stop], site.observed[:stop])
    # Recompute a date's predictors after truncating every later event.
    for d in (stop // 2, stop - 3):
        idx = np.searchsorted(times, d, side='left')
        a, b, _ = features(times[:idx], energy[:idx], site.mining[:d + 1], site.observed[:d + 1])
        np.testing.assert_array_equal(a[d], compact[d]); np.testing.assert_array_equal(b[d], rich[d])
    train = site.strict[:stop] & (site.split[:stop] == 'train')
    val = site.strict[:stop] & (site.split[:stop] == 'validation')
    dates = np.array([d.isoformat() for d in site.dates[:stop]])
    windows = {'validation': np.flatnonzero(val)}
    available = val.copy()
    if stage == 'evaluate':
        scored, _, _ = load_windows(site)
        windows['common'] = np.flatnonzero(np.isin(dates, list(scored['common'])))
        np.testing.assert_array_equal(y[windows['common']], [scored['common'][d] for d in dates[windows['common']]])
        available[windows['common']] = True
        if name == '1208':
            windows['zero_stress_57'] = np.flatnonzero(np.isin(dates, list(scored['zero_stress_57'])))
            assert len(windows['zero_stress_57']) == 57 and y[windows['zero_stress_57']].sum() == 0
            available[windows['zero_stress_57']] = True
    return {'site': site, 'rates': rates['selected'][:stop], 'history9': rates['history9'][:stop], 'dates': dates,
            'train': train, 'feature': (compact, rich), 'y': y, 'windows': windows, 'available': available}


def candidates(data, subset=None):
    r = data['rates']
    y = data['y']
    tr = data['train']
    available = data['available']
    select = None if subset is None else set(subset)
    old = probability_poisson(r)
    out = {'route3': old, 'history9': probability_poisson(data['history9'])}
    h0 = -np.expm1(-r)
    c0 = poisson.sf(1, r) / h0
    for d in (.15, .40, .80):
        out[f'route3_nb_{d:g}'] = probability_nb(r, d)
    for half_life in (14., 42., 84.):
        w = delayed_weights(len(y), available, half_life)
        known = y[available]
        for prior in (6., 18.):
            stem = f'{half_life:g}d_{prior:g}'
            mult = np.clip((w @ known + prior) / (w @ r[available] + prior), .5, 2.)
            out[f'delayed_mean_{stem}'] = probability_poisson(r * mult)
            incidence = shifted_hazard(h0, available, known > 0, np.ones(len(known), dtype=bool), w, prior)
            second = shifted_hazard(c0, available, known >= 2, known > 0, w, prior)
            n_tail = w @ (known >= 2).astype(float)
            tail = ((w @ np.where(known >= 2, known, 0)) + prior * 2.30) / (n_tail + prior)
            # The final bins use the shifted geometric continuation after the first two categories.
            out[f'delayed_threshold_{stem}'] = threshold_with_daily_tail(incidence, second, tail)
    yr = y[tr]
    positives = tr & (y >= 1)
    severity = (yr[yr >= 2].sum() + 6 * 2.25) / ((yr >= 2).sum() + 6)
    for name, a in zip(('compact', 'activity'), data['feature'], strict=True):
        x = standardized(a, tr)
        for ridge in (.035, .15, .60):
            stem = f'{name}_{ridge:g}'
            for family in ('poisson', 'threshold'):
                tags = [f'{family}_{stem}_blend{mix:g}' for mix in (.35, .70, 1.)]
                if select is not None and not select.intersection(tags):
                    continue
                if family == 'poisson':
                    mean = np.exp(x @ fit_link(x[tr], yr, ridge, 'poisson'))
                    p = probability_poisson(np.clip(mean * (r[data['windows']['validation']].sum() /
                                                mean[data['windows']['validation']].sum()), .002, 12.))
                else:
                    one = x @ fit_link(x[tr], yr >= 1, ridge, 'logistic')
                    two = x @ fit_link(x[positives], y[positives] >= 2, ridge, 'logistic')
                    v = data['windows']['validation']
                    # Regularized intercept adjustment to recent observed incidence, using the first half only.
                    early = v[:len(v) // 2]
                    pv = np.mean(expit(one[early]))
                    empirical = (np.sum(y[early] > 0) + 10 * pv) / (len(early) + 10)
                    shift = np.clip(logit(empirical) - logit(pv), -2., 2.)
                    p = probability_threshold(expit(one + shift), expit(two), severity)
                for mix, key in zip((.35, .70, 1.), tags, strict=True):
                    out[key] = (1 - mix) * old + mix * p
    if select is not None:
        out = {key: val for key, val in out.items() if key in select}
    for p in out.values():
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-8, rtol=0)
    return out


def threshold_with_daily_tail(h, c, tail_mean):
    p = probability_threshold(h, c, 2.25)
    continuation = (tail_mean - 2.) / (tail_mean - 1.)
    p[:, 2:] = (h * c * (1. - continuation))[:, None] * continuation[:, None]**(TAIL[2:] - 2.)
    return p


def losses(p, y):
    mean = p @ TAIL
    median = np.argmax(p.cumsum(axis=1) >= .5, axis=1)
    i = np.arange(len(y))
    return {'mean': mean, 'nll': -np.log(np.maximum(p[i, y], 1e-300)),
            'mean_poisson_nll': mean - xlogy(y, mean) + gammaln(y + 1.),
            'mae': np.abs(mean - y), 'median_mae': np.abs(median - y),
            'p1': 1. - p[:, 0], 'brier1': (1. - p[:, 0] - (y >= 1))**2,
            'p2': 1. - p[:, :2].sum(axis=1), 'brier2': (1. - p[:, :2].sum(axis=1) - (y >= 2))**2}


def metrics(raw, y):
    yes = y > 0
    return {**{key: float(values.mean()) for key, values in raw.items()},
            'expected_total': float(raw['mean'].sum()), 'actual_total': int(y.sum()),
            'mae_positive': float(raw['mae'][yes].mean()) if yes.any() else None,
            'mae_zero': float(raw['mae'][~yes].mean()) if (~yes).any() else None,
            'n_days': len(y), 'n_positive_days': int(yes.sum())}


def interval(diff, date, use=None):
    day = pd.DatetimeIndex(date)
    keys = {'month': day.strftime('%Y-%m'), 'fourteen_day': (day - day[0]).days // 14}
    usable = np.ones(len(diff), dtype=bool) if use is None else use
    rng = np.random.default_rng(63108)
    data = {'difference': float(diff[usable].mean())}
    for name, k in keys.items():
        _, blocks = np.unique(np.asarray(k)[usable], return_inverse=True)
        n = np.bincount(blocks)
        delta = np.bincount(blocks, weights=diff[usable])
        draw = rng.integers(0, len(n), size=(15000, len(n)))
        data[f'{name}_ci95'] = np.quantile(delta[draw].sum(axis=1) / n[draw].sum(axis=1), [.025, .975]).tolist()
    return data


def main(name, stage):
    out = HERE / name
    out.mkdir(exist_ok=True)
    data = site_inputs(name, stage)
    lock = out / 'validation_lock.json'
    provenance = {'site': name, 'sources': data['site'].source_hashes, 'code': sha(Path(__file__)), 'protocol': sha(PROTOCOL)}
    if stage == 'freeze':
        archived_validation = data['windows']['validation']
        v = archived_validation[len(archived_validation) // 2:]
        y = data['y'][v]
        options = candidates(data)
        table = pd.DataFrame([{'method': key, **metrics(losses(p[v], y), y)} for key, p in options.items()]).set_index('method')
        base = table.loc['route3']
        cols = ['mean_poisson_nll', 'mae', 'mae_positive', 'mae_zero', 'brier1']
        passes = table.drop('route3').loc[(table.drop('route3')[cols] <= base[cols] + 1e-10).all(axis=1)]
        nll = table.nll.idxmin()
        mae = table.mae.idxmin()
        guard = passes.nll.idxmin() if len(passes) else 'route3'
        table.sort_values('nll').to_csv(out / 'validation_scores.csv')
        write(lock, {'provenance': provenance, 'best_nll': nll, 'best_mae': mae, 'guard': guard,
                     'n_candidates': len(table), 'n_guard': len(passes), 'validation_days': len(y), 'validation_events': int(y.sum()),
                     'validation_calibration_days': len(archived_validation) - len(v)})
        print(name, nll, mae, guard, 'guards=', len(passes), flush=True)
        return
    freeze = json.loads(lock.read_text(encoding='utf-8'))
    assert freeze['provenance'] == provenance
    drawn = ['route3', 'history9', freeze['best_nll'], freeze['best_mae'], freeze['guard']]
    models = candidates(data, drawn)
    records, results = [], {}
    methods = old_forecasts(name)
    wanted = {'neural_adaptive', 'route3_adaptive_same_rule', 'H0_thesis', 'H0_validation_scaled', 'original_mlp_count_mix'}
    for window, days in data['windows'].items():
        if window == 'validation':
            continue
        dates = data['dates'][days]
        y = data['y'][days]
        predictions = {key: p[days] for key, p in models.items()}
        if window == 'common':
            ref = methods.loc[methods.method.eq('route3')].set_index('date').loc[dates]
            np.testing.assert_allclose(ref.mu, data['rates'][days], atol=1e-10, rtol=0)
            for key, group in methods.groupby('method'):
                if key in wanted:
                    matches = group.set_index('date').loc[dates]
                    np.testing.assert_array_equal(matches.n_cd, y)
                    predictions[key] = probability_poisson(matches.mu.to_numpy())
        elif name == '1208':
            stress = pd.read_csv(ARCHIVE / 'count/online/daily_forecasts.csv', dtype={'site': str})
            for key, group in stress.loc[stress.window.eq(window) & stress.site.eq(name)].groupby('method'):
                if key in wanted:
                    predictions[key] = probability_poisson(group.set_index('date').loc[dates, 'mu'].to_numpy())
        raw = {key: losses(p, y) for key, p in predictions.items()}
        by_method = {key: metrics(a, y) for key, a in raw.items()}
        paired = {}
        controls = [key for key in ('route3', 'H0_validation_scaled', 'original_mlp_count_mix') if key in raw]
        for key, values in raw.items():
            for ctrl in controls:
                if key == ctrl:
                    continue
                base = raw[ctrl]
                subset = {'mae_positive': y > 0, 'mae_zero': y == 0}
                measure = {k: interval(values[k] - base[k], dates) for k in ('nll', 'mean_poisson_nll', 'mae', 'brier1', 'brier2')}
                for label, valid in subset.items():
                    if valid.any():
                        measure[label] = interval(values['mae'] - base['mae'], dates, valid)
                paired[f'{key}_minus_{ctrl}'] = measure
        for key, value in raw.items():
            records.append(pd.DataFrame({'window': window, 'method': key, 'date': dates, 'observed': y, **value}))
        results[window] = {'metrics': by_method, 'paired': paired}
    pd.concat(records).to_csv(out / 'daily_predictions.csv', index=False)
    write(out / 'evaluation.json', {'selection': freeze, 'results': results})
    print(name, {k: {m: (v['nll'], v['mae'], v['expected_total']) for m, v in x['metrics'].items()} for k, x in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', choices=('6306', '1208'))
    parser.add_argument('stage', choices=('freeze', 'evaluate'))
    parsed = parser.parse_args()
    main(parsed.site, parsed.stage)
