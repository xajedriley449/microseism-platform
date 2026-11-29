"""Reproduce the frozen two-face occurrence experiment from read-only sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import build_features
from neural import probability as neural_probability


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE / 'chazhi_st_event_process'))
from catalog import load_site  # noqa: E402


SITES = ('6306', '1208')
HIGH = ('high_count_1d', 'high_count_3d', 'high_count_9d', 'high_exp_2d', 'high_age_days')
LOW = ('low_count_1d', 'low_count_3d', 'low_count_9d')
ADVANCE = ('advance_d2', 'advance_d2_to_d4', 'advance_d2_to_d8')
SCALARS = (
    'candidate_low_burst_6h',
    'candidate_low_energy_mean_shift',
    'candidate_low_silence_hours',
    'candidate_spatial_count_anomaly',
    'candidate_spatial_energy_anomaly',
    'low_energy_1d',
    'low_energy_max_1d',
)
QUOTA = .30
BOOTSTRAPS = 3000


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def brier(y, probability):
    return float(np.mean(np.square(y - probability)))


def fit_logit(features, columns, train, target):
    matrix = np.column_stack([features[key] for key in columns])
    missing = ~np.isfinite(matrix)
    fill = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                     for col in matrix[train].T])
    if missing[train].any():
        informative_missing = missing[train].any(axis=0) & (~missing[train]).any(axis=0)
        matrix = np.column_stack([np.where(missing, fill, matrix), missing[:, informative_missing]])
    else:
        matrix = np.where(missing, fill, matrix)
    scaler = StandardScaler().fit(matrix[train])
    standard = scaler.transform(matrix)
    model = LogisticRegression(C=.25, max_iter=1000).fit(standard[train], target[train])
    coefficients = {key: float(coef) for key, coef in zip(columns, model.coef_[0])}
    return model.decision_function(standard), coefficients


def prepare_site(name):
    site = load_site(name)
    event_day = np.floor(site.times).astype(int)
    high = (site.energy_j > 10_000.) & ~site.explicit_blast
    events = np.bincount(event_day[high], minlength=len(site.dates))
    target = (events > 0).astype(int)
    train = np.flatnonzero(site.strict & (site.split == 'train'))
    validation = np.flatnonzero(site.strict & (site.split == 'validation'))
    common = np.flatnonzero(site.strict & (site.split == 'evaluation'))
    raw = build_features(site)
    quiet = raw['high_count_3d'] == 0
    expected_quiet = np.r_[0, events[:-1]] + np.r_[0, 0, events[:-2]] + np.r_[0, 0, 0, events[:-3]] == 0
    if not np.array_equal(quiet, expected_quiet):
        raise ValueError(f'High-energy past-only count mismatch for {name}')
    if set(key for key in raw if key.startswith('candidate_')) != set(SCALARS[:-2]):
        raise ValueError(f'Unexpected scalar features for {name}')
    features = {key: np.log1p(raw[key]) for key in (*HIGH, *LOW, *SCALARS[-2:])}
    features.update({key: raw[key] for key in SCALARS[:-2]})
    features.update(dict(zip(ADVANCE, np.log1p(site.mining).T, strict=True)))
    columns = (*HIGH, *LOW, *ADVANCE)
    model_columns = {
        'high_only': HIGH,
        'high_plus_p1': (*HIGH, LOW[0]),
        'activity': columns,
        **{f'add_{scalar}': (*columns, scalar) for scalar in SCALARS},
        'all_scalars': (*columns, *SCALARS),
    }
    model_logits = {}
    coefficients = {}
    for method, fields in model_columns.items():
        model_logits[method], coefficients[method] = fit_logit(features, fields, train, target)
    predictions = {method: expit(value) for method, value in model_logits.items()}
    predictions['constant_train'] = np.full(len(target), target[train].mean())
    future = np.arange(train.max() + 1, len(site.dates))
    predictions['point_set'] = np.full(len(site.dates), np.nan)
    predictions['point_set'][future] = neural_probability(site, train, target, model_logits['activity'], future)
    return {'site': site, 'events': events, 'y': target, 'features': features, 'raw': raw,
            'train': train, 'validation': validation, 'common': common, 'quiet': quiet,
            'predictions': predictions, 'coefficients': coefficients, 'columns': columns}


def lock_models(states, output):
    validation_rows = []
    for name, state in states.items():
        idx = state['validation']
        target = state['y'][idx]
        base = brier(target, state['predictions']['activity'][idx])
        for key, values in state['predictions'].items():
            score = brier(target, values[idx])
            validation_rows.append({'site': name, 'method': key, 'n': len(idx), 'positive': int(target.sum()),
                                    'brier': score, 'gain_vs_activity': base - score})

    ranked = (pd.DataFrame(validation_rows).query("method.str.startswith('add_')", engine='python')
              .groupby('method', as_index=False)['gain_vs_activity'].mean()
              .sort_values(['gain_vs_activity', 'method'], ascending=[False, True]))
    winner = str(ranked.iloc[0]['method'])
    scalar = winner.removeprefix('add_')
    receipts = {}
    for name, state in states.items():
        target, train, quiet = state['y'], state['train'], state['quiet']
        use = train[quiet[train]]
        counts = np.bincount(target[use], minlength=2)
        local_train = use if counts.min() >= 10 else train
        for method, fields in [('quiet_activity', state['columns']),
                               ('quiet_selected', (*state['columns'], scalar))]:
            if np.array_equal(local_train, train):
                parent = 'activity' if method == 'quiet_activity' else winner
                state['predictions'][method] = state['predictions'][parent].copy()
                state['coefficients'][method] = state['coefficients'][parent].copy()
            else:
                logit, coef = fit_logit(state['features'], fields, local_train, target)
                state['predictions'][method] = expit(logit)
                state['coefficients'][method] = coef
        thresholds = {}
        val = state['validation']
        for method, values in state['predictions'].items():
            pool = val[quiet[val]] if method.startswith('quiet_') else val
            if not len(pool):
                pool = val
            thresholds[method] = float(np.quantile(values[pool], 1 - QUOTA, method='higher'))
        receipts[name] = {'train_days': len(train), 'validation_days': len(val),
                          'quiet_train_class_counts': counts.tolist(),
                          'quiet_specialist_uses_quiet_only': len(local_train) != len(train),
                          'thresholds': thresholds, 'coefficients': state['coefficients'],
                          'source_sha256': state['site'].source_hashes}
        state['thresholds'] = thresholds
    pd.DataFrame(validation_rows).to_csv(output / 'validation_scores.csv', index=False)
    write_json(output / 'selection_lock.json', {'selected_single': winner, 'scalar': scalar,
               'validation_ranking': ranked.to_dict('records'), 'sites': receipts,
               'code_sha256': {path: sha256(ROOT / path) for path in ('run.py', 'features.py', 'neural.py', '实验协议.md')}})
    return winner


def add_archives(state):
    name = state['site'].name
    count_folder = WORKSPACE / 'chazhi_st_etas_challenge'
    poisson = pd.read_csv(count_folder / 'results' / 'count_forecasts.csv', dtype={'site': str})
    etas = pd.read_csv(count_folder / 'count' / 'native_distribution_calibrated.csv', dtype={'site': str})
    names = {'route3': 'archive_route3', 'HM_D2' if name == '6306' else 'H0_thesis': 'archive_thesis'}
    pieces = [poisson.loc[(poisson['site'] == name) & poisson['method'].isin(names)]
              .replace({'method': names}).rename(columns={'p_ge1_poisson': 'probability', 'cohort': 'window'}),
              etas.loc[(etas['site'] == name) & (etas['method'] == 'etas_selected')]
              .replace({'method': {'etas_selected': 'archive_etas'}}).rename(columns={'p_ge1': 'probability'})]
    records = pd.concat([piece[['date', 'method', 'window', 'n_cd', 'probability']] for piece in pieces])
    dates = {day.isoformat(): i for i, day in enumerate(state['site'].dates)}
    for method, values in records.groupby('method'):
        output = np.full(len(dates), np.nan)
        for row in values.itertuples(index=False):
            i = dates[row.date]
            if row.n_cd != state['events'][i]:
                raise ValueError(f'Archive count mismatch for {name} / {method} / {row.date}')
            if np.isfinite(output[i]) and not np.isclose(output[i], row.probability, atol=1e-9, rtol=0):
                if method != 'archive_etas':
                    raise ValueError(f'Inconsistent duplicate archive for {name} / {method} / {row.date}')
                # Per-window Monte Carlo estimations may differ. Keep the matching window below.
            output[i] = row.probability
        state['predictions'][method] = output
    state['archive'] = records


def archived_window(state, scope, method, idx):
    keys = {'common': 'common', 'quiet_common': 'common', 'report_assisted': 'report_assisted',
            'quiet_report_assisted': 'report_assisted', 'zero_stress_57': 'zero_stress_57'}
    values = state['archive']
    series = values.loc[(values['method'] == method) & (values['window'] == keys[scope])]
    by_date = dict(zip(series['date'], series['probability'], strict=True))
    return np.array([by_date.get(state['site'].dates[i].isoformat(), np.nan) for i in idx])


def cohorts(state):
    site, common, quiet = state['site'], state['common'], state['quiet']
    path = WORKSPACE / 'chazhi_st_event_process' / 'results' / 'v5_end_to_end' / site.name / 'window_audit.csv'
    ledger = pd.read_csv(path, keep_default_na=False)
    expected = ledger.loc[ledger['scoring_windows'].str.split('|').apply(lambda x: 'common' in x), 'day_index']
    if not np.array_equal(common, expected.to_numpy()):
        raise ValueError(f'The compared common cohort changed for {site.name}')
    scopes = {'common': common, 'quiet_common': common[quiet[common]]}
    name = 'report_assisted' if site.name == '6306' else 'zero_stress_57'
    extra = ledger.loc[ledger['scoring_windows'].str.split('|').apply(lambda x: name in x)
                       & (ledger['known_cd_for_scoring'] != '')]
    idx = extra['day_index'].to_numpy()
    if not np.array_equal(state['events'][idx], extra['known_cd_for_scoring'].astype(int)):
        raise ValueError(f'Extra cohort count differs from the archive for {site.name}')
    scopes[name] = idx
    if name == 'report_assisted':
        scopes['quiet_report_assisted'] = idx[quiet[idx]]
    return scopes


def budget(y, score):
    k = math.ceil(QUOTA * len(score))
    boundary = np.partition(score, -k)[-k]
    above, tied = score > boundary, score == boundary
    true_hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return float(true_hits), k


def scores(y, p, threshold):
    result = {'days': len(y), 'positive_days': int(y.sum()), 'observed_fraction': float(y.mean()),
              'mean_probability': float(p.mean()), 'brier': brier(y, p)}
    p_clip = np.clip(p, 1e-12, 1 - 1e-12)
    result['logloss'] = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log1p(-p_clip)))
    if 0 < y.sum() < len(y):
        hits, k = budget(y, p)
        result.update(ap=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                      budget_days=k, budget_hits=hits, budget_recall=hits / y.sum(), budget_precision=hits / k)
    if threshold is not None:
        alerted = p >= threshold
        result.update(frozen_threshold=threshold, frozen_alarm_days=int(alerted.sum()),
                      frozen_alarm_fraction=float(alerted.mean()), frozen_tp=int(y[alerted].sum()),
                      frozen_fp=int((1 - y[alerted]).sum()), frozen_fn=int(y[~alerted].sum()))
    return result


def intervals(y, candidate, reference, groups, confidence, seed):
    chunks = [np.flatnonzero(groups == value) for value in np.unique(groups)]
    if len(chunks) < 4:
        return {'n_blocks': len(chunks)}
    draws = np.random.default_rng(seed).integers(0, len(chunks), (BOOTSTRAPS, len(chunks)))
    brier_difference = np.square(y - reference) - np.square(y - candidate)
    boot_brier, boot_recall = [], []
    for draw in draws:
        j = np.concatenate([chunks[i] for i in draw])
        boot_brier.append(brier_difference[j].mean())
        if y[j].sum() > 0:
            boot_recall.append((budget(y[j], candidate[j])[0] - budget(y[j], reference[j])[0]) / y[j].sum())
    q = [(1 - confidence) / 2, (1 + confidence) / 2]
    blo, bhi = np.quantile(boot_brier, q)
    output = {'n_blocks': len(chunks), 'brier_low': blo, 'brier_high': bhi}
    if boot_recall:
        rlo, rhi = np.quantile(boot_recall, q)
        output.update(recall_low=rlo, recall_high=rhi, valid_recall_draws=len(boot_recall))
    return output


def evaluate(states, winner, output):
    rows, pairs, forecasts = [], [], []
    for name, state in states.items():
        add_archives(state)
        site = state['site']
        for scope, idx in cohorts(state).items():
            y = state['y'][idx]
            probabilities = {}
            for method, values in state['predictions'].items():
                if method.startswith('quiet_') and not scope.startswith('quiet_'):
                    continue
                p = archived_window(state, scope, method, idx) if method.startswith('archive_') else values[idx]
                if not np.isfinite(p).all():
                    if not method.startswith('archive_'):
                        raise ValueError(f'Missing prediction for {name} / {scope} / {method}')
                    continue
                threshold = state['thresholds'].get(method)
                probabilities[method] = p
                key = {'site': name, 'scope': scope, 'method': method}
                rows.append({**key, **scores(y, p, threshold)})
                forecasts.extend({**key, 'date': site.dates[i].isoformat(), 'label': int(yi), 'probability': pi,
                                  'frozen_alarm': '' if threshold is None else int(pi >= threshold)}
                                 for i, yi, pi in zip(idx, y, p, strict=True))

            comparisons = [(winner, 'activity', .95), ('high_plus_p1', 'high_only', .95),
                           ('all_scalars', 'activity', .975), ('point_set', 'activity', .975)]
            if scope.startswith('quiet_'):
                comparisons.append(('quiet_selected', 'quiet_activity', .95))
            for candidate_name, reference_name, confidence in comparisons:
                candidate, reference = probabilities[candidate_name], probabilities[reference_name]
                positive = int(y.sum())
                delta_recall = (budget(y, candidate)[0] - budget(y, reference)[0]) / positive if positive else None
                base = {'site': name, 'scope': scope, 'candidate': candidate_name, 'reference': reference_name,
                        'confidence': confidence, 'days': len(y), 'positive_days': positive,
                        'delta_brier_gain': brier(y, reference) - brier(y, candidate),
                        'delta_budget_recall': delta_recall}
                for scheme, groups in [('14d', idx // 14),
                                       ('month', np.array([site.dates[i].strftime('%Y-%m') for i in idx]))]:
                    pairs.append({**base, 'block': scheme,
                                  **intervals(y, candidate, reference, groups, confidence, 20261125)})
    pd.DataFrame(rows).to_csv(output / 'scores.csv', index=False)
    pd.DataFrame(pairs).to_csv(output / 'paired_intervals.csv', index=False)
    pd.DataFrame(forecasts).to_csv(output / 'daily_forecasts.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    states = {name: prepare_site(name) for name in SITES}
    winner = lock_models(states, args.output)
    evaluate(states, winner, args.output)
    print(f'Completed {winner} selection, both workfaces, and coverage checks in {args.output}')


if __name__ == '__main__':
    main()
