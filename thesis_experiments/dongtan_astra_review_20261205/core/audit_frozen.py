"""Independent replay of 6306 calendar counts, Gamma states and paired scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT / 'chazhi_6306_new6'
MAIN = PROJECT / 'results/dongtan_engineering_prior_v3'
EXT = PROJECT / 'results/6306_frozen_temporal_extension_v1'
STRICT = PROJECT / 'results/strict_d2_history_100j_v1'
RISK = ROOT / 'dongtan_validation_optimization_20261205/risk/results_exact'
CORE = ROOT / 'dongtan_mainline_review_20261205/core/results'
AXES = ROOT / 'dongtan_multilevel_coupling_20261205/coupling/results_convgru/axes.npz'
VIEWS = ROOT / 'dongtan_mainline_review_20261205/views/axis_pair'
AUDIT = {}
COMPARISONS = []
BLOCK_REPEATS = 20000
COUNT_COLS = ['day', 'count', 'mu', 'model', 'split']


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)


def add_result(dataset, split, metric, target, control, series, start, end):
    """Compare paired observations using elapsed calendar time, keeping zero-event days."""
    a = series.reset_index(drop=True)
    x = a['target'] - a['reference']
    risks = a.assign(total=x, size=1).groupby('day')[['total', 'size']].sum()
    risks = risks.reindex(pd.date_range(start, end), fill_value=0)
    assert risks['size'].sum() == len(a)
    columns = risks.to_numpy()
    rng = np.random.default_rng(6306)
    monthly = risks.groupby(risks.index.to_period('M')).sum().to_numpy()
    sample = monthly[rng.integers(0, len(monthly), size=(BLOCK_REPEATS, len(monthly)))].sum(1)
    def limits(values):
        good = values[:, 1] > 0
        return np.quantile(values[good, 0] / values[good, 1], [0.025, 0.975])
    totals = monthly.sum(0) - monthly
    leave = totals[totals[:, 1] > 0, 0] / totals[totals[:, 1] > 0, 1]
    lo_month, hi_month = limits(sample)
    row = {'dataset': dataset, 'split': split, 'metric': metric, 'target': target, 'reference': control,
           'n_obs': len(a), 'n_obs_days': a['day'].nunique(), 'n_months': len(monthly),
           'baseline': a['reference'].mean(), 'score': a['target'].mean(), 'delta': x.mean(),
           'macro_positive_day_delta': (risks.loc[risks['size'] > 0, 'total'] / risks.loc[risks['size'] > 0, 'size']).mean(),
           'month_ci_lo': lo_month, 'month_ci_hi': hi_month,
           'worst_leave_month_out': leave.max(), 'best_leave_month_out': leave.min()}
    for block in (7, 14, 28):
        n_days = len(columns)
        n_blocks = (n_days + block - 1) // block
        idx = rng.integers(0, n_days, size=(BLOCK_REPEATS, n_blocks))
        idx = ((idx[:, :, None] + np.arange(block)[None, None, :]) % n_days).reshape(BLOCK_REPEATS, -1)[:, :n_days]
        lo, hi = limits(columns[idx].sum(1))
        row[f'block{block}_lo'], row[f'block{block}_hi'] = lo, hi
    COMPARISONS.append(row)


def event_days_and_rates():
    archive = pd.read_csv(PROJECT / 'data/source/events_local.csv')
    extension = pd.read_csv(EXT / 'extension_events_local.csv')
    events = pd.concat([archive, extension], ignore_index=True)
    events['day'] = pd.to_datetime(events['timestamp'].str[:10])
    dates = pd.date_range('2020-02-14', '2024-04-20')
    with np.load(AXES) as axes:
        edges = [axes[f'{coord}_edges'] for coord in 'xyz']
    local = events[['local_x_m', 'local_y_m', 'z_m']].to_numpy()
    low = np.array([edge[0] for edge in edges])
    high = np.array([edge[-1] for edge in edges])
    inside = ((local >= low) & (local < high)).all(axis=1)
    inside_closed = ((local >= low) & (local <= high)).all(axis=1)
    AUDIT['upper_edge_events'] = int(np.count_nonzero(inside_closed ^ inside))
    high_events = events.loc[inside & events['energy_j'].ge(10_000)].copy()
    assert high_events['event_id'].is_unique
    energy_d = high_events.loc[high_events['energy_j'].ge(100_000)]
    counts = high_events.groupby('day').size().reindex(dates, fill_value=0)
    train_mean = counts.iloc[2:].loc[:'2021-12-31'].mean()
    # Lagged shift gives the inclusive sixty days D−61 to D−2.
    prior_sum = counts.shift(2).rolling(60, min_periods=1).sum()
    prior_length = counts.shift(2).rolling(60, min_periods=1).count()
    recent = (prior_sum + 7 * train_mean) / (prior_length + 7)
    legacy_main = pd.read_csv(MAIN / 'temporal_forecasts.csv', parse_dates=['day', 'asof_day'])
    legacy_main = legacy_main.query('threshold_j == 10000 and model in ["constant_rate", "recent_rate"]').rename(columns={'n_obs': 'count'})
    legacy_ext = pd.read_csv(EXT / 'daily_forecasts.csv', parse_dates=['day', 'asof_day'])
    legacy_ext = legacy_ext.query('threshold_j == 10000 and model in ["cd_training_constant", "cd_recent_rate"]').rename(columns={'observed': 'count'}).assign(split='extension')
    legacy_ext['model'] = legacy_ext['model'].replace({'cd_recent_rate': 'recent_rate', 'cd_training_constant':'constant_rate'})
    combined = pd.concat([legacy_main, legacy_ext], ignore_index=True)
    assert (combined['asof_day'].eq(combined['day'] - pd.Timedelta(days=2))).all()
    assert_close(combined['count'], counts.reindex(combined['day']))
    fixed = combined['model'].eq('constant_rate')
    assert_close(combined.loc[fixed, 'mu'], train_mean)
    assert_close(combined.loc[~fixed, 'mu'], recent.reindex(combined.loc[~fixed, 'day']))
    assert_close(combined['p_any'], -np.expm1(-combined['mu']))
    AUDIT['calendar_count_pairs'] = int(len(combined))
    AUDIT['training_average_count'] = float(train_mean)
    AUDIT['counts_from_canonical_events'] = {}
    for split in ('validation', 'evaluation', 'extension'):
        observed = combined.loc[combined['split'].eq(split) & ~fixed].set_index('day')['count']
        AUDIT['counts_from_canonical_events'][split] = {
            'days': len(observed), 'cd_events': int(observed.sum()), 'cd_event_days': int(observed.gt(0).sum()),
            'd_events': int(energy_d['day'].isin(observed.index).sum())}
    return combined, counts, recent, high_events


def count_scores(combined):
    rows = combined.loc[combined['split'].ne('validation'), COUNT_COLS].copy()
    observed = rows['count'] > 0
    p = -np.expm1(-rows['mu'])
    rows['poisson_nll'] = rows['mu'] - rows['count'] * np.log(rows['mu']) + gammaln(rows['count'] + 1)
    rows['brier'] = (p - observed) ** 2
    rows['occurrence_logloss'] = np.where(observed, -np.log(p), -np.log1p(-p))
    for split, part in rows.groupby('split'):
        rate = part.pivot(index='day', columns='model')
        for metric in ('poisson_nll', 'brier', 'occurrence_logloss'):
            part_scores = rate[metric].rename(columns={'recent_rate': 'target', 'constant_rate': 'reference'}).reset_index()
            add_result('count', split, metric, 'recent_rate', 'constant_rate', part_scores, rate.index.min(), rate.index.max())
    stronger = pd.read_csv(MAIN / 'temporal_forecasts.csv', parse_dates=['day']).query(
        'threshold_j == 10000 and split == "evaluation" and model in ["recent_rate","history_above_only","combined_above_only"]')
    stronger['poisson_nll'] = stronger['mu'] - stronger['n_obs']*np.log(stronger['mu']) + gammaln(stronger['n_obs']+1)
    rate_models = stronger.pivot(index='day', columns='model', values='poisson_nll')
    for control in ['history_above_only','combined_above_only']:
        scores = rate_models[['recent_rate',control]].rename(columns={'recent_rate':'target',control:'reference'}).reset_index()
        add_result('count_candidate', 'evaluation', 'poisson_nll', 'recent_rate', control, scores,
                   rate_models.index.min(), rate_models.index.max())
    return rows


def uncertainty_by_event(high_events):
    base = pd.concat([pd.read_csv(STRICT / 'event_scores.csv').query('split == "evaluation"'),
                      pd.read_csv(STRICT / 'extension_93days/event_scores.csv').assign(split='extension')], ignore_index=True)
    field = pd.read_csv(CORE / 'event_scores.csv')
    core = field.loc[field['arm'].isin(['front_only/rate_legacy', 'front_only/base', 'full/rate_legacy', 'full/vertical_only'])]
    base = base.rename(columns={'date':'day','xyz_density_nll':'xyz_nll','hit_1pct':'hit1','hit_5pct':'hit5','model':'method'})
    field_combined = pd.concat([base, core.rename(columns={'arm':'method'})], ignore_index=True)
    field_combined['day'] = pd.to_datetime(field_combined['day'])
    metrics = ['xyz_nll', 'hit1', 'hit5']
    assert not field_combined.duplicated(['split', 'method', 'event_id']).any()
    field_combined[['hit1','hit5']] = field_combined[['hit1','hit5']].astype(int)
    scopes = {'evaluation': ('2023-01-01','2024-01-18'), 'extension': ('2024-01-19','2024-04-20')}
    for split, span in scopes.items():
        data = field_combined.loc[field_combined['split'].eq(split)]
        declared = set(high_events.loc[high_events['day'].between(*span), 'event_id'])
        assert data.groupby('method')['event_id'].apply(set).map(lambda keys: keys == declared).all()
        contrasts = [('front_only/rate_legacy','KDE'), ('front_only/rate_legacy','xy_yz'),
                     ('front_only/rate_legacy','full/rate_legacy'), ('front_only/rate_legacy','front_only/base'),
                     ('full/vertical_only','three_view'), ('three_view','KDE')]
        for group, d in [('CD', data), ('D', data[data['band'].eq(3)])]:
            if len(set(d['day'].dt.to_period('M'))) < 2:
                continue
            pivot = d.pivot(index=['day','event_id'], columns='method', values=metrics)
            for target, control in contrasts:
                for metric in metrics:
                    series = pivot[metric][[target, control]].rename(columns={target:'target',control:'reference'}).reset_index()
                    add_result('XYZ_'+group, split, metric, target, control, series, *span)
    return field_combined


def gamma_replay(counts, recent, high_events, field):
    source = pd.read_csv(PROJECT / 'data/reference/production_daily.csv', parse_dates=['source_day']).set_index('source_day')
    metadata = pd.read_csv(RISK / 'daily_covariates.csv', parse_dates=['day']).set_index('day')
    audits = pd.read_csv(RISK / 'daily_update_audit.csv', parse_dates=['day','state_max','known_max']).set_index('day')
    states = {}
    for day in metadata.index:
        previous = day - pd.Timedelta(days=2)
        if previous not in source.index or source.loc[previous, 'advance_valid'] != 1:
            states[day] = 'unknown'
            continue
        row = source.loc[previous]
        if row['opinion_valid'] == 1 and row['production_opinion'] == '停止生产':
            states[day] = 'reported_stop'
        else:
            states[day] = 'zero_other' if row['advance_m'] == 0 else 'advancing'
    window_series = counts.shift(2).rolling(59).sum().reindex(metadata.index)
    assert_close(window_series, metadata['recent_cd'])
    np.testing.assert_array_equal(pd.Series(states), metadata['operation'])
    assert_close(counts.reindex(metadata.index), metadata['count'])
    assert_close(recent.reindex(metadata.index), metadata['mu'])
    reconstructed = []
    for day, state in states.items():
        cutoff = day - pd.Timedelta(days=2)
        first = day - pd.Timedelta(days=121)
        prior = metadata.loc[first:cutoff]
        actual = counts.reindex(prior.index)
        estim = recent.reindex(prior.index)
        rate_scale = (10 + actual.sum()) / (10 + estim.sum())
        if state == 'unknown':
            active = prior.index[:0]
        else:
            active = prior.index[prior['operation'].eq(state)]
        reconstructed.append({'day':day, 'known_max': prior.index.max(), 'state_max': cutoff,
                              'known_days': len(prior), 'alpha_count':10+actual.sum(), 'beta_count':10+estim.sum(),
                              'alpha_operations':5*rate_scale+actual.reindex(active).sum(),
                              'beta_operations':5+estim.reindex(active).sum()})
    reconstructed = pd.DataFrame(reconstructed).set_index('day')
    assert_close(reconstructed.select_dtypes('number'), audits[reconstructed.select_dtypes('number').columns])
    np.testing.assert_array_equal(reconstructed['state_max'], audits['state_max'])
    np.testing.assert_array_equal(reconstructed['known_max'].fillna(pd.Timestamp('1900-01-01')),
                                  audits['known_max'].fillna(pd.Timestamp('1900-01-01')))
    AUDIT['online_gamma_state_days'] = len(reconstructed)
    AUDIT['metadata_minimum_same_state_label_day'] = str(metadata.index.min().date())
    zones = pd.read_csv(RISK / 'regional_forecasts.csv', parse_dates=['day'])
    key = ['split','day','region','budget','model']
    raw = zones.loc[zones['calibration'].eq('raw_poisson')].set_index(key).sort_index()
    online = zones.loc[zones['calibration'].eq('online_gamma_operations')].set_index(key).sort_index()
    assert raw.index.equals(online.index)
    assert (raw['observed'] == online['observed']).all()
    assert (raw['captured_events'] == online['captured_events']).all()
    observed = online['captured_events'].gt(0)
    np.testing.assert_array_equal(observed, online['observed'])
    intensity = raw['count_mean'] * raw['conditional_mass']
    dates = intensity.index.get_level_values('day')
    p0 = -np.expm1(-intensity)
    p1 = -np.expm1(-reconstructed['alpha_operations'].reindex(dates).to_numpy() *
                   np.log1p(intensity/reconstructed['beta_operations'].reindex(dates).to_numpy()))
    pooled = zones.loc[zones['calibration'].eq('online_gamma_count')].set_index(key).sort_index()
    p_pooled = -np.expm1(-reconstructed['alpha_count'].reindex(dates).to_numpy() *
                         np.log1p(intensity/reconstructed['beta_count'].reindex(dates).to_numpy()))
    assert_close(p0, raw['risk'])
    assert_close(p1, online['risk'])
    assert_close(p_pooled, pooled['risk'])
    for item, probabilities in [(raw,p0),(online,p1)]:
        assert_close((probabilities-observed) ** 2, item['brier'])
        assert_close(-np.where(observed, np.log(probabilities), np.log1p(-probabilities)), item['log_loss'])
    AUDIT['risk_probabilities_reproduced_per_method'] = len(online)
    for target in (raw, online):
        spread = target['risk'].unstack('budget')
        assert spread[1].le(spread[5]).all()
        daily = target.reset_index().groupby(['split','day','region','budget'])
        assert daily['captured_events'].nunique().eq(1).all()
        assert daily['observed'].nunique().eq(1).all()
    spatial = field.loc[field['method'].eq('full/rate_legacy')]
    for (split, budget), daily in online.reset_index().query('region == "corrected" and model == "corrected" and split != "2022_H2_internal"').groupby(['split','budget']):
        actual = spatial.loc[spatial['split'].eq(split)].groupby('day')[f'hit{budget}'].sum()
        assert_close(actual.reindex(daily['day'], fill_value=0), daily['captured_events'])
        days = daily['day']
        competitors = [('raw_poisson',raw),('online_gamma_count',pooled)]
        for label, result in competitors:
            archive = result.reset_index().query('region == "corrected" and model == "corrected"')
            archive = archive.loc[archive['split'].eq(split) & archive['budget'].eq(budget)].set_index('day')
            for metric in ('brier','log_loss'):
                scores = pd.DataFrame({'day':days.to_numpy(),'target':daily[metric].to_numpy(),
                                       'reference':archive[metric].reindex(days).to_numpy()})
                add_result(f'fixed_region_{budget}pct',split,metric,'online_gamma_operations',label,scores,days.min(),days.max())
    return reconstructed


if __name__ == '__main__':
    daily, counts, mean, high_events = event_days_and_rates()
    temporal_rows = count_scores(daily)
    fields = uncertainty_by_event(high_events)
    state = gamma_replay(counts, mean, high_events, fields)
    summary = pd.DataFrame(COMPARISONS)
    summary.to_csv(HERE / 'paired_reassessment.csv', index=False)
    state.to_csv(HERE / 'gamma_replay.csv')
    temporal_rows.to_csv(HERE / 'count_replay.csv', index=False)
    AUDIT['local_key_inputs_sha256'] = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in [AXES, STRICT/'event_scores.csv', CORE/'event_scores.csv',
                                                    MAIN/'temporal_forecasts.csv', EXT/'daily_forecasts.csv',
                                                    RISK/'regional_forecasts.csv', RISK/'daily_update_audit.csv']}
    (HERE / 'audit_manifest.json').write_text(json.dumps(AUDIT, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(AUDIT, indent=2))
