"""Check frozen event/day pairing and summarize the predeclared history encoders."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from event_data import file_sha256, load_mine, read_csv


RUNS = Path(__file__).resolve().parent / 'runs'
MINES = ('1208', '6306')
SPLITS = ('validation', 'evaluation')
MODELS = ('KDE', 'constant_mix', 'statistics', 'point_set', 'causal_graph', 'sparse_4d')
NEURAL = ('point_set', 'causal_graph', 'sparse_4d')
SEEDS = (42, 43, 44)
PAIRS = (('causal_graph', 'point_set'), ('causal_graph', 'KDE'), ('point_set', 'KDE'),
         ('causal_graph', 'statistics'), ('point_set', 'statistics'),
         ('causal_graph', 'constant_mix'), ('point_set', 'constant_mix'),
         ('point_set', 'sparse_4d'), ('causal_graph', 'sparse_4d'), ('sparse_4d', 'KDE'),
         ('statistics', 'KDE'))
BOOTSTRAP_DRAW_COUNT = 2000
BOOTSTRAP_SEED = 20261121
FILES = ('event_scores.csv', 'day_forecasts.csv', 'seed_scores.csv')


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No records for {path.name}')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_close(value, expected, label, *, absolute=1e-10):
    if not math.isclose(value, expected, abs_tol=absolute, rel_tol=1e-12):
        raise ValueError(f'Mismatch in {label}: {value}, expected {expected}')


def expected_rows(days, edges):
    events = {}
    for day in days:
        for event_id, source_row, energy, coords in zip(day.target_ids, day.target_source_rows, day.target_energy_j,
                                                         day.target_xyz, strict=True):
            key = day.day, event_id
            cells = tuple(min(np.searchsorted(axis, point, side='right') - 1, len(axis) - 2)
                          for axis, point in zip(edges, coords, strict=True))
            if key in events:
                raise ValueError(f'Repeated predeclared target event key {key}')
            events[key] = source_row, energy, cells
    return events


def read_verified(mine, split, data):
    output = RUNS / mine / split
    days = {day.day: day for day in data.splits[split]}
    event_keys = expected_rows(days.values(), data.edges_xyz)
    expected_count = {day: len(item.target_ids) for day, item in days.items()}
    fit_days = data.splits['train']
    train_mean = sum(len(day.target_ids) for day in fit_days) / len(fit_days)
    events = defaultdict(dict)
    scored_by_day = defaultdict(list)
    for row in read_csv(output / FILES[0]):
        key, method = (row['date'], row['event_id']), row['method']
        if key not in event_keys or method not in MODELS or key in events[method]:
            raise ValueError(f'Unexpected or duplicate scored event: {mine} {split} {key} {method}')
        source_row, energy, cells = event_keys[key]
        if (int(row['source_row']) != source_row or float(row['energy_j']) != energy
                or tuple(int(row[axis]) for axis in ('ix', 'iy', 'iz')) != cells):
            raise ValueError(f'Event identity or physical cell differs for {key}')
        nll, hit5, hit10 = float(row['nll']), int(row['hit5']), int(row['hit10'])
        if not math.isfinite(nll) or not 0 <= hit5 <= hit10 <= 1:
            raise ValueError(f'Nonfinite score or nonnested physical-hit budget: {key} {method}')
        events[method][key] = (nll, hit5, hit10)
        scored_by_day[method, key[0]].append(nll)
    if set(events) != set(MODELS) or any(rows.keys() != event_keys.keys() for rows in events.values()):
        raise ValueError(f'Forecast methods do not score the complete frozen paired event cohort: {mine} {split}')

    days_scored = defaultdict(dict)
    for row in read_csv(output / FILES[1]):
        key, method = row['date'], row['method']
        if key not in days or method not in MODELS or key in days_scored[method]:
            raise ValueError(f'Unexpected or duplicate forecast day: {mine} {split} {key} {method}')
        day = days[key]
        count = int(row['target_CD'])
        history = int(row['history_events'])
        history_cd = int(row['history_CD'])
        if (count != expected_count[key] or history != len(day.history_ids) or history_cd != int((day.history_band >= 2).sum())
                or row['target_coverage'] != day.target_coverage or count != len(scored_by_day[method, key])):
            raise ValueError(f'Forecast-day scope/history mismatch at {key} {method}')
        mu = (history_cd + 3 * train_mean) / 12
        require_close(float(row['expectation_CD']), mu, f'shared count {key} {method}')
        spatial = sum(scored_by_day[method, key])
        require_close(float(row['spatial_nll_sum']), spatial, f'daily spatial sum {key} {method}')
        if mine == '1208':
            if day.target_coverage not in {'catalog_has_records', 'report_confirmed_zero'}:
                raise ValueError(f'Unknown SOS target status at {key}')
            poisson = mu - count * math.log(mu) + math.lgamma(count + 1)
            require_close(float(row['count_poisson_nll']), poisson, f'SOS count NLL {key} {method}')
            require_close(float(row['joint_count_location_nll']), poisson + spatial, f'SOS joint NLL {key} {method}')
        elif row['count_poisson_nll'] or row['joint_count_location_nll']:
            raise ValueError(f'6306 counts must not be scored as calibrated ground truth: {key}')
        days_scored[method][key] = row
    if set(days_scored) != set(MODELS) or any(rows.keys() != days.keys() for rows in days_scored.values()):
        raise ValueError(f'Incomplete or nonmatching forecast-day cohort: {mine} {split}')

    seeds = defaultdict(dict)
    for row in read_csv(output / FILES[2]):
        key = (row['date'], row['event_id'])
        model_seed = row['method'], int(row['seed'])
        value = float(row['nll'])
        if (model_seed[0] not in NEURAL or model_seed[1] not in SEEDS or key not in event_keys
                or key in seeds[model_seed] or not math.isfinite(value)):
            raise ValueError(f'Unexpected or duplicate seed score: {mine} {split} {key} {model_seed}')
        seeds[model_seed][key] = value
    if (set(seeds) != {(model, seed) for model in NEURAL for seed in SEEDS}
            or any(rows.keys() != event_keys.keys() for rows in seeds.values())):
        raise ValueError(f'Seed scores do not cover the paired cohort: {mine} {split}')
    ensemble_error = 0.0
    for method in NEURAL:
        for key in event_keys:
            scores = np.array([seeds[method, seed][key] for seed in SEEDS])
            recovered = float(math.log(len(SEEDS)) - np.logaddexp.reduce(-scores))
            nll = events[method][key][0]
            require_close(nll, recovered, f'probability-space seed ensemble {key} {method}')
            ensemble_error = max(ensemble_error, abs(nll - recovered))

    return events, days_scored, seeds, sorted(event_keys), sorted(days), {
        'events_per_model': len(event_keys), 'days_per_model': len(days), 'seeds_per_encoder': len(SEEDS),
        'max_probability_space_ensemble_nll_error': ensemble_error,
        'input_sha256': {str(output / filename): file_sha256(output / filename) for filename in FILES},
    }


def fixed_calendar_months(data, split):
    first, last = data.audit['date_limits'][split]
    start = np.datetime64(first[:7], 'M')
    stop = np.datetime64(last[:7], 'M') + np.timedelta64(1, 'M')
    return np.arange(start, stop, dtype='datetime64[M]').astype(str)


def month_blocks(labels, values, months):
    index = np.searchsorted(months, labels)
    if not np.array_equal(months[index], labels):
        raise ValueError('Paired records fall outside fixed calendar months')
    sums = np.bincount(index, weights=values, minlength=len(months))
    counts = np.bincount(index, minlength=len(months))
    return sums, counts


def block_interval(sums, counts, draws):
    denominator = counts[draws].sum(axis=1)
    valid = denominator > 0
    scores = sums[draws].sum(axis=1)[valid] / denominator[valid]
    lo, hi = np.quantile(scores, (0.025, 0.975))
    return {'mean_delta': float(sums.sum() / counts.sum()), 'ci95_low': float(lo), 'ci95_high': float(hi),
            'n_records': int(counts.sum()), 'n_calendar_month_blocks': len(counts),
            'n_nonempty_month_blocks': int(np.count_nonzero(counts)), 'usable_draws': int(valid.sum())}


def method_summary(mine, split, events, days):
    records = []
    for method in MODELS:
        event_metrics = np.array(list(events[method].values()))
        forecast_days = days[method]
        nll, hit5, hit10 = event_metrics.mean(axis=0)
        records.append(dict(mine=mine, split=split, method=method, n_events=len(event_metrics),
                            n_days=len(forecast_days), n_positive_days=len({date for date, _ in events[method]}),
                            mean_density_nll=float(nll), hit5_count=int(event_metrics[:, 1].sum()),
                            hit10_count=int(event_metrics[:, 2].sum()), hit5_fraction=float(hit5),
                            hit10_fraction=float(hit10),
                            mean_count_poisson_nll=(float(np.mean([float(row['count_poisson_nll']) for row in forecast_days.values()]))
                                                    if mine == '1208' else ''),
                            mean_joint_count_location_nll=(float(np.mean([float(row['joint_count_location_nll']) for row in forecast_days.values()]))
                                                           if mine == '1208' else '')))
    return records


def paired_results(mine, split, event_keys, day_keys, events, days, seeds, months, draws):
    paired_rows, monthly_rows, leave_out_rows, seed_rows = [], [], [], []
    event_months = np.array([key[0][:7] for key in event_keys])
    day_months = np.array([day[:7] for day in day_keys])
    for candidate, reference in PAIRS:
        paired = np.array([events[candidate][key] for key in event_keys]) - np.array([events[reference][key] for key in event_keys])
        comparisons = [(metric, values, event_months) for metric, values in zip(('density_nll', 'hit5', 'hit10'), paired.T, strict=True)]
        if mine == '1208':
            differences = [float(days[candidate][day]['joint_count_location_nll']) -
                           float(days[reference][day]['joint_count_location_nll']) for day in day_keys]
            comparisons.append(('joint_count_location_nll', differences, day_months))
        for metric, values, labels in comparisons:
            sums, counts = month_blocks(labels, values, months)
            prefix = dict(mine=mine, split=split, candidate=candidate, reference=reference, metric=metric,
                          unit='forecast_day' if metric == 'joint_count_location_nll' else 'event')
            paired_rows.append(dict(prefix, **block_interval(sums, counts, draws)))
            for month, total, n in zip(months, sums, counts, strict=True):
                average = float(total / n) if n else ''
                monthly_rows.append(dict(prefix, month=month, n_records=int(n), mean_delta=average,
                                         delta_sign=int(np.sign(average)) if n else ''))
            if (candidate, reference, metric) == ('causal_graph', 'point_set', 'density_nll') and split == 'evaluation':
                total, n_total = sums.sum(), counts.sum()
                for month, amount, n in zip(months, sums, counts, strict=True):
                    rest = int(n_total - n)
                    leave_out_rows.append(dict(prefix, omitted_month=month, omitted_events=int(n), remaining_events=rest,
                                               mean_delta=float((total - amount) / rest) if rest else ''))
    for candidate, reference in (('causal_graph', 'point_set'), ('point_set', 'sparse_4d')):
        for seed in SEEDS:
            values = [seeds[candidate, seed][key] - seeds[reference, seed][key] for key in event_keys]
            sums, counts = month_blocks(event_months, values, months)
            seed_rows.append(dict(mine=mine, split=split, candidate=candidate, reference=reference, seed=seed,
                                  metric='density_nll', **block_interval(sums, counts, draws)))
    return paired_rows, monthly_rows, leave_out_rows, seed_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mine', action='append', choices=MINES, help='Summarize only this mine; may repeat')
    parser.add_argument('--split', action='append', choices=SPLITS, help='Summarize only this split; may repeat')
    args = parser.parse_args()
    mines = tuple(dict.fromkeys(args.mine or MINES))
    splits = tuple(dict.fromkeys(args.split or SPLITS))
    output = RUNS / ('summary' if mines == MINES and splits == SPLITS else 'summary_partial')
    results, audit = defaultdict(list), {}
    for mine in mines:
        data = load_mine(mine)
        audit[mine] = {}
        for split in splits:
            events, days, seeds, event_keys, day_keys, checks = read_verified(mine, split, data)
            months = fixed_calendar_months(data, split)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            draws = rng.integers(0, len(months), size=(BOOTSTRAP_DRAW_COUNT, len(months)))
            results['method_metrics'].extend(method_summary(mine, split, events, days))
            paired = paired_results(mine, split, event_keys, day_keys, events, days, seeds, months, draws)
            for name, rows in zip(('paired_month_block_intervals', 'paired_monthly_direction', 'leave_one_month_graph_vs_point',
                                   'same_seed_stability'), paired, strict=True):
                results[name].extend(rows)
            audit[mine][split] = dict(checks, fixed_calendar_months=months.tolist())
            print(f'Verified {mine} {split}: {len(day_keys)} days, {len(event_keys)} events / model')
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        if rows:
            write_csv(output / f'{name}.csv', rows)
    metadata = dict(draws=BOOTSTRAP_DRAW_COUNT, seed=BOOTSTRAP_SEED,
                    interval='paired fixed calendar month bootstrap, pooled by number of events or forecast days',
                    interpretation='Validation with one calendar month has no between-month uncertainty; both evaluation cohorts are historical replay.',
                    verification=audit, script_sha256=file_sha256(Path(__file__)))
    (output / 'summary_audit.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote checked summaries to {output}', flush=True)


if __name__ == '__main__':
    main()
