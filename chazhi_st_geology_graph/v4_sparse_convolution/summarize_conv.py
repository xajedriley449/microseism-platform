"""Verify frozen paired outputs and summarize occupied-cell convolution comparisons."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / 'v3_history_points'
RUNS = ROOT / 'runs'
sys.path.insert(1, str(V3))
from event_data import file_sha256, load_mine, read_csv
from summarize_scores import (BOOTSTRAP_DRAW_COUNT, BOOTSTRAP_SEED, MINES, SEEDS, SPLITS,
                              block_interval, expected_rows, fixed_calendar_months, month_blocks,
                              read_verified, require_close, write_csv)


NEW = ('sparse_conv4d', 'masked_self4d', 'cell_mlp4d')
OLD = ('sparse_4d', 'KDE', 'constant_mix')
PRIMARY = ('sparse_conv4d', 'masked_self4d')
PAIRS = (*combinations(NEW, 2), *((method, baseline) for method in NEW for baseline in OLD),
         ('sparse_4d', 'KDE'), ('sparse_4d', 'constant_mix'))
SCORE_FILES = ('event_scores.csv', 'day_forecasts.csv', 'seed_scores.csv')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_freeze(mine, split, event_count, day_count):
    """Verify model and source manifests before opening either score CSV."""
    records, recipes = {}, {}
    for version, run in (('v3', V3 / 'runs' / mine), ('v4', RUNS / mine)):
        selection = run / 'training/selection.json'
        score = run / split / 'score_manifest.json'
        recipe = run / split / 'forecast_recipes.jsonl'
        manifest = read_json(score)
        choice = read_json(selection)
        if (choice['mine'] != mine or manifest['mine'] != mine or manifest['split'] != split
                or not manifest['historical_replay'] or manifest['n_events'] != event_count
                or manifest['n_days'] != day_count or tuple(choice['seeds']) != SEEDS):
            raise ValueError(f'Unexpected frozen model or cohort at {score}')
        hashes = {key: file_sha256(path) for key, path in
                  (('selection_sha256', selection), ('score_manifest_sha256', score), ('recipe_sha256', recipe))}
        for key in ('selection_sha256', 'recipe_sha256'):
            if manifest[key] != hashes[key]:
                raise ValueError(f'Frozen input changed: {score} {key}')
        code_hashes = choice['code_sha256'] if version == 'v3' else choice['v4_code_sha256']
        code_root = V3 if version == 'v3' else ROOT
        for filename, digest in code_hashes.items():
            if file_sha256(code_root / filename) != digest:
                raise ValueError(f'Frozen {version} implementation changed: {filename}')
        for item in choice['checkpoints']:
            if version == 'v3' and item['variant'] != 'sparse_4d':
                continue
            name = item['path'] if version == 'v3' else item['checkpoint']
            path = selection.parent / name
            if file_sha256(path) != item['sha256']:
                raise ValueError(f'Frozen checkpoint changed: {path}')
        with recipe.open(encoding='utf-8') as stream:
            recipes[version] = [json.loads(line) for line in stream]
        records[version] = hashes
    if (manifest['v3_selection_sha256'] != records['v3']['selection_sha256']
            or manifest['v3_score_manifest_sha256'] != records['v3']['score_manifest_sha256']
            or choice['v3_selection_sha256'] != records['v3']['selection_sha256']):
        raise ValueError(f'Current experiment was not frozen against the supplied v3 score files: {mine} {split}')
    recorded = read_json(V3 / 'runs/summary/summary_audit.json')['verification'][mine][split]['input_sha256']
    reference_scores = {Path(path).name: digest for path, digest in recorded.items()}
    if set(reference_scores) != set(SCORE_FILES) or any(
        file_sha256(V3 / 'runs' / mine / split / name) != reference_scores[name] for name in SCORE_FILES
    ):
        raise ValueError(f'Frozen v3 score-file hashes differ from the earlier audit: {mine} {split}')
    fixed_recipe = ('date', 'history_ids', 'expectation_count', 'centers_xyz_m', 'sigma_xyz_m')
    if len(recipes['v3']) != day_count or len(recipes['v4']) != day_count or any(
        earlier[key] != later[key]
        for earlier, later in zip(recipes['v3'], recipes['v4'], strict=True)
        for key in fixed_recipe
    ):
        raise ValueError(f'Common day histories, readout arrays or count means differ: {mine} {split}')
    records['v3']['score_inputs_sha256'] = reference_scores
    return records, choice, manifest


def read_new(output, mine, event_keys, days, frozen_days):
    events, by_day, forecasts, seeds = defaultdict(dict), defaultdict(list), defaultdict(dict), defaultdict(dict)
    for row in read_csv(output / SCORE_FILES[0]):
        key = row['date'], row['event_id']
        method = row['method']
        if key not in event_keys or method not in NEW or key in events[method]:
            raise ValueError(f'Unexpected or repeated event in {output}: {method} {key}')
        source, energy, cell = event_keys[key]
        if (int(row['source_row']) != source or float(row['energy_j']) != energy
                or tuple(int(row[field]) for field in ('ix', 'iy', 'iz')) != cell):
            raise ValueError(f'Frozen source, energy or physical cell changed for {key}')
        nll, hit5, hit10 = float(row['nll']), int(row['hit5']), int(row['hit10'])
        if not math.isfinite(nll) or not 0 <= hit5 <= hit10 <= 1:
            raise ValueError(f'Nonfinite NLL or nonnested hits for {method} {key}')
        events[method][key] = nll, hit5, hit10
        by_day[method, key[0]].append(nll)
    if set(events) != set(NEW) or any(table.keys() != event_keys.keys() for table in events.values()):
        raise ValueError(f'New methods do not score all original paired events at {output}')

    for row in read_csv(output / SCORE_FILES[1]):
        method, day = row['method'], row['date']
        if method not in NEW or day not in days or day in forecasts[method]:
            raise ValueError(f'Unexpected or repeated forecast day: {method} {day}')
        for field in ('history_events', 'history_CD', 'target_CD', 'target_coverage'):
            if row[field] != frozen_days[day][field]:
                raise ValueError(f'Frozen forecast-day scope changed for {field} {method} {day}')
        listed = by_day[method, day]
        if int(row['target_CD']) != len(listed) or int(row['basis_components']) != 10:
            raise ValueError(f'Changed event count or readout: {method} {day}')
        spatial = sum(listed)
        require_close(float(row['spatial_nll_sum']), spatial, f'daily spatial sum {method} {day}')
        require_close(float(row['expectation_CD']), float(frozen_days[day]['expectation_CD']),
                      f'frozen count expectation {method} {day}')
        if mine == '1208':
            poisson = float(frozen_days[day]['count_poisson_nll'])
            require_close(float(row['count_poisson_nll']), poisson, f'frozen count NLL {method} {day}')
            require_close(float(row['joint_count_location_nll']), poisson + spatial,
                          f'paired joint NLL {method} {day}')
        elif row['count_poisson_nll'] or row['joint_count_location_nll']:
            raise ValueError(f'6306 observed counts are uncalibrated at {day}')
        forecasts[method][day] = row
    if set(forecasts) != set(NEW) or any(table.keys() != days.keys() for table in forecasts.values()):
        raise ValueError(f'New methods do not predict all original dates at {output}')

    expected_pairs = {(method, seed) for method in NEW for seed in SEEDS}
    for row in read_csv(output / SCORE_FILES[2]):
        key, pair = (row['date'], row['event_id']), (row['method'], int(row['seed']))
        value = float(row['nll'])
        if pair not in expected_pairs or key not in event_keys or key in seeds[pair] or not math.isfinite(value):
            raise ValueError(f'Unexpected or duplicate seed score {pair} {key} at {output}')
        seeds[pair][key] = value
    if set(seeds) != expected_pairs or any(table.keys() != event_keys.keys() for table in seeds.values()):
        raise ValueError(f'Incomplete paired seed rows at {output}')
    error = 0.0
    for method, table in events.items():
        for key, (nll, _, _) in table.items():
            values = np.array([seeds[method, seed][key] for seed in SEEDS])
            recovered = float(math.log(len(SEEDS)) - np.logaddexp.reduce(-values))
            require_close(nll, recovered, f'probability-space ensemble {method} {key}')
            error = max(error, abs(nll - recovered))
    return events, forecasts, seeds, error


def average_day(mine, days, field):
    return float(np.mean([float(row[field]) for row in days.values()])) if mine == '1208' else ''


def summarize_method(mine, split, method, events, days):
    scores = np.array(list(events.values()))
    avg_nll, avg_hit5, avg_hit10 = scores.mean(axis=0)
    return dict(mine=mine, split=split, method=method, provenance='v4' if method in NEW else 'frozen_v3',
                n_events=len(events), n_days=len(days), n_positive_days=len({day for day, _ in events}),
                mean_density_nll=float(avg_nll), hit5_count=int(scores[:, 1].sum()), hit10_count=int(scores[:, 2].sum()),
                hit5_fraction=float(avg_hit5), hit10_fraction=float(avg_hit10),
                mean_count_poisson_nll=average_day(mine, days, 'count_poisson_nll'),
                mean_joint_count_location_nll=average_day(mine, days, 'joint_count_location_nll'))


def comparisons(results, mine, split, events, forecasts, seeds, event_keys, day_keys, months):
    labels = np.array([day[:7] for day, _ in event_keys])
    day_labels = np.array([day[:7] for day in day_keys])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(months), size=(BOOTSTRAP_DRAW_COUNT, len(months)))
    for method, reference in PAIRS:
        prefix = dict(mine=mine, split=split, candidate=method, reference=reference)
        paired = np.array([events[method][key] for key in event_keys]) - np.array([events[reference][key] for key in event_keys])
        results['paired_event_deltas'].extend(
            dict(prefix, date=day, event_id=event_id, delta_density_nll=float(delta[0]), delta_hit5=int(delta[1]),
                 delta_hit10=int(delta[2])) for (day, event_id), delta in zip(event_keys, paired, strict=True))
        metrics = [(column, values, labels) for column, values in
                   zip(('density_nll', 'hit5', 'hit10'), paired.T, strict=True)]
        if mine == '1208':
            field = 'joint_count_location_nll'
            metrics.append((field, [float(forecasts[method][day][field]) - float(forecasts[reference][day][field])
                                    for day in day_keys], day_labels))
        for metric, values, month_labels in metrics:
            sums, counts = month_blocks(month_labels, values, months)
            header = dict(prefix, metric=metric, unit='event' if metric != 'joint_count_location_nll' else 'forecast_day')
            results['paired_month_block_intervals'].append(dict(header, **block_interval(sums, counts, draws)))
            for month, total, n in zip(months, sums, counts, strict=True):
                mean = float(total / n) if n else ''
                results['paired_monthly_direction'].append(dict(header, month=month, n_records=int(n), mean_delta=mean,
                                                              delta_sign=int(np.sign(mean)) if n else ''))
            if (method, reference) == PRIMARY and metric == 'density_nll' and split == 'evaluation':
                for month, total, n in zip(months, sums, counts, strict=True):
                    rest = int(counts.sum() - n)
                    results['leave_one_month_conv_vs_masked'].append(
                        dict(header, omitted_month=month, omitted_events=int(n), remaining_events=rest,
                             mean_delta=float((sums.sum() - total) / rest) if rest else ''))
        if all((method, seed) in seeds and (reference, seed) in seeds for seed in SEEDS):
            for seed in SEEDS:
                values = [seeds[method, seed][key] - seeds[reference, seed][key] for key in event_keys]
                sums, counts = month_blocks(labels, values, months)
                results['same_seed_stability'].append(dict(prefix, seed=seed, metric='density_nll',
                                                           **block_interval(sums, counts, draws)))


def summarize_split(results, mine, split, data):
    days = {day.day: day for day in data.splits[split]}
    event_keys = expected_rows(days.values(), data.edges_xyz)
    frozen, choice, manifest = verify_freeze(mine, split, len(event_keys), len(days))
    old_events, old_days, old_seeds, event_order, day_order, old_audit = read_verified(mine, split, data)
    output = RUNS / mine / split
    events, forecasts, seeds, error = read_new(output, mine, event_keys, days, old_days['KDE'])
    events.update({method: old_events[method] for method in OLD})
    forecasts.update({method: old_days[method] for method in OLD})
    seeds.update({key: table for key, table in old_seeds.items() if key[0] in OLD})
    for method in (*NEW, *OLD):
        results['method_metrics'].append(summarize_method(mine, split, method, events[method], forecasts[method]))
    months = fixed_calendar_months(data, split)
    comparisons(results, mine, split, events, forecasts, seeds, event_order, day_order, months)
    for method in NEW:
        fit = [item for item in choice['checkpoints'] if item['method'] == method]
        results['runtime_metrics'].append(dict(
            mine=mine, split=split, method=method, cpu_threads=choice['threads'], parameters=choice['counts'][method],
            fit_wall_seconds=sum(item['fit_seconds'] for item in fit),
            fit_process_cpu_seconds=sum(item['fit_process_cpu_seconds'] for item in fit),
            fit_seconds_mean=float(np.mean([item['fit_seconds'] for item in fit])),
            training_preparation_seconds=choice['preparation_seconds'], score_preparation_seconds=manifest['preparation_seconds'],
            inference_all_methods_seconds=manifest['inference_seconds'],
            physical_budget_seconds=manifest['physical_budget_seconds_by_method'][method],
            total_scoring_all_methods_seconds=manifest['total_score_wall_seconds']))
    print(f'Verified {mine} {split}: {len(days)} days, {len(event_keys)} events per method', flush=True)
    return dict(frozen=frozen, calendar_months=months.tolist(), event_count=len(event_keys), forecast_days=len(days),
                v3_cohort_verification=old_audit, max_v4_ensemble_nll_error=error,
                v4_inputs={name: file_sha256(output / name) for name in SCORE_FILES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mine', action='append', choices=MINES)
    parser.add_argument('--split', action='append', choices=SPLITS)
    args = parser.parse_args()
    mines = tuple(dict.fromkeys(args.mine or MINES))
    splits = tuple(dict.fromkeys(args.split or SPLITS))
    results, audit = defaultdict(list), {}
    for mine in mines:
        data = load_mine(mine)
        audit[mine] = {split: summarize_split(results, mine, split, data) for split in splits}
    output = RUNS / ('summary' if mines == MINES and splits == SPLITS else 'summary_partial')
    output.mkdir(parents=True, exist_ok=True)
    for table, rows in results.items():
        if rows:
            write_csv(output / f'{table}.csv', rows)
    metadata = dict(primary_comparison=PRIMARY, draws=BOOTSTRAP_DRAW_COUNT, seed=BOOTSTRAP_SEED,
                    interval='paired fixed calendar-month bootstrap pooled by number of events or forecast days',
                    interpretation='One-month validation cannot estimate between-month variation. All evaluation is historical replay.',
                    verification=audit, script_sha256=file_sha256(Path(__file__)))
    (output / 'summary_audit.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {output}', flush=True)


if __name__ == '__main__':
    main()
