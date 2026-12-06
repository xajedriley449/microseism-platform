"""Historical next-day 6306 XYZ experiment. Run with the existing env2 Python -B."""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np

from geology_features import StaticGroups, centers, distances_to_segments

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'chazhi_6306_new6'
FROZEN_SCORES = REFERENCE / 'results/new6_kde_matched_ablation_v1/event_metrics.csv'
OUT = ROOT / 'artifacts' / 'experiment'
ALPHAS = (0.0, 0.10, 0.25, 0.50)
BUDGETS = (0.05, 0.10)

sys.path.insert(0, str(REFERENCE / 'scripts'))
import run_new6_kde_matched_ablation as kde


def load_training(axes_zyx):
    counts = Counter()
    events = defaultdict(list)
    for row in kde.read_csv(kde.EVENTS):
        date = row['timestamp'][:10]
        if float(row['energy_j']) < 10_000 or not '2020-02-14' <= date <= '2021-12-31':
            continue
        indices = kde.cell_indices(kde.event_point(row, 'XYZ'), axes_zyx)
        if indices is None:
            counts['outside_domain'] += 1
        elif date < '2020-02-23':
            counts['insufficient_nine_day_history'] += 1
        else:
            for key, value in zip(('iz', 'iy', 'ix'), indices, strict=True):
                row[key] = value
            events[date].append(row)
    return events, dict(counts)


def base_field(day, catalog, axes_zyx, volume):
    history = kde.history(day, 'AB', catalog)
    kernel = kde.kernel_axes(history, axes_zyx, kde.Candidate('AB', 40, 80))
    return history, kde.dense_mass(kernel, volume)


def target_indices(events):
    return tuple(np.asarray([kde.event_index(row, 'XYZ') for row in events]).T)


def fit_static(specifications, train, validation, catalog, axes_zyx, volume):
    records = {}
    for split, samples in (('train', train), ('validation', validation)):
        records[split] = defaultdict(list)
        for day, events in sorted(samples.items()):
            _, mass = base_field(day, catalog, axes_zyx, volume)
            indices = target_indices(events)
            for name, groups in specifications.items():
                records[split][name].append(groups.record(mass, indices))
    return {name: groups.select(records['train'][name], records['validation'][name])
            for name, groups in specifications.items()}


def load_static(axes_xyz, cad_path, coal_path, depth_reference):
    x, y, _ = map(centers, axes_xyz)
    lattice = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    by_kind = defaultdict(list)
    if cad_path:
        for row in kde.read_csv(cad_path):
            by_kind[row['kind']].append([float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')])
    distances = {kind: distances_to_segments(lattice, rows).reshape(len(y), len(x))
                 for kind, rows in by_kind.items()}
    coal = None
    if coal_path:
        with np.load(coal_path, allow_pickle=False) as source:
            assert np.allclose(x, source['x_centers_m']) and np.allclose(y, source['y_centers_m'])
            coal = np.asarray(source['coal_roof_z_yx_m'], dtype=float)
            assert coal.shape == (len(y), len(x)) and np.isfinite(coal).any()
    specifications = {'all': StaticGroups.build(axes_xyz, distances, coal)}
    if distances and coal is not None:
        specifications['plan_only'] = StaticGroups.build(axes_xyz, distances)
    if coal is not None:
        specifications['z_only'] = StaticGroups.build(axes_xyz, {}, depth_reference=depth_reference)
        specifications['all_plus_z'] = StaticGroups.build(axes_xyz, distances, coal, depth_reference)
    metadata = {'plan_segment_counts': {kind: len(rows) for kind, rows in sorted(by_kind.items())},
                'coal_roof_supported_xy_fraction': None if coal is None else float(np.isfinite(coal).mean())}
    return specifications, metadata


def make_graph(graph_path, axes_xyz):
    if graph_path is None:
        return None
    from graph_features import EngineeringGraph
    return EngineeringGraph(tuple(map(centers, axes_xyz)), graph_path)


def graph_alternatives(graph, history, base, volume):
    if graph is None:
        return base, base, False
    graph_mass = graph.mass(history, base, volume)
    if graph_mass is None:
        return base, base, False
    metric_mass = graph.mass(history, base, volume, metric_only=True)
    if metric_mass is None:
        metric_mass = base
    for field in (graph_mass, metric_mass):
        if field.shape != volume.shape or not np.isfinite(field).all() or np.min(field) < 0:
            raise ValueError('Invalid graph field')
        if not np.isclose(field.sum(), 1, rtol=1e-6, atol=1e-8):
            raise ValueError('Graph mass does not sum to one')
    return graph_mass, metric_mass, True


def mix(base, alternative, alpha):
    if not alpha or alternative is base:
        return base
    return (1 - alpha) * base + alpha * alternative


def select_graph(graph, static, beta, validation, catalog, axes_zyx, volume):
    alternatives = defaultdict(list)
    graph_days = 0
    for day, events in sorted(validation.items()):
        history, base = base_field(day, catalog, axes_zyx, volume)
        base = static.tilt(base, beta)
        indices = target_indices(events)
        connected, _, used = graph_alternatives(graph, history, base, volume)
        graph_days += used
        for alpha in ALPHAS:
            p = mix(base[indices], connected[indices], alpha)
            alternatives[alpha].extend(-np.log(p / volume[indices]))
    means = {alpha: float(np.mean(losses)) for alpha, losses in alternatives.items()}
    return min(means, key=lambda alpha: round(means[alpha], 10)), means, graph_days


def measure_field(mass, volume, axes_zyx, events):
    if not np.isclose(mass.sum(), 1, atol=1e-9):
        raise ValueError('Prediction mass does not sum to one')
    density = mass / volume
    if not np.isfinite(density).all() or density.min() <= 0:
        raise ValueError('Prediction density must be positive and finite')
    order = np.argsort(-density.ravel(), kind='stable')
    cumulative = np.cumsum(volume.ravel()[order])
    indices = target_indices(events)
    points = [kde.event_point(row, 'XYZ') for row in events]
    flat_target = np.ravel_multi_index(indices, volume.shape)
    nll = -np.log(density[indices])
    results = []
    for budget in BUDGETS:
        size = 1 + np.searchsorted(cumulative, budget * volume.sum())
        selected = order[:size]
        hit = np.isin(flat_target, selected)
        cells = np.unravel_index(selected, volume.shape)
        lower = np.array([edge[index] for edge, index in zip(axes_zyx, cells, strict=True)]).T
        upper = np.array([edge[index + 1] for edge, index in zip(axes_zyx, cells, strict=True)]).T
        distances = [0.0 if flag else float(np.sqrt(np.min(np.square(
            np.maximum(np.maximum(lower - point, point - upper), 0)).sum(axis=1))))
                     for flag, point in zip(hit, points, strict=True)]
        actual_fraction = float(cumulative[size - 1] / volume.sum())
        assert 0 <= actual_fraction - budget <= volume.max() / volume.sum() + 1e-13
        results.extend((budget, float(loss), int(flag), distance, actual_fraction, row)
                       for row, loss, flag, distance in zip(events, nll, hit, distances, strict=True))
    return results


def evaluate(splits, graph, alpha, groups, fit, catalog, axes_zyx, volume):
    results, support = [], []
    for split, samples in splits.items():
        for day_number, (day, events) in enumerate(sorted(samples.items()), start=1):
            history, base = base_field(day, catalog, axes_zyx, volume)
            fields = {'A_KDE': base}
            used = False
            if groups is not None:
                static = groups['all'].tilt(base, fit['all'][0])
                fields.update(B_geology=static, B_fixed_l2_0p1=groups['all'].tilt(base, fit['all'][1]))
                if 'plan_only' in groups:
                    fields['B_plan_only'] = groups['plan_only'].tilt(base, fit['plan_only'][0])
                if 'z_only' in groups:
                    fields['control_catalog_z'] = groups['z_only'].tilt(base, fit['z_only'][0])
                    fields['B_geology_plus_catalog_z'] = groups['all_plus_z'].tilt(base, fit['all_plus_z'][0])
                if graph is not None:
                    connected, metric, used = graph_alternatives(graph, history, static, volume)
                    diagnostic = mix(static, connected, 0.25)
                    fields['C_graph'] = diagnostic if alpha == 0.25 else mix(static, connected, alpha)
                    fields['C_fixed_alpha_0p25'] = diagnostic
                    fields['C_metric_only_alpha_0p25'] = mix(static, metric, 0.25)
            graph_attached = 0 if graph is None else graph.history_weights(history)[1]['history_attached']
            support.append(dict(split=split, date=day, ab_history=len(history), targets=len(events),
                                graph_used=int(used), graph_attached_ab=graph_attached))
            day_cache = {}
            for method, field in fields.items():
                if id(field) not in day_cache:
                    day_cache[id(field)] = measure_field(field, volume, axes_zyx, events)
                for budget, nll, hit, distance, fraction, event in day_cache[id(field)]:
                    results.append(dict(split=split, date=day, source_row=event['source_row'], event_id=event['event_id'],
                                        energy_band=event['energy_band'], method=method, view='XYZ', budget=budget,
                                        density_nll=nll, hit=hit, distance_m=distance, actual_fraction=fraction))
            if day_number % 30 == 0 or day_number == len(samples):
                print(f'{split}: scored {day_number}/{len(samples)} active days', flush=True)
    return results, support


def join_reference(results):
    references = defaultdict(dict)
    for row in kde.read_csv(FROZEN_SCORES):
        if row['view'] != 'XYZ' or row['method'] not in ('KDE_AB', 'T'):
            continue
        key = (row['split'], row['source_row'], row['event_id'], float(row['budget']))
        references[row['method']][key] = row
    checks = {'n': 0, 'max_abs_delta_nll': 0.0, 'max_abs_delta_distance_m': 0.0}
    for row in [row for row in results if row['method'] == 'A_KDE']:
        key = (row['split'], row['source_row'], row['event_id'], row['budget'])
        old = references['KDE_AB'].pop(key)
        if row['date'] != old['date'] or row['hit'] != int(old['hit']):
            raise ValueError(f'KDE reference mismatch: {key}')
        checks['n'] += 1
        for field in ('density_nll', 'distance_m'):
            name = 'max_abs_delta_nll' if field == 'density_nll' else 'max_abs_delta_distance_m'
            checks[name] = max(checks[name], abs(row[field] - float(old[field])))
        frozen = references['T'].pop(key)
        results.append(dict(row, method='reference_T', actual_fraction='', density_nll=float(frozen['density_nll']),
                            hit=int(frozen['hit']), distance_m=float(frozen['distance_m'])))
    if any(references.values()) or checks['max_abs_delta_nll'] > 1e-8 or checks['max_abs_delta_distance_m'] > 1e-7:
        raise ValueError(f'Frozen reference did not reconcile: {checks}')
    return checks


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        groups[row['split'], row['method'], row['budget']].append(row)
    return [dict(split=split, method=method, budget=budget, n_events=len(rows),
                 n_days=len({row['date'] for row in rows}), hit_count=sum(row['hit'] for row in rows),
                 mean_density_nll=float(np.mean([row['density_nll'] for row in rows])),
                 mean_distance_m=float(np.mean([row['distance_m'] for row in rows])))
            for (split, method, budget), rows in sorted(groups.items())]


def paired_bootstrap(results):
    paired = defaultdict(dict)
    for row in results:
        paired[row['split'], row['budget'], row['method']][row['event_id']] = row
    comparisons = [('B_geology', 'A_KDE'), ('C_graph', 'B_geology'), ('C_graph', 'A_KDE'),
                   ('B_fixed_l2_0p1', 'A_KDE'), ('B_plan_only', 'A_KDE'), ('B_geology', 'B_plan_only'),
                   ('control_catalog_z', 'A_KDE'), ('B_geology_plus_catalog_z', 'control_catalog_z'),
                   ('C_fixed_alpha_0p25', 'B_geology'), ('C_fixed_alpha_0p25', 'C_metric_only_alpha_0p25'),
                   ('reference_T', 'A_KDE')]
    output = []
    rng = np.random.default_rng(kde.BOOTSTRAP_SEED)
    bounds_by_split = {'validation': ('2022-01', '2023-01'), 'evaluation': ('2023-01', '2024-02')}
    for split, bounds in bounds_by_split.items():
        months = np.arange(*map(np.datetime64, bounds), np.timedelta64(1, 'M')).astype(str)
        sampled = rng.integers(0, len(months), size=(kde.RESAMPLES, len(months)))
        for budget in BUDGETS:
            for first, second in comparisons:
                a, b = paired.get((split, budget, first)), paired.get((split, budget, second))
                if a is None or b is None:
                    continue
                assert a.keys() == b.keys()
                month = np.array([row['date'][:7] for row in a.values()])
                index = np.searchsorted(months, month)
                n = np.bincount(index, minlength=len(months))
                counts = n[sampled].sum(axis=1)
                valid = counts > 0
                for metric in ('density_nll', 'hit', 'distance_m'):
                    d = np.array([row[metric] - b[key][metric] for key, row in a.items()])
                    sums = np.bincount(index, weights=d, minlength=len(months))
                    boot = sums[sampled].sum(axis=1)[valid] / counts[valid]
                    low, high = np.quantile(boot, [0.025, 0.975])
                    output.append(dict(split=split, budget=budget, method=first, reference=second, metric=metric,
                                       n_events=len(d), n_month_blocks=len(n), bootstrap_valid_draws=int(valid.sum()), mean_delta=float(d.mean()),
                                       ci95_low=float(low), ci95_high=float(high)))
    return output


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--config', type=Path, default=ROOT / 'experiment_config.json')
    args = parser.parse_args()
    config = {} if args.baseline_only else json.loads(args.config.read_text(encoding='utf-8'))
    inputs = {name: ROOT / path for name, path in config.get('inputs', {}).items()}
    axes_xyz = kde.domain_axes(kde.DOMAIN)
    axes_zyx = tuple(reversed(axes_xyz))
    volume = kde.measures(*axes_xyz)['XYZ']
    catalog = kde.catalog_by_date(axes_zyx)
    train, excluded = load_training(axes_zyx)
    splits = {name: kde.target_events(name, axes_zyx) for name in ('validation', 'evaluation')}
    groups, fit, graph, alpha = None, {}, None, 0.0
    metadata = dict(config=config, training_days=len(train), training_events=sum(map(len, train.values())),
                    training_excluded=excluded, volume_m3=float(volume.sum()), shape_zyx=list(volume.shape),
                    last_z_width_m=float(np.diff(axes_zyx[0])[-1]))
    print('Split event counts:', {name: sum(map(len, samples.values())) for name, samples in splits.items()}, flush=True)
    if not args.baseline_only:
        depth_reference = float(np.median([float(row['z_m']) for day in train.values() for row in day]))
        groups, features = load_static(axes_xyz, inputs.get('cad_segments'), inputs.get('coal_roof_npz'), depth_reference)
        features['catalog_z_control_reference_m'] = depth_reference
        if not groups['all'].names:
            raise ValueError('Provide at least one audited geology feature')
        graph = make_graph(inputs.get('graph_segments'), axes_xyz)
        fit = fit_static(groups, train, splits['validation'], catalog, axes_zyx, volume)
        for name, (_, _, penalty, records) in fit.items():
            print(f'Static {name}: L2={penalty}', flush=True)
        metadata['feature_inventory'] = features
        metadata['static_selection'] = {name: dict(selected_l2=record[2], candidates=record[3]) for name, record in fit.items()}
        if graph is not None:
            alpha, means, graph_days = select_graph(graph, groups['all'], fit['all'][0], splits['validation'], catalog, axes_zyx, volume)
            metadata['graph_selection'] = dict(selected_alpha=alpha, mean_validation_nll=means, validation_graph_supported_days=graph_days)
            print(f'Graph: alpha={alpha}; validation support={graph_days}', flush=True)
    rows, support = evaluate(splits, graph, alpha, groups, fit, catalog, axes_zyx, volume)
    metadata['reference_checks'] = join_reference(rows)
    input_files = [kde.DOMAIN, kde.CANONICAL, kde.EVENTS, FROZEN_SCORES, *inputs.values()]
    metadata['input_sha256'] = {str(path.resolve()): kde.sha256(path) for path in input_files}
    metadata['script_sha256'] = {path.name: kde.sha256(path) for path in (Path(__file__), ROOT / 'geology_features.py')}
    if graph is not None:
        metadata['script_sha256']['graph_features.py'] = kde.sha256(ROOT / 'graph_features.py')
    output = OUT / ('baseline' if args.baseline_only else config.get('output_name', 'replay'))
    output.resolve().relative_to(OUT.resolve())
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'event_metrics.csv', rows)
    write_csv(output / 'day_support.csv', support)
    write_csv(output / 'summary_metrics.csv', summarize(rows))
    write_csv(output / 'paired_month_bootstrap.csv', paired_bootstrap(rows))
    kde.write_json(output / 'run_metadata.json', metadata)
    print(f'Wrote {output}; baseline reconciliation: {metadata["reference_checks"]}', flush=True)


if __name__ == '__main__':
    main()
