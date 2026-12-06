"""Fixed CPU comparison and XY proximity audit of the postdated 2024-04 drawing."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parent
sys.path.insert(0, str(ROOT))
import run_experiment as trial
import numpy as np

from geology_features import centers, distances_to_segments


OUTPUT = VERSION / 'postdated_proximity'
CAD = ROOT / 'artifacts/cad/segments.csv'
GRAPH = ROOT / 'artifacts/cad/graph_segments.csv'
PRIOR = ROOT / 'artifacts/experiment/plan_graph'
PENALTY = 0.1
ALPHA = 0.1
CUTS = (25.0, 50.0, 75.0, 150.0)
LABELS = ('0_to_25', '25_to_50', '50_to_75', '75_to_150', '150_or_more')
METHODS = ('KDE', 'plan_distance', 'straight_0p10', 'topology_0p10')
COMPARISONS = (('plan_distance', 'KDE'), ('straight_0p10', 'KDE'), ('topology_0p10', 'KDE'),
               ('straight_0p10', 'plan_distance'), ('topology_0p10', 'plan_distance'),
               ('topology_0p10', 'straight_0p10'))
BOUNDS = {'validation': ('2022-01', '2023-01'), 'evaluation': ('2023-01', '2024-02')}


def frozen_design(axes_xyz):
    groups, _ = trial.load_static(axes_xyz, CAD, None, None)
    design = groups['all']
    source = json.loads((PRIOR / 'run_metadata.json').read_text(encoding='utf-8'))
    selection = source['static_selection']['all']
    if selection['selected_l2'] != PENALTY or source['graph_selection']['selected_alpha'] != ALPHA:
        raise ValueError('The previous validation selection differs from the fixed design')
    for path in (CAD, GRAPH):
        if source['input_sha256'][str(path)] != trial.kde.sha256(path):
            raise ValueError(f'Frozen source changed: {path}')
    row, = [row for row in selection['candidates'] if row['l2'] == PENALTY]
    if set(row['coefficients']) != set(design.names):
        raise ValueError('Frozen planar features differ')
    return design, np.array([row['coefficients'][name] for name in design.names])


def roadway_distances(axes_xyz):
    endpoints = [[float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]
                 for row in trial.kde.read_csv(GRAPH) if row['kind'] == 'road_centerline']
    x, y, _ = map(centers, axes_xyz)
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    return endpoints, distances_to_segments(xy, endpoints).reshape(xy.shape[:2])


def make_bootstrap():
    rng = np.random.default_rng(trial.kde.BOOTSTRAP_SEED)
    draws = {}
    for split, bounds in BOUNDS.items():
        months = np.arange(*map(np.datetime64, bounds), np.timedelta64(1, 'M')).astype(str)
        draws[split] = months, rng.integers(len(months), size=(trial.kde.RESAMPLES, len(months)))
    return draws


def interval(days, differences, draws):
    months, sampled = draws
    labels = np.searchsorted(months, [day[:7] for day in days])
    n = np.bincount(labels, minlength=len(months))[sampled].sum(axis=1)
    positive = n > 0
    total = np.bincount(labels, weights=differences, minlength=len(months))[sampled].sum(axis=1)
    lo, hi = np.quantile(total[positive] / n[positive], (0.025, 0.975))
    return dict(mean_delta=float(np.mean(differences)), ci95_low=float(lo), ci95_high=float(hi),
                n_calendar_months=len(months), bootstrap_valid_draws=int(positive.sum()))


def diagnose():
    axes_xyz = trial.kde.domain_axes(trial.kde.DOMAIN)
    axes_zyx = tuple(reversed(axes_xyz))
    volume = trial.kde.measures(*axes_xyz)['XYZ']
    volume_xy = volume.sum(axis=0)
    catalog = trial.kde.catalog_by_date(axes_zyx)
    graph = trial.make_graph(GRAPH, axes_xyz)
    if graph.attach_m != 50 or graph.path_bandwidth_m != 100:
        raise ValueError('The graph defaults differ from the fixed diagnostic')
    design, coefficients = frozen_design(axes_xyz)
    endpoints, xy_distance = roadway_distances(axes_xyz)
    bands = np.digitize(xy_distance, CUTS)
    supported = graph.voxel_node >= 0
    volume_by_band = np.bincount(bands.ravel(), weights=volume_xy.ravel(), minlength=len(LABELS))
    volume_attached = float(volume_xy[supported].sum() / volume.sum())
    matches = {'KDE': 'A_KDE', 'plan_distance': 'B_geology', 'topology_0p10': 'C_graph'}
    original = {(row['split'], row['date'], row['event_id'], row['method'], float(row['budget'])): row
                for row in trial.kde.read_csv(PRIOR / 'event_metrics.csv') if row['method'] in matches.values()}
    verification = Counter()
    events, scores, daily = [], [], []
    for split in BOUNDS:
        dates = trial.kde.target_events(split, axes_zyx)
        for day_number, (day, targets) in enumerate(sorted(dates.items()), start=1):
            history, base = trial.base_field(day, catalog, axes_zyx, volume)
            plan = design.tilt(base, coefficients)
            topo, straight, used = trial.graph_alternatives(graph, history, plan, volume)
            predictions = dict(zip(METHODS, (base, plan, trial.mix(plan, straight, ALPHA),
                                             trial.mix(plan, topo, ALPHA)), strict=True))
            marginal = base.sum(axis=0)
            expected = np.bincount(bands.ravel(), weights=marginal.ravel(), minlength=len(LABELS))
            expected_attached = float(marginal[supported].sum())
            _, iy, ix = trial.target_indices(targets)
            point_xy = [trial.kde.event_point(event, 'XYZ')[[2, 1]] for event in targets]
            point_distance = distances_to_segments(point_xy, endpoints)
            for i, event in enumerate(targets):
                attached = bool(supported[iy[i], ix[i]])
                events.append(dict(split=split, date=day, event_id=event['event_id'], source_row=event['source_row'],
                                   voxel_axis_distance_m=xy_distance[iy[i], ix[i]], observed_axis_distance_m=point_distance[i],
                                   voxel_band=LABELS[bands[iy[i], ix[i]]], point_band=LABELS[np.digitize(point_distance[i], CUTS)],
                                   attached=int(attached), graph_day_supported=int(used)))
            daily.append(dict(split=split, date=day, n_targets=len(targets), graph_day_supported=int(used),
                              ab_history=len(history), ab_history_attached=graph.history_weights(history)[1]['history_attached'],
                              expected_attached_under_kde=expected_attached,
                              **dict(zip(LABELS, expected.tolist(), strict=True))))
            for name, field in predictions.items():
                for budget, nll, hit, distance, fraction, event in trial.measure_field(field, volume, axes_zyx, targets):
                    if name in matches:
                        key = split, day, event['event_id'], matches[name], budget
                        old = original.pop(key)
                        if not (abs(nll - float(old['density_nll'])) <= 1e-10 and hit == int(old['hit'])
                                and abs(distance - float(old['distance_m'])) <= 1e-8):
                            raise ValueError(f'Frozen replay mismatch at {key}')
                        verification[name] += 1
                    scores.append(dict(split=split, date=day, source_row=event['source_row'], event_id=event['event_id'],
                                       method=name, budget=budget, density_nll=nll, hit=hit,
                                       distance_m=distance, actual_fraction=fraction))
            if day_number % 30 == 0 or day_number == len(dates):
                print(f'{split} {day_number}/{len(dates)} target dates', flush=True)
    if original or set(verification.values()) != {350}:
        raise ValueError('Frozen postdated rows did not reconcile')
    return scores, events, daily, volume_by_band / volume.sum(), volume_attached, dict(verification)


def proximity_summary(events, daily, volume_bands, volume_attached, draws):
    output = []
    for split in BOUNDS:
        target = [row for row in events if row['split'] == split]
        day_lookup = {row['date']: row for row in daily if row['split'] == split}
        assert sum(row['n_targets'] for row in day_lookup.values()) == len(target)
        for label, physical in zip((*LABELS, 'nearest_graph_node_le_50'), (*volume_bands, volume_attached), strict=True):
            if label in LABELS:
                voxel = np.array([row['voxel_band'] == label for row in target])
                points = sum(row['point_band'] == label for row in target)
                key = label
            else:
                voxel = np.array([row['attached'] for row in target], dtype=bool)
                points = ''
                key = 'expected_attached_under_kde'
            days = [row['date'] for row in target]
            expected = np.array([day_lookup[day][key] for day in days])
            output.append(dict(split=split, band=label, n_events=len(target), voxel_count=int(voxel.sum()),
                               continuous_point_count=points, xyz_volume_fraction=float(physical),
                               event_fraction=float(voxel.mean()), expected_count_kde=float(expected.sum()),
                               expected_event_fraction_kde=float(expected.mean()),
                               **interval(days, voxel - expected, draws[split])))
    return output


def paired(scores, events, draws):
    summary = trial.summarize(scores)
    attached = {row['event_id']: bool(row['attached']) for row in events}
    rows = defaultdict(dict)
    for row in scores:
        rows[row['split'], row['budget'], row['method']][row['event_id']] = row
    output = []
    for split in BOUNDS:
        for budget in trial.BUDGETS:
            for model, control in COMPARISONS:
                a, b = rows[split, budget, model], rows[split, budget, control]
                assert a.keys() == b.keys()
                for subset, flag in (('all', None), ('graph_attached', True), ('outside_graph_attachment', False)):
                    keys = [key for key in a if flag is None or attached[key] == flag]
                    for metric in ('density_nll', 'hit', 'distance_m'):
                        values = np.array([a[key][metric] - b[key][metric] for key in keys])
                        output.append(dict(split=split, budget=budget, method=model, reference=control,
                                           subset=subset, metric=metric, n_events=len(keys),
                                           **interval([a[key]['date'] for key in keys], values, draws[split])))
    return summary, output


def main():
    scores, events, daily, volume_bands, volume_attached, checks = diagnose()
    draws = make_bootstrap()
    summary, pairs = paired(scores, events, draws)
    proximity = proximity_summary(events, daily, volume_bands, volume_attached, draws)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('event_scores', scores), ('event_proximity', events), ('day_support', daily),
                       ('proximity_summary', proximity), ('metrics', summary), ('paired_month_blocks', pairs)):
        trial.write_csv(OUTPUT / f'{name}.csv', rows)
    sources = (trial.kde.DOMAIN, trial.kde.CANONICAL, trial.kde.EVENTS, CAD, GRAPH,
               PRIOR / 'run_metadata.json', PRIOR / 'event_metrics.csv', VERSION / '方案.md',
               Path(__file__), ROOT / 'geology_features.py', ROOT / 'graph_features.py', ROOT / 'run_experiment.py',
               Path(trial.kde.__file__), trial.REFERENCE / 'src/spatial_metric_repair.py')
    trial.kde.write_json(OUTPUT / 'run_metadata.json', dict(
        mode='postdated_CAD_historical_exploration', cpu_only=True, dates='Asia/Shanghai',
        bands_m=CUTS, fit_from='prior 2022 validation selection for plan_distance, no new fit', alpha=ALPHA,
        planar_l2=PENALTY, attachment_m=50, kernel_bandwidth_m=100, bootstrap_seed=trial.kde.BOOTSTRAP_SEED,
        bootstrap_draws=trial.kde.RESAMPLES, reconciliation=checks,
        input_sha256={str(source): trial.kde.sha256(source) for source in sources}))
    print(f'Wrote {OUTPUT}; checks {checks}', flush=True)


if __name__ == '__main__':
    main()
