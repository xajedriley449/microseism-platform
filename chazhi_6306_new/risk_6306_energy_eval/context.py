"""Read only recorded data and cached predictions; never import a model/trainer."""
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from .core import ARMS, require, read_json, sha, build_labels, probability


class Evidence:
    def __init__(self): self.hashes = {}

    def check(self, path, expected=None):
        path = Path(path).resolve()
        require(path.is_file(), 'Missing input: ' + str(path))
        actual = sha(path)
        if expected is not None: require(actual == expected, 'Input hash mismatch: ' + str(path))
        self.hashes[str(path)] = actual
        return path

    def verify(self):
        for name, digest in self.hashes.items():
            require(sha(name) == digest, 'Input changed during evaluation: ' + name)


def manifest_file(root, manifest, relative, evidence):
    relative = relative.replace('\\', '/')
    p = (Path(root) / relative).resolve()
    require(Path(root).resolve() in p.parents, 'Unsafe manifest path')
    require(relative in manifest, 'Unrecorded artifact: ' + relative)
    return evidence.check(p, manifest[relative])


def recorded_source(project, protocol, suffix, evidence):
    """Rebase the recorded Windows project suffix; never pick a newer session."""
    suffix = suffix.replace('\\', '/')
    matches = [(k.replace('\\', '/'), v) for k, v in protocol['source_fingerprints'].items()
               if k.replace('\\', '/').endswith('/' + suffix)
               and (suffix.startswith(('input_', 'data/')) or '/output_6306_rotated_v1/' in k.replace('\\', '/'))]
    require(len(matches) == 1, 'Ambiguous/missing recorded source: ' + suffix)
    name, digest = matches[0]
    if suffix.startswith(('input_', 'data/')):
        relative = suffix
    else:
        parts = PurePosixPath(name).parts
        anchors = [i for i, s in enumerate(parts) if s == 'output_6306_rotated_v1']
        require(len(anchors) == 1, 'Cannot rebase source path: ' + name)
        relative = '/'.join(parts[anchors[0]:])
    return evidence.check(Path(project) / relative, digest)


def select_period(samples, period):
    valid = samples[samples.usable]
    cut = '2023-01-01' if period == 'A' else '2023-07-01'
    train = valid[valid.target_date < cut].target_index.to_numpy(int)
    evaluation = valid[valid.target_date >= cut]
    if period == 'A': evaluation = evaluation[evaluation.target_date < '2023-07-01']
    ids = evaluation.target_index.to_numpy(int)
    require(len(train) and len(ids) and train.max() < ids.min(), 'Invalid period ' + period)
    return train, ids


def load_context(project, joint):
    project = Path(project).resolve(); joint = Path(joint).resolve(); evidence = Evidence()
    end = read_json(evidence.check(joint / 'completed.json'))
    require(end.get('status') == 'complete', 'Original engineering experiment is incomplete')
    manifest = end['hashes']
    old = read_json(manifest_file(joint, manifest, 'protocol.json', evidence))
    require(old['seeds'] == [42, 43, 44], 'Expected frozen seeds 42/43/44')
    require(set(old['comparisons']) == set(ARMS), 'Unexpected original comparison arms')
    cfg = read_json(recorded_source(project, old, 'input_6306_levels/config.json', evidence))
    identity = read_json(recorded_source(project, old, 'coordinate_audit.json', evidence))
    dataset = recorded_source(project, old, 'prepared_dataset.npz', evidence)
    with np.load(dataset, allow_pickle=False) as z:
        arr = {k: z[k].copy() for k in ('dates', 'x_edges', 'y_edges', 'active_mask',
                                       'cell_area_m2', 'event_counts')}
    dates = arr['dates'].astype(str); n = len(dates); area = arr['cell_area_m2']; active = area > 0
    require(np.array_equal(active, arr['active_mask']), 'Active domain mismatch')
    require(np.isfinite(area).all() and (area >= 0).all() and area.sum() > 0, 'Invalid cell areas')
    require(area.shape == (len(arr['y_edges'])-1, len(arr['x_edges'])-1), 'Grid dimensions differ')
    require((np.diff(pd.to_datetime(dates).values) == np.timedelta64(1, 'D')).all(), 'Calendar gaps')
    fractions = identity['grid_audit']['area_budget_fractions']
    require(set(fractions) == {'5', '10', '20'} and 0 < fractions['5'] < fractions['10'] < fractions['20'] <= 1,
            'Unexpected fixed area budgets')
    samples = pd.read_csv(recorded_source(project, old, 'sample_manifest.csv', evidence))
    require(samples.usable.dtype == bool, 'Expected boolean usable column')
    np.testing.assert_array_equal(samples.target_index, np.arange(n))
    np.testing.assert_array_equal(samples.target_date.astype(str), dates)
    monitoring = pd.read_csv(recorded_source(project, old, 'input_6306_daily_xy/daily_manifest.csv', evidence))
    require(not monitoring.date.duplicated().any(), 'Duplicate monitoring dates')
    monitoring = monitoring.set_index('date').reindex(dates)
    require(monitoring.monitoring_status.notna().all(), 'Missing monitoring metadata')
    samples['monitoring_status'] = monitoring.monitoring_status.to_numpy()
    require(not (samples.usable & samples.monitoring_status.eq('missing')).any(), 'Missing monitoring day marked usable')
    # Unknown monitoring status is retained exactly as in the original exploratory experiment.
    e = pd.read_csv(recorded_source(project, old, 'event_alignment.csv', evidence), float_precision='round_trip')
    require(not e.event_id.duplicated().any() and e.event_id.notna().all(), 'Invalid event IDs')
    require(len(e) == identity['match_audit']['matched_events'], 'Event catalog count changed')
    require(np.isfinite(e[['cad_x', 'cad_y', 'x', 'y', 'z', 'energy_J']]).all().all()
            and (e.energy_J > 0).all(), 'Nonfinite/invalid event attributes')
    xmin, xmax, ymin, ymax = cfg['bounds_xy']
    inside = e.cad_x.between(xmin, xmax) & e.cad_y.between(ymin, ymax)
    excluded = e.loc[~inside].copy(); e = e.loc[inside].copy().reset_index(drop=True)
    require(len(e) == identity['grid_audit']['events_in_same_physical_domain'], 'Physical domain mismatch')
    index = {d: i for i, d in enumerate(dates)}
    require(e.date.isin(index).all(), 'Event outside calendar')
    e['day_index'] = e.date.map(index).astype(int)
    for axis in ('x', 'y'):
        edges = arr[axis+'_edges']
        require(np.all(np.diff(edges) > 0), 'Unsorted grid edges')
        require(e[axis].between(edges[0]-1e-4, edges[-1]+1e-4).all(), 'Event outside grid')
        e[axis+'_index'] = np.clip(np.searchsorted(edges, e[axis], side='right')-1, 0, len(edges)-2)
    require(active[e.y_index, e.x_index].all(), 'Event inside inactive grid cell')
    require(e.datetime.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$', regex=True).all(),
            'Event timestamps need timezone offsets')
    dt = pd.to_datetime(e.datetime, utc=True).dt.tz_convert('Asia/Shanghai')
    require(np.array_equal(dt.dt.strftime('%Y-%m-%d'), e.date), 'Local timestamp/date mismatch')
    seconds = dt.dt.hour*3600 + dt.dt.minute*60 + dt.dt.second + dt.dt.microsecond/1e6
    e['time_bin'] = np.floor(seconds.to_numpy()/21600).astype(int)
    labels, cell_grade, day_grade = build_labels(e, n, area.shape)
    np.testing.assert_array_equal(labels['ge1e4']['xy'], arr['event_counts'][:, 0])
    np.testing.assert_array_equal(labels['ge1e5']['xy'], arr['event_counts'][:, 1])
    periods = {}; audits = {}
    for period in ('A', 'B'):
        train, ids = select_period(samples, period); periods[period] = (train, ids)
        audit = read_json(manifest_file(joint, manifest, f'audit/{period}_preprocessing.json', evidence))
        np.testing.assert_array_equal(train, audit['train_ids'])
        require(audit['time_bin_edges_hours'] == [0., 6., 12., 18., 24.], 'Unexpected time bins')
        audits[period] = audit
    require(not np.intersect1d(periods['A'][1], periods['B'][1]).size, 'Evaluation periods overlap')
    original_metrics = pd.read_csv(manifest_file(joint, manifest, 'metrics.csv', evidence))
    original_daily = pd.read_csv(manifest_file(joint, manifest, 'daily_scores.csv', evidence))
    original_time = pd.read_csv(manifest_file(joint, manifest, 'time_bin_scores.csv', evidence))
    require(len(original_metrics) == 24 and not original_metrics.duplicated(['period', 'arm', 'seed']).any(),
            'Original metric table must contain the complete 24 runs')
    return dict(project=project, joint=joint, evidence=evidence, manifest=manifest, original_protocol=old,
                dates=dates, area=area, active=active, fractions=fractions, samples=samples,
                events=e, excluded_events=excluded, labels=labels, cell_grade=cell_grade, day_grade=day_grade,
                periods=periods, audits=audits, original_metrics=original_metrics,
                original_daily=original_daily, original_time=original_time,
                source_run=dataset.parent, x_edges=arr['x_edges'], y_edges=arr['y_edges'])


def load_prediction(ctx, period, arm, seed):
    relative = f'predictions/{period}_{arm}_seed{seed}.npz'
    path = manifest_file(ctx['joint'], ctx['manifest'], relative, ctx['evidence'])
    ids = ctx['periods'][period][1]; area = ctx['area']; audit = ctx['audits'][period]
    ny, nx = area.shape; nz = len(audit['z_edges'])-1
    shapes = dict(xy=(ny, nx), xz=(nz, nx), yz=(nz, ny), tx=(4, nx), ty=(4, ny), tz=(4, nz),
                  day=(), time=(4,))
    with np.load(path, allow_pickle=False) as z:
        require(set(shapes) | {'ids'} <= set(z.files), 'Incomplete prediction cache: ' + str(path))
        require(np.issubdtype(z['ids'].dtype, np.integer), 'Prediction IDs must be integers')
        np.testing.assert_array_equal(z['ids'], ids)
        pred = {k: z[k].copy() for k in shapes}
    for k, shape in shapes.items():
        a = pred[k]
        require(a.shape == (len(ids), *shape) and np.isfinite(a).all() and (a >= 0).all(),
                'Invalid cached ' + k + ': ' + str(path))
    require(np.all(pred['xy'][:, ~ctx['active']] == 0), 'Predictions outside active domain')
    return pred


def verify_old_scores(ctx, period, arm, seed, pred, summary):
    meta = dict(period=period, arm=arm, seed=seed); records = []
    old = ctx['original_metrics']; match = old[(old.period == period) & (old.arm == arm) & (old.seed == seed)]
    require(len(match) == 1, 'Missing original metric row'); old = match.iloc[0]
    ids = ctx['periods'][period][1]; y = ctx['labels']['ge1e5']['xy'][ids] > 0
    yp = probability(pred['xy']); day = probability(pred['day']); time = probability(pred['time'])
    comparison = {k: summary[k] for k in ('days', 'events', 'cell_AP', 'day_AP', 'time_bin_AP',
                  'recall_top5', 'recall_top10', 'recall_top20', 'area_top5', 'area_top10', 'area_top20',
                  'event_time_top1_recall')}
    comparison.update(cell_brier=float(np.mean((yp[:, ctx['active']]-y[:, ctx['active']])**2)),
                      day_brier=float(np.mean((day-y.any((1, 2)))**2)),
                      time_bin_brier=float(np.mean((time-(ctx['labels']['ge1e5']['time'][ids] > 0))**2)))
    for metric, value in comparison.items():
        expected = old[metric]
        require((value is None and pd.isna(expected)) or
                (value is not None and np.isclose(value, expected, rtol=2e-6, atol=1e-9)),
                f'Original metric reproduction failed: {meta} {metric}: {value} vs {expected}')
        records.append(dict(**meta, metric=metric, recomputed=value, recorded=expected, passed=True))
    for name, values in [('original_daily', day), ('original_time', time.ravel())]:
        frame = ctx[name]; f = frame[(frame.period == period) & (frame.arm == arm) & (frame.seed == seed)]
        sort = ['date'] if name == 'original_daily' else ['date', 'time_bin']
        f = f.sort_values(sort)
        np.testing.assert_array_equal(f.date, ctx['dates'][ids] if name == 'original_daily'
                                      else np.repeat(ctx['dates'][ids], 4))
        if name == 'original_time': np.testing.assert_array_equal(f.time_bin, np.tile(np.arange(4), len(ids)))
        np.testing.assert_allclose(f['day_score' if name == 'original_daily' else 'score'], values, rtol=2e-6, atol=1e-9)
        observed = ctx['labels']['ge1e5']['xy'][ids].sum((1, 2)) if name == 'original_daily' else ctx['labels']['ge1e5']['time'][ids].ravel()
        np.testing.assert_array_equal(f.events, observed)
    return records
