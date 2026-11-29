"""Verified rotated inputs; causal scaling; hard future high-event projection labels."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .geometry import make_grid, event_kernel

HISTORY = 10
VIEWS = ('xy', 'xz', 'yz', 'tx', 'ty', 'tz')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def verify(root, hashes):
    for name, digest in hashes.items():
        p = Path(root) / name.replace('\\', '/')
        require(sha(p) == digest, 'File changed: ' + str(p))


def select_period(samples, period):
    require(period in ('A', 'B'), 'Unknown period')
    s = samples[samples.usable]
    cut = '2023-01-01' if period == 'A' else '2023-07-01'
    train = s[s.target_date < cut].target_index.to_numpy(int)
    ev = s[s.target_date >= cut]
    if period == 'A':
        ev = ev[ev.target_date < '2023-07-01']
    ev = ev.target_index.to_numpy(int)
    require(len(train) > 0 and len(ev) > 0 and train.max() < ev.min(), 'Invalid chronological period')
    return train, ev


def inner_split(train):
    """Last 20% of usable training dates; purge train targets overlapping val histories."""
    train = np.asarray(train, int)
    require(len(train) >= 40 and np.all(np.diff(train) > 0), 'Insufficient/unsorted training dates')
    nval = max(1, int(np.ceil(len(train) * .2)))
    validation = train[-nval:]
    fit = train[train < validation[0] - HISTORY]
    require(len(fit) >= 20, 'Too few inner-training dates after 10-day purge')
    require(fit.max() < validation.min() - HISTORY, 'Inner history overlap')
    return fit, validation


def time_bins(events, bins):
    require(bins >= 2 and 24 % bins == 0, 'Future bins must divide 24 and be >= 2')
    require(events.datetime.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$', regex=True).all(),
            'Event timestamps must carry explicit timezone offsets')
    dt = pd.to_datetime(events.datetime, utc=True).dt.tz_convert('Asia/Shanghai')
    require((dt.dt.strftime('%Y-%m-%d') == events.date).all(), 'Local timestamp/date mismatch')
    seconds = dt.dt.hour * 3600 + dt.dt.minute * 60 + dt.dt.second + dt.dt.microsecond / 1e6
    return np.floor(seconds.to_numpy() * bins / 86400).astype(int)


def load_source(project, source_run=None):
    project = Path(project)
    if source_run is None:
        candidates = sorted((project / 'output_6306_rotated_v1').glob('session_*'))
        candidates = [p for p in candidates if (p / 'completed.json').exists()
                      and read_json(p / 'completed.json').get('status') == 'rotated_experiment_complete']
        require(bool(candidates), 'No completed rotated experiment; pass --source-run explicitly')
        source_run = candidates[-1]
    source_run = Path(source_run).resolve()
    protocol = read_json(source_run / 'protocol.json')
    prepared = read_json(source_run / 'prepared_completed.json')
    require(prepared.get('status') == 'rotated_data_verified_and_rebuilt', 'Rotated audit incomplete')
    needed = {'prepared_dataset.npz', 'sample_manifest.csv', 'event_alignment.csv', 'coordinate_audit.json'}
    require(needed <= set(prepared['hashes']), 'Missing source artifact hashes')
    verify(source_run, prepared['hashes'])
    identity = protocol['identity']
    require(read_json(source_run / 'coordinate_audit.json') == identity, 'Coordinate identity mismatch')
    verify(project / 'input_6306_levels', identity['original_dataset'])
    verify(project / 'input_6306_daily_xy', identity['clean_source_hashes'])
    extra = {'data/6306_xyzet_rotated.csv': identity['rotated_csv_sha256'],
             'data/6306_all.csv': identity['raw_catalog_sha256'],
             'input_6306_daily_xy/summary.json': identity['summary_sha256']}
    verify(project, extra)
    cfg = read_json(project / 'input_6306_levels/config.json')
    require(cfg['seq_len'] == HISTORY and cfg['thresholds_J'] == [1e4, 1e5], 'Unexpected frozen task')
    with np.load(source_run / 'prepared_dataset.npz', allow_pickle=False) as z:
        arr = {k: z[k].copy() for k in z.files}
    samples = pd.read_csv(source_run / 'sample_manifest.csv')
    require(samples.usable.dtype == bool, 'Invalid usable column; expected True/False')
    np.testing.assert_array_equal(samples.target_index, np.arange(len(arr['dates'])))
    np.testing.assert_array_equal(samples.target_date, arr['dates'])
    days = pd.to_datetime(arr['dates'])
    require((np.diff(days.values) == np.timedelta64(1, 'D')).all(), 'Calendar gaps')
    np.testing.assert_array_equal(arr['target'], arr['event_counts'] > 0)
    require(np.isfinite(arr['inputs']).all() and (arr['inputs'] >= 0).all(), 'Invalid frozen inputs')
    xmin, xmax, ymin, ymax = cfg['bounds_xy']
    grid = make_grid(np.array([xmin, xmax]), np.array([ymin, ymax]), cfg['requested_max_cell_m'])
    for key in ('x_edges', 'y_edges', 'cell_area_m2', 'domain_polygon'):
        np.testing.assert_allclose(grid[key], arr[key], rtol=1e-10, atol=1e-6)
    np.testing.assert_array_equal(arr['active_mask'], arr['cell_area_m2'] > 0)
    e = pd.read_csv(source_run / 'event_alignment.csv', float_precision='round_trip')
    require(len(e) == identity['match_audit']['matched_events'] and not e.event_id.duplicated().any(),
            'Event identity/count mismatch')
    require(np.isfinite(e[['x', 'y', 'z', 'energy_J']]).all().all() and (e.energy_J > 0).all(), 'Bad events')
    e = e[e.cad_x.between(xmin, xmax) & e.cad_y.between(ymin, ymax)].reset_index(drop=True)
    require(len(e) == identity['grid_audit']['events_in_same_physical_domain'], 'Domain event count mismatch')
    idx = {str(d): i for i, d in enumerate(arr['dates'])}
    require(e.date.isin(idx).all(), 'Event outside calendar')
    e['day_index'] = e.date.map(idx).astype(int)
    for name in ('x', 'y'):
        edges = arr[name + '_edges']
        require(e[name].between(edges[0] - 1e-4, edges[-1] + 1e-4).all(), 'Event outside rotated grid')
        e[name + '_index'] = np.clip(np.searchsorted(edges, e[name], side='right') - 1, 0, len(edges)-2)
    require(arr['active_mask'][e.y_index, e.x_index].all(), 'Event in inactive cell')
    check = np.zeros_like(arr['event_counts'])
    for k, threshold in enumerate((1e4, 1e5)):
        high = e[e.energy_J >= threshold]
        np.add.at(check[:, k], (high.day_index, high.y_index, high.x_index), 1)
    np.testing.assert_array_equal(check, arr['event_counts'])
    # Compute clipped-domain XY kernels once and reuse their true X/Y marginals.
    wx, wy = [], []
    for r in e.itertuples(index=False):
        kernel = event_kernel(grid, r.x, r.y, cfg['sigma_m'])
        wx.append(kernel.sum(0)); wy.append(kernel.sum(1))
    fingerprints = {str(source_run / n): sha(source_run / n)
                    for n in (*prepared['hashes'], 'prepared_completed.json', 'protocol.json')}
    for root, hashes in [(project, extra), (project/'input_6306_levels', identity['original_dataset']),
                         (project/'input_6306_daily_xy', identity['clean_source_hashes'])]:
        fingerprints.update({str(root / n): digest for n, digest in hashes.items()})
    return dict(arr=arr, samples=samples, events=e, wx=np.asarray(wx), wy=np.asarray(wy),
                sigma=cfg['sigma_m'], fractions=identity['grid_audit']['area_budget_fractions'],
                source_run=str(source_run), fingerprints=fingerprints, source_identity=identity)


def make_labels(e, arr, ze, bins):
    """Hard counts, no KDE smoothing, all six projections of exactly the same events."""
    n, ny, nx = len(arr['dates']), len(arr['y_edges'])-1, len(arr['x_edges'])-1
    nz = len(ze)-1
    shape = {'xy': (ny,nx), 'xz': (nz,nx), 'yz': (nz,ny),
             'tx': (bins,nx), 'ty': (bins,ny), 'tz': (bins,nz)}
    labels = {k: np.zeros((n, *s), np.float32) for k, s in shape.items()}
    tb = time_bins(e, bins)
    zi = np.clip(np.searchsorted(ze, e.z, side='right')-1, 0, nz-1)
    hi = e.energy_J.to_numpy() >= 1e5
    d, x, y = [e[c].to_numpy(int)[hi] for c in ('day_index','x_index','y_index')]
    t, z = tb[hi], zi[hi]
    for k, indices in {'xy':(d,y,x), 'xz':(d,z,x), 'yz':(d,z,y),
                       'tx':(d,t,x), 'ty':(d,t,y), 'tz':(d,t,z)}.items():
        np.add.at(labels[k], indices, 1)
    np.testing.assert_array_equal(labels['xy'], arr['event_counts'][:, 1])
    totals = labels['xy'].sum((1,2))
    for a in labels.values():
        np.testing.assert_array_equal(a.sum((1,2)), totals)
    np.testing.assert_array_equal(labels['tx'].sum(2), labels['ty'].sum(2))
    np.testing.assert_array_equal(labels['tx'].sum(2), labels['tz'].sum(2))
    return labels, tb


def prepare_stage(ctx, train_ids, bins=4, z_bins=16):
    arr, e = ctx['arr'], ctx['events']
    train_ids = np.asarray(train_ids, int)
    require(len(train_ids) and train_ids.min() >= HISTORY, 'Insufficient history')
    hist = np.unique(np.concatenate([np.arange(i-HISTORY, i) for i in train_ids]))
    fit = e[e.day_index.isin(hist)]
    require(fit.z.nunique() > 1, 'Training historical Z is missing/constant')
    sigma = float(ctx['sigma'])
    ze = np.linspace(fit.z.min()-3*sigma, fit.z.max()+3*sigma, z_bins+1)
    n, nx, ny = len(arr['dates']), len(arr['x_edges'])-1, len(arr['y_edges'])-1
    xz = np.zeros((n,3,z_bins,nx), np.float64)
    yz = np.zeros((n,3,z_bins,ny), np.float64)
    for j, r in enumerate(e.itertuples(index=False)):
        wz = np.diff(ndtr((ze - np.clip(r.z, ze[0], ze[-1]))/sigma))
        require(np.isfinite(wz).all() and wz.sum() > 0, 'Invalid Z kernel')
        wz /= wz.sum()
        ch = 2 if r.energy_J >= 1e5 else 1
        for a, spatial in ((xz, ctx['wx'][j]), (yz, ctx['wy'][j])):
            kernel = np.outer(wz, spatial)
            a[r.day_index,0] += kernel; a[r.day_index,ch] += r.energy_J * kernel
    raw = dict(xy=arr['inputs'], xz=(xz*10000/np.outer(np.diff(ze),np.diff(arr['x_edges']))).astype(np.float32),
               yz=(yz*10000/np.outer(np.diff(ze),np.diff(arr['y_edges']))).astype(np.float32))
    views, scales = {}, {}
    for k, a in raw.items():
        s = np.maximum(np.log1p(a[hist].astype(np.float64)).max(axis=(0,2,3)), 1e-6).astype(np.float32)
        scales[k] = s.tolist(); views[k] = np.log1p(a).astype(np.float32)/s[None,:,None,None]
        require(np.isfinite(views[k]).all(), 'Nonfinite history tensor')
    labels, tb = make_labels(e, arr, ze, bins)
    active = arr['active_mask']
    masks = dict(xy=active, xz=np.broadcast_to(active.any(0),(z_bins,nx)).copy(),
                 yz=np.broadcast_to(active.any(1),(z_bins,ny)).copy(),
                 tx=np.broadcast_to(active.any(0),(bins,nx)).copy(),
                 ty=np.broadcast_to(active.any(1),(bins,ny)).copy(), tz=np.ones((bins,z_bins),bool))
    hist_mask = e.day_index.isin(hist).to_numpy()
    require(len(np.unique(tb[hist_mask])) > 1, 'Training timestamps occupy only one future bin; inspect source times')
    audit = dict(train_ids=train_ids.tolist(), fit_history_start=str(arr['dates'][hist[0]]),
                 fit_history_end=str(arr['dates'][hist[-1]]), z_edges=ze.tolist(), scales=scales,
                 time_bin_edges_hours=np.linspace(0,24,bins+1).tolist(), timezone='Asia/Shanghai',
                 train_history_time_histogram=np.bincount(tb[hist_mask],minlength=bins).tolist(),
                 z_overflow_events=int(((e.z<ze[0])|(e.z>ze[-1])).sum()),
                 z_overflow_policy='clip to train-fitted boundary; retain all events and dates',
                 timestamp_note='Catalogue timestamps parsed; instrument/reporting accuracy not independently verified')
    return dict(views=views, labels=labels, masks=masks, audit=audit, bins=bins, z_bins=z_bins,
                area=arr['cell_area_m2'])


def history_batch(views, ids):
    ids = np.asarray(ids, int)
    require(len(ids) > 0 and ids.min() >= HISTORY, 'Invalid history ids')
    return {k: np.stack([a[i-HISTORY:i] for i in ids]) for k, a in views.items()}


