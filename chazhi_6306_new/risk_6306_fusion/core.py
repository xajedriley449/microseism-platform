"""Shared data integrity, chronological splits and channel-specific scaling."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fresh(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Refusing to overwrite: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def boolean(values):
    s = pd.Series(values).astype(str).str.lower()
    if not s.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid Boolean column')
    return s.isin(['true', '1']).to_numpy()


def load(root):
    root = Path(root)
    c = read_json(root/'config.json')
    for name, expected in c['files'].items():
        if sha(root/name) != expected:
            raise ValueError(f'Data integrity failure: {name}')
    with np.load(root/'dataset.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    s = pd.read_csv(root/'sample_manifest.csv', keep_default_na=False)
    s['usable'] = boolean(s.usable)
    validate(a, c, s)
    return c, a, s


def validate(a, c, s):
    x, y, n = a['inputs'], a['target'], a['event_counts']
    if x.ndim != 4 or y.ndim != 4 or x.shape[0] != y.shape[0] or x.shape[2:] != y.shape[2:]:
        raise ValueError('Expected [day, channel/threshold, y, x]')
    if x.shape[1] != len(c['channels']) or y.shape[1] != len(c['thresholds_J']):
        raise ValueError('Channel/threshold metadata mismatch')
    if not np.isfinite(x).all() or not np.isfinite(n).all() or n.shape != y.shape:
        raise ValueError('Invalid arrays')
    if (n < 0).any() or not np.equal(n, np.floor(n)).all() or not np.array_equal(y, n > 0):
        raise ValueError('Invalid hard event counts')
    if (np.diff(n.astype(np.int64), axis=1) > 0).any():
        raise ValueError('Non-nested counts')
    if not np.array_equal(a['classes'], y.sum(axis=1)):
        raise ValueError('Invalid exclusive class labels')
    dates = a['dates'].astype(str)
    if list(dates) != list(pd.date_range(str(dates[0]), str(dates[-1])).strftime('%Y-%m-%d')):
        raise ValueError('Non-contiguous calendar')
    if len(s) != len(dates) or not np.array_equal(s.target_index, np.arange(len(dates))):
        raise ValueError('Sample indices do not match dates')
    if not np.array_equal(s.target_date.astype(str), dates):
        raise ValueError('Sample dates do not match arrays')
    length = c['seq_len']
    for r in s[s.usable].itertuples():
        i = int(r.target_index)
        if i < length or r.input_start != dates[i-length] or r.input_end != dates[i-1]:
            raise ValueError('Input window crosses target or has wrong length')
    for edges, size in ((a['x_edges'], x.shape[3]), (a['y_edges'], x.shape[2])):
        if len(edges) != size+1 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
            raise ValueError('Invalid grid edges')
        if not np.allclose(np.diff(edges), np.diff(edges)[0]):
            raise ValueError('Area-budget evaluation requires equal-area cells')


def period(s, name):
    u = s[s.usable]
    if name == 'development':
        tr, ev = u[u.split == 'train'], u[u.split == 'val']
    elif name == 'A':
        tr = u[u.target_date < '2023-01-01']
        ev = u[(u.target_date >= '2023-01-01') & (u.target_date < '2023-07-01')]
    elif name == 'B':
        tr, ev = u[u.target_date < '2023-07-01'], u[u.target_date >= '2023-07-01']
    else:
        raise ValueError(name)
    ti, ei = tr.target_index.to_numpy(int), ev.target_index.to_numpy(int)
    if not len(ti) or not len(ei) or ti.max() >= ei.min():
        raise ValueError('Empty or nonchronological training/evaluation split')
    return ti, ei


def select_channels(c, feature_set):
    groups = {'base': {'base'}, 'face-events': {'base', 'face_events'},
              'face-grid': {'base', 'face_grid'}, 'fault': {'base', 'fault'},
              'face-fault': {'base', 'face_grid', 'fault'},
              'all': {v['group'] for v in c['channels']}}
    wanted = groups[feature_set]
    present = {v['group'] for v in c['channels']}
    if not wanted <= present:
        raise ValueError(f'Requested features unavailable: {wanted-present}')
    return [i for i, v in enumerate(c['channels']) if v['group'] in wanted]


def transform_raw(x, specs):
    z = x.astype(np.float64).copy()
    for j, spec in enumerate(specs):
        kind = spec['transform']
        if kind == 'log1p':
            if (z[:, j] < 0).any():
                raise ValueError('Negative values in nonnegative channel')
            z[:, j] = np.log1p(z[:, j])
        elif kind == 'signed_log1p':
            z[:, j] = np.sign(z[:, j])*np.log1p(np.abs(z[:, j]))
        elif kind != 'identity':
            raise ValueError(kind)
    return z


def scale_inputs(x, specs, train_ids, length, scale=None):
    z = transform_raw(x, specs)
    if scale is None:
        if not len(train_ids) or min(train_ids) < length:
            raise ValueError('No valid training histories')
        history = np.unique(np.concatenate([np.arange(i-length, i) for i in train_ids]))
        scale = np.maximum(np.abs(z[history]).max(axis=(0, 2, 3)), 1e-6)
    scale = np.asarray(scale, float)
    if scale.shape != (x.shape[1],) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid scale')
    return (z/scale[None, :, None, None]).astype(np.float32), scale


def class_probs(q):
    q = np.asarray(q)
    if q.ndim != 4 or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError('Invalid exceedance probabilities')
    if (np.diff(q, axis=1) > 1e-7).any():
        raise ValueError('Non-monotone probabilities')
    return np.concatenate([1-q[:, :1], q[:, :-1]-q[:, 1:], q[:, -1:]], axis=1)


def code_hashes():
    return {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
