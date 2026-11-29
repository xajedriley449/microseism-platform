"""Optional observed-history features. No guessed geometry or future positions."""
import numpy as np
import pandas as pd
from scipy.special import ndtr


def kernel(x, y, xe, ye, sigma):
    k = np.outer(np.diff(ndtr((ye-y)/sigma)), np.diff(ndtr((xe-x)/sigma)))
    if k.sum() <= 0:
        raise ValueError('Zero Gaussian mass')
    return k/k.sum()


def distance_segment(points, a, b):
    v = b-a
    if np.dot(v, v) <= 0:
        raise ValueError('Zero-length geometry segment')
    t = np.clip(((points-a)*v).sum(-1)/np.dot(v, v), 0, 1)
    return np.linalg.norm(points-a-t[..., None]*v, axis=-1)


def numeric(frame, columns):
    v = frame[columns].apply(pd.to_numeric, errors='raise').to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError(f'Nonfinite geometry: {columns}')
    return v


def auxiliary(events, dates, xe, ye, sigma, event_path=None, face_path=None, fault_path=None):
    shape = (len(dates), len(ye)-1, len(xe)-1)
    fields, specs, audit = [], [], {}
    xx, yy = np.meshgrid((xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2)
    points = np.stack([xx, yy], axis=-1)
    area = np.outer(np.diff(ye), np.diff(xe))

    def add(name, group, value, transform='log1p'):
        fields.append(value.astype(np.float32))
        specs.append(dict(name=name, group=group, transform=transform))

    if event_path:
        f = pd.read_csv(event_path, dtype={'event_id': str})
        if f.empty or not {'event_id', 'dist_to_face_m'} <= set(f.columns) or f.event_id.duplicated().any():
            raise ValueError('Event features need unique event_id and dist_to_face_m; empty template is not data')
        if not set(f.event_id) <= set(events.event_id):
            raise ValueError('Unknown event IDs; join using source_event_map, never row order')
        f['dist_to_face_m'] = pd.to_numeric(f.dist_to_face_m, errors='raise')
        if np.isinf(f.dist_to_face_m).any() or not f.dist_to_face_m.notna().any():
            raise ValueError('No finite event distance values')
        g = events.merge(f[['event_id', 'dist_to_face_m']], on='event_id', how='left', validate='one_to_one')
        canvases = np.zeros((4, *shape))
        index = {d: i for i, d in enumerate(dates)}
        for r in g.itertuples():
            if not (xe[0] <= r.x <= xe[-1] and ye[0] <= r.y <= ye[-1]):
                continue
            d = r.dist_to_face_m
            j = 3 if pd.isna(d) else (0 if d > 0 else (1 if d < 0 else 2))
            canvases[j, index[r.date]] += kernel(r.x, r.y, xe, ye, sigma)*10000/area
        for name, value in zip(['ahead', 'behind', 'at_face', 'distance_unknown'], canvases):
            add('face_event_'+name+'_per_ha', 'face_events', value)
        audit['face_events'] = {'matched_finite': int(g.dist_to_face_m.notna().sum()),
                                'unknown': int(g.dist_to_face_m.isna().sum()),
                                'meaning': 'Historical event density by signed distance; not a grid distance field'}
    if face_path:
        f = pd.read_csv(face_path)
        required = ['date', 'x1', 'y1', 'x2', 'y2']
        if f.empty or not set(required) <= set(f.columns):
            raise ValueError('Face positions need date,x1,y1,x2,y2')
        f['date'] = pd.to_datetime(f.date, errors='raise').dt.strftime('%Y-%m-%d')
        if f.date.duplicated().any():
            raise ValueError('Multiple face positions on a date')
        numeric(f, required[1:])
        f = f.set_index('date')
        values, known = np.zeros(shape), np.zeros(shape)
        for i, date in enumerate(dates):
            if date in f.index:
                r = f.loc[date]
                values[i] = distance_segment(points, np.array([r.x1, r.y1]), np.array([r.x2, r.y2]))
                known[i] = 1
        if not known.any():
            raise ValueError('No face dates overlap dataset')
        add('face_segment_distance_m', 'face_grid', values)
        add('face_position_known', 'face_grid', known, 'identity')
        audit['face_grid'] = {'known_days': int(known[:, 0, 0].sum()), 'missing_days': int((known[:, 0, 0] == 0).sum()),
                              'meaning': 'Same-day observed face segment; input uses historical days only; no interpolation'}
    if fault_path:
        f = pd.read_csv(fault_path)
        if f.empty or not {'fault_id', 'vertex_order', 'x', 'y'} <= set(f.columns):
            raise ValueError('Fault CSV needs fault_id,vertex_order,x,y')
        numeric(f, ['vertex_order', 'x', 'y'])
        if f.fault_id.isna().any() or f.duplicated(['fault_id', 'vertex_order']).any():
            raise ValueError('Invalid fault IDs or duplicate vertices')
        dist = np.full(points.shape[:2], np.inf)
        for _, g in f.groupby('fault_id'):
            v = g.sort_values('vertex_order')[['x', 'y']].to_numpy(float)
            if len(v) < 2:
                raise ValueError('Every fault must have at least two vertices')
            for a, b in zip(v[:-1], v[1:]):
                dist = np.minimum(dist, distance_segment(points, a, b))
        add('fault_distance_m', 'fault', np.broadcast_to(dist, shape))
        audit['fault'] = {'faults': int(f.fault_id.nunique()), 'meaning': 'Planar distance to surveyed polylines, not 3-D fault-plane distance'}
    return (np.stack(fields, axis=1) if fields else np.empty((len(dates), 0, *shape[1:]), np.float32)), specs, audit
