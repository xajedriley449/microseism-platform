"""Extend the existing audited levels dataset, never rebuild from PNGs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT, sha, fresh, read_json, write_json, boolean, validate
from .features import auxiliary


def counts_from_events(e, dates, xe, ye, thresholds):
    n = np.zeros((len(dates), len(thresholds), len(ye)-1, len(xe)-1), np.int32)
    maximum = np.zeros((len(dates), len(ye)-1, len(xe)-1), float)
    idx = {str(d): i for i, d in enumerate(dates)}
    inside = e.x.between(xe[0], xe[-1]) & e.y.between(ye[0], ye[-1])
    for r in e[inside].itertuples():
        i = idx[r.date]
        ix = min(len(xe)-2, np.searchsorted(xe, r.x, side='right')-1)
        iy = min(len(ye)-2, np.searchsorted(ye, r.y, side='right')-1)
        n[i, :, iy, ix] += (r.energy_J >= thresholds).astype(np.int32)
        maximum[i, iy, ix] = max(maximum[i, iy, ix], r.energy_J)
    return n, maximum, inside


def audit_levels(e, arrays, samples, thresholds):
    rows = []
    subsets = [('catalog_all', e, None), ('usable_all', e, samples[samples.usable])]
    subsets += [(s, e, samples[samples.usable & (samples.split == s)]) for s in ['train', 'val', 'test']]
    for scope, events, selected in subsets:
        if selected is not None:
            events = events[events.date.isin(selected.target_date)]
            ids = selected.target_index.to_numpy(int)
        else:
            ids = np.arange(len(arrays['dates']))
        labels = np.searchsorted(thresholds, events.energy_J.to_numpy(), side='right')
        for k in range(len(thresholds)+1):
            g = events[labels == k]
            # Positive cells for an exclusive class are grid-day MAXIMUM classes.
            rows.append(dict(scope=scope, kind='exclusive', level=f'L{k}', events=len(g),
                             event_days=int(g.date.nunique()),
                             grid_days=int((arrays['classes'][ids] == k).sum())))
        for k, t in enumerate(thresholds):
            g = events[events.energy_J >= t]
            rows.append(dict(scope=scope, kind='cumulative', level=f'ge{t:g}', events=len(g),
                             event_days=int(g.date.nunique()),
                             grid_days=int(arrays['target'][ids, k].sum())))
    return pd.DataFrame(rows)


def prepare(base, source, output, thresholds, event_features=None, face_positions=None,
            faults=None, metadata=None):
    base, source = Path(base), Path(source)
    c0 = read_json(base/'config.json')
    if c0['thresholds_J'] != [10000., 100000.]:
        raise ValueError('Expected original two-threshold levels dataset')
    source_hashes = c0['source_hashes']
    for name, h in source_hashes.items():
        if sha(source/name) != h:
            raise ValueError(f'Source changed: {name}; rebuild the audited base first')
    for name, key in [('dataset.npz', 'dataset_sha256'), ('sample_manifest.csv', 'samples_sha256'),
                      ('daily_audit.csv', 'daily_audit_sha256')]:
        if sha(base/name) != c0[key]:
            raise ValueError(f'Base integrity failure: {name}')
    with np.load(base/'dataset.npz', allow_pickle=False) as z:
        a = {k: z[k].copy() for k in z.files}
    s = pd.read_csv(base/'sample_manifest.csv', keep_default_na=False)
    s['usable'] = boolean(s.usable)
    e = pd.read_csv(source/'events_selected.csv', dtype={'event_id': str})
    required = {'event_id', 'date', 'x', 'y', 'energy_J'}
    if not required <= set(e.columns) or e.event_id.isna().any() or e.event_id.duplicated().any():
        raise ValueError('Invalid cleaned event table')
    e['date'] = pd.to_datetime(e.date, errors='raise').dt.strftime('%Y-%m-%d')
    if not e.date.isin(a['dates']).all() or not np.isfinite(e[['x', 'y', 'energy_J']]).all().all() or (e.energy_J <= 0).any():
        raise ValueError('Invalid event dates, coordinates or energy')
    thresholds = np.asarray(thresholds, float)
    if thresholds.tolist() not in ([10000., 50000., 100000.], [10000., 100000.]):
        raise ValueError('Only predeclared three/four-class schemes are supported')
    counts, maximum, inside = counts_from_events(e, a['dates'], a['x_edges'], a['y_edges'], thresholds)
    # Prove that the preserved thresholds reproduce all original event counts.
    for j, t in enumerate(c0['thresholds_J']):
        k = thresholds.tolist().index(t)
        if not np.array_equal(counts[:, k], a['event_counts'][:, j]):
            raise ValueError('Original threshold counts cannot be reproduced')
    a.update(event_counts=counts, target=(counts > 0).astype(np.uint8),
             classes=(counts > 0).sum(1).astype(np.uint8), max_energy_J=maximum)
    channels = [dict(name=n, group='base', transform='log1p') for n in c0['channels']]
    aux_sources = {k: str(v) for k, v in [('event_features', event_features),
                   ('face_positions', face_positions), ('faults', faults)] if v}
    meta = None
    if aux_sources:
        if not metadata:
            raise ValueError('Auxiliary data require --aux-metadata with provenance declarations')
        meta = read_json(metadata)
        if meta.get('base_config_sha256') != sha(base/'config.json'):
            raise ValueError('Aux metadata must reference this exact base config SHA256')
        if meta.get('coordinate_system') != 'same_xy_as_base_in_meters':
            raise ValueError('Confirm auxiliary geometry uses original base X,Y in meters (not rotated 7303 coordinates)')
        for name in aux_sources:
            item = meta.get(name, {})
            if not item.get('source_description') or item.get('available_by_history_day_end') is not True:
                raise ValueError(f'Unconfirmed source/availability for {name}')
        if faults:
            known_before = pd.to_datetime(meta['faults'].get('known_before', ''), errors='coerce')
            if pd.isna(known_before) or known_before > pd.Timestamp(str(a['dates'][0])):
                raise ValueError('Static fault geometry must have a valid known_before date no later than dataset start')
    fields, extra, aux_audit = auxiliary(e, a['dates'], a['x_edges'], a['y_edges'],
                                       c0['sigma_m'], event_features, face_positions, faults)
    a['inputs'] = np.concatenate([a['inputs'], fields], axis=1)
    c = dict(version=1, thresholds_J=thresholds.tolist(), channels=channels+extra,
             seq_len=c0['seq_len'], coverage=c0['coverage'], base_config_sha256=sha(base/'config.json'),
             source_hashes=source_hashes, base_path=str(base.resolve()), source_path=str(source.resolve()),
             auxiliary_metadata=meta, auxiliary_hashes={k: sha(v) for k, v in aux_sources.items()},
             target='Next-day maximum single-event energy class per grid; nested occurrence labels',
             monitoring_note='Inherited base exploratory/strict eligibility; unknown is NOT confirmed zero activity',
             coordinate_note='Original XY meters; row zero smallest Y; same grid and sample dates as audited base')
    validate(a, c, s)
    out = fresh(output)
    np.savez_compressed(out/'dataset.npz', **a)
    s.to_csv(out/'sample_manifest.csv', index=False, encoding='utf-8-sig')
    e[~inside].to_csv(out/'out_of_bounds.csv', index=False, encoding='utf-8-sig')
    audit_levels(e, a, s, thresholds).to_csv(out/'level_audit.csv', index=False, encoding='utf-8-sig')
    write_json(out/'auxiliary_audit.json', aux_audit)
    c['files'] = {n: sha(out/n) for n in ['dataset.npz', 'sample_manifest.csv', 'level_audit.csv', 'auxiliary_audit.json', 'out_of_bounds.csv']}
    write_json(out/'config.json', c)
    print(f'Prepared {out}; channels={len(c["channels"])}; classes={len(thresholds)+1}; inspect level_audit.csv BEFORE training')
    return c, a, s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT/'input_6306_levels')
    p.add_argument('--source', type=Path, default=ROOT/'input_6306_daily_xy')
    p.add_argument('--output', type=Path, default=ROOT/'input_6306_fusion')
    p.add_argument('--scheme', choices=['four', 'three'], default='four')
    p.add_argument('--event-features', type=Path)
    p.add_argument('--face-positions', type=Path)
    p.add_argument('--faults', type=Path)
    p.add_argument('--aux-metadata', type=Path)
    a = p.parse_args()
    thresholds = [1e4, 5e4, 1e5] if a.scheme == 'four' else [1e4, 1e5]
    prepare(a.base, a.source, a.output, thresholds, a.event_features, a.face_positions, a.faults, a.aux_metadata)


if __name__ == '__main__':
    main()
