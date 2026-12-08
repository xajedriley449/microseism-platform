"""Score fixed-XY forecasts over predeclared physical location windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REINFORCEMENT = ROOT / 'dongtan_reinforcement_20261207'
sys.path.insert(0, str(REINFORCEMENT / 'budget'))
from run_budget import CACHE, FORMAL, intervals, iter_fields

WINDOWS = {'Z5': (5., 0., 0.), 'Z10': (10., 0., 0.), 'Z25': (25., 0., 0.), 'XYZ10': (10., 10., 10.)}
ARM_MAP = ('base', 'sections')
EARLY_OUT = REINFORCEMENT / 'budget/event_ranks.csv'
LATE_OUT = REINFORCEMENT / 'replication/results/event_scores.csv'
SPLITS = {**FORMAL, 'later': ('2024-04-21', '2025-10-20')}


def exact_column_nll(field, axes, coords):
    voxel_mass = field[coords]
    xy_mass = field[:, coords[1], coords[2]].sum(axis=0)
    nll = -np.log(voxel_mass / (xy_mass * np.diff(axes[0])[coords[0]]))
    assert np.isfinite(nll).all()
    return nll


def interval_voxels(edge, origin, radius, cell):
    if not 0 <= cell < len(edge) - 1 or not edge[cell] <= origin < edge[cell + 1]:
        raise ValueError("Catalogue coordinates must lie in the corresponding in-domain voxel")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("A scoring window needs a finite, nonnegative half-width")
    if radius == 0.:
        return slice(cell, cell + 1), np.ones(1), edge[cell+1] - edge[cell]
    lo, hi = np.clip((origin - radius, origin + radius), edge[0], edge[-1])
    start = np.searchsorted(edge, lo, side='right') - 1
    stop = np.searchsorted(edge, hi, side='left')
    window_edges = edge[start:stop + 1]
    if hi <= lo:
        raise ValueError("The scoring window has no representable width in the grid")
    overlap = np.minimum(window_edges[1:], hi) - np.maximum(window_edges[:-1], lo)
    return slice(start, stop), overlap / np.diff(window_edges), hi - lo


def window_nll(field, axes, positions, coords, radius):
    result=[]
    for pos, index in zip(positions, np.stack(coords, axis=-1), strict=True):
        z,y,x = [interval_voxels(axis,p,h,i) for axis,p,h,i in zip(axes,pos,radius,index,strict=True)]
        wxy = y[1][:,None] * x[1][None,:]
        window_xy = float(np.sum(field[:,y[0],x[0]] * wxy[None]))
        window_joint = float(np.sum(field[z[0],y[0],x[0]] * (z[1][:,None,None] * wxy[None])))
        result.append(-np.log(window_joint / (window_xy * z[2])))
    return result


def early():
    cases=json.loads((CACHE/'cohort.json').read_text('utf-8'))
    lookup = {event['event_id']:event['position_zyx'] for case in cases for event in case['events']}
    bands = pd.read_csv(REINFORCEMENT.parent/'dongtan_experiment_closeout_20261205/energy/results/paired_event_energy.csv')
    energy_column = next(iter(c for c in ('energy_j','energy') if c in bands), None)
    if energy_column is None or bands.groupby('event_id')[energy_column].nunique(dropna=False).gt(1).any():
        raise ValueError('The frozen archive must provide one consistent energy per event')
    energies = bands.drop_duplicates('event_id').set_index('event_id')[energy_column]
    for observed, _, coords, axes, fields in iter_fields(FORMAL, include_compact=False):
        positions=np.array([lookup[event] for event in observed['event_id']])
        observed=observed.assign(energy_j=observed['event_id'].map(energies))
        yield observed, coords, axes, positions, (fields['full_base'], fields['same_xy_sections'])


def late():
    from later_fields import iter_later_fields
    for observed, _, coords, axes, baseline, updated in iter_later_fields():
        cols = ['z_m','local_y_m','local_x_m']
        pos = observed[cols].to_numpy()
        yield observed.assign(split='later'), coords, axes, pos, (baseline, updated)


def all_scores(iterator):
    rows=[]
    for observed, coords, axes, positions, fields in iterator:
        np.testing.assert_array_equal(np.stack(coords, axis=-1),
            np.stack([np.searchsorted(edge, positions[:,i], side='right')-1
                      for i,edge in enumerate(axes)], axis=-1))
        assert pd.to_datetime(observed['day']).nunique() == 1
        assert np.isfinite(observed['energy_j']).all()
        for mode, field in zip(ARM_MAP, fields, strict=True):
            for label, nll in [('point', exact_column_nll(field, axes, coords))] + [
                    (name, window_nll(field, axes, positions, coords, radius))
                    for name, radius in WINDOWS.items()]:
                rows.append(observed[['day','event_id','split','energy_j']].assign(model=mode, scenario=label, nll=nll))
    return pd.concat(rows, ignore_index=True)


def verify_exact(scores, archival_path, lookup, source_column):
    archived = pd.read_csv(archival_path, parse_dates=['day']).loc[lambda p: p[source_column].isin(lookup)].copy()
    if 'split' in archived:
        archived = archived.loc[archived['split'].isin(FORMAL)].copy()
    archived['model'] = archived[source_column].map(lookup)
    keys = ['day', 'event_id', 'model']
    points = scores.loc[scores['scenario'].eq('point')].copy()
    points['day'] = points['day'].astype('datetime64[ns]')
    predicted = points.set_index(keys, verify_integrity=True).sort_index()
    wanted = archived.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(predicted.index, wanted.index)
    np.testing.assert_allclose(predicted['nll'], wanted['z_given_xy_nll'], atol=1e-8, rtol=0.)
    return len(wanted)


def summarize(scores):
    results=[]
    for (split, scenario), sub in scores.groupby(['split','scenario']):
        table=sub.pivot(index=['day','event_id','energy_j'], columns='model', values='nll').reset_index()
        for label, part in [('C+D', table),('D only',table[table['energy_j'].ge(100_000)])]:
            err=(part['sections']-part['base']).to_numpy()
            data={'split':split,'scenario':scenario,'events':len(err),'days':part['day'].nunique(),
                  'threshold':label,'base_nll':part['base'].mean(),'sections_nll':part['sections'].mean(),
                  'delta':err.mean(),'improved_events':sum(err < -1e-10),'worsened_events':sum(err > 1e-10)}
            if part['day'].nunique()>1:
                data.update(intervals(part['day'],err,SPLITS[split]))
            results.append(data)
    return pd.DataFrame(results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['early','later'],required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    stage = args.stage
    out = args.out if args.out is not None else HERE / stage
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        is_later = stage=='later'
        point_archive = LATE_OUT if is_later else EARLY_OUT
        lookup = {'network_base':'base', 'section_update':'sections'} if is_later else {
            'full_base':'base', 'same_xy_sections':'sections'}
        scores=all_scores(late() if is_later else early())
        checked = verify_exact(scores, point_archive, lookup, 'method' if is_later else 'model')
        assert checked == (120 if is_later else 298)
        out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out/'event_scores.csv',encoding='utf-8-sig',index=False)
        summary=summarize(scores)
        summary.to_csv(out/'summary.csv',encoding='utf-8-sig',index=False)
        checks={file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in out.glob('*.csv')}
        (out/'verification.json').write_text(json.dumps({'point_scores_reproduced':checked,'artifacts':checks},indent=2)+'\n')
        print(summary.round(4).to_string(index=False))

