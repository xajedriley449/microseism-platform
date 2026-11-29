"""Check whether regional and layer calibration can share one probability field."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def rake(base, rows, columns):
    """Find positive row and column factors that preserve the joint table's support."""
    support_rows = base.sum(axis=2) > 0
    support_columns = base.sum(axis=1) > 0
    for target, support in ((rows, support_rows), (columns, support_columns)):
        if not np.array_equal(target > 0, support):
            raise ValueError('Proposed margins change the spatial support.')
        np.testing.assert_allclose(target.sum(axis=1), 1., atol=1e-9, rtol=0)
    col_factor = np.ones_like(columns)
    for iteration in range(1, 501):
        row_total = np.einsum('drl,dl->dr', base, col_factor)
        row_factor = np.divide(rows, row_total, out=np.ones_like(rows), where=support_rows)
        col_total = np.einsum('drl,dr->dl', base, row_factor)
        col_factor = np.divide(columns, col_total, out=np.ones_like(columns), where=support_columns)
        updated = base * row_factor[:, :, None] * col_factor[:, None, :]
        error = max(np.abs(updated.sum(axis=2) - rows).max(), np.abs(updated.sum(axis=1) - columns).max())
        if error <= 1e-10:
            return updated, row_factor, col_factor, iteration, error
    raise ValueError(f'Margin fitting did not converge, discrepancy {error:g}.')


def region_shares(path, name, data):
    rows = pd.read_csv(path, dtype={'date': str})
    rows = rows.loc[rows.model.eq(name)].pivot(index='date', columns='zone', values='share')
    return rows.loc[data['dates'], data['zones']].to_numpy()


def loss_interval(diff, dates, start, length=None):
    d = pd.DatetimeIndex(dates)
    keys = d.strftime('%Y-%m') if length is None else (d - pd.Timestamp(start)).days // length
    _, group = np.unique(keys, return_inverse=True)
    totals = np.bincount(group, weights=diff)
    counts = np.bincount(group)
    draw = np.random.default_rng(6306).integers(0, len(totals), size=(20000, len(totals)))
    return np.quantile(totals[draw].sum(axis=1) / counts[draw].sum(axis=1), [.025, .975]).tolist()


def evaluate(region_file, region_method, layer_file, name):
    data = np.load(HERE / 'evaluation_joint_support.npz')
    ev = pd.read_csv(HERE / 'evaluation_joint_events.csv', dtype={'event_id': str})
    i, r, z = ev[['date_index', 'zone', 'iz']].to_numpy(dtype=int).T
    base = data['corrected']
    rows, cols = base.sum(axis=2), base.sum(axis=1)
    target_rows = region_shares(region_file, region_method, data)
    alternate = np.load(layer_file)
    np.testing.assert_array_equal(alternate['dates'], data['dates'])
    target_cols = alternate['z_mass'] @ data['overlap']
    outputs = {'archive_e20': (rows, cols), 'region_only': (target_rows, cols),
               'layer_only': (rows, target_cols), 'both': (target_rows, target_cols)}
    rawscore = ev.mass_nll_corrected.to_numpy()
    results = {}
    start = str(data['dates'][0])
    for arm, (row_targets, col_targets) in outputs.items():
        updated, row_factor, col_factor, iterations, error = rake(base, row_targets, col_targets)
        # The old voxel held a uniform mixture of the reference layers that intersect it.
        multiplier = row_factor[i, r] * np.sum(data['overlap'][z] * col_factor[i], axis=1)
        nll = rawscore - np.log(multiplier)
        delta = nll - rawscore
        assert np.allclose(updated.sum(axis=(1, 2)), 1., atol=1e-10, rtol=0)
        results[arm] = {'voxel_nll_per_event': float(nll.mean()), 'vs_e20': float(delta.mean()),
                        'ci95_month': loss_interval(delta, ev.date, start),
                        'ci95_14d': loss_interval(delta, ev.date, start, 14),
                        'row_layer_solver_iterations': iterations, 'max_margin_error': float(error)}
        ev[arm + '_voxel_nll'] = nll
    assert abs(results['archive_e20']['vs_e20']) < 1e-10
    ev.to_csv(HERE / f'{name}_joint_scores.csv', index=False)
    metadata = {'region_model': region_method, 'layer_file': layer_file.name, 'days': len(rows), 'events': len(ev),
                'scope': 'retrospective joint-support experiment, layer mass aggregated geometrically within voxel',
                'candidate_nll': results}
    (HERE / f'{name}_joint_scores.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regional-forecasts', type=Path, required=True)
    parser.add_argument('--regional-model', required=True)
    parser.add_argument('--layer-forecast', type=Path, required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.regional_forecasts, args.regional_model, args.layer_forecast, args.name), indent=2))


if __name__ == '__main__':
    main()
