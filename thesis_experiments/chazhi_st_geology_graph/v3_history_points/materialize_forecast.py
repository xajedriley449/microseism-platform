"""Reconstruct a frozen day-ahead XYZ probability/count field on demand."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_history import BACKGROUND, LEARNED, basis_for, digest
from event_data import load_mine
from spatial_score import Candidate, Grid, kde_basis


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mine', required=True, choices=('1208', '6306'))
    parser.add_argument('--split', default='evaluation', choices=('validation', 'evaluation'))
    parser.add_argument('--date', help='Target date YYYY-MM-DD; defaults to the first frozen date')
    parser.add_argument('--method', default='causal_graph', choices=('KDE', *LEARNED))
    parser.add_argument('--write-field', action='store_true', help='Save exact float64 probability mass and axis edges')
    args = parser.parse_args()
    run = ROOT / 'runs' / args.mine / args.split
    with (run / 'forecast_recipes.jsonl').open(encoding='utf-8') as stream:
        rows = map(json.loads, stream)
        recipe = next(row for row in rows if args.date is None or row['date'] == args.date)
    selection_path = run.parent / 'training/selection.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    score_manifest = json.loads((run / 'score_manifest.json').read_text(encoding='utf-8'))
    if (score_manifest['selection_sha256'] != digest(selection_path)
            or score_manifest['recipe_sha256'] != digest(run / 'forecast_recipes.jsonl')):
        raise ValueError('Frozen selection or forecast recipe changed')
    data = load_mine(args.mine)
    if json.loads(json.dumps(data.audit)) != selection['source_audit']:
        raise ValueError('Historical forecast source audit changed')
    grid = Grid(data.edges_xyz)
    day = next(day for day in data.splits[args.split] if day.day == recipe['date'])
    if list(day.history_ids) != recipe['history_ids']:
        raise ValueError('Historical event keys changed')
    if args.method == 'KDE':
        basis, weights = kde_basis(grid, day.history_xyz, day.history_band, Candidate(**recipe['KDE']))
    else:
        basis = basis_for(grid, recipe['centers_xyz_m'], recipe['sigma_xyz_m'])
        weights = recipe['mixture_weights'][args.method]
    mass = basis.dense_mass(weights, background=BACKGROUND)
    mass_total = float(mass.sum())
    if not np.isclose(mass_total, 1.0, atol=1e-10, rtol=0) or not np.isfinite(mass).all() or mass.min() < 0:
        raise ValueError('Invalid probability field')
    rate = float(recipe['expectation_count'])
    print(json.dumps(dict(date=recipe['date'], method=args.method, shape_zyx=mass.shape,
                          probability_mass=mass_total, expectation_count=rate,
                          expected_count_field_sum=mass_total * rate), ensure_ascii=False))
    if args.write_field:
        output = run / f'field_{recipe["date"]}_{args.method}.npz'
        x, y, z = grid.edges_xyz
        np.savez_compressed(output, probability_mass_zyx=mass, x_edges_m=x, y_edges_m=y, z_edges_m=z,
                            expectation_count=rate)
        print(output)


if __name__ == '__main__':
    main()
