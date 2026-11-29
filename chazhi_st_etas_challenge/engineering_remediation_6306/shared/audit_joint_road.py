"""Check roadway ranking after preserving e20 front counts and revising back counts."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'road'))
sys.path.insert(0, str(PROJECT / 'regional_replay_6306'))
import replay_road
from replay_regions import Regions, ZONES, archive

GUARDS = {
    'front_guard_free': HERE.parent / 'regions/back_results/evaluation_daily.csv',
    'persistent_fixed': HERE.parent / 'regions/persistent_back_results/evaluation_daily.csv',
    'persistent_free': HERE.parent / 'regions/persistent_back_results/evaluation_daily.csv',
}


def adapt(archive_data, regions, path, model):
    daily = pd.read_csv(path)
    lines = daily.loc[daily.model.eq(model)].pivot(index='date', columns='zone', values='mean_count')
    counts = lines.loc[archive_data['dates'], list(ZONES)].to_numpy()
    total = counts.sum(axis=1)
    revised = np.empty_like(archive_data['corrected_xy'])
    for i, face in enumerate(archive_data['face_x']):
        labels = regions.labels(face)
        spatial = archive_data['corrected_xy'][i]
        current = np.bincount(labels.ravel(), spatial.ravel(), minlength=len(ZONES))
        np.testing.assert_allclose(counts[i, 0], archive_data['mu'][i] * current[0], atol=1e-8, rtol=0)
        new_shares = counts[i] / total[i]
        weights = np.divide(new_shares, current, out=np.zeros_like(current), where=current > 0)
        assert (counts[i, current == 0] == 0).all()
        revised[i] = spatial * weights[labels]
        np.testing.assert_allclose(np.bincount(labels.ravel(), revised[i].ravel(), minlength=len(ZONES)),
                                   new_shares, atol=1e-10, rtol=0)
    return {**archive_data, 'corrected_xy': revised, 'mu': total}


def main():
    input_npz = PROJECT / 'engineering_ppt_6306/probability_marginals.npz'
    with np.load(input_npz) as pack:
        data = {key: pack[key] for key in ('dates', 'mu', 'face_x', 'x_edges', 'y_edges', 'corrected_xy', 'reference_xy')}
    regions = Regions(data['x_edges'], data['y_edges'])
    roads, _, _ = replay_road.original.read_road_edges()
    _, table = archive()
    events = table[['event_id', 'date', 'timestamp', 'local_x_m', 'local_y_m']]
    hist, _ = replay_road.train_rates(roads, replay_road.catalog())
    arms = {'e20': data}
    arms.update({name: adapt(data, regions, file, name) for name, file in GUARDS.items()})
    comparison = {}
    for name, arm in arms.items():
        forecasts = replay_road.road_fields(roads, arm, events, 50., hist)
        summary = {}
        for budget in (1, 2, 3, 4):
            daily, _ = replay_road.score(forecasts, 'corrected', budget)
            assert daily.eligible.sum() == 17
            summary[budget * 100] = {'hits': int(daily.hits.sum()), 'eligible': 17,
                                     'mean_truncated_cost_m': float(daily.first_cost_m_sum.sum() / 17)}
        comparison[name] = summary
    assert [x['hits'] for x in comparison['e20'].values()] == [10, 12, 17, 17]
    (HERE / 'joint_road_audit.json').write_text(json.dumps(comparison, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
